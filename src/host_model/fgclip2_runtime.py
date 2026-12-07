from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForCausalLM, AutoTokenizer

MODEL_PATH = Path("./models/fg-clip2-large")
SHORT_TEXT_MAX_LENGTH = 64
LONG_TEXT_MAX_LENGTH = 196


class FGClip2Embedder:
    """Local FG-CLIP 2 encoder shared by the serving worker and indexer."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        device: str | None = None,
    ) -> None:
        self.device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        self.model_path = Path(model_path) if model_path else MODEL_PATH
        self.short_text_max_length = SHORT_TEXT_MAX_LENGTH
        self.long_text_max_length = LONG_TEXT_MAX_LENGTH

        if not self.model_path.is_dir():
            raise FileNotFoundError(
                f"FG-CLIP 2 model not found: {self.model_path}. "
                "Download it before starting the worker."
            )

        source = str(self.model_path)
        options = {
            "local_files_only": True,
            "trust_remote_code": True,
        }
        self.tokenizer = AutoTokenizer.from_pretrained(source, **options)
        self.image_processor = AutoImageProcessor.from_pretrained(source, **options)
        self.model = AutoModelForCausalLM.from_pretrained(source, **options)
        self.model.to(self.device)
        self.model.eval()
        self._repair_text_position_ids()

    def _repair_text_position_ids(self) -> None:
        """Replace the model's expand()-view position_ids buffer with a real tensor.

        Fgclip2TextEmbeddings registers `torch.arange(...).expand((1, -1))` with
        `persistent=False`. That view can dangle after init, so short-text
        embedding lookups gather garbage indices and trip a CUDA assert.
        """
        embeddings = self.model.text_model.embeddings
        length = embeddings.position_embedding_res.num_embeddings
        embeddings.register_buffer(
            "position_ids",
            torch.arange(length, device=self.device).unsqueeze(0),
            persistent=False,
        )

    @staticmethod
    def _max_image_patches(image: Image.Image) -> int:
        width, height = image.size
        patches = (width // 16) * (height // 16)
        if patches > 784:
            return 1024
        if patches > 576:
            return 784
        if patches > 256:
            return 576
        if patches > 128:
            return 256
        return 128

    @staticmethod
    def _normalize(embedding: torch.Tensor) -> np.ndarray:
        embedding = torch.nn.functional.normalize(embedding.float(), dim=-1)
        return embedding.squeeze(0).cpu().numpy()

    def _select_text_walk(self, text: str) -> tuple[str, int]:
        token_ids = self.tokenizer(
            text,
            add_special_tokens=True,
            truncation=False,
        )["input_ids"]
        if len(token_ids) > self.short_text_max_length:
            return "long", self.long_text_max_length
        return "short", self.short_text_max_length

    def embed_text(self, text: str) -> np.ndarray:
        if not text.strip():
            raise ValueError("Text query must not be empty.")

        lowered = text.lower()
        walk_type, max_length = self._select_text_walk(lowered)
        tokens = self.tokenizer(
            [lowered],
            padding="max_length",
            max_length=max_length,
            truncation=True,
            return_tensors="pt",
        )
        input_ids = tokens["input_ids"].to(self.device)
        position_ids = torch.arange(
            input_ids.shape[-1], device=self.device
        ).unsqueeze(0)
        with torch.inference_mode():
            embedding = self.model.get_text_features(
                input_ids=input_ids,
                position_ids=position_ids,
                walk_type=walk_type,
            )
        return self._normalize(embedding)

    def embed_image(self, image: Image.Image) -> np.ndarray:
        inputs = self.image_processor(
            images=image.convert("RGB"),
            max_num_patches=self._max_image_patches(image),
            return_tensors="pt",
        ).to(self.device)
        with torch.inference_mode():
            embedding = self.model.get_image_features(**inputs)
        return self._normalize(embedding)
