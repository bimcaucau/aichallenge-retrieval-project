import io
import os
import torch
import numpy as np
from PIL import Image
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import JSONResponse
from transformers import AutoProcessor, AutoModel

# Ép HuggingFace tải/load cache từ Cubi/models_cache y như script trích xuất để tái sử dụng
os.environ["HF_HOME"] = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "..", "models_cache")

app = FastAPI(default_response_class=JSONResponse)

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
MODEL_ID = "google/siglip2-so400m-patch16-naflex"

print(f"--- [Worker] Loading {MODEL_ID} on {DEVICE}... ---")
try:
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = AutoModel.from_pretrained(MODEL_ID).to(DEVICE)
    model.eval()
    print("--- [Worker] Model loaded successfully! ---")
except Exception as e:
    print(f"--- [Worker] FATAL: Failed to load {MODEL_ID}: {e} ---")
    raise e


@app.post("/embed")
async def embed_endpoint(
    text_query: str = Form(None),
    image_file: UploadFile = File(None)
):
    """
    Extract embeddings for image or text inputs using SigLIP2 NAFlex.
    """
    try:
        if image_file:
            content = await image_file.read()
            image = Image.open(io.BytesIO(content)).convert("RGB")
            
            inputs = processor(images=[image], return_tensors="pt", padding=True)
            if "pixel_values" in inputs:
                inputs["pixel_values"] = inputs["pixel_values"].to(DEVICE)
            else:
                inputs = {k: v.to(DEVICE) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
                
            with torch.inference_mode(), torch.autocast(device_type="cuda" if "cuda" in DEVICE else "cpu", dtype=torch.float16):
                outputs = model.get_image_features(**inputs) if hasattr(model, 'get_image_features') else model(**inputs)
                
                # Trích xuất Tensor gốc
                if hasattr(outputs, "image_embeds"):
                    image_features = outputs.image_embeds
                elif hasattr(outputs, "pooler_output"):
                    image_features = outputs.pooler_output
                elif hasattr(outputs, "last_hidden_state"):
                    image_features = outputs.last_hidden_state.mean(dim=1)
                else:
                    image_features = outputs
                    
                image_features = image_features.float()
                image_features = image_features / image_features.norm(dim=-1, keepdim=True)
                embedding = image_features.cpu().numpy()[0].tolist()
            
            return {"embedding": [embedding]}
            
        elif text_query:
            # Trích xuất văn bản tương đương
            inputs = processor(text=[text_query], return_tensors="pt", padding="max_length", truncation=True)
            inputs = {k: v.to(DEVICE) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
            
            with torch.inference_mode(), torch.autocast(device_type="cuda" if "cuda" in DEVICE else "cpu", dtype=torch.float16):
                outputs = model.get_text_features(**inputs) if hasattr(model, 'get_text_features') else None
                if outputs is None:
                    raise Exception("Model/Tokenizer does not explicitly support get_text_features in this version")
                    
                # Có thể là ModelOutput hoặc Tensor
                text_features = outputs.text_embeds if hasattr(outputs, "text_embeds") else (
                    outputs.pooler_output if hasattr(outputs, "pooler_output") else outputs
                )
                
                text_features = text_features.float()
                text_features = text_features / text_features.norm(dim=-1, keepdim=True)
                embedding = text_features.cpu().numpy()[0].tolist()
                
            return {"embedding": [embedding]}
            
        else:
            raise HTTPException(status_code=400, detail="Either 'text_query' or 'image_file' must be provided.")
            
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"SigLIP2 inference failed: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    # Sử dụng port 2008 cho model SigLIP2 (tránh đụng 2001 của BGE, 2002 BEIT3, 2005 FGCLIP2)
    uvicorn.run(app, host="0.0.0.0", port=2008)
