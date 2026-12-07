from __future__ import annotations

import asyncio
import base64
import json
import re
from io import BytesIO
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from PIL import Image, ImageDraw, ImageOps

from backend.core import runtime
from backend.core.config import ASR_SEARCH_FIELD, OCR_SEARCH_FIELD, OCR_ASR_INDEX_NAME
from backend.services.media import resolve_keyframe_path
from backend.services.search import (
    fuse_results,
    search_all_models,
    search_semantic_asr,
    search_text_on_meilisearch_sync,
)
from backend.services.dropped_frames import filter_dropped_frames

MODALITIES = ("text", "ocr", "semantic_asr")
CANVAS_FRAME_COUNT = 20  # Max 20 frames per grid canvas (5 cols x 4 rows)
MAX_SELECTED_PER_CANVAS = 3  # Strictly select maximum 3 candidates per canvas


def _load_skill(skill_filename: str) -> str:
    skill_path = Path(__file__).resolve().parents[1] / "skills" / skill_filename
    if skill_path.exists():
        try:
            return skill_path.read_text(encoding="utf-8")
        except Exception:
            pass
    return ""


def parse_json_response(content: Any) -> Any:
    """Extract one JSON object or list from an LLM response without trusting its formatting."""
    if isinstance(content, list):
        content = "".join(
            item.get("text", "") if isinstance(item, dict) else str(item)
            for item in content
        )
    text = str(content or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE).strip()
    decoder = json.JSONDecoder()
    for offset, char in enumerate(text):
        if char not in ("{", "["):
            continue
        try:
            value, _ = decoder.raw_decode(text[offset:])
            if isinstance(value, (dict, list)):
                return value
        except json.JSONDecodeError:
            continue
    raise ValueError("The model did not return a JSON object or list.")


def deduplicate_frames(frames: list[dict[str, Any]], limit: Optional[int] = None) -> list[dict[str, Any]]:
    deduplicated: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in frames:
        key = str(item.get("frame_name") or item.get("filepath") or "")
        if not key or key in seen:
            continue
        seen.add(key)
        deduplicated.append(item)
        if limit is not None and len(deduplicated) >= limit:
            break
    return deduplicated


# ==============================================================================
# 1. CHECKLIST NODE TOOLS
# ==============================================================================

async def create_checklist(
    search_prompt: str,
    llm: Any = None,
) -> list[dict[str, Any]]:
    """
    Decompose user search prompt into a list of atomic, verifiable checklist criteria.
    Categories: 'entity', 'action', 'visual', 'ocr', 'asr'
    """
    skill_doc = _load_skill("checklist_generation_skill.md")
    system_prompt = skill_doc or (
        "You are a Multi-Modal Query & Checklist Planner.\n"
        "Decompose the user's search prompt into atomic, verifiable criteria.\n"
        "Categories: 'entity', 'action', 'visual', 'ocr', 'asr'.\n"
        "Return pure JSON format: {'checklist': [{'id': 'c1', 'category': 'entity', 'description': '...', 'is_mandatory': true, 'weight': 1.0}]}"
    )

    prompt = (
        f"{system_prompt}\n\n"
        f"Search Prompt: {search_prompt}\n\n"
        "Generate the atomic verification checklist criteria now. Return JSON only:"
    )

    default_checklist = [
        {"id": "c1", "category": "entity", "description": search_prompt, "is_mandatory": True, "weight": 1.0}
    ]

    if llm is None:
        return default_checklist

    try:
        from langchain_core.messages import HumanMessage
        if hasattr(llm, "ainvoke"):
            inv = llm.ainvoke([HumanMessage(content=prompt)])
            response = await inv if asyncio.iscoroutine(inv) else inv
        else:
            response = await asyncio.to_thread(llm.invoke, [HumanMessage(content=prompt)])

        parsed = parse_json_response(response.content)
        items = parsed.get("checklist", [])
        if isinstance(items, list) and items:
            valid_items = []
            for idx, itm in enumerate(items):
                if isinstance(itm, dict):
                    valid_items.append({
                        "id": str(itm.get("id") or f"c{idx + 1}"),
                        "category": str(itm.get("category", "visual")),
                        "description": str(itm.get("description", "")).strip(),
                        "is_mandatory": bool(itm.get("is_mandatory", True)),
                        "weight": float(itm.get("weight", 1.0)),
                    })
            if valid_items:
                return valid_items
    except Exception as exc:
        print(f"[Checklist] Failed to generate checklist: {exc}")

    return default_checklist


# ==============================================================================
# 2. SEARCH NODE TOOLS
# ==============================================================================

async def search_text(
    query: str,
    frame_limit: int = 50,
    exclude_frames: Optional[Set[str]] = None,
    models: Optional[list[str]] = None,
) -> list[dict[str, Any]]:
    """Retrieve visual-semantic candidates using specified embedding model(s)."""
    if not query:
        return []
    exclude = exclude_frames or set()
    try:
        active_models = [m for m in (models or ["beit3"]) if m]
        if not active_models:
            active_models = ["beit3"]
        results_by_model = await search_all_models(active_models, text=query, limit=frame_limit)
        combined = []
        for m in active_models:
            combined.extend(results_by_model.get(m, []))
        filtered = [f for f in combined if str(f.get("frame_name") or f.get("filepath")) not in exclude]
        return deduplicate_frames(filter_dropped_frames(filtered), frame_limit)
    except Exception as exc:
        print(f"[Search Text] Error: {exc}")
        return []


async def search_ocr(
    query: str,
    frame_limit: int = 50,
    exclude_frames: Optional[Set[str]] = None,
) -> list[dict[str, Any]]:
    """Retrieve candidate frames matching OCR text on screen via Meilisearch."""
    if not query:
        return []
    exclude = exclude_frames or set()
    try:
        results = await asyncio.to_thread(search_text_on_meilisearch_sync, query, OCR_SEARCH_FIELD, frame_limit)
        filtered = [f for f in results if str(f.get("frame_name") or f.get("filepath")) not in exclude]
        return deduplicate_frames(filter_dropped_frames(filtered), frame_limit)
    except Exception as exc:
        print(f"[Search OCR] Error: {exc}")
        return []


async def search_asr(
    query: str,
    frame_limit: int = 50,
    exclude_frames: Optional[Set[str]] = None,
) -> list[dict[str, Any]]:
    """Retrieve candidate frames matching spoken dialogue via hybrid semantic ASR."""
    if not query:
        return []
    exclude = exclude_frames or set()
    try:
        from backend.services.search import get_embedding
        qwen_vector = await get_embedding(model_name="qwen", text=query)
        scenes, _ = await search_semantic_asr(
            query_text=query,
            query_vector=qwen_vector,
            search_mode="hybrid" if qwen_vector else "meilisearch",
            embedding_weight=0.25,
            meilisearch_weight=0.75,
            limit=frame_limit,
        )
        frames = [shot for scene in scenes for shot in scene.get("shots", [])]
        filtered = [f for f in frames if str(f.get("frame_name") or f.get("filepath")) not in exclude]
        return deduplicate_frames(filter_dropped_frames(filtered), frame_limit)
    except Exception as exc:
        print(f"[Search ASR] Error: {exc}")
        return []


async def search_candidates(
    search_prompt: str,
    queries: Optional[dict[str, str]] = None,
    frame_limit: int = 50,
    exclude_frames: Optional[Set[str]] = None,
    search_models: Optional[list[str]] = None,
) -> list[dict[str, Any]]:
    """Execute search_text(), search_ocr(), and search_asr() in parallel to build candidate pool."""
    active_queries = {
        "text": (queries or {}).get("text") or search_prompt,
        "ocr": (queries or {}).get("ocr") or search_prompt,
        "semantic_asr": (queries or {}).get("semantic_asr") or search_prompt,
    }

    t_res, o_res, a_res = await asyncio.gather(
        search_text(active_queries["text"], frame_limit, exclude_frames, models=search_models),
        search_ocr(active_queries["ocr"], frame_limit, exclude_frames),
        search_asr(active_queries["semantic_asr"], frame_limit, exclude_frames),
    )

    merged = t_res + o_res + a_res
    return deduplicate_frames(merged)



# ==============================================================================
# 3. CANVAS CREATION (create_canvas)
# ==============================================================================

async def make_canvas(
    frames: list[dict[str, Any]], 
    cols: int = 5,
    thumb_size: tuple[int, int] = (320, 180),
    save_path: Optional[Path | str] = None,
) -> tuple[str | None, list[dict[str, Any]]]:
    """
    Create an in-memory grid canvas of up to 20 images (default 5 columns x 4 rows).
    Preserves aspect ratio with letterboxing/padding so no visuals are cropped.
    """
    if not frames:
        return None, []

    cell_width, cell_height = thumb_size
    label_height = 28
    
    # Concurrently resolve keyframe paths
    resolved_paths = await asyncio.gather(*(resolve_keyframe_path(f) for f in frames))
    inspectable: list[tuple[Image.Image, dict[str, Any]]] = []

    for frame, path in zip(frames, resolved_paths):
        if path is None:
            continue
        try:
            with Image.open(path) as source:
                src_rgb = source.convert("RGB")
                fitted = ImageOps.pad(src_rgb, (cell_width, cell_height), color=(15, 23, 42), centering=(0.5, 0.5))
                inspectable.append((fitted, frame))
        except Exception:
            continue

    if not inspectable:
        return None, []

    total_count = len(inspectable)
    columns = min(total_count, cols)
    rows = max(1, (total_count + columns - 1) // columns)
    
    canvas_w = columns * cell_width
    canvas_h = rows * (cell_height + label_height)
    canvas = Image.new("RGB", (canvas_w, canvas_h), "#0f172a")
    draw = ImageDraw.Draw(canvas)

    valid_frames: list[dict[str, Any]] = []

    for idx, (img, frame) in enumerate(inspectable):
        col_idx = idx % columns
        row_idx = idx // columns
        
        x = col_idx * cell_width
        y = row_idx * (cell_height + label_height)
        
        canvas.paste(img, (x, y))
        
        number = idx + 1
        draw.rectangle((x, y, x + 40, y + 26), fill="#eab308")
        draw.text((x + 8, y + 5), str(number), fill="#0f172a")
        
        label = f"#{number} | {frame.get('video_id', '?')} | {frame.get('frame_id', '?')}"
        draw.rectangle((x, y + cell_height, x + cell_width, y + cell_height + label_height), fill="#1e293b")
        draw.text((x + 8, y + cell_height + 6), label[:35], fill="#f8fafc")
        
        valid_frames.append(frame)

    if save_path:
        try:
            sp = Path(save_path)
            sp.parent.mkdir(parents=True, exist_ok=True)
            canvas.save(sp, format="JPEG", quality=85)
        except Exception as e:
            print(f"  [DEBUG] Failed to save canvas to {save_path}: {e}")

    output = BytesIO()
    canvas.save(output, format="JPEG", quality=85)
    return base64.b64encode(output.getvalue()).decode("ascii"), valid_frames


create_canvas = make_canvas


async def create_all_canvases(
    candidates: list[dict[str, Any]],
    batch_size: int = CANVAS_FRAME_COUNT,
    debug: bool = False,
) -> list[dict[str, Any]]:
    """Build all grid canvases in parallel from candidate list."""
    batches = [candidates[i:i + batch_size] for i in range(0, len(candidates), batch_size)]
    if not batches:
        return []

    async def build_single(idx: int, batch: list[dict[str, Any]]) -> dict[str, Any] | None:
        save_path = None
        if debug:
            from backend.core.config import TEMP_UPLOAD_DIR
            save_path = TEMP_UPLOAD_DIR / f"canvas_batch_{idx + 1}.jpg"

        encoded, valid_frames = await make_canvas(batch, cols=5, save_path=save_path)
        if encoded and valid_frames:
            return {
                "batch_index": idx + 1,
                "canvas_base64": encoded,
                "frames": valid_frames,
            }
        return None

    built = await asyncio.gather(*(build_single(idx, batch) for idx, batch in enumerate(batches)))
    return [c for c in built if c is not None]


# ==============================================================================
# 4. SELECT NODE TOOLS (select_candidate & extract_artifacts)
# ==============================================================================

async def select_candidate(
    canvases: list[dict[str, Any]],
    search_prompt: str,
    llm: Any,
    human_message_factory: Callable[[list[dict[str, Any]]], Any],
    max_selected_per_canvas: int = MAX_SELECTED_PER_CANVAS,
) -> list[dict[str, Any]]:
    """Inspect all grid canvases using VLM and pick top candidate keyframes."""
    if not canvases or llm is None:
        all_frames = [f for c in canvases for f in c.get("frames", [])]
        return all_frames[:15]

    async def inspect_single_canvas(canvas_obj: dict[str, Any]) -> list[dict[str, Any]]:
        encoded = canvas_obj.get("canvas_base64")
        frames = canvas_obj.get("frames", [])
        if not encoded or not frames:
            return []

        prompt_select = (
            f"You are a strict Multi-Modal Visual Critic inspecting a {len(frames)}-frame grid canvas.\n"
            f"User Search Prompt: {search_prompt}\n"
            f"Numbered frames on this canvas: 1 to {len(frames)}.\n"
            f"Select AT MOST {max_selected_per_canvas} best frames that visually match or relate to the request.\n"
            "If none match, return an empty list.\n"
            "Return JSON only:\n"
            '{"selected_frames": [{"number": 1, "relevance": 90, "reason": "visible match reason"}]}'
        )

        try:
            response = await asyncio.to_thread(
                llm.invoke,
                human_message_factory([
                    {"type": "text", "text": prompt_select},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{encoded}"}},
                ]),
            )
            payload = parse_json_response(response.content)
            if isinstance(payload, list):
                selected_items = payload
            elif isinstance(payload, dict):
                selected_items = payload.get("selected_frames") or payload.get("frames") or payload.get("selected") or []
            else:
                selected_items = []

            valid_selected = []
            for item in selected_items:
                if isinstance(item, dict):
                    num = int(item.get("number") or item.get("frame_number") or 0)
                    rel = float(item.get("relevance") or item.get("score") or 0.0)
                    reason = str(item.get("reason", ""))
                    if 1 <= num <= len(frames):
                        frame_data = {**frames[num - 1], "selection_score": rel, "selection_reason": reason}
                        valid_selected.append((rel, frame_data))

            valid_selected.sort(key=lambda x: -x[0])
            return [f for _, f in valid_selected[:max_selected_per_canvas]]
        except Exception as exc:
            print(f"[Select Candidate] Canvas inspection failed: {exc}")
            return []

    results = await asyncio.gather(*(inspect_single_canvas(c) for c in canvases))
    merged = [f for batch in results for f in batch]
    return deduplicate_frames(merged)


async def extract_artifacts(
    candidates: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """
    For each candidate, extract rich multi-modal artifacts:
    - keyframe_path: High-resolution local path
    - temporal_neighbor_paths: Neighboring context keyframes
    - ocr_text: OCR text detected in frame
    - asr_sentence_level: Verbatim sentence-level transcript and timestamps
    - asr_semantic_level: Scene-level summary and topic context
    """
    # Ensure mapping in runtime is loaded
    if not runtime.scene_frame_mapping:
        runtime.load_scene_frame_mapping_json()
    if not runtime.scene_frame_mapping_sentence_level:
        runtime.load_scene_frame_mapping_sentence_level_json()
    if not runtime.frame_context_cache:
        runtime.load_frame_context_json()

    artifacts: dict[str, dict[str, Any]] = {}

    async def extract_single(frame: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        frame_name = str(frame.get("frame_name") or "")
        key = frame_name or str(frame.get("filepath") or "")
        video_id = str(frame.get("video_id") or "")
        frame_id = int(frame.get("frame_id", 0))

        # 1. Resolve keyframe path
        kf_path = await resolve_keyframe_path(frame)
        kf_path_str = str(kf_path) if kf_path else ""

        # 2. Temporal neighbors
        neighbor_names = runtime.frame_context_cache.get(frame_name, [])
        if not neighbor_names and frame_name:
            base = frame_name.replace(".webp", "").replace(".jpg", "")
            neighbor_names = runtime.frame_context_cache.get(base, [])
        
        # Pick 5 immediate neighbors
        temporal_paths = []
        if neighbor_names:
            sub_neighbors = neighbor_names[:5]
            for n_name in sub_neighbors:
                p = await resolve_keyframe_path({"frame_name": n_name})
                if p:
                    temporal_paths.append(str(p))

        # 3. OCR text lookup via Meilisearch
        ocr_text = str(frame.get("ocr_text") or "")
        if not ocr_text and runtime.meili_client and frame_name:
            try:
                def _fetch_meili_ocr():
                    index = runtime.meili_client.index(OCR_ASR_INDEX_NAME)
                    stem = Path(frame_name).stem
                    try:
                        doc = index.get_document(stem)
                        return str((doc if isinstance(doc, dict) else getattr(doc, "__dict__", {})).get("ocr_text", ""))
                    except Exception:
                        return ""
                ocr_text = await asyncio.to_thread(_fetch_meili_ocr)
            except Exception:
                pass

        # 4. asr_sentence_level: Verbatim sentence
        asr_sentence_level = None
        s_ids = runtime.frame_scene_ids_map_sentence_level.get(frame_name, [])
        if not s_ids and frame_name:
            base = frame_name.replace(".webp", "").replace(".jpg", "")
            s_ids = runtime.frame_scene_ids_map_sentence_level.get(base, [])
        if s_ids:
            s_id = s_ids[0]
            s_data = runtime.scene_frame_mapping_sentence_level.get(s_id, {})
            asr_sentence_level = {
                "sentence_id": s_id,
                "text": s_data.get("summary", ""),
                "start_id": s_data.get("start_id"),
                "end_id": s_data.get("end_id"),
            }

        # 5. asr_semantic_level: Semantic scene summary
        asr_semantic_level = None
        sc_ids = runtime.frame_scene_ids_map.get(frame_name, [])
        if not sc_ids and frame_name:
            base = frame_name.replace(".webp", "").replace(".jpg", "")
            sc_ids = runtime.frame_scene_ids_map.get(base, [])
        if sc_ids:
            sc_id = sc_ids[0]
            sc_data = runtime.scene_frame_mapping.get(sc_id, {})
            asr_semantic_level = {
                "scene_id": sc_id,
                "summary": sc_data.get("summary", ""),
                "start_id": sc_data.get("start_id"),
                "end_id": sc_data.get("end_id"),
            }

        fps = float(frame.get("fps", 25.0) or 25.0)
        timestamp_sec = round(frame_id / fps, 2) if fps > 0 else 0.0

        artifact_data = {
            "frame_name": frame_name,
            "video_id": video_id,
            "frame_id": frame_id,
            "timestamp_sec": timestamp_sec,
            "keyframe_path": kf_path_str,
            "temporal_neighbor_paths": temporal_paths,
            "ocr_text": ocr_text,
            "asr_sentence_level": asr_sentence_level,
            "asr_semantic_level": asr_semantic_level,
        }
        return key, artifact_data

    extracted_items = await asyncio.gather(*(extract_single(c) for c in candidates))
    for k, data in extracted_items:
        if k:
            artifacts[k] = data
    return artifacts


# ==============================================================================
# 5. VERIFY NODE (verify_candidates_with_checklist)
# ==============================================================================

async def verify_candidates_with_checklist(
    selected_candidates: list[dict[str, Any]],
    artifacts: dict[str, dict[str, Any]],
    checklist: list[dict[str, Any]],
    llm: Any,
    human_message_factory: Callable[[list[dict[str, Any]]], Any],
) -> list[dict[str, Any]]:
    """
    Verify each selected candidate and its extracted artifacts against all checklist criteria.
    Outputs scored and ranked Results.
    """
    if not selected_candidates:
        return []

    skill_doc = _load_skill("verification_skill.md")

    async def verify_single(candidate: dict[str, Any]) -> dict[str, Any]:
        key = str(candidate.get("frame_name") or candidate.get("filepath") or "")
        art = artifacts.get(key, {})
        kf_path = art.get("keyframe_path")

        # Encode keyframe image
        encoded_img = None
        if kf_path and Path(kf_path).exists():
            try:
                with open(kf_path, "rb") as img_file:
                    encoded_img = base64.b64encode(img_file.read()).decode("ascii")
            except Exception:
                pass

        checklist_items_str = json.dumps(checklist, ensure_ascii=False, indent=2)
        
        sent_asr = art.get("asr_sentence_level")
        sem_asr = art.get("asr_semantic_level")
        ocr_str = art.get("ocr_text") or "None"
        sent_asr_str = sent_asr.get("text", "") if sent_asr else "None"
        sem_asr_str = sem_asr.get("summary", "") if sem_asr else "None"

        prompt_verify = (
            f"{skill_doc}\n\n"
            f"--- CANDIDATE INFORMATION ---\n"
            f"Frame: {art.get('frame_name', '')} (Video: {art.get('video_id', '')}, Timestamp: {art.get('timestamp_sec', 0)}s)\n"
            f"OCR Text detected in frame: {ocr_str}\n"
            f"ASR Sentence-Level (Verbatim spoken dialogue): {sent_asr_str}\n"
            f"ASR Semantic-Level (Scene topic summary): {sem_asr_str}\n"
            f"Neighboring context frames available: {len(art.get('temporal_neighbor_paths', []))} frames\n\n"
            f"--- CHECKLIST CRITERIA ---\n"
            f"{checklist_items_str}\n\n"
            "Evaluate this candidate against EVERY criterion in the checklist.\n"
            "Determine whether each criterion is satisfied (true/false) with confidence (0.0 to 1.0) and evidence.\n"
            "If any criterion marked 'is_mandatory: true' fails, set 'is_passed: false'.\n"
            "Return JSON only:\n"
            "{\n"
            '  "verification_results": [\n'
            '    {"checklist_id": "c1", "satisfied": true, "confidence": 0.95, "evidence": "..."}\n'
            "  ],\n"
            '  "total_score": 90.0,\n'
            '  "is_passed": true,\n'
            '  "summary_reason": "Summary of verification"\n'
            "}"
        )

        content_parts: list[dict[str, Any]] = [{"type": "text", "text": prompt_verify}]
        if encoded_img:
            content_parts.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{encoded_img}"},
            })

        try:
            response = await asyncio.to_thread(llm.invoke, human_message_factory(content_parts))
            payload = parse_json_response(response.content)
            if isinstance(payload, list):
                v_results = payload
                tot_score = sum(float(it.get("confidence", 0.8)) * 100 for it in v_results if it.get("satisfied")) / max(1, len(v_results))
                is_passed = all(it.get("satisfied", True) for it in v_results if it.get("is_mandatory"))
                summary_reason = "Evaluated against checklist criteria."
            elif isinstance(payload, dict):
                v_results = payload.get("verification_results", [])
                tot_score = float(payload.get("total_score", candidate.get("selection_score", 70.0)))
                is_passed = bool(payload.get("is_passed", True))
                summary_reason = str(payload.get("summary_reason", ""))
            else:
                v_results = []
                tot_score = 0.0
                is_passed = False
                summary_reason = "Invalid verification format."
        except Exception as exc:
            print(f"[Verify Node] Verification failed for {key}: {exc}")
            v_results = []
            tot_score = 0.0
            is_passed = False
            summary_reason = f"Verification error: {exc}"

        return {
            **candidate,
            "artifacts": art,
            "verification_results": v_results,
            "total_score": round(tot_score, 1),
            "verification_score": round(tot_score, 1),
            "is_passed": is_passed,
            "summary_reason": summary_reason,
        }

    verified_list = await asyncio.gather(*(verify_single(c) for c in selected_candidates))
    
    # Prioritize candidates that passed verification with score >= 40.0
    passed_list = [c for c in verified_list if c.get("is_passed", False) and c.get("total_score", 0.0) >= 40.0]
    if passed_list:
        passed_list.sort(key=lambda x: x.get("total_score", 0.0), reverse=True)
        return passed_list

    # Fallback: return candidates with at least some relevant score (>= 35.0)
    relevant_list = [c for c in verified_list if c.get("total_score", 0.0) >= 35.0]
    relevant_list.sort(key=lambda x: x.get("total_score", 0.0), reverse=True)
    return relevant_list
