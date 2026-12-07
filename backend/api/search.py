from __future__ import annotations

import asyncio
import logging
import shutil
import time
import uuid
import re
import requests
from urllib.parse import quote
from collections import defaultdict
from typing import Optional

from fastapi import APIRouter, BackgroundTasks, File, Form, HTTPException, UploadFile

from backend.core import runtime
from backend.core.config import DROP_SIMILAR_MAX_FRAMES, MAX_FRAME_LIMIT, MODEL_CONFIGS, TEMP_UPLOAD_DIR, TRANSLATE_PROVIDER, VECTOR_DATABASE
from backend.schemas.search import ConfirmDropSimilarFramesRequest, DropSimilarFramesRequest, EnhanceQueryRequest, StageData, TemporalSearchRequest, UnifiedSearchRequest, SemanticAsrSearchRequest
from backend.services.search import (
    _combine_and_rerank_results,
    fuse_results,
    get_embedding,
    process_and_cluster_results,
    search_all_models,
    infer_spatial_query,
    search_ocr_asr_on_meilisearch_async,
    attach_similarity_labels,
    embed_image_bytes,
    find_similar_frames,
    get_stored_vector,
    search_semantic_asr,
    search_qdrant,
    rerank_semantic_scene_frames,
    filter_by_max_videos,
)
from backend.services.translation import google_translate_text, llm_translate_text, pad_translate_text
from backend.services.dropped_frames import filter_dropped_frames, mark_frames_removed, record_dropped_frames
from backend.services.index_deletion import remove_from_meili, remove_from_milvus, remove_from_qdrant
from backend.services.media import resolve_keyframe_path


from backend.services.search_scope import filter_search_scope, time_range_candidates
from backend.api.media import load_fps_mapping


def apply_search_scope(results, scope):
    return filter_search_scope(results, scope, load_fps_mapping() if scope.time_ranges else {})


def prepare_search_scope(scope):
    if scope.time_ranges or scope.video_prefixes or getattr(scope, 'exclude_video_prefixes', None):
        if not runtime.video_frame_mapping:
            runtime.load_video_frame_mapping_json()
        if not runtime.video_frame_mapping:
            raise HTTPException(status_code=503, detail="Video frame mapping is unavailable for search limits.")
            
    if scope.time_ranges:
        scope.candidate_frame_names = time_range_candidates(scope, runtime.video_frame_mapping, load_fps_mapping())
        
    if scope.video_prefixes:
        matched_vids = [vid for vid in runtime.video_frame_mapping.keys() if any(vid.startswith(p) for p in scope.video_prefixes)]
        if scope.video_ids is None:
            scope.video_ids = matched_vids
        else:
            scope.video_ids = list(set(scope.video_ids) & set(matched_vids))

    if getattr(scope, 'exclude_video_prefixes', None):
        matched_exclude_vids = [vid for vid in runtime.video_frame_mapping.keys() if any(vid.startswith(p) for p in scope.exclude_video_prefixes)]
        scope.excluded_video_ids.extend(matched_exclude_vids)


router = APIRouter()
logger = logging.getLogger(__name__)


@router.get("/search_fps")
def search_fps():
    return load_fps_mapping()


# Image and composed image+text retrieval are deliberately not configurable.
# The BGE-VL collection was built with BGE embeddings, and BGE-VL is the model
# that supports native image + textual-feedback (CIR) embeddings.
IMAGE_SEARCH_MODEL = "bge"


def image_search_models(image_name: Optional[str], image_text: Optional[str], requested_models: list[str]) -> list[str]:
    """Return the only valid model set for an image-mode query.

    Enforcing this in the API is intentional: the UI model picker is only a
    convenience and must not be able to make an image vector incompatible with
    the BGE Qdrant collection.
    """
    # `image_text` is feedback for an already supplied image. On its
    # own it is a plain text query and must retain the selected text models.
    if image_name and image_text:
        return [IMAGE_SEARCH_MODEL]
    return [model for model in requested_models if model in MODEL_CONFIGS]


def get_google_images(keyword: str, k: int = 15):
    try:
        from backend.core.config import TAVILY_API_KEY
        import requests
        
        if not TAVILY_API_KEY:
            print("TAVILY_API_KEY is not set.")
            return []
            
        res = requests.post("https://api.tavily.com/search", json={
            "api_key": TAVILY_API_KEY,
            "query": keyword,
            "include_images": True,
            "search_depth": "basic"
        })
        res.raise_for_status()
        data = res.json()
        images = data.get("images", [])
        return images[:k]
    except Exception as e:
        print(f"Error during Image Search (Tavily): {e}")
        return []

@router.get("/google_images")
async def google_images(q: str):
    if not q:
        return []
    results = await asyncio.to_thread(get_google_images, q, 30)
    return results

@router.post("/search")
async def search_unified(search_data: str = Form(...), query_image: Optional[UploadFile] = File(None)):
    start_time = time.time()
    timings = {}
    
    try:
        search_model = UnifiedSearchRequest.parse_raw(search_data)
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Cấu trúc dữ liệu không hợp lệ: {e}")

    prepare_search_scope(search_model)

    image_name = None
    if query_image:
        image_name = f"direct_{uuid.uuid4()}.jpg"
        temp_filepath = TEMP_UPLOAD_DIR / image_name
        with temp_filepath.open("wb") as buffer:
            shutil.copyfileobj(query_image.file, buffer)
    else:
        image_name = search_model.query_image_name

    models_to_use = image_search_models(
        image_name,
        search_model.image_search_text or search_model.query_text,
        search_model.models or ["beit3"],
    )
    if not models_to_use: models_to_use = ["beit3"]

    spatial = infer_spatial_query(search_model.query_text, search_model.spatial_region)
    spatial_only = bool(search_model.spatial_only and spatial["spatial_region"] != "full")
    if spatial_only:
        models_to_use = ["beit3"]
        
    weights = ({IMAGE_SEARCH_MODEL: 1.0} if models_to_use == [IMAGE_SEARCH_MODEL]
               else search_model.model_weights or {"beit3": 1.0})

    has_vector_query = bool(search_model.query_text or image_name or search_model.image_search_text)
    has_filter_query = bool(search_model.ocr_query or search_model.asr_query) 

    async def _vector_stage():
        if not has_vector_query:
            return []
        results_by_model = await search_all_models(
            models_to_use,
            text=spatial["semantic_query"],
            image_name=image_name,
            image_text=search_model.image_search_text,
            limit=MAX_FRAME_LIMIT,
            candidate_frame_names=search_model.candidate_frame_names,
            video_ids=search_model.video_ids,  
            spatial_region=spatial["spatial_region"],
            spatial_only=spatial_only,
        )
        return fuse_results(results_by_model, {m: weights.get(m, 1.0) for m in models_to_use})

    async def _ocr_stage():
        if not has_filter_query:
            return []
        ocr_limit = 500 if not has_vector_query else min(MAX_FRAME_LIMIT * 2, 500)
        return await search_ocr_asr_on_meilisearch_async(
            ocr_keyword=search_model.ocr_query,
            asr_keyword=search_model.asr_query,
            limit=ocr_limit,
            candidate_frame_names=search_model.candidate_frame_names,
            video_ids=search_model.video_ids, 
        )

    start_retrieval = time.time()
    fused_vector_results, filter_search_results = await asyncio.gather(_vector_stage(), _ocr_stage())
    timings["retrieval_s"] = time.time() - start_retrieval

    final_results = []
    if has_vector_query and has_filter_query:
        final_results = _combine_and_rerank_results(fused_vector_results, filter_search_results)
    elif has_vector_query:
        final_results = fused_vector_results
    elif has_filter_query:
        for res in filter_search_results: 
            res['score'] = res.get('score', 0.0)
            res['url'] = f"/keyframes/{res['frame_name']}"
        final_results = sorted(filter_search_results, key=lambda x: x.get('score', 0), reverse=True)

    start_final = time.time()
    final_results = apply_search_scope(final_results, search_model)
    final_results = filter_dropped_frames(final_results)
    attach_similarity_labels(final_results)
    clustered = process_and_cluster_results(final_results)
    total_results = len(clustered)
    
    start_idx = (search_model.page - 1) * search_model.page_size
    paginated = clustered[start_idx:start_idx + search_model.page_size]
    timings["final_processing_s"] = time.time() - start_final

    timings["total_request_s"] = time.time() - start_time
    
    return {
        "results": paginated,
        "total_results": total_results,
        "timing_info": timings,
        "spatial_interpretation": spatial,
    }

# --- Corrected Enhance Query Endpoint (Direct calls to LangChain base structures and Async helper) ---
@router.post("/enhance_query")
async def enhance_query(request_data: EnhanceQueryRequest):
    query = (request_data.query or "").strip()
    if not query:
        raise HTTPException(status_code=400, detail="Query is required.")

    if request_data.literal_translate:
        translation_provider = request_data.translation_provider or TRANSLATE_PROVIDER
        try:
            if translation_provider == "pad":
                enhanced, suggested_query = await pad_translate_text(runtime.http_client, query)
            elif translation_provider in {"google", "google_translate", "googletrans"}:
                enhanced = await google_translate_text(query)
                suggested_query = None
            elif translation_provider in {"llm", "llm_translate", "vllm"}:
                enhanced = await llm_translate_text(runtime.llm_translate, query)
                suggested_query = None
            else:
                raise HTTPException(
                    status_code=500,
                    detail="Invalid translation provider. Use 'llm', 'pad', or 'google_translate'.",
                )

            print(f"Translated Query ({translation_provider}): {enhanced}")
            return {
                "enhanced_query": enhanced,
                **({"suggested_query": suggested_query} if suggested_query else {}),
            }
        except HTTPException as exc:
            if exc.status_code == 500:
                raise
            print(f"Translation failed with provider '{translation_provider}': {exc.detail}. Using original query.")
            return {"enhanced_query": query, "translation_error": str(exc.detail)}
        except Exception as exc:
            print(f"Translation failed with provider '{translation_provider}': {exc}. Using original query.")
            return {"enhanced_query": query, "translation_error": str(exc)}

    context_parts = []
    if request_data.ocr_query:
        context_parts.append(f"OCR filter: {request_data.ocr_query.strip()}")
    if request_data.asr_query:
        context_parts.append(f"ASR filter: {request_data.asr_query.strip()}")
    context_text = "\n".join(context_parts) if context_parts else "No OCR/ASR filters."

    from backend.services.translation import _load_translation_skill
    glossary_content = _load_translation_skill()
    system_prompt = f"""
        Rewrite the user's video/image retrieval query into a concise, vivid visual search query for FG-CLIP2 / BEiT3.
        Preserve all concrete entities, actions, colors, locations, text, and temporal intent.
        Do not add facts that are not implied. Return only the improved query, no quotes or explanation.
        If the user's query is in Vietnamese, translate and enhance it into English following the visual vocabulary glossary below. If the query is in English, keep it in English.

        ==================================================
        VISUAL TRANSLATION & VOCABULARY GLOSSARY
        ==================================================
        {glossary_content}
    """
    human_prompt = f"Query:\n{query}\n\nContext:\n{context_text}"

    messages = [
        ("system", system_prompt),
        ("human", human_prompt)
    ]

    if runtime.llm_enhance is None:
        raise HTTPException(status_code=503, detail="Groq LLM for query enhancement is not initialized.")
    enhanced = runtime.llm_enhance.invoke(messages).content.strip()

    print(f"Enhanced Query: {enhanced}")

    return {"enhanced_query": enhanced}


@router.post("/temporal_search")
async def temporal_search_previous_behavior(request_data: TemporalSearchRequest):
    start_time = time.time()
    timings = {}
    prepare_search_scope(request_data)
    stages = request_data.stages
    ambiguous = request_data.ambiguous
    specified_videos = set(request_data.specified_videos or request_data.video_ids or [])
    candidate_frame_names = request_data.candidate_frame_names

    if not stages:
        raise HTTPException(status_code=400, detail="Stages are required.")

    models_to_use = [
        model
        for model in (request_data.models or ["beit3"])
        if model in MODEL_CONFIGS
    ] or ["beit3"]
    weights = request_data.model_weights or {"beit3": 1.0}

    async def get_stage_results(index: int, stage: StageData):
        has_vector_query = bool(stage.query or stage.query_image_name or stage.image_search_text)
        has_filter_query = bool(stage.ocr_query or stage.asr_query)
        if not has_vector_query and not has_filter_query:
            return index, [], "Empty Stage", {"semantic_query": "", "spatial_region": "full", "source": "none"}

        spatial = infer_spatial_query(stage.query, stage.spatial_region)
        stage_spatial_only = bool(stage.spatial_only and spatial["spatial_region"] != "full")

        async def vector_search():
            if not has_vector_query:
                return []
            stage_models = image_search_models(
                stage.query_image_name,
                stage.image_search_text or stage.query,
                models_to_use,
            ) or ["beit3"]
            if stage_spatial_only:
                stage_models = ["beit3"]
            stage_weights = ({IMAGE_SEARCH_MODEL: 1.0}
                             if stage_models == [IMAGE_SEARCH_MODEL]
                             else {model: weights.get(model, 1.0) for model in stage_models})
            results_by_model = await search_all_models(
                stage_models,
                text=spatial["semantic_query"],
                image_name=stage.query_image_name,
                image_text=stage.image_search_text,
                limit=MAX_FRAME_LIMIT,
                candidate_frame_names=candidate_frame_names,
                video_ids=list(specified_videos) if specified_videos else None,
                spatial_region=spatial["spatial_region"],
                spatial_only=stage_spatial_only,
            )
            return fuse_results(
                results_by_model,
                stage_weights,
            )

        async def filter_search():
            if not has_filter_query:
                return []
            return await search_ocr_asr_on_meilisearch_async(
                ocr_keyword=stage.ocr_query, asr_keyword=stage.asr_query,
                limit=MAX_FRAME_LIMIT,
                candidate_frame_names=candidate_frame_names,
                video_ids=list(specified_videos) if specified_videos else None,
            )

        vector_results, filter_results = await asyncio.gather(
            vector_search(),
            filter_search(),
        )

        if has_vector_query and has_filter_query:
            stage_results = _combine_and_rerank_results(vector_results, filter_results)
        elif has_vector_query:
            stage_results = vector_results
        else:
            for result in filter_results:
                result['score'] = result.get('score', 0.0)
                result['url'] = f"/keyframes/{result['frame_name']}"
            stage_results = sorted(
                filter_results,
                key=lambda result: result.get('score', 0),
                reverse=True,
            )

        stage_results = apply_search_scope(stage_results, request_data)
        stage_results = filter_dropped_frames(stage_results)
        display_query = stage.query or stage.ocr_query or stage.asr_query or f"Stage {index + 1} Input"
        return index, stage_results, display_query, spatial

    stage_started = time.time()
    gathered_stages = await asyncio.gather(
        *(get_stage_results(index, stage) for index, stage in enumerate(stages)),
        return_exceptions=True,
    )
    timings["stage_candidate_gathering_s"] = time.time() - stage_started

    stage_failure = next(
        (result for result in gathered_stages if isinstance(result, Exception)),
        None,
    )
    if stage_failure is not None:
        print(f"Temporal stage failed: {stage_failure}")
        return {
            "results": [],
            "processed_queries": [],
            "is_temporal_search": not ambiguous,
            "is_ambiguous_search": ambiguous,
            "total_results": 0,
            "timing_info": {**timings, "total_request_s": time.time() - start_time},
        }

    ordered_stages = sorted(gathered_stages, key=lambda result: result[0])
    processed_queries = [result[2] for result in ordered_stages]
    spatial_interpretations = [result[3] for result in ordered_stages]
    stage_candidates = [result[1] for result in ordered_stages]
    stage_candidate_counts = [len(candidates) for candidates in stage_candidates]

    if specified_videos:
        stage_candidates = [
            [shot for shot in candidates if shot.get('video_id') in specified_videos]
            for candidates in stage_candidates
        ]

    clustered_results_by_stage = []
    for candidates in stage_candidates:
        unique_candidates = {}
        for shot in candidates:
            candidate_key = shot.get('frame_name') or shot.get('filepath')
            if candidate_key:
                unique_candidates[candidate_key] = shot
        clustered_results_by_stage.append(
            process_and_cluster_results(list(unique_candidates.values()))
        )
    stage_cluster_counts = [len(clusters) for clusters in clustered_results_by_stage]
    temporal_debug = {
        "stage_candidate_counts": stage_candidate_counts,
        "stage_candidate_counts_after_video_filter": [len(candidates) for candidates in stage_candidates],
        "stage_cluster_counts": stage_cluster_counts,
        "candidate_limit_per_stage": MAX_FRAME_LIMIT,
        "used_relaxed_fallback": False,
        "failure_reason": None,
    }

    if any(not clusters for clusters in clustered_results_by_stage):
        temporal_debug["failure_reason"] = "at_least_one_stage_has_no_clusters"
        return {
            "results": [],
            "processed_queries": processed_queries,
            "is_temporal_search": not ambiguous,
            "is_ambiguous_search": ambiguous,
            "total_results": 0,
            "timing_info": {**timings, "total_request_s": time.time() - start_time},
            "temporal_debug": temporal_debug,
        }

    assembly_started = time.time()
    for stage_clusters in clustered_results_by_stage:
        for cluster in stage_clusters:
            shot_ids = [
                shot['shot_id_int']
                for shot in cluster.get('shots', [])
                if 'shot_id_int' in shot
            ]
            if shot_ids:
                cluster['min_shot_id'] = min(shot_ids)
                cluster['max_shot_id'] = max(shot_ids)
                cluster['video_id'] = cluster['best_shot']['video_id']

    clusters_by_video = defaultdict(lambda: defaultdict(list))
    for stage_index, stage_clusters in enumerate(clustered_results_by_stage):
        for cluster in stage_clusters:
            if cluster.get('video_id'):
                clusters_by_video[cluster['video_id']][stage_index].append(cluster)

    valid_sequences = []
    if not ambiguous:
        for video_stages in clusters_by_video.values():
            if len(video_stages) < len(stages):
                continue

            def find_sequences(stage_index: int, current_sequence: list):
                if stage_index == len(stages):
                    valid_sequences.append(list(current_sequence))
                    return
                for next_cluster in video_stages.get(stage_index, []):
                    if (
                        not current_sequence
                        or next_cluster.get('min_shot_id', -1)
                        > current_sequence[-1].get('max_shot_id', -1)
                    ):
                        current_sequence.append(next_cluster)
                        find_sequences(stage_index + 1, current_sequence)
                        current_sequence.pop()

            find_sequences(0, [])
        if not valid_sequences:
            temporal_debug["used_relaxed_fallback"] = True
            for video_stages in clusters_by_video.values():
                if len(video_stages) < len(stages):
                    continue
                relaxed_sequence = []
                for stage_index in range(len(stages)):
                    stage_clusters = video_stages.get(stage_index, [])
                    if not stage_clusters:
                        relaxed_sequence = []
                        break
                    relaxed_sequence.append(
                        max(stage_clusters, key=lambda cluster: cluster.get('cluster_score', 0))
                    )
                if relaxed_sequence:
                    valid_sequences.append(relaxed_sequence)
    else:
        for video_stages in clusters_by_video.values():
            if len(video_stages) < len(stages):
                continue
            best_clusters = []
            for stage_index in range(len(stages)):
                stage_clusters = video_stages.get(stage_index, [])
                if not stage_clusters:
                    best_clusters = []
                    break
                best_clusters.append(
                    max(stage_clusters, key=lambda cluster: cluster.get('cluster_score', 0))
                )
            if best_clusters:
                best_clusters.sort(key=lambda cluster: (
                    cluster.get('min_shot_id', 0) if cluster.get('min_shot_id') is not None else 0,
                    cluster.get('best_shot', {}).get('frame_id', 0) if cluster.get('best_shot', {}).get('frame_id') is not None else 0,
                    cluster.get('best_shot', {}).get('frame_name', '')
                ))
                valid_sequences.append(best_clusters)
    timings["sequence_assembly_s"] = time.time() - assembly_started
    if not valid_sequences:
        temporal_debug["failure_reason"] = "no_video_contains_all_stages"

    final_started = time.time()
    temporal_penalty_weight = 0.05
    processed_sequences = []
    for cluster_sequence in valid_sequences:
        average_score = (
            sum(cluster.get('cluster_score', 0) for cluster in cluster_sequence)
            / len(cluster_sequence)
        )
        total_gap = 0
        if len(cluster_sequence) > 1 and not ambiguous:
            for index in range(len(cluster_sequence) - 1):
                gap = (
                    cluster_sequence[index + 1].get('min_shot_id', 0)
                    - cluster_sequence[index].get('max_shot_id', 0)
                )
                if gap > 0:
                    total_gap += gap
                elif temporal_debug["used_relaxed_fallback"]:
                    total_gap += abs(gap)

        combined_score = average_score / (1 + total_gap * temporal_penalty_weight)
        if ambiguous:
            cluster_sequence = sorted(
                cluster_sequence,
                key=lambda cluster: (
                    cluster.get('min_shot_id', 0) if cluster.get('min_shot_id') is not None else 0,
                    cluster.get('best_shot', {}).get('frame_id', 0) if cluster.get('best_shot', {}).get('frame_id') is not None else 0,
                    cluster.get('best_shot', {}).get('frame_name', '')
                )
            )
            for cluster in cluster_sequence:
                if 'shots' in cluster and isinstance(cluster['shots'], list):
                    cluster['shots'] = sorted(
                        cluster['shots'],
                        key=lambda s: (
                            s.get('shot_id_int', 0) if s.get('shot_id_int') is not None else 0,
                            s.get('frame_id', 0) if s.get('frame_id') is not None else 0,
                            s.get('frame_name', '')
                        )
                    )
            display_shots = [
                shot
                for cluster in cluster_sequence
                for shot in cluster.get('shots', [])
            ]
        else:
            display_shots = [cluster['best_shot'] for cluster in cluster_sequence]

        processed_sequences.append({
            "combined_score": combined_score,
            "average_rrf_score": average_score,
            "temporal_gap": total_gap,
            "used_relaxed_fallback": temporal_debug["used_relaxed_fallback"],
            "clusters": cluster_sequence,
            "shots": display_shots,
            "video_id": cluster_sequence[0].get('video_id', 'N/A'),
        })

    ranked_sequences = sorted(
        processed_sequences,
        key=lambda sequence: sequence['combined_score'],
        reverse=True,
    )
    total_results = len(ranked_sequences)
    start_index = (request_data.page - 1) * request_data.page_size
    page_results = ranked_sequences[start_index:start_index + request_data.page_size]
    timings["final_processing_s"] = time.time() - final_started
    timings["total_request_s"] = time.time() - start_time

    return {
        "results": page_results,
        "processed_queries": processed_queries,
        "is_temporal_search": not ambiguous,
        "is_ambiguous_search": ambiguous,
        "total_results": total_results,
        "timing_info": timings,
        "temporal_debug": temporal_debug,
        "spatial_interpretations": spatial_interpretations,
    }

@router.get("/similar")
async def similar_frames(
    frame_name: str,
    limit: int = 15,
    threshold: float = 0.95,
    intro_min_frame_gap: int = 100,
    intro_start_window_frames: int = 300,
    search_scope: Optional[str] = None,
):
    """Fetch and classify near-duplicate frames using BEiT3 similarity."""
    try:
        scope = UnifiedSearchRequest.model_validate_json(search_scope or '{}')
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    try:
        similar = await find_similar_frames(
            frame_name,
            limit=MAX_FRAME_LIMIT if (scope.time_ranges or scope.excluded_video_ids or scope.video_ids) else limit,
            threshold=threshold,
            intro_min_frame_gap=intro_min_frame_gap,
            intro_start_window_frames=intro_start_window_frames,
        )
        return {"results": filter_dropped_frames(apply_search_scope(similar, scope))[:limit]}
    except Exception as e:
        print(f"Error finding similar frames for {frame_name}: {e}")
        raise HTTPException(status_code=500, detail=str(e))


async def find_drop_candidates(request: DropSimilarFramesRequest) -> list[dict]:
    """Find similar candidates in the model(s) used by the current search."""
    models = list(dict.fromkeys(request.models))
    if not models or any(model not in MODEL_CONFIGS or model == "qwen" for model in models):
        raise HTTPException(status_code=422, detail="Drop similarity requires one or more visual search models.")

    keyframe_path = None
    image_bytes = None
    matches_by_frame: dict[str, dict] = {}
    for model in models:
        vector = await get_stored_vector(request.source_frame_name, model)
        if vector is None:
            if image_bytes is None:
                keyframe_path = await resolve_keyframe_path({"frame_name": request.source_frame_name})
                if keyframe_path is None:
                    raise HTTPException(
                        status_code=404,
                        detail=f"Could not locate the selected keyframe to create its {model} embedding.",
                    )
                try:
                    image_bytes = await asyncio.to_thread(keyframe_path.read_bytes)
                except OSError as exc:
                    raise HTTPException(
                        status_code=500,
                        detail=f"Could not read the selected keyframe: {exc}",
                    ) from exc
            vector = await embed_image_bytes(model, image_bytes, filename=keyframe_path.name)
            if vector is None:
                raise HTTPException(
                    status_code=502,
                    detail=f"Could not create a {model} embedding for the selected frame. Check that model worker.",
                )

        matches = await search_qdrant(vector, model, limit=DROP_SIMILAR_MAX_FRAMES + 1)
        for match in matches:
            frame_name = match.get("frame_name")
            score = float(match.get("score", 0))
            if not frame_name or score <= request.threshold:
                continue
            candidate = matches_by_frame.setdefault(
                frame_name, {"frame_name": frame_name, "score": score, "models": [], "similarities": {}},
            )
            candidate["similarities"][model] = score
            candidate["models"].append(model)
            candidate["score"] = max(candidate["score"], score)

    dropped_matches = list(matches_by_frame.values())
    source = matches_by_frame.get(request.source_frame_name)
    if source is None:
        dropped_matches.append({
            "frame_name": request.source_frame_name,
            "score": 1.0,
            "models": models,
            "similarities": {model: 1.0 for model in models},
        })
    else:
        source["score"] = 1.0
    dropped_matches.sort(
        key=lambda match: (match["frame_name"] == request.source_frame_name, match["score"]),
        reverse=True,
    )
    if len(dropped_matches) > DROP_SIMILAR_MAX_FRAMES:
        raise HTTPException(
            status_code=409,
            detail=("Too many matching frames to safely drop at once. "
                    "Raise DROP_SIMILAR_MAX_FRAMES and retry."),
        )
    return dropped_matches


@router.post("/dropped_frames/similar/preview")
async def preview_drop_similar_frames(request: DropSimilarFramesRequest):
    matches = await find_drop_candidates(request)
    return {
        "source_frame_name": request.source_frame_name,
        "threshold": request.threshold,
        "models": request.models,
        "matches": matches,
        "count": len(matches),
    }


def _remove_dropped_frame_indexes(frame_names: set[str]) -> None:
    """Best-effort worker; the registry preserves failures for the cleanup CLI."""
    try:
        if VECTOR_DATABASE == "milvus":
            if runtime.milvus_client is None:
                raise RuntimeError("Milvus is unavailable")
            remove_from_milvus(runtime.milvus_client, frame_names, execute=True)
            mark_frames_removed(frame_names, "milvus")
        elif VECTOR_DATABASE == "qdrant":
            if runtime.qdrant_client is None:
                raise RuntimeError("Qdrant is unavailable")
            remove_from_qdrant(runtime.qdrant_client, frame_names, execute=True)
            mark_frames_removed(frame_names, "qdrant")
    except Exception:
        logger.exception("Dropped-frame vector index deletion is pending")

    try:
        if runtime.meili_client is None:
            raise RuntimeError("Meilisearch is unavailable")
        remove_from_meili(runtime.meili_client, frame_names, execute=True)
        mark_frames_removed(frame_names, "meili")
    except Exception:
        logger.exception("Dropped-frame Meilisearch deletion is pending")


@router.post("/dropped_frames/similar")
async def drop_similar_frames(request: ConfirmDropSimilarFramesRequest, background_tasks: BackgroundTasks):
    """Commit only the previewed names that still meet the score threshold."""
    candidates = await find_drop_candidates(request)
    candidate_names = {match["frame_name"] for match in candidates}
    requested_names = set(request.frame_names)
    if len(requested_names) != len(request.frame_names) or requested_names != candidate_names:
        raise HTTPException(
            status_code=409,
            detail="The matching frames changed. Preview the group again before confirming.",
        )

    added = record_dropped_frames(
        candidates,
        source_frame_name=request.source_frame_name,
        threshold=request.threshold,
        dropped_by=request.dropped_by,
    )
    # Respond as soon as the durable registry is written. A large group can
    # take minutes to delete; pending names remain filtered until completion.
    background_tasks.add_task(_remove_dropped_frame_indexes, requested_names)
    return {
        "dropped_frames": candidates,
        "dropped_count": len(candidates),
        "newly_dropped_count": added,
        "cleanup_pending": True,
    }

@router.post("/search_semantic_asr")
async def search_semantic_asr_endpoint(request_data: SemanticAsrSearchRequest):
    start_time = time.time()
    timings = {}

    prepare_search_scope(request_data)
    query_text = (request_data.query_text or "").strip()
    if not query_text:
        raise HTTPException(status_code=400, detail="Query text is required.")

    embedding = None
    if request_data.search_mode in {"embedding", "hybrid"}:
        embedding = await get_embedding(model_name="qwen", text=query_text)
        if not embedding:
            raise HTTPException(
                status_code=502,
                detail="Failed to generate embedding from Qwen worker (Check if Qwen worker is running on port 2006).",
            )
    if request_data.search_mode == "hybrid" and (
        request_data.embedding_weight + request_data.meilisearch_weight <= 0
    ):
        raise HTTPException(status_code=422, detail="At least one search weight must be greater than zero.")

    max_videos = request_data.max_videos if getattr(request_data, "max_videos", None) is not None else (getattr(request_data, "k", None) if getattr(request_data, "k", None) is not None else 20)
    has_hard_scope = bool(request_data.time_ranges or request_data.excluded_video_ids)
    scoped = bool(has_hard_scope or max_videos)
    offset = (request_data.page - 1) * request_data.page_size
    results, total_results = await search_semantic_asr(
        query_text=query_text,
        query_vector=embedding,
        search_mode=request_data.search_mode,
        embedding_weight=request_data.embedding_weight,
        meilisearch_weight=request_data.meilisearch_weight,
        limit=MAX_FRAME_LIMIT if has_hard_scope else request_data.page_size,
        offset=0 if scoped else offset,
        video_ids=request_data.video_ids,
        candidate_frame_names=request_data.candidate_frame_names,
        sentence_level=request_data.sentence_level,
        max_videos=max_videos,
    )

    if request_data.ocr_query or request_data.text_query or request_data.query_image_name:
        results = await rerank_semantic_scene_frames(
            results=results,
            ocr_query=request_data.ocr_query,
            text_query=request_data.text_query,
            image_name=request_data.query_image_name,
            models=request_data.models,
        )
        total_results = len(results)

    results = filter_dropped_frames(results)
    total_results = len(results)

    if scoped:
        results = apply_search_scope(results, request_data)
        if max_videos:
            results = filter_by_max_videos(results, max_videos)
        total_results = len(results)
        results = results[offset:offset + request_data.page_size]

    timings["total_request_s"] = time.time() - start_time
    return {
        "results": results,
        "total_results": total_results,
        "page": request_data.page,
        "page_size": request_data.page_size,
        "is_semantic_asr": True,
        "search_mode": request_data.search_mode,
        "timing_info": timings,
    }
