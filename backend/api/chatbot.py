# backend/api/chatbot.py
from __future__ import annotations

import asyncio
import uuid
from typing import Any, List, Optional
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from typing_extensions import TypedDict

from backend.core import runtime
from backend.core.config import GEMINI_API_KEY, GEMINI_BASE_URL, GEMINI_MODEL_NAME
from backend.api.realtime import broadcast_event
from backend.services.multiagent_search import (
    create_all_canvases,
    create_checklist,
    extract_artifacts,
    search_candidates,
    select_candidate,
    verify_candidates_with_checklist,
)

router = APIRouter(prefix="/chatbot", tags=["chatbot"])

model = ChatOpenAI(
    model_name=GEMINI_MODEL_NAME,
    base_url=GEMINI_BASE_URL,
    api_key=GEMINI_API_KEY,
    temperature=0.0,
)


def _multiagent_human_message(content: list[dict[str, Any]]) -> list[HumanMessage]:
    return [HumanMessage(content=content)]


# ==============================================================================
# 1. AGENT PIPELINE STATE
# ==============================================================================

class AgentPipelineState(TypedDict):
    original_query: str
    search_prompt: str
    search_models: Optional[list[str]]
    translation_mode: Optional[str]
    frame_limit: int
    debug: bool
    # Checklist branch
    checklist: Optional[list[dict[str, Any]]]
    # Search & Select branch
    candidates: list[dict[str, Any]]
    canvases: list[dict[str, Any]]
    selected_candidates: Optional[list[dict[str, Any]]]
    artifacts: dict[str, dict[str, Any]]
    # Verify branch & Results
    results: list[dict[str, Any]]
    modalities: dict[str, dict[str, Any]]
    warnings: list[str]
    is_finished: bool


# Backward-compatible alias
UnifiedAgentState = AgentPipelineState


# ==============================================================================
# 2. PIPELINE NODES (Exact Match to Architecture)
# ==============================================================================

# --- Node A: Checklist Node ---
async def checklist_node(state: AgentPipelineState) -> dict[str, Any]:
    """Checklist Node: Calls create_checklist() to build atomic criteria."""
    agent_llm = runtime.llm_multiagent or model
    prompt = state.get("search_prompt") or state.get("original_query", "")
    print(f"\n[Pipeline Checklist Node] Creating checklist for: '{prompt}'")
    
    checklist = await create_checklist(prompt, llm=agent_llm)
    print(f"[Pipeline Checklist Node] Generated {len(checklist)} criteria: {[c.get('id') for c in checklist]}")

    try:
        asyncio.create_task(broadcast_event("pipeline_checklist_created", {
            "query": prompt,
            "checklist": checklist,
        }))
    except Exception as exc:
        print(f"[Pipeline Checklist Node] Broadcast failed: {exc}")

    return {"checklist": checklist}


# --- Node B: Search Node ---
async def search_node(state: AgentPipelineState) -> dict[str, Any]:
    """
    Search Node:
    1. Executes search_text(), search_ocr(), and search_asr() concurrently to produce Candidates.
    2. Calls create_canvas() to build grid visual canvases.
    """
    prompt = state.get("search_prompt") or state.get("original_query", "")
    frame_limit = state.get("frame_limit", 50)
    debug = state.get("debug", False)
    search_models = state.get("search_models") or ["beit3"]
    print(f"\n[Pipeline Search Node] Retrieving candidate pool across modalities for: '{prompt}' (Models: {search_models})")

    candidates = await search_candidates(
        search_prompt=prompt,
        frame_limit=frame_limit,
        search_models=search_models,
    )
    print(f"[Pipeline Search Node] Retrieved {len(candidates)} candidate frames.")

    canvases = await create_all_canvases(candidates, batch_size=20, debug=debug)
    print(f"[Pipeline Search Node] Built {len(canvases)} visual grid canvases.")

    try:
        asyncio.create_task(broadcast_event("pipeline_search_completed", {
            "query": prompt,
            "candidate_count": len(candidates),
            "canvas_count": len(canvases),
        }))
    except Exception as exc:
        print(f"[Pipeline Search Node] Broadcast failed: {exc}")

    return {"candidates": candidates, "canvases": canvases}


# --- Node C: Select Node ---
async def select_node(state: AgentPipelineState) -> dict[str, Any]:
    """
    Select Node:
    1. Calls select_candidate() on the canvases to select top candidate keyframes.
    2. Calls extract_artifacts() to gather temporal context, OCR text,
       asr_sentence_level, and asr_semantic_level.
    """
    agent_llm = runtime.llm_multiagent or model
    prompt = state.get("search_prompt") or state.get("original_query", "")
    canvases = state.get("canvases", [])
    print(f"\n[Pipeline Select Node] Inspecting {len(canvases)} canvases with VLM...")

    selected = await select_candidate(
        canvases=canvases,
        search_prompt=prompt,
        llm=agent_llm,
        human_message_factory=_multiagent_human_message,
    )
    print(f"[Pipeline Select Node] Selected {len(selected)} candidate keyframes: {[f.get('frame_name') for f in selected]}")

    artifacts = await extract_artifacts(selected)
    print(f"[Pipeline Select Node] Extracted rich artifacts for {len(artifacts)} candidates (temporal, OCR, sentence-level & semantic-level ASR).")

    try:
        asyncio.create_task(broadcast_event("pipeline_select_completed", {
            "query": prompt,
            "selected_count": len(selected),
        }))
    except Exception as exc:
        print(f"[Pipeline Select Node] Broadcast failed: {exc}")

    return {"selected_candidates": selected, "artifacts": artifacts}


# --- Node D: Verify Node ---
async def verify_node(state: AgentPipelineState) -> dict[str, Any]:
    """
    Verify Node:
    Converges Selected Candidates + Artifacts with CheckList.
    Performs multi-modal fact checking and outputs ranked Results.
    """
    selected_candidates = state.get("selected_candidates")
    checklist = state.get("checklist")

    # Barrier synchronization: Wait for both parallel branches to complete
    if selected_candidates is None or checklist is None:
        return {}

    agent_llm = runtime.llm_multiagent or model
    artifacts = state.get("artifacts", {})
    prompt = state.get("search_prompt") or state.get("original_query", "")
    print(f"\n[Pipeline Verify Node] Verifying {len(selected_candidates)} candidates against {len(checklist)} checklist criteria...")

    results = await verify_candidates_with_checklist(
        selected_candidates=selected_candidates,
        artifacts=artifacts,
        checklist=checklist,
        llm=agent_llm,
        human_message_factory=_multiagent_human_message,
    )
    print(f"[Pipeline Verify Node] Completed verification. Total ranked results: {len(results)}")

    modalities_output = {
        "text": {
            "query": prompt,
            "candidate_count": len(state.get("candidates", [])),
            "frames": results,
        },
        "ocr": {
            "query": prompt,
            "candidate_count": sum(1 for c in results if c.get("artifacts", {}).get("ocr_text")),
            "frames": [c for c in results if c.get("artifacts", {}).get("ocr_text")],
        },
        "semantic_asr": {
            "query": prompt,
            "candidate_count": sum(1 for c in results if c.get("artifacts", {}).get("asr_sentence_level") or c.get("artifacts", {}).get("asr_semantic_level")),
            "frames": [c for c in results if c.get("artifacts", {}).get("asr_sentence_level") or c.get("artifacts", {}).get("asr_semantic_level")],
        }
    }

    try:
        progress_payload = {
            "query": prompt,
            "current_iteration": 1,
            "k_iterations": 1,
            "modalities": modalities_output,
            "selected_count": len(results),
            "checklist": checklist,
            "results": results,
            "is_done": True,
        }
        asyncio.create_task(broadcast_event("multiagent_loop_progress", progress_payload))
        asyncio.create_task(broadcast_event("pipeline_verification_completed", progress_payload))
    except Exception as exc:
        print(f"[Pipeline Verify Node] Broadcast failed: {exc}")

    return {
        "results": results,
        "modalities": modalities_output,
        "is_finished": True,
    }


# ==============================================================================
# 3. BUILD PIPELINE STATEGRAPH
# ==============================================================================

pipeline_builder = StateGraph(AgentPipelineState)

pipeline_builder.add_node("checklist_node", checklist_node)
pipeline_builder.add_node("search_node", search_node)
pipeline_builder.add_node("select_node", select_node)
pipeline_builder.add_node("verify_node", verify_node)

# Fan-out from START to Checklist Node and Search Node
pipeline_builder.add_edge(START, "checklist_node")
pipeline_builder.add_edge(START, "search_node")

# Search Node flows to Select Node
pipeline_builder.add_edge("search_node", "select_node")

# Both Select Node and Checklist Node converge at Verify Node
pipeline_builder.add_edge("select_node", "verify_node")
pipeline_builder.add_edge("checklist_node", "verify_node")

# Verify Node completes the pipeline
pipeline_builder.add_edge("verify_node", END)

pipeline_memory = MemorySaver()
pipeline_multiagent_graph = pipeline_builder.compile(checkpointer=pipeline_memory)


# ==============================================================================
# 4. FASTAPI REQUEST / RESPONSE MODELS & ENDPOINTS
# ==============================================================================

class MultiAgentSearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    original_query: Optional[str] = None
    frame_limit: int = Field(default=50, ge=10, le=200)
    debug: bool = True
    search_models: Optional[List[str]] = None
    models: Optional[List[str]] = None
    translation_mode: Optional[str] = "off"


@router.post("/search")
async def multiagent_search_endpoint(req: MultiAgentSearchRequest):
    """
    Requested Pipeline Architecture:
    Search Prompt
      -> [Checklist Node] (create_checklist) -> CheckList ----\
      -> [Search Node] (search_text, search_ocr, search_asr)   \
           -> Candidates -> (create_canvas) -> Canvas           \
           -> [Select Node] (select_candidate)                   \
                -> Selected Candidates -> (extract_artifacts) ---\
      -> [Verify Node] (evaluates Candidates + Artifacts vs CheckList)
      -> Results
    """
    query = req.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    active_models = req.search_models or req.models or ["beit3"]
    trans_mode = req.translation_mode or "off"

    initial_state = {
        "original_query": req.original_query or query,
        "search_prompt": query,
        "search_models": active_models,
        "translation_mode": trans_mode,
        "frame_limit": req.frame_limit,
        "checklist": None,
        "candidates": [],
        "canvases": [],
        "selected_candidates": None,
        "artifacts": {},
        "results": [],
        "modalities": {},
        "warnings": [],
        "is_finished": False,
        "debug": getattr(req, "debug", True),
    }

    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": f"pipeline_{thread_id}"}}

    try:
        result = await pipeline_multiagent_graph.ainvoke(initial_state, config)
        modalities = result.get("modalities", {})
        results_list = result.get("results", [])
        checklist = result.get("checklist", [])

        return {
            "query": result["original_query"],
            "checklist": checklist,
            "candidates_count": len(result.get("candidates", [])),
            "canvas_count": len(result.get("canvases", [])),
            "selected_count": len(result.get("selected_candidates", [])),
            "results_count": len(results_list),
            "results": results_list,
            "modalities": modalities,
            "warnings": result.get("warnings", []),
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Pipeline Search failed: {str(e)}")
