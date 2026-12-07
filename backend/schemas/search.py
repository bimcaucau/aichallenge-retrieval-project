from __future__ import annotations

from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field, model_validator


SpatialRegion = Literal[
    "auto", "full",
    "left", "right", "top", "bottom",
    "top_left", "top_right", "bottom_left", "bottom_right",
]


class TimeRange(BaseModel):
    start: float = Field(ge=0, allow_inf_nan=False)
    end: float = Field(ge=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def ordered(self):
        if self.end < self.start:
            raise ValueError("Time range end must be >= start")
        return self


class SearchScope(BaseModel):
    excluded_video_ids: List[str] = Field(default_factory=list)
    time_ranges: List[TimeRange] = Field(default_factory=list)
    video_prefixes: Optional[List[str]] = Field(default_factory=list)
    exclude_video_prefixes: Optional[List[str]] = Field(default_factory=list)


class UnifiedSearchRequest(SearchScope):
    query_text: Optional[str] = None
    query_image_name: Optional[str] = None
    image_search_text: Optional[str] = None
    ocr_query: Optional[str] = None
    asr_query: Optional[str] = None
    page: int = 1
    page_size: int = 100
    models: Optional[List[str]] = ["beit3"]
    model_weights: Optional[Dict[str, float]] = {"beit3": 1.0}
    # When set, every retrieval mode is restricted to these keyframes.
    candidate_frame_names: Optional[List[str]] = None
    video_ids: Optional[List[str]] = None
    spatial_region: SpatialRegion = "auto"
    spatial_only: bool = False


class StageData(BaseModel):
    query: Optional[str] = None
    query_image_name: Optional[str] = None
    image_search_text: Optional[str] = None
    ocr_query: Optional[str] = None
    asr_query: Optional[str] = None
    spatial_region: SpatialRegion = "auto"
    spatial_only: bool = False

class TemporalSearchRequest(SearchScope):
    stages: List[StageData]
    cluster: bool = False
    ambiguous: bool = False
    page: int = 1
    page_size: int = 100
    models: Optional[List[str]] = ["beit3"]
    model_weights: Optional[Dict[str, float]] = {"beit3": 1.0}
    specified_videos: Optional[List[str]] = None
    # Persistent similarity-search scope supplied by the UI.
    video_ids: Optional[List[str]] = None
    candidate_frame_names: Optional[List[str]] = None


class EnhanceQueryRequest(BaseModel):
    query: str
    ocr_query: Optional[str] = None
    asr_query: Optional[str] = None
    literal_translate: bool = False
    translation_provider: Optional[Literal["llm", "pad"]] = None

class SemanticAsrSearchRequest(SearchScope):
    query_text: str
    page: int = Field(default=1, ge=1)
    page_size: int = Field(default=50, ge=1, le=200)
    candidate_frame_names: Optional[List[str]] = None
    video_ids: Optional[List[str]] = None
    search_mode: Literal["embedding", "meilisearch", "hybrid"] = "meilisearch"
    embedding_weight: float = Field(default=0.7, ge=0)
    meilisearch_weight: float = Field(default=0.3, ge=0)
    sentence_level: bool = False
    ocr_query: Optional[str] = None
    text_query: Optional[str] = None
    query_image_name: Optional[str] = None
    models: Optional[List[str]] = None
    max_videos: Optional[int] = Field(default=None, ge=1)
    k: Optional[int] = Field(default=20, ge=1)


class DropSimilarFramesRequest(BaseModel):
    """Preview or confirm a visual-similarity group for every user."""

    source_frame_name: str = Field(min_length=1)
    threshold: float = Field(default=0.90, ge=-1, le=1)
    dropped_by: Optional[str] = Field(default=None, max_length=128)
    models: List[str] = Field(default_factory=lambda: ["beit3"], min_length=1)


class ConfirmDropSimilarFramesRequest(DropSimilarFramesRequest):
    frame_names: List[str] = Field(min_length=1)
