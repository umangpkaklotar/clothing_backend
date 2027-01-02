"""Virtual try-on job, result, and history schemas."""

from datetime import datetime
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel


class ModelStatusResponse(BaseModel):
    loaded: bool
    provider: str = "local"
    space_id: Optional[str] = None
    hf_token_configured: bool = False
    gradio_client_version: Optional[str] = None
    cuda_available: bool
    device: str
    dtype: str
    weights_path: str
    weights_present: bool
    dwpose_present: bool
    human_parser_ready: bool
    supports_generation: bool = False
    model_architecture: Optional[str] = None
    model_classes: List[str] = []
    gpu_name: Optional[str] = None
    gpu_memory_allocated_mb: Optional[float] = None
    gpu_memory_reserved_mb: Optional[float] = None
    gpu_memory_total_mb: Optional[float] = None
    queue_size: int = 0
    active_jobs: int = 0
    quota_exhausted: bool = False
    monthly_budget_usd: Optional[float] = None
    monthly_spend_usd: Optional[float] = None
    remaining_budget_usd: Optional[float] = None
    availability_message: str
    error: Optional[str] = None


class TryOnGenerateResponse(BaseModel):
    job_id: str
    status: Literal["Queued", "Processing", "Generating outfit", "Completed", "Failed", "Cancelled"]
    stage_message: str
    product_id: str
    vton_category: str
    garment_photo_type: Literal["model", "flat-lay"]
    mode: Literal["fast", "quality"]
    num_timesteps: int
    seed: int


class TryOnJobStatusResponse(BaseModel):
    job_id: str
    product_id: str
    product_name: str
    status: Literal["Queued", "Processing", "Generating outfit", "Completed", "Failed", "Cancelled"]
    stage_message: str
    progress_percent: Optional[int] = None
    current_step: Optional[int] = None
    total_steps: Optional[int] = None
    cancelled: bool = False
    started_at: Optional[datetime] = None
    last_heartbeat_at: Optional[datetime] = None
    elapsed_seconds: Optional[float] = None
    vton_category: str
    garment_photo_type: str
    mode: str
    num_timesteps: int
    seed: int
    result_url: Optional[str] = None
    warnings: List[str] = []
    preservation_metrics: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    error_code: Optional[str] = None
    duration_seconds: Optional[float] = None
    created_at: datetime
    updated_at: datetime
    completed_at: Optional[datetime] = None


class TryOnHistoryItemResponse(BaseModel):
    id: str
    job_id: str
    product_id: str
    product_name: str
    vton_category: str
    result_url: str
    seed: int
    mode: str
    warnings: List[str] = []
    preservation_metrics: Dict[str, Any] = {}
    person_image_retained: bool = False
    created_at: datetime
