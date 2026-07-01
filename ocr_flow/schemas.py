from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field


class FieldType(str, Enum):
    string = "string"
    number = "number"
    integer = "integer"
    boolean = "boolean"
    date = "date"
    currency = "currency"
    array = "array"
    object = "object"


class TemplateField(BaseModel):
    name: str = Field(min_length=1, pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")
    label: str = Field(min_length=1)
    type: FieldType = Field(default=FieldType.string)
    required: bool = True
    description: str = ""
    instruction: str = ""


class FlowMode(str, Enum):
    extract = "extract"
    categorize = "categorize"
    validate = "validate"
    claim_audit = "claim_audit"


class FlowSettings(BaseModel):
    mode: FlowMode = FlowMode.extract
    split_documents: bool = True
    classify_pages: bool = True
    require_evidence: bool = True
    reject_low_confidence: bool = False
    confidence_threshold: float = Field(default=0.65, ge=0, le=1)
    max_pages: int = Field(default=12, ge=1, le=100)
    global_instruction: str = ""


class TemplateCreate(BaseModel):
    name: str = Field(min_length=1)
    slug: str = Field(min_length=1, pattern=r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
    description: str = ""
    category_hint: str = ""
    fields: list[TemplateField] = Field(default_factory=list)
    model: str | None = None
    flow: FlowSettings = Field(default_factory=FlowSettings)


class Template(TemplateCreate):
    id: str
    deploy_token_hash: str | None = None
    deploy_token_label: str | None = None
    created_at: str
    updated_at: str


class DocumentStatus(str, Enum):
    uploaded = "uploaded"
    processing = "processing"
    complete = "complete"
    failed = "failed"


class Document(BaseModel):
    id: str
    filename: str
    content_type: str
    status: DocumentStatus = DocumentStatus.uploaded
    page_count: int | None = None
    storage_path: str
    created_at: str
    updated_at: str


class PageArtifact(BaseModel):
    page_number: int
    image_path: str | None = None
    text: str = ""
    source: str = "none"
    document_type: str | None = None
    merchant: str | None = None
    currency: str | None = None
    amount: float | None = None
    item_count: int = 0
    classification_confidence: float | None = None
    diagnostics: list[str] = Field(default_factory=list)


class TraceEvent(BaseModel):
    step: str
    status: str = "ok"
    message: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: str = ""


class ExtractionValue(BaseModel):
    value: Any = None
    confidence: float | None = None
    evidence: str = ""


class ExtractionResult(BaseModel):
    fields: dict[str, ExtractionValue] = Field(default_factory=dict)
    document_type: str | None = None
    summary: str = ""
    warnings: list[str] = Field(default_factory=list)
    validation_errors: list[str] = Field(default_factory=list)
    raw_provider_output: str | None = None


class RunStatus(str, Enum):
    queued = "queued"
    running = "running"
    complete = "complete"
    failed = "failed"


class ReviewStatus(str, Enum):
    needs_review = "needs_review"
    approved = "approved"
    rejected = "rejected"


class Run(BaseModel):
    id: str
    document_id: str
    template_id: str
    status: RunStatus = RunStatus.queued
    review_status: ReviewStatus = ReviewStatus.needs_review
    result: ExtractionResult | None = None
    pages: list[PageArtifact] = Field(default_factory=list)
    diagnostics: list[str] = Field(default_factory=list)
    trace: list[TraceEvent] = Field(default_factory=list)
    created_at: str
    updated_at: str


class BatchStatus(str, Enum):
    queued = "queued"
    running = "running"
    complete = "complete"
    partial_failed = "partial_failed"
    failed = "failed"


class BatchItem(BaseModel):
    document_id: str
    run_id: str
    filename: str
    status: RunStatus = RunStatus.queued
    review_status: ReviewStatus = ReviewStatus.needs_review
    validation_errors: int = 0
    summary: str = ""
    updated_at: str


class Batch(BaseModel):
    id: str
    template_id: str
    status: BatchStatus = BatchStatus.queued
    items: list[BatchItem] = Field(default_factory=list)
    created_at: str
    updated_at: str


class ProviderMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class ApiExtractionResponse(BaseModel):
    run_id: str
    status: RunStatus
    result: ExtractionResult | None = None
    diagnostics: list[str] = Field(default_factory=list)


class BatchExtractionResponse(BaseModel):
    runs: list[ApiExtractionResponse]


class RunCorrection(BaseModel):
    fields: dict[str, ExtractionValue]
    append_warning: str | None = None


class DocumentItemCorrection(BaseModel):
    index: int = Field(ge=0)
    item: dict[str, Any]
    append_warning: str | None = None


class RunReviewUpdate(BaseModel):
    status: ReviewStatus
    note: str | None = None


class OpenRouterSettingsUpdate(BaseModel):
    api_key: str | None = None
    model: str | None = None
    site_url: str | None = None


class DeployTokenResponse(BaseModel):
    template: Template
    token: str


class ProviderTestResult(BaseModel):
    ok: bool
    message: str
    model: str | None = None
