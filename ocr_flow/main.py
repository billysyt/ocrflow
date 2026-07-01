from __future__ import annotations

import hashlib
import json
import secrets
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import uuid4

import httpx
from fastapi import (
    BackgroundTasks,
    Depends,
    FastAPI,
    File,
    Form,
    Header,
    HTTPException,
    UploadFile,
)
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.responses import PlainTextResponse
from fastapi.staticfiles import StaticFiles

from ocr_flow.config import Settings, get_settings
from ocr_flow.exporting import run_csv, run_flattened_json
from ocr_flow.model_profiles import RECOMMENDED_MODELS
from ocr_flow.pipeline import ExtractionPipeline
from ocr_flow.pdf_tools import detect_tesseract
from ocr_flow.schemas import (
    ApiExtractionResponse,
    Batch,
    BatchExtractionResponse,
    BatchItem,
    BatchStatus,
    DeployTokenResponse,
    DocumentItemCorrection,
    OpenRouterSettingsUpdate,
    ProviderTestResult,
    ReviewStatus,
    RunCorrection,
    RunReviewUpdate,
    RunStatus,
    Template,
    TemplateCreate,
)
from ocr_flow.storage import JsonStore, now_iso
from ocr_flow.templating import classify_pages_from_result
from ocr_flow.templating import template_output_schema
from ocr_flow.templating import validate_and_normalize_result


@asynccontextmanager
async def lifespan(_: FastAPI):
    settings = get_settings()
    store = JsonStore(settings)
    seed_default_templates(store)
    ensure_template_deploy_tokens(store)
    yield


app = FastAPI(
    title="ocr-flow",
    description="Agentic OCR and structured extraction flows for untrusted documents.",
    version="0.1.0",
    lifespan=lifespan,
)
app.mount("/data", StaticFiles(directory=get_settings().data_dir), name="data")


def get_store(settings: Settings = Depends(get_settings)) -> JsonStore:
    return JsonStore(settings)


def get_pipeline(
    settings: Settings = Depends(get_settings), store: JsonStore = Depends(get_store)
) -> ExtractionPipeline:
    return ExtractionPipeline(settings, store)


@app.get("/", response_class=HTMLResponse)
async def console(store: JsonStore = Depends(get_store)) -> str:
    html = Path(__file__).with_name("static").joinpath("index.html").read_text(encoding="utf-8")
    state = json.dumps(store.dump_seed_state())
    return html.replace("__OCR_FLOW_STATE__", state)


@app.get("/health")
async def health(settings: Settings = Depends(get_settings)) -> dict[str, object]:
    return {
        "ok": True,
        "openrouter_configured": bool(settings.openrouter_api_key),
        "model": settings.openrouter_model,
    }


@app.get("/api/providers")
async def providers(settings: Settings = Depends(get_settings)) -> dict[str, object]:
    return {
        "openrouter": {
            "configured": bool(settings.openrouter_api_key),
            "model": settings.openrouter_model,
            "base_url": settings.openrouter_base_url,
        },
        "local_ocr": {
            "tesseract_binary": detect_tesseract(),
            "language": settings.tesseract_lang,
        },
        "rendering": {
            "dpi": settings.render_dpi,
        },
        "storage": {
            "data_dir": str(settings.data_dir),
        },
    }


@app.get("/api/settings")
async def settings_status(settings: Settings = Depends(get_settings)) -> dict[str, object]:
    return {
        "openrouter": {
            "configured": bool(settings.openrouter_api_key),
            "key_label": mask_key(settings.openrouter_api_key),
            "model": settings.openrouter_model,
            "site_url": settings.openrouter_site_url,
            "base_url": settings.openrouter_base_url,
        },
        "rendering": {"dpi": settings.render_dpi},
    }


@app.put("/api/settings/openrouter")
async def update_openrouter_settings(payload: OpenRouterSettingsUpdate) -> dict[str, object]:
    existing = read_env_file()
    if payload.api_key:
        existing["OPENROUTER_API_KEY"] = payload.api_key.strip()
    if payload.model:
        existing["OPENROUTER_MODEL"] = payload.model.strip()
    if payload.site_url:
        existing["OPENROUTER_SITE_URL"] = payload.site_url.strip()
    existing.setdefault("OCR_FLOW_DATA_DIR", "data")
    existing.setdefault("OCR_FLOW_RENDER_DPI", "180")
    existing.setdefault("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
    existing.setdefault("OPENROUTER_APP_NAME", "ocr-flow")
    existing.setdefault("TESSERACT_LANG", "eng")
    write_env_file(existing)
    get_settings.cache_clear()
    return await settings_status(get_settings())


@app.post("/api/settings/openrouter/test", response_model=ProviderTestResult)
async def test_openrouter_settings(settings: Settings = Depends(get_settings)) -> ProviderTestResult:
    if not settings.openrouter_api_key:
        return ProviderTestResult(ok=False, message="OpenRouter key is not configured.")
    headers = {"Authorization": f"Bearer {settings.openrouter_api_key}"}
    try:
        async with httpx.AsyncClient(timeout=20) as client:
            response = await client.get(
                f"{settings.openrouter_base_url.rstrip('/')}/models",
                headers=headers,
            )
            response.raise_for_status()
    except httpx.HTTPError as exc:
        return ProviderTestResult(
            ok=False,
            message=f"OpenRouter connection failed: {exc}",
            model=settings.openrouter_model,
        )
    return ProviderTestResult(
        ok=True,
        message="OpenRouter connection is ready.",
        model=settings.openrouter_model,
    )


@app.get("/api/model-profiles")
async def model_profiles() -> dict[str, object]:
    return {"models": RECOMMENDED_MODELS}


@app.get("/api/templates")
async def list_templates(store: JsonStore = Depends(get_store)) -> list[Template]:
    return store.list_templates()


@app.get("/api/templates/{template_id}")
async def get_template(template_id: str, store: JsonStore = Depends(get_store)) -> Template:
    template = store.get_template(template_id)
    if not template:
        raise HTTPException(status_code=404, detail="Template not found.")
    return template


@app.post("/api/templates")
async def create_template(
    payload: TemplateCreate, store: JsonStore = Depends(get_store)
) -> Template:
    timestamp = now_iso()
    template = Template(id=uuid4().hex, created_at=timestamp, updated_at=timestamp, **payload.model_dump())
    existing = store.get_template_by_slug(template.slug)
    if existing:
        template.deploy_token_hash = existing.deploy_token_hash
        template.deploy_token_label = existing.deploy_token_label
    else:
        token = generate_deploy_token()
        template.deploy_token_hash = hash_deploy_token(token)
        template.deploy_token_label = mask_deploy_token(token)
    return store.upsert_template_by_slug(template)


@app.delete("/api/templates/{template_id}")
async def delete_template(template_id: str, store: JsonStore = Depends(get_store)) -> dict[str, bool]:
    if not store.delete_template(template_id):
        raise HTTPException(status_code=404, detail="Template not found.")
    return {"deleted": True}


@app.post("/api/documents")
async def upload_document(
    file: UploadFile = File(...), store: JsonStore = Depends(get_store)
) -> dict[str, object]:
    if not file.filename:
        raise HTTPException(status_code=400, detail="A filename is required.")
    data = await file.read()
    document = store.save_uploaded_bytes(file.filename, file.content_type or "application/pdf", data)
    return {"document": document}


@app.get("/api/documents")
async def list_documents(store: JsonStore = Depends(get_store)) -> dict[str, object]:
    return {"documents": store.list_documents()}


@app.post("/api/runs")
async def create_run(
    background_tasks: BackgroundTasks,
    document_id: str = Form(...),
    template_id: str = Form(...),
    store: JsonStore = Depends(get_store),
    pipeline: ExtractionPipeline = Depends(get_pipeline),
) -> dict[str, object]:
    document = store.get_document(document_id)
    template = store.get_template(template_id)
    if not document:
        raise HTTPException(status_code=404, detail="Document not found.")
    if not template:
        raise HTTPException(status_code=404, detail="Template not found.")
    run = store.create_run(document.id, template.id)
    background_tasks.add_task(pipeline.run, run, document, template)
    return {"run": run}


@app.get("/api/runs")
async def list_runs(store: JsonStore = Depends(get_store)) -> dict[str, object]:
    return {"runs": store.list_runs()}


@app.get("/api/runs/{run_id}")
async def get_run(run_id: str, store: JsonStore = Depends(get_store)) -> dict[str, object]:
    run = store.get_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found.")
    return {"run": run}


@app.get("/api/batches")
async def list_batches(store: JsonStore = Depends(get_store)) -> dict[str, object]:
    return {"batches": [refresh_batch_from_runs(batch, store) for batch in store.list_batches()]}


@app.get("/api/batches/{batch_id}")
async def get_batch(batch_id: str, store: JsonStore = Depends(get_store)) -> dict[str, object]:
    batch = store.get_batch(batch_id)
    if not batch:
        raise HTTPException(status_code=404, detail="Batch not found.")
    return {"batch": refresh_batch_from_runs(batch, store)}


@app.post("/api/batches")
async def create_batch(
    background_tasks: BackgroundTasks,
    template_id: str = Form(...),
    files: list[UploadFile] = File(...),
    store: JsonStore = Depends(get_store),
    pipeline: ExtractionPipeline = Depends(get_pipeline),
) -> dict[str, object]:
    template = store.get_template(template_id)
    if not template:
        raise HTTPException(status_code=404, detail="Template not found.")
    if not files:
        raise HTTPException(status_code=400, detail="Upload at least one PDF.")

    batch = store.create_batch(template.id)
    for file in files:
        data = await file.read()
        document = store.save_uploaded_bytes(file.filename or "upload.pdf", file.content_type or "", data)
        run = store.create_run(document.id, template.id)
        batch.items.append(
            BatchItem(
                document_id=document.id,
                run_id=run.id,
                filename=document.filename,
                status=run.status,
                review_status=run.review_status,
                updated_at=now_iso(),
            )
        )
    store.save_batch(batch)
    background_tasks.add_task(run_batch_pipeline, batch.id, store, pipeline)
    return {"batch": batch}


@app.patch("/api/runs/{run_id}/corrections")
async def correct_run(
    run_id: str,
    payload: RunCorrection,
    store: JsonStore = Depends(get_store),
) -> dict[str, object]:
    run = store.get_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found.")
    template = store.get_template(run.template_id)
    if not template:
        raise HTTPException(status_code=404, detail="Template not found.")
    if not run.result:
        raise HTTPException(status_code=400, detail="Run has no result to correct.")
    allowed_fields = {field.name for field in template.fields}
    unknown_fields = sorted(set(payload.fields) - allowed_fields)
    if unknown_fields:
        raise HTTPException(status_code=400, detail=f"Unknown fields: {', '.join(unknown_fields)}")
    for field_name, value in payload.fields.items():
        run.result.fields[field_name] = value
    if "document_items" in payload.fields:
        run.result.validation_errors = []
        run.result = validate_and_normalize_result(template, run.result)
        run.pages = classify_pages_from_result(run.pages, run.result)
    if payload.append_warning:
        run.result.warnings.append(payload.append_warning)
    store.save_run(run)
    return {"run": run}


@app.patch("/api/runs/{run_id}/document-items")
async def correct_document_item(
    run_id: str,
    payload: DocumentItemCorrection,
    store: JsonStore = Depends(get_store),
) -> dict[str, object]:
    run = store.get_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found.")
    template = store.get_template(run.template_id)
    if not template:
        raise HTTPException(status_code=404, detail="Template not found.")
    if not run.result:
        raise HTTPException(status_code=400, detail="Run has no result to correct.")

    document_items = run.result.fields.get("document_items")
    if not document_items or not isinstance(document_items.value, list):
        raise HTTPException(status_code=400, detail="Run has no document_items array.")
    if payload.index >= len(document_items.value):
        raise HTTPException(status_code=400, detail="Document item index is out of range.")

    document_items.value[payload.index] = payload.item
    document_items.confidence = 1
    document_items.evidence = "Human-reviewed document item rows."
    run.result.fields["document_items"] = document_items
    if payload.append_warning:
        run.result.warnings.append(payload.append_warning)
    run.result.validation_errors = []
    run.result = validate_and_normalize_result(template, run.result)
    run.pages = classify_pages_from_result(run.pages, run.result)
    run.review_status = ReviewStatus.needs_review
    store.save_run(run)
    return {"run": run}


@app.patch("/api/runs/{run_id}/review")
async def update_run_review(
    run_id: str,
    payload: RunReviewUpdate,
    store: JsonStore = Depends(get_store),
) -> dict[str, object]:
    run = store.get_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found.")
    run.review_status = payload.status
    if payload.note and run.result:
        run.result.warnings.append(payload.note)
    store.save_run(run)
    return {"run": run}


@app.post("/api/runs/{run_id}/revalidate")
async def revalidate_run(run_id: str, store: JsonStore = Depends(get_store)) -> dict[str, object]:
    run = store.get_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found.")
    template = store.get_template(run.template_id)
    if not template:
        raise HTTPException(status_code=404, detail="Template not found.")
    if not run.result:
        raise HTTPException(status_code=400, detail="Run has no result to revalidate.")
    run.result.validation_errors = []
    run.result = validate_and_normalize_result(template, run.result)
    run.pages = classify_pages_from_result(run.pages, run.result)
    store.save_run(run)
    return {"run": run}


@app.get("/api/runs/{run_id}/export.json")
async def export_run_json(run_id: str, store: JsonStore = Depends(get_store)) -> dict[str, object]:
    run = store.get_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found.")
    template = store.get_template(run.template_id)
    if not template:
        raise HTTPException(status_code=404, detail="Template not found.")
    return run_flattened_json(run, template)


@app.get("/api/runs/{run_id}/export.csv", response_class=PlainTextResponse)
async def export_run_csv(run_id: str, store: JsonStore = Depends(get_store)) -> PlainTextResponse:
    run = store.get_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found.")
    template = store.get_template(run.template_id)
    if not template:
        raise HTTPException(status_code=404, detail="Template not found.")
    return PlainTextResponse(
        run_csv(run, template),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="ocr-flow-{run.id}.csv"'},
    )


@app.post("/api/deploy/{template_slug}/extract", response_model=ApiExtractionResponse)
async def deployed_extract(
    template_slug: str,
    file: UploadFile | None = File(default=None),
    authorization: str | None = Header(default=None),
    store: JsonStore = Depends(get_store),
    pipeline: ExtractionPipeline = Depends(get_pipeline),
) -> ApiExtractionResponse:
    template = store.get_template_by_slug(template_slug)
    if not template:
        raise HTTPException(status_code=404, detail="Template slug not found.")
    require_deploy_token(template, authorization)
    if not file:
        raise HTTPException(status_code=400, detail="Upload a PDF file.")
    data = await file.read()
    document = store.save_uploaded_bytes(file.filename or "upload.pdf", file.content_type or "", data)
    run = store.create_run(document.id, template.id)
    await pipeline.run(run, document, template)
    return ApiExtractionResponse(
        run_id=run.id,
        status=run.status,
        result=run.result,
        diagnostics=run.diagnostics,
    )


@app.post("/api/deploy/{template_slug}/batch", response_model=BatchExtractionResponse)
async def deployed_batch_extract(
    template_slug: str,
    files: list[UploadFile] | None = File(default=None),
    authorization: str | None = Header(default=None),
    store: JsonStore = Depends(get_store),
    pipeline: ExtractionPipeline = Depends(get_pipeline),
) -> BatchExtractionResponse:
    template = store.get_template_by_slug(template_slug)
    if not template:
        raise HTTPException(status_code=404, detail="Template slug not found.")
    require_deploy_token(template, authorization)
    if not files:
        raise HTTPException(status_code=400, detail="Upload at least one PDF.")
    responses: list[ApiExtractionResponse] = []
    for file in files:
        data = await file.read()
        document = store.save_uploaded_bytes(file.filename or "upload.pdf", file.content_type or "", data)
        run = store.create_run(document.id, template.id)
        await pipeline.run(run, document, template)
        responses.append(
            ApiExtractionResponse(
                run_id=run.id,
                status=run.status,
                result=run.result,
                diagnostics=run.diagnostics,
            )
        )
    return BatchExtractionResponse(runs=responses)


@app.get("/api/deploy/{template_slug}/schema")
async def deployed_schema(template_slug: str, store: JsonStore = Depends(get_store)) -> dict[str, object]:
    template = store.get_template_by_slug(template_slug)
    if not template:
        raise HTTPException(status_code=404, detail="Template slug not found.")
    return {
        "template": template,
        "endpoint": f"/api/deploy/{template.slug}/extract",
        "batch_endpoint": f"/api/deploy/{template.slug}/batch",
        "result_schema": template_output_schema(template),
    }


@app.post("/api/deploy/{template_slug}/token", response_model=DeployTokenResponse)
async def rotate_deploy_token(
    template_slug: str,
    store: JsonStore = Depends(get_store),
) -> DeployTokenResponse:
    template = store.get_template_by_slug(template_slug)
    if not template:
        raise HTTPException(status_code=404, detail="Template slug not found.")
    token = generate_deploy_token()
    template.deploy_token_hash = hash_deploy_token(token)
    template.deploy_token_label = mask_deploy_token(token)
    store.save_template(template)
    return DeployTokenResponse(template=template, token=token)


async def run_batch_pipeline(
    batch_id: str,
    store: JsonStore,
    pipeline: ExtractionPipeline,
) -> None:
    batch = store.get_batch(batch_id)
    if not batch:
        return
    template = store.get_template(batch.template_id)
    if not template:
        batch.status = BatchStatus.failed
        store.save_batch(batch)
        return

    batch.status = BatchStatus.running
    store.save_batch(batch)
    for item in batch.items:
        document = store.get_document(item.document_id)
        run = store.get_run(item.run_id)
        if not document or not run:
            item.status = RunStatus.failed
            item.summary = "Stored document or run was not found."
            item.updated_at = now_iso()
            store.save_batch(batch)
            continue
        await pipeline.run(run, document, template)
        saved_run = store.get_run(run.id) or run
        sync_batch_item(item, saved_run)
        store.save_batch(batch)
    finalize_batch(batch, store)


def refresh_batch_from_runs(batch: Batch, store: JsonStore) -> Batch:
    changed = False
    for item in batch.items:
        run = store.get_run(item.run_id)
        if run:
            before = item.model_dump()
            sync_batch_item(item, run)
            changed = changed or before != item.model_dump()
    old_status = batch.status
    finalize_batch(batch, store, save=False)
    changed = changed or old_status != batch.status
    if changed:
        store.save_batch(batch)
    return batch


def sync_batch_item(item: BatchItem, run) -> None:
    item.status = run.status
    item.review_status = run.review_status
    item.validation_errors = len(run.result.validation_errors) if run.result else 0
    item.summary = run.result.summary if run.result else ""
    item.updated_at = now_iso()


def finalize_batch(batch: Batch, store: JsonStore, save: bool = True) -> None:
    statuses = [item.status for item in batch.items]
    if not statuses:
        batch.status = BatchStatus.failed
    elif any(status in {RunStatus.queued, RunStatus.running} for status in statuses):
        batch.status = BatchStatus.running
    elif all(status == RunStatus.complete for status in statuses):
        batch.status = BatchStatus.complete
    elif any(status == RunStatus.complete for status in statuses):
        batch.status = BatchStatus.partial_failed
    else:
        batch.status = BatchStatus.failed
    if save:
        store.save_batch(batch)


def require_deploy_token(template: Template, authorization: str | None) -> None:
    if not template.deploy_token_hash:
        raise HTTPException(status_code=403, detail="Template deploy token has not been issued.")
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing deploy token.")
    token = authorization.removeprefix("Bearer ").strip()
    if not token or not secrets.compare_digest(hash_deploy_token(token), template.deploy_token_hash):
        raise HTTPException(status_code=403, detail="Invalid deploy token.")


@app.exception_handler(ValueError)
async def value_error_handler(_, exc: ValueError) -> JSONResponse:
    return JSONResponse(status_code=400, content={"detail": str(exc)})


def mask_key(key: str | None) -> str:
    if not key:
        return "Not configured"
    if len(key) <= 12:
        return "Configured"
    return f"{key[:8]}...{key[-4:]}"


def generate_deploy_token() -> str:
    return f"of_live_{secrets.token_urlsafe(24)}"


def hash_deploy_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def mask_deploy_token(token: str) -> str:
    if len(token) <= 14:
        return "Configured"
    return f"{token[:10]}...{token[-6:]}"


def ensure_template_deploy_tokens(store: JsonStore) -> None:
    for template in store.list_templates():
        if template.deploy_token_hash:
            continue
        token = generate_deploy_token()
        template.deploy_token_hash = hash_deploy_token(token)
        template.deploy_token_label = mask_deploy_token(token)
        store.save_template(template)


def read_env_file(path: Path = Path(".env")) -> dict[str, str]:
    if not path.exists():
        return {}
    values: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip()
    return values


def write_env_file(values: dict[str, str], path: Path = Path(".env")) -> None:
    ordered_keys = [
        "OCR_FLOW_DATA_DIR",
        "OCR_FLOW_RENDER_DPI",
        "OPENROUTER_API_KEY",
        "OPENROUTER_MODEL",
        "OPENROUTER_BASE_URL",
        "OPENROUTER_APP_NAME",
        "OPENROUTER_SITE_URL",
        "TESSERACT_LANG",
    ]
    lines = []
    for key in ordered_keys:
        if key in values:
            lines.append(f"{key}={values[key]}")
    for key in sorted(set(values) - set(ordered_keys)):
        lines.append(f"{key}={values[key]}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def seed_default_templates(store: JsonStore) -> None:
    if store.list_templates():
        return
    timestamp = now_iso()
    payload = TemplateCreate(
        name="Claim Receipt Bundle",
        slug="claim-receipt-bundle",
        description=(
            "Extract structured claim data from mixed receipts, invoices, and reimbursement scans."
        ),
        category_hint="medical, travel, staff claim, reimbursement, receipts",
        fields=[
            {
                "name": "claimant_name",
                "label": "Claimant Name",
                "type": "string",
                "required": False,
                "description": "Person requesting reimbursement if visible.",
                "instruction": "Look for employee, patient, member, or claimant names across pages.",
            },
            {
                "name": "merchant_names",
                "label": "Merchant Names",
                "type": "array",
                "required": True,
                "description": "All merchants, clinics, vendors, or receipt issuers.",
                "instruction": "Return unique names in document order.",
            },
            {
                "name": "transaction_dates",
                "label": "Transaction Dates",
                "type": "array",
                "required": True,
                "description": "Dates shown on receipts or invoices.",
                "instruction": "Normalize dates to ISO format where possible.",
            },
            {
                "name": "total_amount",
                "label": "Total Amount",
                "type": "currency",
                "required": True,
                "description": "Grand total claim amount across all documents.",
                "instruction": "If multiple receipts appear, sum the payable totals and explain evidence.",
            },
            {
                "name": "expense_category",
                "label": "Expense Category",
                "type": "string",
                "required": True,
                "description": "Best-fit reimbursement category.",
                "instruction": "Use concise categories such as medical, meal, travel, office, or other.",
            },
            {
                "name": "document_items",
                "label": "Document Items",
                "type": "array",
                "required": True,
                "description": "One row per visible receipt, invoice, bill, or grouped taxi receipt item.",
                "instruction": (
                    "Return an array of objects with merchant, document_type, date, amount, "
                    "currency, page_number, and short evidence. Do not invent missing fields."
                ),
            },
            {
                "name": "currency_totals",
                "label": "Currency Totals",
                "type": "object",
                "required": True,
                "description": "Totals grouped by original currency only.",
                "instruction": (
                    "Group visible amounts by currency. Do not convert currencies unless a visible "
                    "exchange rate exists."
                ),
            },
            {
                "name": "review_flags",
                "label": "Review Flags",
                "type": "array",
                "required": False,
                "description": "Issues a human reviewer should inspect.",
                "instruction": (
                    "Flag missing claimant, mixed currencies, unclear merchants, low confidence "
                    "totals, or duplicate-looking receipts."
                ),
            },
        ],
        model=None,
        flow={
            "mode": "claim_audit",
            "split_documents": True,
            "classify_pages": True,
            "require_evidence": True,
            "reject_low_confidence": False,
            "confidence_threshold": 0.65,
            "max_pages": 12,
            "global_instruction": (
                "Act like an enterprise claims extraction analyst. Split mixed PDF bundles into "
                "visible document items, preserve original currencies, cite page evidence, and "
                "avoid speculative totals."
            ),
        },
    )
    template = Template(
        id=uuid4().hex,
        created_at=timestamp,
        updated_at=timestamp,
        **payload.model_dump(),
    )
    store.create_template(template)
