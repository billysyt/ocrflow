# ocr-flow Architecture

ocr-flow is built around a simple contract: a template turns untrusted documents into a versioned structured API.

## Runtime Flow

1. A PDF is uploaded and stored under `data/uploads`.
2. The pipeline reads embedded PDF text when available.
3. Pages are rendered to PNG artifacts under `data/rendered`.
4. Local Tesseract OCR is used when installed.
5. OpenRouter vision extraction is used when `OPENROUTER_API_KEY` is configured.
6. Provider output is normalized against the template field definitions.
7. For claim templates, line-item totals are computed from `document_items`.
8. Pages are classified from extracted line items to build a bundle map for mixed scans.
9. Reviewers can correct fields or individual document-item rows; the run is revalidated and moved back to review.
10. The run is stored as JSON under `data/runs` and returned through the API.

## Main Modules

- `ocr_flow/main.py`: FastAPI routes, console, deployed template endpoints.
- `ocr_flow/schemas.py`: Pydantic contracts for templates, documents, runs, and results.
- `ocr_flow/pipeline.py`: PDF rendering, OCR provider orchestration, result validation.
- `ocr_flow/providers/openrouter.py`: OpenRouter chat/vision integration.
- `ocr_flow/providers/local_ocr.py`: Optional local Tesseract OCR.
- `ocr_flow/templating.py`: JSON Schema generation and typed output normalization.
- `ocr_flow/storage.py`: Local JSON/document artifact storage.
- `data/batches`: Persisted batch job metadata that points to document/run records.

## Deployed Template API

Every template slug exposes:

```text
POST /api/deploy/{template_slug}/extract
POST /api/deploy/{template_slug}/batch
GET  /api/deploy/{template_slug}/schema
```

The schema endpoint returns the template, endpoint paths, and the expected result JSON Schema.
Extract and batch endpoints require `Authorization: Bearer <deploy_token>`. Tokens are issued per
template, stored as SHA-256 hashes, and can be rotated from the console.

## Human Review

Runs keep `review_status` as `needs_review`, `approved`, or `rejected`. Field corrections use
`PATCH /api/runs/{run_id}/corrections`. Claim line-item corrections use
`PATCH /api/runs/{run_id}/document-items`, which recomputes `currency_totals` and `total_amount`
from reviewed rows.

## Secrets

Secrets belong in `.env`, not source files. Use:

```bash
python scripts/setup_env.py
```

The repository ignores `.env`, `data/`, and `tmp/`.
