# ocr-flow

ocr-flow turns untrusted scanned documents into structured data flows. It is built for messy PDFs such as mixed receipts, invoices, claim bundles, and rotated image scans where normal PDF text extraction returns nothing.

## What is included

- Upload PDFs and render page images for scan-first processing.
- Define extraction templates with fields, types, and per-field user instructions.
- Run a document through an agentic extraction flow.
- Process multiple PDFs as a persisted batch job with per-file status.
- Review extracted line items, correct rows, and recompute currency totals.
- Classify mixed-bundle pages into a bundle map using extracted document items.
- Use OpenRouter vision/document models when `OPENROUTER_API_KEY` is configured.
- Fall back to embedded PDF text and clear diagnostics when OCR/model providers are unavailable.
- Deploy each template as a stable API endpoint:

```bash
POST /api/deploy/{template_slug}/extract
POST /api/deploy/{template_slug}/batch
GET  /api/deploy/{template_slug}/schema
```

The extract and batch endpoints require a deploy token:

```bash
curl -X POST "http://127.0.0.1:8001/api/deploy/claim-receipt-bundle/extract" \
  -H "Authorization: Bearer of_live_your_token" \
  -F "file=@/path/to/claim-bundle.pdf"
```

Rotate a template token from the Deploy API screen. The token is shown once; only its hash and
masked label are stored.

## Quick start

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
cp .env.example .env
uvicorn ocr_flow.main:app --host 127.0.0.1 --port 8001 --reload
```

Open [http://127.0.0.1:8001](http://127.0.0.1:8001).

## Configure OpenRouter

Put your key in `.env`; never commit it.

```bash
OPENROUTER_API_KEY=sk-or-v1-...
OPENROUTER_MODEL=qwen/qwen3-vl-30b-a3b-instruct
```

Or run the interactive helper:

```bash
python scripts/setup_env.py
```

The model can be changed per deployment later. The default is intentionally conservative and can be replaced with any OpenRouter model that supports image inputs.

## Local OCR

If Tesseract is installed, ocr-flow can use it as a local OCR provider:

```bash
brew install tesseract
python -m pip install -e ".[local-ocr]"
```

Without Tesseract, scanned PDFs still work through the OpenRouter vision provider.

## Environment variables

See `.env.example` for all configuration.

## Architecture

See `docs/ARCHITECTURE.md` and `docs/ROADMAP.md`.
