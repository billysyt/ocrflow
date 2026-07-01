# ocr-flow Roadmap

## Current MVP

- Scan-first PDF ingestion.
- Page rendering artifacts for image-only PDFs.
- Template builder with per-field instructions.
- Flow settings for extraction mode, page limits, evidence, and confidence thresholds.
- OpenRouter vision provider abstraction.
- Optional local Tesseract OCR provider.
- Deployed single and batch extraction endpoints.
- Persisted batch jobs in the web console.
- Human review status, field corrections, editable line items, and recomputed totals.
- Bundle map page classification inferred from extracted document items.
- JSON Schema endpoint for each deployed template.
- Web console for templates, uploads, runs, pages, provider status, and results.

## Next Product Loops

1. Add real document splitting for mixed PDF bundles.
2. Add page-level classification before field extraction.
3. Add dedicated async queue workers for long batch jobs.
4. Add template versioning and deployment tokens.
5. Add model benchmarking across OpenRouter models and local OCR/VLM backends.
6. Add model/provider comparison inside the processing workbench.
7. Add export connectors for CSV, webhooks, S3, Google Drive, and claim systems.
8. Add tenant/project isolation with auth.
9. Add visual field evidence overlays on rendered pages.
10. Add evaluation datasets and regression scoring for extraction quality.
