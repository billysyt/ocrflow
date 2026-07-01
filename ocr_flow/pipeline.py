from __future__ import annotations

from pathlib import Path

from ocr_flow.config import Settings
from ocr_flow.pdf_tools import extract_embedded_text, get_pdf_page_count, render_pdf_pages
from ocr_flow.providers.local_ocr import LocalTesseractOcr
from ocr_flow.providers.openrouter import OpenRouterProvider
from ocr_flow.schemas import (
    Document,
    DocumentStatus,
    PageArtifact,
    Run,
    RunStatus,
    Template,
    TraceEvent,
)
from ocr_flow.storage import JsonStore
from ocr_flow.storage import now_iso
from ocr_flow.templating import classify_pages_from_result
from ocr_flow.templating import validate_and_normalize_result


class ExtractionPipeline:
    def __init__(self, settings: Settings, store: JsonStore):
        self.settings = settings
        self.store = store
        self.provider = OpenRouterProvider(settings)
        self.local_ocr = LocalTesseractOcr(settings)

    async def run(self, run: Run, document: Document, template: Template) -> Run:
        run.status = RunStatus.running
        document.status = DocumentStatus.processing
        self.store.save_run(run)
        self.store.save_document(document)

        diagnostics: list[str] = []
        trace: list[TraceEvent] = []
        try:
            source_path = Path(document.storage_path)
            trace.append(
                TraceEvent(
                    step="ingest",
                    message="Document loaded from storage.",
                    metadata={"filename": document.filename, "path": str(source_path)},
                    created_at=now_iso(),
                )
            )
            document.page_count = get_pdf_page_count(source_path)
            trace.append(
                TraceEvent(
                    step="inspect_pdf",
                    message="PDF page count detected.",
                    metadata={"page_count": document.page_count},
                    created_at=now_iso(),
                )
            )
            embedded_text = extract_embedded_text(source_path)
            rendered = render_pdf_pages(
                source_path,
                self.store.rendered_document_dir(document.id),
                dpi=self.settings.render_dpi,
            )
            trace.append(
                TraceEvent(
                    step="render_pages",
                    message="PDF pages rendered to images.",
                    metadata={"rendered_pages": len(rendered), "dpi": self.settings.render_dpi},
                    created_at=now_iso(),
                )
            )
            pages = self._build_page_artifacts(embedded_text, rendered, diagnostics)
            trace.append(
                TraceEvent(
                    step="ocr",
                    message="Page text artifacts prepared.",
                    metadata={
                        "embedded_text_pages": sum(1 for text in embedded_text if text),
                        "text_pages": sum(1 for page in pages if page.text),
                    },
                    created_at=now_iso(),
                )
            )
            provider_images = [
                str(path)
                for path in rendered[: template.flow.max_pages]
            ]
            if document.page_count and document.page_count > template.flow.max_pages:
                diagnostics.append(
                    f"Only the first {template.flow.max_pages} pages were sent to the model."
                )
                trace.append(
                    TraceEvent(
                        step="page_limit",
                        status="warning",
                        message="Document exceeded template max_pages.",
                        metadata={
                            "page_count": document.page_count,
                            "max_pages": template.flow.max_pages,
                        },
                        created_at=now_iso(),
                    )
                )
            trace.append(
                TraceEvent(
                    step="provider_extract",
                    message="Extraction provider invoked.",
                    metadata={
                        "provider": self.provider.name,
                        "model": template.model or self.settings.openrouter_model,
                        "image_pages": len(provider_images),
                    },
                    created_at=now_iso(),
                )
            )
            result = await self.provider.extract(template, pages, provider_images, diagnostics)
            result = validate_and_normalize_result(template, result)
            pages = classify_pages_from_result(pages, result)
            classified_pages = sum(1 for page in pages if page.item_count > 0)
            trace.append(
                TraceEvent(
                    step="classify_pages",
                    status="ok" if classified_pages else "warning",
                    message="Pages classified from extracted document items.",
                    metadata={"classified_pages": classified_pages},
                    created_at=now_iso(),
                )
            )
            trace.append(
                TraceEvent(
                    step="validate_result",
                    status="warning" if result.validation_errors else "ok",
                    message="Result normalized against template fields.",
                    metadata={"validation_errors": len(result.validation_errors)},
                    created_at=now_iso(),
                )
            )
            run.pages = pages
            run.result = result
            run.diagnostics = diagnostics
            run.trace = trace
            run.status = RunStatus.complete
            document.status = DocumentStatus.complete
        except Exception as exc:  # Keep workflow failures visible to the console/API.
            diagnostics.append(f"Pipeline failed: {exc}")
            trace.append(
                TraceEvent(
                    step="pipeline",
                    status="failed",
                    message=str(exc),
                    created_at=now_iso(),
                )
            )
            run.diagnostics = diagnostics
            run.trace = trace
            run.status = RunStatus.failed
            document.status = DocumentStatus.failed
        finally:
            self.store.save_run(run)
            self.store.save_document(document)
        return run

    def _build_page_artifacts(
        self,
        embedded_text: list[str],
        rendered: list[Path],
        diagnostics: list[str],
    ) -> list[PageArtifact]:
        pages: list[PageArtifact] = []
        tesseract_available = self.local_ocr.available
        if not tesseract_available:
            diagnostics.append("Local Tesseract OCR is not installed or pytesseract is unavailable.")

        max_pages = max(len(embedded_text), len(rendered))
        for index in range(max_pages):
            text = embedded_text[index].strip() if index < len(embedded_text) else ""
            source = "embedded-text" if text else "none"
            page_diagnostics: list[str] = []
            image_path = str(rendered[index]) if index < len(rendered) else None
            public_image_path = None
            if image_path:
                public_image_path = str(Path(image_path).relative_to(self.store.root))
            if not text and image_path and tesseract_available:
                text = self.local_ocr.image_to_text(image_path)
                source = "tesseract" if text else "none"
                if not text:
                    page_diagnostics.append("Tesseract returned no text.")
            elif not text and image_path:
                page_diagnostics.append("Page is image-only; waiting for vision extraction provider.")
            pages.append(
                PageArtifact(
                    page_number=index + 1,
                    image_path=public_image_path,
                    text=text,
                    source=source,
                    diagnostics=page_diagnostics,
                )
            )
        return pages
