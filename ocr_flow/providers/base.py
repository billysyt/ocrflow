from __future__ import annotations

from abc import ABC, abstractmethod

from ocr_flow.schemas import ExtractionResult, PageArtifact, Template


class ExtractionProvider(ABC):
    name: str

    @abstractmethod
    async def extract(
        self,
        template: Template,
        pages: list[PageArtifact],
        image_paths: list[str],
        diagnostics: list[str],
    ) -> ExtractionResult:
        """Return structured extraction results for a document."""

