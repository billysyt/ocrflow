from __future__ import annotations

import json
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import TypeVar
from uuid import uuid4

from pydantic import BaseModel

from ocr_flow.config import Settings
from ocr_flow.schemas import Batch, Document, Run, Template

T = TypeVar("T", bound=BaseModel)


def now_iso() -> str:
    return datetime.now(UTC).isoformat()


class JsonStore:
    def __init__(self, settings: Settings):
        self.root = settings.data_dir
        self.uploads_dir = self.root / "uploads"
        self.rendered_dir = self.root / "rendered"
        self.templates_dir = self.root / "templates"
        self.documents_dir = self.root / "documents"
        self.runs_dir = self.root / "runs"
        self.batches_dir = self.root / "batches"
        for directory in (
            self.root,
            self.uploads_dir,
            self.rendered_dir,
            self.templates_dir,
            self.documents_dir,
            self.runs_dir,
            self.batches_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)

    def _read(self, path: Path, model: type[T]) -> T:
        data = json.loads(path.read_text(encoding="utf-8"))
        return model.model_validate(data)

    def _write(self, path: Path, model: BaseModel) -> None:
        path.write_text(model.model_dump_json(indent=2), encoding="utf-8")

    def create_template(self, template: Template) -> Template:
        if self.get_template_by_slug(template.slug):
            raise ValueError(f"Template slug already exists: {template.slug}")
        self._write(self.templates_dir / f"{template.id}.json", template)
        return template

    def upsert_template_by_slug(self, template: Template) -> Template:
        existing = self.get_template_by_slug(template.slug)
        if existing:
            template.id = existing.id
            template.created_at = existing.created_at
        self._write(self.templates_dir / f"{template.id}.json", template)
        return template

    def save_template(self, template: Template) -> Template:
        template.updated_at = now_iso()
        self._write(self.templates_dir / f"{template.id}.json", template)
        return template

    def delete_template(self, template_id: str) -> bool:
        path = self.templates_dir / f"{template_id}.json"
        if not path.exists():
            return False
        path.unlink()
        return True

    def list_templates(self) -> list[Template]:
        return sorted(
            [self._read(path, Template) for path in self.templates_dir.glob("*.json")],
            key=lambda item: item.created_at,
            reverse=True,
        )

    def get_template(self, template_id: str) -> Template | None:
        path = self.templates_dir / f"{template_id}.json"
        return self._read(path, Template) if path.exists() else None

    def get_template_by_slug(self, slug: str) -> Template | None:
        for template in self.list_templates():
            if template.slug == slug:
                return template
        return None

    def save_upload(self, filename: str, content_type: str, source_path: Path) -> Document:
        document_id = uuid4().hex
        extension = Path(filename).suffix or ".pdf"
        storage_path = self.uploads_dir / f"{document_id}{extension}"
        shutil.copyfile(source_path, storage_path)
        timestamp = now_iso()
        document = Document(
            id=document_id,
            filename=filename,
            content_type=content_type or "application/octet-stream",
            storage_path=str(storage_path),
            created_at=timestamp,
            updated_at=timestamp,
        )
        self.save_document(document)
        return document

    def save_uploaded_bytes(self, filename: str, content_type: str, data: bytes) -> Document:
        temp_path = self.uploads_dir / f"{uuid4().hex}.upload"
        temp_path.write_bytes(data)
        try:
            return self.save_upload(filename, content_type, temp_path)
        finally:
            temp_path.unlink(missing_ok=True)

    def save_document(self, document: Document) -> Document:
        document.updated_at = now_iso()
        self._write(self.documents_dir / f"{document.id}.json", document)
        return document

    def list_documents(self) -> list[Document]:
        return sorted(
            [self._read(path, Document) for path in self.documents_dir.glob("*.json")],
            key=lambda item: item.created_at,
            reverse=True,
        )

    def get_document(self, document_id: str) -> Document | None:
        path = self.documents_dir / f"{document_id}.json"
        return self._read(path, Document) if path.exists() else None

    def create_run(self, document_id: str, template_id: str) -> Run:
        timestamp = now_iso()
        run = Run(
            id=uuid4().hex,
            document_id=document_id,
            template_id=template_id,
            created_at=timestamp,
            updated_at=timestamp,
        )
        self.save_run(run)
        return run

    def save_run(self, run: Run) -> Run:
        run.updated_at = now_iso()
        self._write(self.runs_dir / f"{run.id}.json", run)
        return run

    def list_runs(self) -> list[Run]:
        return sorted(
            [self._read(path, Run) for path in self.runs_dir.glob("*.json")],
            key=lambda item: item.created_at,
            reverse=True,
        )

    def get_run(self, run_id: str) -> Run | None:
        path = self.runs_dir / f"{run_id}.json"
        return self._read(path, Run) if path.exists() else None

    def create_batch(self, template_id: str) -> Batch:
        timestamp = now_iso()
        batch = Batch(id=uuid4().hex, template_id=template_id, created_at=timestamp, updated_at=timestamp)
        self.save_batch(batch)
        return batch

    def save_batch(self, batch: Batch) -> Batch:
        batch.updated_at = now_iso()
        self._write(self.batches_dir / f"{batch.id}.json", batch)
        return batch

    def list_batches(self) -> list[Batch]:
        return sorted(
            [self._read(path, Batch) for path in self.batches_dir.glob("*.json")],
            key=lambda item: item.created_at,
            reverse=True,
        )

    def get_batch(self, batch_id: str) -> Batch | None:
        path = self.batches_dir / f"{batch_id}.json"
        return self._read(path, Batch) if path.exists() else None

    def run_result_path(self, run_id: str) -> Path:
        return self.runs_dir / f"{run_id}.json"

    def rendered_document_dir(self, document_id: str) -> Path:
        path = self.rendered_dir / document_id
        path.mkdir(parents=True, exist_ok=True)
        return path

    def dump_seed_state(self) -> dict[str, object]:
        return {
            "templates": [json.loads(item.model_dump_json()) for item in self.list_templates()],
            "documents": [json.loads(item.model_dump_json()) for item in self.list_documents()],
            "runs": [json.loads(item.model_dump_json()) for item in self.list_runs()],
            "batches": [json.loads(item.model_dump_json()) for item in self.list_batches()],
        }
