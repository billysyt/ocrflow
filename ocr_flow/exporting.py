from __future__ import annotations

import csv
import io
import json
from typing import Any

from ocr_flow.schemas import Run, Template


def run_flattened_json(run: Run, template: Template) -> dict[str, Any]:
    result = run.result
    fields = result.fields if result else {}
    return {
        "run_id": run.id,
        "document_id": run.document_id,
        "template_id": run.template_id,
        "template_slug": template.slug,
        "status": run.status,
        "review_status": run.review_status,
        "document_type": result.document_type if result else None,
        "summary": result.summary if result else "",
        "warnings": result.warnings if result else [],
        "validation_errors": result.validation_errors if result else [],
        "trace": [event.model_dump() for event in run.trace],
        "fields": {
            field.name: fields.get(field.name).model_dump() if fields.get(field.name) else None
            for field in template.fields
        },
    }


def run_csv(run: Run, template: Template) -> str:
    result = run.result
    fields = result.fields if result else {}
    output = io.StringIO()
    columns = [
        "run_id",
        "template_slug",
        "status",
        "review_status",
        "document_type",
        "summary",
        "warnings",
        "validation_errors",
    ]
    for field in template.fields:
        columns.extend([field.name, f"{field.name}_confidence", f"{field.name}_evidence"])
    writer = csv.DictWriter(output, fieldnames=columns)
    writer.writeheader()
    row: dict[str, Any] = {
        "run_id": run.id,
        "template_slug": template.slug,
        "status": run.status,
        "review_status": run.review_status,
        "document_type": result.document_type if result else "",
        "summary": result.summary if result else "",
        "warnings": "; ".join(result.warnings) if result else "",
        "validation_errors": "; ".join(result.validation_errors) if result else "",
    }
    for field in template.fields:
        value = fields.get(field.name)
        row[field.name] = _csv_value(value.value) if value else ""
        row[f"{field.name}_confidence"] = value.confidence if value else ""
        row[f"{field.name}_evidence"] = value.evidence if value else ""
    writer.writerow(row)
    return output.getvalue()


def _csv_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    return str(value)
