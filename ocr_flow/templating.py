from __future__ import annotations

from typing import Any

from ocr_flow.schemas import ExtractionResult, ExtractionValue, FieldType, PageArtifact, Template


def field_json_schema(field_type: FieldType) -> dict[str, Any]:
    if field_type == FieldType.string:
        return {"type": ["string", "null"]}
    if field_type == FieldType.number:
        return {"type": ["number", "null"]}
    if field_type == FieldType.integer:
        return {"type": ["integer", "null"]}
    if field_type == FieldType.boolean:
        return {"type": ["boolean", "null"]}
    if field_type == FieldType.date:
        return {
            "type": ["string", "null"],
            "format": "date",
            "description": "ISO 8601 date when known.",
        }
    if field_type == FieldType.currency:
        return {
            "type": ["object", "null"],
            "properties": {
                "amount": {"type": ["number", "null"]},
                "currency": {"type": ["string", "null"]},
                "raw": {"type": ["string", "null"]},
            },
            "additionalProperties": False,
        }
    if field_type == FieldType.array:
        return {"type": ["array", "null"], "items": {}}
    if field_type == FieldType.object:
        return {"type": ["object", "null"], "additionalProperties": True}
    return {"type": ["string", "null"]}


def template_output_schema(template: Template) -> dict[str, Any]:
    properties: dict[str, Any] = {}
    required: list[str] = []
    for field in template.fields:
        schema = field_json_schema(field.type)
        schema["title"] = field.label
        if field.description:
            schema["description"] = field.description
        properties[field.name] = {
            "type": "object",
            "properties": {
                "value": schema,
                "confidence": {"type": ["number", "null"], "minimum": 0, "maximum": 1},
                "evidence": {"type": "string"},
            },
            "required": ["value", "confidence", "evidence"],
            "additionalProperties": False,
        }
        if field.required:
            required.append(field.name)
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": f"{template.name} extraction result",
        "type": "object",
        "properties": {
            "document_type": {"type": ["string", "null"]},
            "summary": {"type": "string"},
            "warnings": {"type": "array", "items": {"type": "string"}},
            "validation_errors": {"type": "array", "items": {"type": "string"}},
            "fields": {
                "type": "object",
                "properties": properties,
                "required": required,
                "additionalProperties": False,
            },
        },
        "required": ["fields", "warnings", "validation_errors"],
        "additionalProperties": False,
    }


def normalize_value(value: Any, field_type: FieldType) -> Any:
    if value is None:
        return None
    if field_type == FieldType.string or field_type == FieldType.date:
        return str(value)
    if field_type == FieldType.number:
        try:
            return float(value)
        except (TypeError, ValueError):
            return value
    if field_type == FieldType.integer:
        try:
            return int(value)
        except (TypeError, ValueError):
            return value
    if field_type == FieldType.boolean:
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            lowered = value.strip().lower()
            if lowered in {"true", "yes", "y", "1"}:
                return True
            if lowered in {"false", "no", "n", "0"}:
                return False
        return value
    if field_type == FieldType.array:
        return value if isinstance(value, list) else [value]
    if field_type == FieldType.object:
        return value if isinstance(value, dict) else {"raw": value}
    if field_type == FieldType.currency:
        if isinstance(value, dict):
            return {
                "amount": _coerce_float(value.get("amount")),
                "currency": value.get("currency"),
                "raw": value.get("raw") or value.get("value"),
            }
        return {"amount": _coerce_float(value), "currency": None, "raw": str(value)}
    return value


def validate_and_normalize_result(template: Template, result: ExtractionResult) -> ExtractionResult:
    enrich_result_from_items(result)
    errors = list(result.validation_errors)
    normalized: dict[str, ExtractionValue] = {}
    for field in template.fields:
        extracted = result.fields.get(field.name, ExtractionValue())
        value = normalize_value(extracted.value, field.type)
        confidence = extracted.confidence
        if field.required and _empty(value):
            errors.append(f"{field.name} is required but was not extracted.")
        if (
            template.flow.reject_low_confidence
            and confidence is not None
            and confidence < template.flow.confidence_threshold
        ):
            errors.append(
                f"{field.name} confidence {confidence:.2f} is below "
                f"{template.flow.confidence_threshold:.2f}."
            )
        if (
            template.flow.require_evidence
            and value is not None
            and not extracted.evidence
            and not _has_nested_evidence(value)
            and field.name != "review_flags"
        ):
            errors.append(f"{field.name} is missing evidence.")
        normalized[field.name] = ExtractionValue(
            value=value,
            confidence=confidence,
            evidence=extracted.evidence,
        )

    unknown = sorted(set(result.fields) - {field.name for field in template.fields})
    for field_name in unknown:
        errors.append(f"Provider returned unknown field {field_name}.")

    result.fields = normalized
    result.validation_errors = errors
    return result


def enrich_result_from_items(result: ExtractionResult) -> None:
    items_field = result.fields.get("document_items")
    if not items_field or not isinstance(items_field.value, list):
        return
    totals: dict[str, float] = {}
    for item in items_field.value:
        if not isinstance(item, dict):
            continue
        currency = str(item.get("currency") or "").strip().upper()
        amount = _coerce_float(item.get("amount"))
        if not currency or amount is None:
            continue
        totals[currency] = round(totals.get(currency, 0) + amount, 2)
    if totals and "currency_totals" in result.fields:
        result.fields["currency_totals"] = ExtractionValue(
            value=totals,
            confidence=0.99,
            evidence="Computed by ocr-flow from extracted document_items.",
        )
    if len(totals) == 1 and "total_amount" in result.fields:
        currency, amount = next(iter(totals.items()))
        result.fields["total_amount"] = ExtractionValue(
            value={"amount": amount, "currency": currency, "raw": f"{currency} {amount:.2f}"},
            confidence=0.99,
            evidence="Computed by ocr-flow from extracted document_items.",
        )


def classify_pages_from_result(pages: list[PageArtifact], result: ExtractionResult) -> list[PageArtifact]:
    items_field = result.fields.get("document_items")
    if not items_field or not isinstance(items_field.value, list):
        return pages
    items_by_page: dict[int, list[dict[str, Any]]] = {}
    for item in items_field.value:
        if not isinstance(item, dict):
            continue
        page_number = _coerce_int(item.get("page_number"))
        if page_number is None:
            continue
        items_by_page.setdefault(page_number, []).append(item)

    for page in pages:
        items = items_by_page.get(page.page_number, [])
        if not items:
            page.item_count = 0
            page.classification_confidence = None
            continue
        page.item_count = len(items)
        page.document_type = _most_common_text(item.get("document_type") for item in items)
        page.merchant = _most_common_text(item.get("merchant") for item in items)
        page.currency = _most_common_text(item.get("currency") for item in items)
        amounts = [_coerce_float(item.get("amount")) for item in items]
        page.amount = round(sum(amount for amount in amounts if amount is not None), 2)
        page.classification_confidence = 0.95 if len(items) == 1 else 0.85
    return pages


def _empty(value: Any) -> bool:
    return value is None or value == "" or value == [] or value == {}


def _has_nested_evidence(value: Any) -> bool:
    if isinstance(value, dict):
        return bool(value.get("evidence") or value.get("short_evidence"))
    if isinstance(value, list):
        return any(_has_nested_evidence(item) for item in value)
    return False


def _coerce_float(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        cleaned = "".join(ch for ch in value if ch.isdigit() or ch in ".-")
        if not cleaned:
            return None
        try:
            return float(cleaned)
        except ValueError:
            return None
    return None


def _coerce_int(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    if isinstance(value, str):
        cleaned = "".join(ch for ch in value if ch.isdigit())
        if not cleaned:
            return None
        try:
            return int(cleaned)
        except ValueError:
            return None
    return None


def _most_common_text(values) -> str | None:
    counts: dict[str, int] = {}
    for value in values:
        text = str(value or "").strip()
        if not text:
            continue
        counts[text] = counts.get(text, 0) + 1
    if not counts:
        return None
    return sorted(counts.items(), key=lambda item: (-item[1], item[0]))[0][0]
