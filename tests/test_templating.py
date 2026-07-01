from ocr_flow.schemas import ExtractionResult, ExtractionValue, PageArtifact, Template, TemplateCreate
from ocr_flow.storage import now_iso
from ocr_flow.templating import (
    classify_pages_from_result,
    template_output_schema,
    validate_and_normalize_result,
)


def _template() -> Template:
    payload = TemplateCreate(
        name="Receipt",
        slug="receipt",
        fields=[
            {"name": "total", "label": "Total", "type": "currency", "required": True},
            {"name": "count", "label": "Count", "type": "integer", "required": False},
            {"name": "document_items", "label": "Document Items", "type": "array", "required": False},
            {"name": "currency_totals", "label": "Currency Totals", "type": "object", "required": False},
            {"name": "total_amount", "label": "Total Amount", "type": "currency", "required": False},
        ],
    )
    return Template(id="t1", created_at=now_iso(), updated_at=now_iso(), **payload.model_dump())


def test_template_output_schema_contains_fields():
    schema = template_output_schema(_template())

    assert schema["properties"]["fields"]["properties"]["total"]["properties"]["value"][
        "properties"
    ]["amount"]["type"] == ["number", "null"]
    assert "total" in schema["properties"]["fields"]["required"]


def test_validate_and_normalize_result_coerces_values_and_reports_required():
    template = _template()
    result = ExtractionResult(
        fields={
            "total": ExtractionValue(value="HK$42.50", confidence=0.91, evidence="total"),
            "count": ExtractionValue(value="2", confidence=0.8, evidence="items"),
            "extra": ExtractionValue(value="ignored"),
        }
    )

    normalized = validate_and_normalize_result(template, result)

    assert normalized.fields["total"].value["amount"] == 42.5
    assert normalized.fields["count"].value == 2
    assert "Provider returned unknown field extra." in normalized.validation_errors


def test_validate_and_normalize_result_computes_currency_totals_from_items():
    template = _template()
    result = ExtractionResult(
        fields={
            "document_items": ExtractionValue(
                value=[
                    {"merchant": "A", "amount": "10.50", "currency": "HKD"},
                    {"merchant": "B", "amount": 2, "currency": "HKD"},
                ],
                confidence=0.9,
                evidence="rows",
            ),
            "currency_totals": ExtractionValue(value=None),
            "total_amount": ExtractionValue(value=None),
        }
    )

    normalized = validate_and_normalize_result(template, result)

    assert normalized.fields["currency_totals"].value == {"HKD": 12.5}
    assert normalized.fields["total_amount"].value["amount"] == 12.5
    assert "document_items is missing evidence." not in normalized.validation_errors


def test_classify_pages_from_result_annotates_bundle_pages():
    result = ExtractionResult(
        fields={
            "document_items": ExtractionValue(
                value=[
                    {
                        "merchant": "Clinic A",
                        "document_type": "receipt",
                        "amount": "10.50",
                        "currency": "HKD",
                        "page_number": 1,
                    },
                    {
                        "merchant": "Taxi",
                        "document_type": "receipt",
                        "amount": 20,
                        "currency": "HKD",
                        "page_number": 2,
                    },
                    {
                        "merchant": "Taxi",
                        "document_type": "receipt",
                        "amount": 5,
                        "currency": "HKD",
                        "page_number": 2,
                    },
                ]
            )
        }
    )
    pages = classify_pages_from_result(
        [
            PageArtifact(page_number=1),
            PageArtifact(page_number=2),
            PageArtifact(page_number=3),
        ],
        result,
    )

    assert pages[0].merchant == "Clinic A"
    assert pages[0].amount == 10.5
    assert pages[0].item_count == 1
    assert pages[1].merchant == "Taxi"
    assert pages[1].amount == 25
    assert pages[1].item_count == 2
    assert pages[2].document_type is None
