from ocr_flow.providers.openrouter import normalize_provider_json
from ocr_flow.schemas import Template, TemplateCreate
from ocr_flow.storage import now_iso


def test_normalize_provider_json_maps_field_values():
    payload = TemplateCreate(
        name="Receipt",
        slug="receipt",
        fields=[
            {"name": "total", "label": "Total", "type": "currency", "required": True},
            {"name": "merchant", "label": "Merchant", "type": "string", "required": True},
        ],
    )
    template = Template(id="t1", created_at=now_iso(), updated_at=now_iso(), **payload.model_dump())

    result = normalize_provider_json(
        template,
        '{"document_type":"receipt","summary":"ok","warnings":[],"fields":{"total":{"value":"10.50","confidence":0.9,"evidence":"total line"},"merchant":"Cafe"}}',
    )

    assert result.document_type == "receipt"
    assert result.fields["total"].value == "10.50"
    assert result.fields["merchant"].value == "Cafe"

