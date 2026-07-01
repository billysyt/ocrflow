from ocr_flow.main import seed_default_templates
from ocr_flow.storage import JsonStore
from ocr_flow.config import Settings


def test_seed_default_template(tmp_path):
    store = JsonStore(Settings(OCR_FLOW_DATA_DIR=tmp_path))
    seed_default_templates(store)

    templates = store.list_templates()
    assert len(templates) == 1
    assert templates[0].slug == "claim-receipt-bundle"
    field_names = {field.name for field in templates[0].fields}
    assert {"document_items", "currency_totals", "review_flags"}.issubset(field_names)
    assert templates[0].flow.mode == "claim_audit"
