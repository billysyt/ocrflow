from pathlib import Path

from fastapi.testclient import TestClient
from reportlab.pdfgen import canvas

from ocr_flow.config import get_settings
from ocr_flow.main import app


def _make_pdf(path: Path) -> None:
    pdf = canvas.Canvas(str(path))
    pdf.drawString(72, 720, "Receipt total HK$123.45")
    pdf.save()


def test_schema_and_deployed_extract_endpoint(tmp_path, monkeypatch):
    monkeypatch.setenv("OCR_FLOW_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("OPENROUTER_API_KEY", "")
    get_settings.cache_clear()
    with TestClient(app) as client:
        schema = client.get("/api/deploy/claim-receipt-bundle/schema")
        assert schema.status_code == 200
        assert schema.json()["endpoint"] == "/api/deploy/claim-receipt-bundle/extract"
        assert schema.json()["template"]["deploy_token_label"]

        token_response = client.post("/api/deploy/claim-receipt-bundle/token")
        assert token_response.status_code == 200
        deploy_token = token_response.json()["token"]
        assert deploy_token.startswith("of_live_")

        empty_rejected = client.post("/api/deploy/claim-receipt-bundle/extract")
        assert empty_rejected.status_code == 401
        empty_authorized = client.post(
            "/api/deploy/claim-receipt-bundle/extract",
            headers={"Authorization": f"Bearer {deploy_token}"},
        )
        assert empty_authorized.status_code == 400

        pdf_path = tmp_path / "receipt.pdf"
        _make_pdf(pdf_path)
        with pdf_path.open("rb") as handle:
            rejected = client.post(
                "/api/deploy/claim-receipt-bundle/extract",
                files={"file": ("receipt.pdf", handle, "application/pdf")},
            )
        assert rejected.status_code == 401

        with pdf_path.open("rb") as handle:
            response = client.post(
                "/api/deploy/claim-receipt-bundle/extract",
                files={"file": ("receipt.pdf", handle, "application/pdf")},
                headers={"Authorization": f"Bearer {deploy_token}"},
            )

        assert response.status_code == 200
        payload = response.json()
        assert payload["status"] == "complete"
        assert "run_id" in payload
        assert payload["result"]["fields"]["total_amount"]["value"] is None

        run_id = payload["run_id"]
        export = client.get(f"/api/runs/{run_id}/export.json")
        assert export.status_code == 200
        assert export.json()["template_slug"] == "claim-receipt-bundle"

        correction = client.patch(
            f"/api/runs/{run_id}/corrections",
            json={
                "fields": {
                    "expense_category": {
                        "value": "medical",
                        "confidence": 1,
                        "evidence": "human review",
                    }
                },
                "append_warning": "Corrected by reviewer.",
            },
        )
        assert correction.status_code == 200
        assert correction.json()["run"]["result"]["fields"]["expense_category"]["value"] == "medical"

        seeded_items = client.patch(
            f"/api/runs/{run_id}/corrections",
            json={
                "fields": {
                    "document_items": {
                        "value": [
                            {
                                "merchant": "Clinic A",
                                "document_type": "receipt",
                                "date": "2026-06-23",
                                "amount": 100,
                                "currency": "HKD",
                                "page_number": 1,
                                "short_evidence": "Receipt total HK$100.",
                            }
                        ],
                        "confidence": 0.8,
                        "evidence": "Seeded review rows.",
                    },
                    "currency_totals": {
                        "value": {},
                        "confidence": 0.8,
                        "evidence": "Will be recomputed.",
                    },
                    "total_amount": {
                        "value": None,
                        "confidence": 0.8,
                        "evidence": "Will be recomputed.",
                    },
                }
            },
        )
        assert seeded_items.status_code == 200

        item_correction = client.patch(
            f"/api/runs/{run_id}/document-items",
            json={
                "index": 0,
                "item": {
                    "merchant": "Clinic A",
                    "document_type": "receipt",
                    "date": "2026-06-23",
                    "amount": 125.5,
                    "currency": "HKD",
                    "page_number": 1,
                    "short_evidence": "Human checked receipt total HK$125.50.",
                },
                "append_warning": "Line item corrected by reviewer.",
            },
        )
        assert item_correction.status_code == 200
        corrected = item_correction.json()["run"]
        assert corrected["review_status"] == "needs_review"
        assert corrected["result"]["fields"]["currency_totals"]["value"] == {"HKD": 125.5}
        assert corrected["result"]["fields"]["total_amount"]["value"]["amount"] == 125.5
        assert corrected["pages"][0]["merchant"] == "Clinic A"
        assert corrected["pages"][0]["document_type"] == "receipt"
        assert corrected["pages"][0]["amount"] == 125.5

        review = client.patch(
            f"/api/runs/{run_id}/review",
            json={"status": "approved", "note": "Approved after sample review."},
        )
        assert review.status_code == 200
        assert review.json()["run"]["review_status"] == "approved"

        revalidate = client.post(f"/api/runs/{run_id}/revalidate")
        assert revalidate.status_code == 200
        assert revalidate.json()["run"]["result"]["fields"]["expense_category"]["value"] == "medical"

        csv_export = client.get(f"/api/runs/{run_id}/export.csv")
        assert csv_export.status_code == 200
        assert "review_status" in csv_export.text
        assert "expense_category" in csv_export.text


def test_batch_workflow_endpoint(tmp_path, monkeypatch):
    monkeypatch.setenv("OCR_FLOW_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("OPENROUTER_API_KEY", "")
    get_settings.cache_clear()
    with TestClient(app) as client:
        first_pdf = tmp_path / "first.pdf"
        second_pdf = tmp_path / "second.pdf"
        _make_pdf(first_pdf)
        _make_pdf(second_pdf)

        with first_pdf.open("rb") as first_handle, second_pdf.open("rb") as second_handle:
            response = client.post(
                "/api/batches",
                data={"template_id": client.get("/api/templates").json()[0]["id"]},
                files=[
                    ("files", ("first.pdf", first_handle, "application/pdf")),
                    ("files", ("second.pdf", second_handle, "application/pdf")),
                ],
            )

        assert response.status_code == 200
        batch_id = response.json()["batch"]["id"]

        batch = client.get(f"/api/batches/{batch_id}")
        assert batch.status_code == 200
        payload = batch.json()["batch"]
        assert payload["status"] == "complete"
        assert len(payload["items"]) == 2
        assert {item["status"] for item in payload["items"]} == {"complete"}

        token_response = client.post("/api/deploy/claim-receipt-bundle/token")
        deploy_token = token_response.json()["token"]
        empty_rejected = client.post("/api/deploy/claim-receipt-bundle/batch")
        assert empty_rejected.status_code == 401
        empty_authorized = client.post(
            "/api/deploy/claim-receipt-bundle/batch",
            headers={"Authorization": f"Bearer {deploy_token}"},
        )
        assert empty_authorized.status_code == 400
        with first_pdf.open("rb") as first_handle, second_pdf.open("rb") as second_handle:
            rejected = client.post(
                "/api/deploy/claim-receipt-bundle/batch",
                files=[
                    ("files", ("first.pdf", first_handle, "application/pdf")),
                    ("files", ("second.pdf", second_handle, "application/pdf")),
                ],
            )
        assert rejected.status_code == 401

        with first_pdf.open("rb") as first_handle, second_pdf.open("rb") as second_handle:
            deployed_batch = client.post(
                "/api/deploy/claim-receipt-bundle/batch",
                files=[
                    ("files", ("first.pdf", first_handle, "application/pdf")),
                    ("files", ("second.pdf", second_handle, "application/pdf")),
                ],
                headers={"Authorization": f"Bearer {deploy_token}"},
            )
        assert deployed_batch.status_code == 200
        assert len(deployed_batch.json()["runs"]) == 2
