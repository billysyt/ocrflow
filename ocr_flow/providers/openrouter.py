from __future__ import annotations

import base64
from io import BytesIO
import json
from pathlib import Path
from typing import Any

import httpx
from PIL import Image

from ocr_flow.config import Settings
from ocr_flow.schemas import ExtractionResult, ExtractionValue, PageArtifact, Template


class OpenRouterProvider:
    name = "openrouter"

    def __init__(self, settings: Settings):
        self.settings = settings

    @property
    def configured(self) -> bool:
        return bool(self.settings.openrouter_api_key)

    async def extract(
        self,
        template: Template,
        pages: list[PageArtifact],
        image_paths: list[str],
        diagnostics: list[str],
    ) -> ExtractionResult:
        if not self.configured:
            diagnostics.append("OPENROUTER_API_KEY is not configured; skipped vision extraction.")
            return heuristic_result(template, pages, diagnostics)

        model = template.model or self.settings.openrouter_model
        messages = self._build_messages(template, pages, image_paths)
        headers = {
            "Authorization": f"Bearer {self.settings.openrouter_api_key}",
            "HTTP-Referer": self.settings.openrouter_site_url,
            "X-Title": self.settings.openrouter_app_name,
        }
        payload = {
            "model": model,
            "messages": messages,
            "temperature": 0,
            "max_tokens": 2400,
            "response_format": {"type": "json_object"},
        }

        try:
            async with httpx.AsyncClient(timeout=120) as client:
                response = await client.post(
                    f"{self.settings.openrouter_base_url.rstrip('/')}/chat/completions",
                    headers=headers,
                    json=payload,
                )
                if response.status_code in {400, 422}:
                    payload.pop("response_format", None)
                    response = await client.post(
                        f"{self.settings.openrouter_base_url.rstrip('/')}/chat/completions",
                        headers=headers,
                        json=payload,
                    )
                response.raise_for_status()
        except httpx.HTTPError as exc:
            diagnostics.append(f"OpenRouter request failed: {exc}")
            return heuristic_result(template, pages, diagnostics)

        content = response.json()["choices"][0]["message"]["content"]
        return normalize_provider_json(template, content)

    def _build_messages(
        self, template: Template, pages: list[PageArtifact], image_paths: list[str]
    ) -> list[dict[str, Any]]:
        schema = {
            field.name: {
                "label": field.label,
                "type": field.type.value,
                "required": field.required,
                "description": field.description,
                "instruction": field.instruction,
            }
            for field in template.fields
        }
        page_text = "\n\n".join(
            f"PAGE {page.page_number} OCR/TEXT ({page.source}):\n{page.text or '[no text]'}"
            for page in pages
        )
        system = (
            "You are ocr-flow, an extraction engine for untrusted scanned documents. "
            "Return strict JSON only. Do not invent values. Use null for unknown values. "
            "Each field must include value, confidence from 0 to 1, and short evidence. "
            "Evidence must cite only visible text and page numbers from the supplied images; "
            "the first image is page 1. Never refer to pages outside the supplied range. "
            "Do not combine currencies unless an exchange rate is explicitly visible. "
            "For bundles with multiple receipts or invoices, prefer arrays of visible merchants, dates, "
            "and amounts over a speculative single answer. If arithmetic is uncertain, lower confidence "
            "and explain the uncertainty in warnings. Keep evidence concise, under 35 words per field."
        )
        user_content: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": (
                    f"Template: {template.name}\n"
                    f"Template description: {template.description}\n"
                    f"Category hint: {template.category_hint}\n"
                    f"Flow mode: {template.flow.mode.value}\n"
                    f"Flow settings: {template.flow.model_dump_json()}\n"
                    f"Fields JSON: {json.dumps(schema, ensure_ascii=False)}\n\n"
                    f"Global instruction: {template.flow.global_instruction}\n\n"
                    "Return JSON in this shape: "
                    '{"document_type": string|null, "summary": string, "warnings": string[], '
                    '"validation_errors": string[], '
                    '"fields": {"field_name": {"value": any, "confidence": number|null, '
                    '"evidence": string}}}\n\n'
                    "Important extraction policy:\n"
                    "- Use the visible page order as page 1, page 2, etc.\n"
                    "- Do not mention page numbers greater than the number of supplied images.\n"
                    "- Do not convert currencies unless the document itself shows the conversion rate.\n"
                    "- If the template asks for a total and currencies differ, return an object or string "
                    "that preserves currency separation instead of a fake combined total.\n"
                    "- Category should describe the bundle as a whole; use 'mixed' when multiple categories appear.\n\n"
                    "Keep every evidence string short. Do not include full calculations in evidence; place concise "
                    "uncertainty in warnings.\n\n"
                    f"Available OCR text:\n{page_text[:24000]}"
                ),
            }
        ]
        for image_path in image_paths[:8]:
            encoded = encode_image_for_vision(Path(image_path))
            user_content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{encoded}"},
                }
            )
        return [{"role": "system", "content": system}, {"role": "user", "content": user_content}]


def encode_image_for_vision(path: Path, max_edge: int = 1400, quality: int = 82) -> str:
    image = Image.open(path).convert("RGB")
    image.thumbnail((max_edge, max_edge))
    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=quality, optimize=True)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def normalize_provider_json(template: Template, content: str) -> ExtractionResult:
    try:
        data = json.loads(content)
    except json.JSONDecodeError:
        start = content.find("{")
        end = content.rfind("}")
        if start == -1 or end == -1:
            return ExtractionResult(
                warnings=["Provider returned non-JSON output."],
                raw_provider_output=content,
            )
        try:
            data = json.loads(content[start : end + 1])
        except json.JSONDecodeError as exc:
            return ExtractionResult(
                fields={
                    field.name: ExtractionValue(
                        value=None,
                        confidence=0,
                        evidence="Provider JSON was malformed; inspect raw output.",
                    )
                    for field in template.fields
                },
                summary="Provider returned malformed JSON.",
                warnings=[f"Provider JSON parse failed: {exc}"],
                validation_errors=["Provider output could not be parsed as strict JSON."],
                raw_provider_output=content,
            )

    fields: dict[str, ExtractionValue] = {}
    raw_fields = data.get("fields", {})
    for field in template.fields:
        raw_value = raw_fields.get(field.name, {})
        if isinstance(raw_value, dict):
            fields[field.name] = ExtractionValue(
                value=raw_value.get("value"),
                confidence=raw_value.get("confidence"),
                evidence=raw_value.get("evidence", ""),
            )
        else:
            fields[field.name] = ExtractionValue(value=raw_value)
    return ExtractionResult(
        fields=fields,
        document_type=data.get("document_type"),
        summary=data.get("summary", ""),
        warnings=data.get("warnings", []),
        validation_errors=data.get("validation_errors", []),
        raw_provider_output=content,
    )


def heuristic_result(
    template: Template, pages: list[PageArtifact], diagnostics: list[str]
) -> ExtractionResult:
    text = "\n".join(page.text for page in pages if page.text).strip()
    warnings = list(diagnostics)
    if not text:
        warnings.append(
            "No embedded text was found. Configure OpenRouter or install Tesseract for scanned PDFs."
        )
    fields = {
        field.name: ExtractionValue(
            value=None,
            confidence=0,
            evidence="No model provider was available." if not text else text[:240],
        )
        for field in template.fields
    }
    return ExtractionResult(
        fields=fields,
        document_type=None,
        summary="Extraction provider was not configured; returned an empty structured result.",
        warnings=warnings,
        validation_errors=[],
    )
