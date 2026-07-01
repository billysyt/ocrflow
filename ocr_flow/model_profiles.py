from __future__ import annotations

from pydantic import BaseModel


class ModelProfile(BaseModel):
    id: str
    label: str
    provider: str
    supports_images: bool = True
    note: str = ""


RECOMMENDED_MODELS = [
    ModelProfile(
        id="qwen/qwen3-vl-30b-a3b-instruct",
        label="Qwen3 VL 30B A3B Instruct",
        provider="openrouter",
        note="Balanced default for scanned document extraction.",
    ),
    ModelProfile(
        id="qwen/qwen3-vl-32b-instruct",
        label="Qwen3 VL 32B Instruct",
        provider="openrouter",
        note="Strong visual extraction model.",
    ),
    ModelProfile(
        id="qwen/qwen3.6-27b",
        label="Qwen3.6 27B",
        provider="openrouter",
        note="User-requested Qwen3.6 option; verify image support for your route.",
    ),
    ModelProfile(
        id="qwen/qwen3.6-flash",
        label="Qwen3.6 Flash",
        provider="openrouter",
        note="Lower-latency option for lighter batches.",
    ),
    ModelProfile(
        id="local/olmocr",
        label="olmOCR Local",
        provider="local",
        supports_images=True,
        note="Placeholder profile for a future local olmOCR worker.",
    ),
]

