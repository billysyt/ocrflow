from __future__ import annotations

import getpass
from pathlib import Path


ENV_PATH = Path(".env")


def main() -> None:
    existing = read_env()
    print("ocr-flow local setup")
    print("Values are written to .env, which is ignored by git.")

    api_key = getpass.getpass("OpenRouter API key (leave blank to keep current): ").strip()
    default_model = existing.get("OPENROUTER_MODEL", "qwen/qwen3-vl-30b-a3b-instruct")
    model = input(f"OpenRouter model [{default_model}]: ").strip()
    data_dir = input(f"Data directory [{existing.get('OCR_FLOW_DATA_DIR', 'data')}]: ").strip()
    render_dpi = input(f"Render DPI [{existing.get('OCR_FLOW_RENDER_DPI', '180')}]: ").strip()

    values = {
        "OCR_FLOW_DATA_DIR": data_dir or existing.get("OCR_FLOW_DATA_DIR", "data"),
        "OCR_FLOW_RENDER_DPI": render_dpi or existing.get("OCR_FLOW_RENDER_DPI", "180"),
        "OPENROUTER_API_KEY": api_key or existing.get("OPENROUTER_API_KEY", ""),
        "OPENROUTER_MODEL": model or existing.get(
            "OPENROUTER_MODEL", "qwen/qwen3-vl-30b-a3b-instruct"
        ),
        "OPENROUTER_BASE_URL": existing.get(
            "OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"
        ),
        "OPENROUTER_APP_NAME": existing.get("OPENROUTER_APP_NAME", "ocr-flow"),
        "OPENROUTER_SITE_URL": existing.get("OPENROUTER_SITE_URL", "http://localhost:8000"),
        "TESSERACT_LANG": existing.get("TESSERACT_LANG", "eng"),
    }
    ENV_PATH.write_text("\n".join(f"{key}={value}" for key, value in values.items()) + "\n")
    print(".env updated.")


def read_env() -> dict[str, str]:
    if not ENV_PATH.exists():
        return {}
    values: dict[str, str] = {}
    for line in ENV_PATH.read_text().splitlines():
        if not line or line.strip().startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip()
    return values


if __name__ == "__main__":
    main()
