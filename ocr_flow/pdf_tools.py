from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pdfplumber


def _binary(name: str) -> str | None:
    bundled = Path.home() / ".cache/codex-runtimes/codex-primary-runtime/dependencies/bin" / name
    if bundled.exists():
        return str(bundled)
    return shutil.which(name)


def get_pdf_page_count(path: Path) -> int:
    with pdfplumber.open(path) as pdf:
        return len(pdf.pages)


def extract_embedded_text(path: Path) -> list[str]:
    with pdfplumber.open(path) as pdf:
        return [(page.extract_text() or "").strip() for page in pdf.pages]


def render_pdf_pages(path: Path, output_dir: Path, dpi: int) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    pdftoppm = _binary("pdftoppm")
    if not pdftoppm:
        raise RuntimeError("pdftoppm was not found. Install Poppler or use the bundled runtime.")
    prefix = output_dir / "page"
    command = [pdftoppm, "-png", "-r", str(dpi), str(path), str(prefix)]
    subprocess.run(command, check=True, capture_output=True)
    return sorted(output_dir.glob("page-*.png"), key=_page_sort_key)


def _page_sort_key(path: Path) -> int:
    stem = path.stem
    suffix = stem.rsplit("-", 1)[-1]
    return int(suffix) if suffix.isdigit() else 0


def detect_tesseract() -> bool:
    return bool(shutil.which("tesseract"))


def file_size_mb(path: Path) -> float:
    return os.path.getsize(path) / (1024 * 1024)

