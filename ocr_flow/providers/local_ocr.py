from __future__ import annotations

from pathlib import Path

from ocr_flow.config import Settings


class LocalTesseractOcr:
    name = "tesseract"

    def __init__(self, settings: Settings):
        self.settings = settings
        self._pytesseract = None

    @property
    def available(self) -> bool:
        try:
            import pytesseract  # type: ignore

            self._pytesseract = pytesseract
            return True
        except Exception:
            return False

    def image_to_text(self, image_path: str | Path) -> str:
        if self._pytesseract is None and not self.available:
            return ""
        from PIL import Image

        image = Image.open(image_path)
        return self._pytesseract.image_to_string(image, lang=self.settings.tesseract_lang).strip()

