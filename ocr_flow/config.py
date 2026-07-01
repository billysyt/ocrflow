from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    data_dir: Path = Field(default=Path("data"), alias="OCR_FLOW_DATA_DIR")
    render_dpi: int = Field(default=180, alias="OCR_FLOW_RENDER_DPI")

    openrouter_api_key: str | None = Field(default=None, alias="OPENROUTER_API_KEY")
    openrouter_model: str = Field(default="qwen/qwen3-vl-30b-a3b-instruct", alias="OPENROUTER_MODEL")
    openrouter_base_url: str = Field(
        default="https://openrouter.ai/api/v1", alias="OPENROUTER_BASE_URL"
    )
    openrouter_app_name: str = Field(default="ocr-flow", alias="OPENROUTER_APP_NAME")
    openrouter_site_url: str = Field(default="http://localhost:8000", alias="OPENROUTER_SITE_URL")

    tesseract_lang: str = Field(default="eng", alias="TESSERACT_LANG")


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    return settings
