from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    host: str = "127.0.0.1"
    port: int = 8100
    internal_api_key: str = ""
    max_file_size_mb: int = 25
    max_pages: int = 30
    pdf_render_dpi: int = 220
    ocr_engine: str = "rapidocr"
    ocr_lang: str = "en"
    ocr_use_gpu: bool = False
    allowed_origins: str = "http://localhost:4000"

    @property
    def max_file_size_bytes(self) -> int:
        return self.max_file_size_mb * 1024 * 1024

    @property
    def cors_origins(self) -> list[str]:
        return [o.strip() for o in self.allowed_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
