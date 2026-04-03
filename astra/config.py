from pathlib import Path

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="ASTRA_", env_file=".env", extra="ignore")

    project_root: Path = Path(__file__).resolve().parent.parent
    data_dir: Path | None = None
    rag_index_dir: Path | None = None

    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "gemma:7b"
    ollama_fallback_model: str = "tinyllama"

    embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    retrieve_top_k: int = 5

    confidence_high_threshold: float = 0.75
    confidence_uncertain_threshold: float = 0.45

    whisper_model_size: str = "tiny"
    blip_model_name: str = "Salesforce/blip-image-captioning-base"

    @model_validator(mode="after")
    def _default_paths(self) -> "Settings":
        if self.data_dir is None:
            object.__setattr__(self, "data_dir", self.project_root / "data")
        if self.rag_index_dir is None:
            object.__setattr__(self, "rag_index_dir", self.project_root / "rag_index")
        return self


settings = Settings()
