"""Application configuration using Pydantic Settings."""

from pydantic import Field
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Runtime configuration for the Semantic AI Gateway."""

    # Server settings
    host: str = Field(default="0.0.0.0", alias="HOST")
    port: int = Field(default=8000, alias="PORT")

    # Redis Stack connection
    redis_url: str = Field(default="redis://localhost:6379", alias="REDIS_URL")
    redis_ttl_seconds: int = Field(default=86400, alias="REDIS_TTL_SECONDS")  # 1 day

    # Embedding settings
    embedding_model: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2",
        alias="EMBEDDING_MODEL"
    )
    embedding_dimension: int = Field(default=384, alias="EMBEDDING_DIMENSION")

    # Semantic similarity threshold (98% = 0.98)
    similarity_threshold: float = Field(default=0.98, alias="SIMILARITY_THRESHOLD")

    # Upstream LLM proxy settings
    upstream_base_url: str = Field(default="http://localhost:8080", alias="UPSTREAM_BASE_URL")
    upstream_api_key: str = Field(default="", alias="UPSTREAM_API_KEY")

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


settings = Settings()