from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

# .env lives in the project root: backend/app/core/config.py -> up three folders.
ENV_FILE = Path(__file__).resolve().parents[3] / ".env"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=ENV_FILE, env_file_encoding="utf-8", extra="ignore"
    )

    app_env: str = "development"
    github_token: str = ""

    openai_api_key: str = ""
    embedding_model: str = "text-embedding-3-small"
    embedding_dim: int = 1536

    pinecone_api_key: str = ""
    pinecone_index_name: str = "gitrag"
    pinecone_cloud: str = "aws"
    pinecone_region: str = "us-east-1"


settings = Settings()
