from typing import Optional
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    database_url: str
    anthropic_api_key: str
    groq_api_key: Optional[str] = None
    embedding_model: str = "all-MiniLM-L6-v2"
    chunk_size: int = 200
    chunk_overlap: int = 30
    top_k: int = 5

    class Config:
        env_file = ".env"
        extra = "ignore"


settings = Settings()
