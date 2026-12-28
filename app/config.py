from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    database_url: str
    gemini_api_key: str
    embedding_model: str = "gemini-embedding-001"
    embedding_dim: int = 768
    chat_model: str = "gemini-3.8-flash"
    rewrite_model: str = "gemini-3.5-flash-lite"

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


settings = Settings()