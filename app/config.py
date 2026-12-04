from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    ollama_model: str = "qwen2.5:7b-instruct"
    ollama_url: str = "http://localhost:11434"
    db_path: str = "careerpilot.db"

    class Config:
        env_file = ".env"


settings = Settings()
