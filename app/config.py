from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field
from pathlib import Path

class AppConfig(BaseSettings):
    # reading from .env file
    model_config = SettingsConfigDict(env_file=".env", 
                                    env_file_encoding="utf-8",
                                    extra="ignore")
    db_url: str=Field(...,validation_alias="DATABASE_URL")
    artifact_dir: Path=Field(...,validation_alias="ARTIFACT_DIR")
    secret_key: str = Field(...,validation_alias="SECRET_KEY")

settings = AppConfig(_env_file=".env.example")
settings.artifact_dir.mkdir(parents=True, exist_ok=True)