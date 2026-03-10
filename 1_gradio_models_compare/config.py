from functools import lru_cache

from pydantic_settings import BaseSettings, SecretsSettingsSource


class Settings(BaseSettings):
    HF_TOKEN: str

    model_config = SecretsSettingsSource(env_file=".env", env_file_encoding="utf-8")


@lru_cache(maxsize=1)
def get_settings():
    return Settings()


settings = get_settings()
