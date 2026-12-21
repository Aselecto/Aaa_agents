# Все конфигурации (модели, лимиты, пути)
from pydantic import Field, AliasChoices
from pydantic_settings import BaseSettings, SettingsConfigDict
import logging

class Settings(BaseSettings):
    GEMINI_API_KEY: str = Field(
        default="mock_key", 
        validation_alias=AliasChoices("GEMINI_API_KEY", "GOOGLE_API_KEY")
    )
    GEMINI_BASE_URL: str = ""
    GEMINI_MODEL: str = "gemini-3.5-flash-lite"
    MAX_QA_LOOPS: int = 2
    MAX_OUTPUT_TOKENS: int = 8192
    OUTPUT_DIR: str = "outputs"

    # Доступ к API (BUG-01). Ключи через запятую: каждый ключ = отдельный пользователь.
    API_KEYS: str = ""
    AUTH_DISABLED: bool = False  # только для локальной разработки!

    # Нагрузка и хранение статусов (BUG-08, BUG-09)
    MAX_ACTIVE_JOBS_PER_USER: int = 2
    MAX_ACTIVE_JOBS_TOTAL: int = 10
    START_RATE_LIMIT_PER_MINUTE: int = 10
    JOB_TIMEOUT_SECONDS: int = 600
    STATUS_TTL_SECONDS: int = 86400  # через сутки статус, чекпоинт и файлы проекта удаляются

    # Полная конфигурация с защитой от пустых строк
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        env_ignore_empty=True  # Игнорирует пустые переменные типа KEY=, переходя к алиасам или дефолтам
    )

settings = Settings()



def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)
