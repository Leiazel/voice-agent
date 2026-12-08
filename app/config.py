from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Configuración de la aplicación cargada desde variables de entorno."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Entorno, servidor y zona horaria
    app_env: str = Field(default="development", alias="APP_ENV")
    app_host: str = Field(default="0.0.0.0", alias="APP_HOST")
    app_port: int = Field(default=8000, alias="APP_PORT")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")
    timezone: str = Field(default="America/Argentina/Buenos_Aires", alias="APP_TIMEZONE")

    # Privacidad de endpoints de demostración
    expose_reservas_api: bool = Field(default=True, alias="EXPOSE_RESERVAS_API")
    mask_reservas_pii: bool = Field(default=True, alias="MASK_RESERVAS_PII")

    # Persistencia
    database_path: Path = Field(default=Path("data/reservas.db"), alias="DATABASE_PATH")
    menu_file_path: Path = Field(default=Path("data/menu.json"), alias="MENU_FILE_PATH")

    # Proveedores LLM
    llm_provider: str = Field(default="gemini", alias="LLM_PROVIDER")
    gemini_api_key: str = Field(default="", alias="GEMINI_API_KEY")
    gemini_model: str = Field(default="gemini-3.5-flash-lite", alias="GEMINI_MODEL")
    ollama_base_url: str = Field(default="http://localhost:11434", alias="OLLAMA_BASE_URL")
    ollama_model: str = Field(default="qwen2.5:7b", alias="OLLAMA_MODEL")
    openai_base_url: str = Field(default="https://api.groq.com/openai/v1", alias="OPENAI_BASE_URL")
    openai_api_key: str = Field(default="", alias="OPENAI_API_KEY")
    openai_model: str = Field(default="openai/gpt-oss-20b", alias="OPENAI_MODEL")
    openai_fallback_models: str = Field(default="", alias="OPENAI_FALLBACK_MODELS")

    # Liquid AI (Modelos de decisión d1, d1.1, d1-ultra)
    liquid_api_key: str = Field(default="", alias="LIQUID_API_KEY")
    liquid_base_url: str = Field(default="https://api.liquid.ai", alias="LIQUID_BASE_URL")
    liquid_model: str = Field(default="d1.1", alias="LIQUID_MODEL")

    # Pipeline de voz
    vad_provider: str = Field(default="silero", alias="VAD_PROVIDER")
    stt_provider: str = Field(default="hybrid", alias="STT_PROVIDER")
    stt_model: str = Field(default="base", alias="STT_MODEL")
    groq_api_key: str = Field(default="", alias="GROQ_API_KEY")
    stt_groq_base_url: str = Field(default="https://api.groq.com/openai/v1", alias="STT_GROQ_BASE_URL")
    stt_groq_model: str = Field(default="whisper-large-v3-turbo", alias="STT_GROQ_MODEL")
    tts_provider: str = Field(default="hybrid", alias="TTS_PROVIDER")
    tts_voice_edge: str = Field(default="es-AR-ElenaNeural", alias="TTS_VOICE_EDGE")
    tts_model: str = Field(default="es_AR-daniela-high", alias="TTS_MODEL")


settings = Settings()


def get_app_tz() -> ZoneInfo | timezone:
    """Obtiene el objeto tzinfo configurado (con fallback seguro a UTC-3 si falta tzdata)."""
    try:
        return ZoneInfo(settings.timezone)
    except (ZoneInfoNotFoundError, KeyError, ValueError):
        return timezone(timedelta(hours=-3))


def get_now() -> datetime:
    """Retorna la fecha y hora actual con conciencia de zona horaria del restaurante."""
    return datetime.now(get_app_tz())


def get_local_naive_now() -> datetime:
    """Retorna la hora local del restaurante sin tzinfo para comparaciones con horarios de turno."""
    return get_now().replace(tzinfo=None)
