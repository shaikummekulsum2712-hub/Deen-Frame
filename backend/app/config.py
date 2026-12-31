# WHAT: Reads all settings (database url, app mode, allowed frontend origins) in one place.
# WHY:  Secrets and machine-specific values must not be hard-coded in source files.
#       Every other file imports `settings` from here instead of reading env vars itself.
# HOW:  A pydantic-settings class. Each attribute is a setting with a default.
#       pydantic-settings fills it from an environment variable with the same name
#       (DATABASE_URL, APP_ENV, ...) or from the .env file, and falls back to the default.

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # reads backend/.env if it exists; ignores variables we don't use yet
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_env: str = "development"
    database_url: str = "postgresql+psycopg://deenframe:deenframe@localhost:5432/deenframe"
    # the React dev server (Vite) runs here, so the browser is allowed to call our API
    cors_origins: list[str] = ["http://localhost:5173"]
    openrouter_api_key: str = ""
    openrouter_model: str = "openrouter/free"
    # a stronger model just for planning and writing the script (analysis and research stay on the
    # cheaper one above). Empty = use openrouter_model for everything. Pin a named model: the
    # "openrouter/free" router can switch models between runs.
    openrouter_script_model: str = ""
    # voice (edge-tts is free and online) and the font used for captions and verse cards
    tts_voice: str = "en-US-AndrewNeural"
    tts_rate: str = "+0%"
    font_path: str = ""  # empty = look for Arial / Segoe UI / DejaVu; set it if the video shows boxes instead of letters
    # safety: only free OpenRouter models (":free") are allowed unless this is true
    allow_paid_models: bool = False
    # Groq remains available with --llm groq.
    groq_api_key: str = ""
    groq_model: str = "llama-3.3-70b-versatile"
    # smaller Groq model with its own, bigger free budget; used when the main model's DAILY limit
    # is used up. Lower quality, so the trace shows when it was used. Empty = never fall back.
    groq_fallback_model: str = "llama-3.1-8b-instant"
    # how text is turned into search vectors: "fastembed" (real, local, free) or "hash" (tests only).
    # Loading the data and searching it MUST use the same one.
    embed_provider: str = "fastembed"


settings = Settings()
