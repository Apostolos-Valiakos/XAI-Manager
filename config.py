# config.py
import os
from datetime import timedelta
from dotenv import load_dotenv

load_dotenv()


class Config:
    SECRET_KEY = os.getenv("SECRET_KEY", "local-dev-secret-xai-manager-2025-change-me")
    # Separate JWT secret so rotating Flask session key doesn't invalidate tokens
    # Must be at least 32 bytes for HS256 (RFC 7518 §3.2)
    JWT_SECRET_KEY = os.getenv("JWT_SECRET_KEY", "jwt-dev-secret-xai-manager-2025-change-me")

    SQLALCHEMY_DATABASE_URI = os.getenv(
        "DATABASE_URL", "postgresql+psycopg2://postgres:pass@localhost:5432/XAI"
    )
    SQLALCHEMY_TRACK_MODIFICATIONS = False

    # Upload size cap — override with MAX_UPLOAD_MB env var (default 500 MB)
    MAX_CONTENT_LENGTH = int(os.getenv("MAX_UPLOAD_MB", 500)) * 1024 * 1024

    # Token lifetime — extend as needed (default Flask-JWT-Extended: 15 min)
    JWT_ACCESS_TOKEN_EXPIRES = timedelta(hours=8)

    # JWT stored in cookies with CSRF protection
    JWT_TOKEN_LOCATION = ["cookies"]
    JWT_COOKIE_CSRF_PROTECT = True
    # Send the JWT cookie over HTTPS only: set COOKIE_SECURE=true behind HTTPS
    # (as on the XTRUST-6G cluster). Off by default for http://localhost.
    COOKIE_SECURE = os.getenv("COOKIE_SECURE", "false").lower() == "true"
    JWT_COOKIE_SECURE = COOKIE_SECURE
    SESSION_COOKIE_SECURE = COOKIE_SECURE
    REMEMBER_COOKIE_SECURE = COOKIE_SECURE

    # Celery: defaults to in-memory synchronous execution for local dev.
    # Set CELERY_BROKER_URL=redis://... in the environment to enable real async workers.
    CELERY_BROKER_URL = os.getenv("CELERY_BROKER_URL", "memory://")
    CELERY_RESULT_BACKEND = os.getenv("CELERY_RESULT_BACKEND", "cache+memory://")
    # Eager mode (synchronous) when no external broker is configured
    CELERY_TASK_ALWAYS_EAGER = not bool(os.getenv("CELERY_BROKER_URL"))
    CELERY_TASK_STORE_EAGER_RESULT = True

    # Ollama LLM advisor — gracefully degraded when Ollama is not running
    OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "mistral")
    # Set to 0 to disable SHAP bootstrap uncertainty (faster, no error bars)
    SHAP_BOOTSTRAP_N = int(os.getenv("SHAP_BOOTSTRAP_N", "20"))
