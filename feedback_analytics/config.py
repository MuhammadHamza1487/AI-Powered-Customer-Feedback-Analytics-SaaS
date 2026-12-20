"""Settings, all overridable through environment variables."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DB_PATH = Path(os.getenv("FEEDBACK_DB", ROOT / "data" / "feedback.db"))
API_HOST = os.getenv("API_HOST", "127.0.0.1")
API_PORT = int(os.getenv("API_PORT", "5000"))
DASHBOARD_PORT = int(os.getenv("DASHBOARD_PORT", "8501"))
API_URL = os.getenv("API_URL", f"http://127.0.0.1:{API_PORT}")

SENTIMENT_MODEL = os.getenv(
    "SENTIMENT_MODEL", "cardiffnlp/twitter-roberta-base-sentiment-latest"
)
EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
)

MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "10"))
MAX_REVIEWS = int(os.getenv("MAX_REVIEWS", "5000"))
TOKEN_DAYS = int(os.getenv("TOKEN_DAYS", "7"))  # how long a sign-in lasts
# Review tokens each account may analyze per calendar month (UTC).
MONTHLY_TOKEN_LIMIT = int(os.getenv("MONTHLY_TOKEN_LIMIT", "500000"))
