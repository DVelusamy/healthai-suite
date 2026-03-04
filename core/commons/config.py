import os
from pathlib import Path

from dotenv import load_dotenv

# ── paths ──────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENV_FILE = PROJECT_ROOT / "env_var"
RAW_DATA_DIR = PROJECT_ROOT / "core" / "data" / "raw"
SQL_DIR = PROJECT_ROOT / "core" / "sql"

# ── load env_var ───────────────────────────────────────────────────────
load_dotenv(ENV_FILE)

SQLITE_URL: str = os.getenv("SQLITE_URL", "sqlite:///core/sql/healthai.db")
PORT: int = int(os.getenv("PORT", "8000"))
