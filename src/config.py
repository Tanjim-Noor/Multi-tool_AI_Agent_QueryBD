"""
Centralized configuration for the Multi-Tool AI Agent.

Loads environment variables and defines paths, model settings, and constants.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

# ── Load .env ────────────────────────────────────────────────────────────────
load_dotenv()

# ── Paths ────────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

# Database file paths
INSTITUTIONS_DB = DATA_DIR / "institutions.db"
HOSPITALS_DB = DATA_DIR / "hospitals.db"
RESTAURANTS_DB = DATA_DIR / "restaurants.db"

# ── API Keys ─────────────────────────────────────────────────────────────────
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")

# ── Active LLM provider: "gemini" | "ollama" ──────────────────────────────────
# Override via LLM_PROVIDER env var or the Streamlit UI switcher.
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "gemini")

# ── Gemini Settings ───────────────────────────────────────────────────────────
MODEL_NAME = "gemini-2.5-flash-lite"
MODEL_PROVIDER = "google_genai"
MODEL_TEMPERATURE = 0

# ── Ollama Settings ───────────────────────────────────────────────────────────
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3:4b")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

# ── HuggingFace Dataset IDs ─────────────────────────────────────────────────
HF_INSTITUTIONS_DATASET = "Mahadih534/Institutional-Information-of-Bangladesh"
HF_HOSPITALS_DATASET = "Mahadih534/all-bangladeshi-hospitals"
HF_RESTAURANTS_DATASET = "Mahadih534/Bangladeshi-Restaurant-Data"
