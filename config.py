import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

ROOT_DIR = Path(__file__).parent
KNOWLEDGE_BASE_PATH = ROOT_DIR / "knowledge_base.json"

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "groq")

LLM_MODELS = {
    "openai":    "gpt-4o-mini",
    "anthropic": "claude-3-haiku-20240307",
    "gemini":    "gemini-1.5-flash",
    "groq":      "llama-3.3-70b-versatile",
}

LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.3"))

OPENAI_API_KEY    = os.getenv("OPENAI_API_KEY")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
GOOGLE_API_KEY    = os.getenv("GOOGLE_API_KEY")
GROQ_API_KEY      = os.getenv("GROQ_API_KEY")

RAG_TOP_K = int(os.getenv("RAG_TOP_K", "3"))

AGENT_NAME = "Aria"
PRODUCT_NAME = "AutoStream"

def validate_config():
    required = {
        "openai":    ("OPENAI_API_KEY",    OPENAI_API_KEY),
        "anthropic": ("ANTHROPIC_API_KEY", ANTHROPIC_API_KEY),
        "gemini":    ("GOOGLE_API_KEY",    GOOGLE_API_KEY),
        "groq":      ("GROQ_API_KEY",      GROQ_API_KEY),
    }

    if LLM_PROVIDER not in required:
        raise ValueError(f"Unknown LLM_PROVIDER '{LLM_PROVIDER}'.")

    env_name, value = required[LLM_PROVIDER]
    if not value:
        raise ValueError(f"Missing API key: {env_name} is not set.")