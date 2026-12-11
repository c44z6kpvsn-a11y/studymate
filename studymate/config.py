"""Central configuration, read from environment variables (or a .env file)."""
import os

from dotenv import load_dotenv

load_dotenv()

# Main model used by the tutor / exam coach. Override with CLAUDE_MODEL.
CLAUDE_MODEL = os.getenv("CLAUDE_MODEL", "claude-opus-5-5")
# Cheaper model used only as the LLM judge in evaluation. Override with JUDGE_MODEL.
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "claude-haiku-5-5")
# Effort controls how much the model thinks: low | medium | high | xhigh | max
EFFORT = os.getenv("CLAUDE_EFFORT", "medium")

DB_DIR = os.getenv("STUDYMATE_DB_DIR", os.path.join("data", "chroma"))
COLLECTION = os.getenv("STUDYMATE_COLLECTION", "course_material")

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "900"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))
TOP_K = int(os.getenv("TOP_K", "4"))
