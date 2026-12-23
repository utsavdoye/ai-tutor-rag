"""Every setting in one place. Each can be overridden with an environment variable."""

import os

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")  # text -> vector
CHAT_MODEL = os.getenv("CHAT_MODEL", "llama3.2:3b")  # writes the answer
FAKE_MODELS = os.getenv("FAKE_MODELS", "0") == "1"  # offline stand-ins, for tests only

TOP_K = int(os.getenv("TOP_K", "4"))  # chunks sent to the chat model per question
# Measured, not guessed: scripts/calibrate.py and scripts/eval.py show what each value does.
MIN_SIM = float(os.getenv("MIN_SIM", "0.60"))  # best chunk below this => "not in the chapter"
SPELLING_SIM = float(os.getenv("SPELLING_SIM", "0.75"))  # how alike two words must be to count as a typo, 0 to 1
IMG_MIN_SIM = float(os.getenv("IMG_MIN_SIM", "0.71"))  # best image below this => no image

MAX_PDF_MB = int(os.getenv("MAX_PDF_MB", "20"))
DATA_DIR = os.getenv("DATA_DIR", "data")
