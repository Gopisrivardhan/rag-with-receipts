import os
from pathlib import Path

ROOT = Path(os.getenv("RAG_HOME", "."))
DATA_FILE = ROOT / "data" / "squad.json"
DETECTOR_FILE = ROOT / "models" / "detector.joblib"
REPORT_FILE = ROOT / "reports" / "retrieval.md"
DATA_URL = "https://raw.githubusercontent.com/rajpurkar/SQuAD-explorer/master/dataset/dev-v2.0.json"
LLM = "Qwen/Qwen2.5-0.5B-Instruct"
EMBEDDER = "sentence-transformers/all-MiniLM-L6-v2"
TOP_K = 3
MAX_TOKENS = 1536
