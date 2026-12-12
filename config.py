DOCS_DIR = "data/docs"
CHUNKS_FILE = "data/chunks.jsonl"
INDEX_DIR = "index"
GOLD_FILE = "data/gold_qa.jsonl"
RESULTS_DIR = "results"
PAIRS_FILE = "data/synthetic_pairs.jsonl"
TRAIN_FILE = "data/train.jsonl"

MAX_WORDS_PER_CHUNK = 200

EMBED_MODEL = "intfloat/multilingual-e5-small"

TOP_K = 3
SEARCH_MODE = "hybrid"
RERANK_MODEL = "BAAI/bge-reranker-v2-m3"
USE_RERANKER = False

LLM_BACKEND = "ollama"
OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "qwen2.5:3b"

BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
LORA_DIR = "thozhan-lora"

REFUSAL_TEXT = "I don't know. இந்தத் தகவல் ஆவணங்களில் இல்லை."
