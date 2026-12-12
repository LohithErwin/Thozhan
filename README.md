# Thozhan

**Thozhan** (தோழன், "companion") is a bilingual (Tamil + English) question-answering assistant for Indian and Tamil Nadu government welfare schemes. It answers only from the official scheme documents you give it. Every fact cites the exact document chunk it came from. If the documents don't contain the answer, it says *"I don't know"* instead of making one up.

The full pipeline runs on free, local tools: document ingestion, hybrid retrieval, grounded answer generation, an evaluation harness, synthetic training data and QLoRA fine-tuning.

```
Q: How much money does PM-KISAN give?
A: Eligible farmer families receive Rs. 6,000 per year in three instalments. [pm_kisan_p1_s2]
Sources:
  * [pm_kisan_p1_s2] pm_kisan.pdf p.1 - Benefits
    [pm_kisan_p1_s3] pm_kisan.pdf p.1 - Eligibility
    [kmut_p1_s2]     kmut.html p.1 - Benefits
```

---

## Features

- **Bilingual:** handles Tamil and English questions and answers in the language of the question.
- **Hybrid retrieval:** FAISS vector search (meaning) and BM25 keyword search (exact words), combined with Reciprocal Rank Fusion.
- **Optional reranking:** a multilingual cross-encoder (`BAAI/bge-reranker-v2-m3`) reorders the candidate chunks.
- **Cited answers:** every answer includes `[chunk_id]` citations that trace back to a file, page and section.
- **Refusals:** the assistant is trained and prompted to refuse when the context doesn't hold the answer.
- **Three answer backends:** a local LLM through Ollama, a fine-tuned QLoRA model, or a no-LLM "simple" mode for testing.
- **Evaluation harness:** measures correctness, citation accuracy, hallucinations and refusals, and logs every failure.
- **Fine-tuning pipeline:** builds grounded synthetic Q&A pairs, including refusal examples, and trains a LoRA adapter on a free GPU.
- **Graceful fallbacks:** if the embedding model, reranker or Ollama isn't available, the pipeline still runs.

---

## Architecture

```
 data/docs/*.pdf|html
        │
        ▼
 ┌─────────────┐   data/chunks.jsonl   ┌─────────────┐   index/
 │ 1. ingest   │ ────────────────────▶ │ 2. index    │ ─────────▶ faiss.index, bm25.pkl, embedder.pkl
 └─────────────┘                       └─────────────┘
                                              │
        question ─────────────────────────────▼
                                       ┌─────────────┐
                                       │ 3. ask      │  vector + BM25 → RRF → (rerank) → top-k
                                       │             │  → LLM answer with [chunk_id] citations
                                       └─────────────┘
                                              │
              data/gold_qa.jsonl ─────────────▼
                                       ┌─────────────┐
                                       │ 4. eval     │ ──▶ results/scoreboard.csv, <version>_failures.csv
                                       └─────────────┘

 ┌───────────────┐   data/train.jsonl   ┌───────────────┐
 │ 5. make_pairs │ ───────────────────▶ │ 6. fine_tune  │ ──▶ thozhan-lora/  (used by backend "hf_lora")
 └───────────────┘                      └───────────────┘
```

| Step | File | What it does |
|------|------|--------------|
| 1 | [ingest.py](ingest.py) | Reads PDFs and HTML from `data/docs`, splits them into sections (`<h2>` headings in HTML, short heading-like lines in PDFs), cuts long sections into chunks of up to 200 words, and writes `data/chunks.jsonl` with stable `chunk_id`s and language tags. |
| 2 | [index.py](index.py) | Embeds chunks with `intfloat/multilingual-e5-small` (falls back to character n-gram TF-IDF) into a FAISS index, and builds a BM25 keyword index. |
| 3 | [ask.py](ask.py) | Retrieves, fuses, optionally reranks, and generates a cited answer. Supports one-shot and interactive modes. |
| 4 | [eval.py](eval.py) | Runs a gold question set through the system, scores it, and records results per version. |
| 5 | [make_pairs.py](make_pairs.py) | Generates synthetic Q&A pairs per chunk (via Ollama or templates), drops ungrounded answers and gold questions, adds about 20% refusal examples with distractor chunks, and writes chat-format training data. |
| 6 | [fine_tune.py](fine_tune.py) | QLoRA fine-tunes `Qwen/Qwen2.5-1.5B-Instruct` (4-bit NF4 + LoRA on attention projections). Loss is computed only on the answer tokens. |
| – | [config.py](config.py) | All settings in one place: paths, models, retrieval mode, backend. |

---

## Getting started

### 1. Install dependencies

Python 3.9+ is recommended.

```bash
pip install faiss-cpu numpy rank-bm25 scikit-learn pypdf beautifulsoup4 requests sentence-transformers
```

For fine-tuning or running the fine-tuned model (GPU needed):

```bash
pip install torch transformers peft bitsandbytes accelerate
```

### 2. (Optional) Set up a local LLM

Install [Ollama](https://ollama.com), then:

```bash
ollama pull qwen2.5:3b
```

If Ollama isn't running, `ask.py` falls back to the `simple` backend automatically.

### 3. Add documents

Put scheme PDFs or HTML pages into `data/docs/`. The first `<h1>` (HTML) or the first line (PDF) is used as the scheme name.

### 4. Run the pipeline

```bash
python ingest.py                              # -> data/chunks.jsonl
python index.py                               # -> index/
python ask.py "How much money does PM-KISAN give?"
python ask.py                                 # interactive mode, Tamil or English
```

---

## Evaluation

Create `data/gold_qa.jsonl` with one test question per line:

```json
{"id": "q01", "category": "benefit", "question": "How much does PM-KISAN give per year?", "answerable": true, "gold_chunks": ["pm_kisan_p1_s2"], "answer_facts": ["6000"]}
{"id": "q02", "category": "out_of_scope", "question": "What is the capital of France?", "answerable": false, "gold_chunks": [], "answer_facts": []}
```

Then run:

```bash
python eval.py --version v1_hybrid
```

| Metric | Meaning |
|--------|---------|
| `answer_correctness` | Answer contains all expected facts (answerable questions) |
| `citation_accuracy` | Answer cites at least one correct gold chunk |
| `hallucination_rate` | Answer contains a number that isn't in the cited chunks or the question |
| `correct_refusals` | Says "I don't know" for unanswerable questions |
| `false_refusals` | Says "I don't know" when the answer was in the documents |
| `retrieval_hit_rate` | A gold chunk was among the retrieved chunks |

Each failed question gets one category (`retrieval_miss`, `false_refusal`, `hallucination`, `wrong_answer`, `bad_citation` or `missed_refusal`) in `results/<version>_failures.csv`. Every run is appended to `results/scoreboard.csv`, so you can compare configurations side by side, for example `hybrid` vs `bm25` vs `vector`, with and without the reranker, base vs fine-tuned.

---

## Fine-tuning

```bash
python make_pairs.py      # -> data/synthetic_pairs.jsonl, data/train.jsonl
```

Every synthetic pair keeps its `source_chunk_id`, so each training example traces back to a document. Pairs whose numbers don't appear in the source chunk are dropped, and gold test questions are excluded to avoid leakage.

Train on a free GPU (a Google Colab or Kaggle T4 is enough):

```bash
python fine_tune.py       # -> thozhan-lora/  (~20 MB adapter)
```

Then set `LLM_BACKEND = "hf_lora"` in `config.py` and evaluate:

```bash
python eval.py --version v3_finetuned
```

---

## Configuration

Key settings in [config.py](config.py):

| Setting | Default | Options / notes |
|---------|---------|-----------------|
| `EMBED_MODEL` | `intfloat/multilingual-e5-small` | `BAAI/bge-m3` for higher quality |
| `SEARCH_MODE` | `hybrid` | `hybrid`, `bm25`, `vector` |
| `TOP_K` | `3` | Chunks passed to the LLM |
| `USE_RERANKER` | `False` | Enable the cross-encoder reranker |
| `LLM_BACKEND` | `ollama` | `ollama`, `hf_lora`, `simple` |
| `OLLAMA_MODEL` | `qwen2.5:3b` | Any Ollama model |
| `BASE_MODEL` | `Qwen/Qwen2.5-1.5B-Instruct` | Base model for QLoRA |
| `MAX_WORDS_PER_CHUNK` | `200` | Chunk size for long sections |

---

## Project structure

```
Thozhan/
├── config.py          # settings
├── ingest.py          # step 1: documents -> chunks
├── index.py           # step 2: chunks -> FAISS + BM25 indexes
├── ask.py             # step 3: retrieve, rerank, answer with citations
├── eval.py            # step 4: evaluation harness
├── make_pairs.py      # step 5: synthetic training data
├── fine_tune.py       # step 6: QLoRA fine-tuning
├── data/
│   ├── docs/          # your scheme PDFs / HTML
│   ├── chunks.jsonl
│   ├── gold_qa.jsonl
│   ├── synthetic_pairs.jsonl
│   └── train.jsonl
├── index/             # generated search indexes
├── results/           # eval scoreboard + failure logs
└── thozhan-lora/      # fine-tuned LoRA adapter
```

---

## Tech stack

Python · FAISS · BM25 (`rank-bm25`) · Sentence-Transformers (multilingual E5, BGE reranker) · Ollama (Qwen 2.5) · Hugging Face Transformers · PEFT / QLoRA · bitsandbytes · pypdf · BeautifulSoup

## Notes

- Tamil PDFs with broken text extraction should be OCR'd first, for example with Tesseract using `lang="tam"`.
- Answers are only as accurate as the documents provided. Always verify scheme details with official government sources.
