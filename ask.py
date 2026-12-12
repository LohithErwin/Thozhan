import os
import pickle
import re
import sys

import faiss
import numpy as np

import config
from index import Embedder, chunk_to_search_text, load_chunks, tokenize

SYSTEM_PROMPT = (
    "You are Thozhan, an assistant for Indian / Tamil Nadu government schemes. "
    "Answer ONLY using the context chunks given. "
    "After each fact, cite the chunk it came from like [chunk_id]. "
    "Answer in the same language as the question (Tamil or English). "
    f"If the answer is not in the context, reply exactly: {config.REFUSAL_TEXT}"
)


def build_prompt(question, chunks):
    context = "\n\n".join(f"[{c['chunk_id']}] ({c['scheme']} / {c['section']})\n{c['text']}" for c in chunks)
    return f"Context:\n{context}\n\nQuestion: {question}"


def is_refusal(answer):
    return "i don't know" in answer.lower()


def get_citations(answer):
    return re.findall(r"\[([A-Za-z0-9_\-]+)\]", answer)


class Retriever:
    def __init__(self):
        self.chunks = load_chunks()
        self.index = faiss.read_index(os.path.join(config.INDEX_DIR, "faiss.index"))
        self.embedder = Embedder.load(os.path.join(config.INDEX_DIR, "embedder.pkl"))
        with open(os.path.join(config.INDEX_DIR, "bm25.pkl"), "rb") as f:
            self.bm25 = pickle.load(f)
        self.reranker = None
        if config.USE_RERANKER:
            try:
                from sentence_transformers import CrossEncoder
                self.reranker = CrossEncoder(config.RERANK_MODEL)
            except Exception as e:
                print(f"(Reranker not loaded: {type(e).__name__}: {e}. Skipping rerank.)")

    def search(self, question, top_k=config.TOP_K, candidates=10):
        n = len(self.chunks)
        qvec = self.embedder.encode([question], is_query=True)
        _, vec_ids = self.index.search(qvec, min(candidates, n))
        vec_ranking = list(vec_ids[0])
        scores = self.bm25.get_scores(tokenize(question))
        bm25_ranking = list(np.argsort(scores)[::-1][:candidates])
        rankings = {"hybrid": (vec_ranking, bm25_ranking),
                    "bm25": (bm25_ranking,), "vector": (vec_ranking,)}[config.SEARCH_MODE]
        fused = {}
        for ranking in rankings:
            for rank, idx in enumerate(ranking):
                fused[idx] = fused.get(idx, 0) + 1 / (60 + rank)
        candidate_ids = sorted(fused, key=fused.get, reverse=True)
        if self.reranker:
            pairs = [(question, chunk_to_search_text(self.chunks[i])) for i in candidate_ids]
            rr = self.reranker.predict(pairs)
            candidate_ids = [candidate_ids[i] for i in np.argsort(rr)[::-1]]
        return [self.chunks[i] for i in candidate_ids[:top_k]]


def answer_with_ollama(question, chunks):
    import requests
    r = requests.post(config.OLLAMA_URL, timeout=120, json={
        "model": config.OLLAMA_MODEL,
        "system": SYSTEM_PROMPT,
        "prompt": build_prompt(question, chunks),
        "stream": False,
        "options": {"temperature": 0},
    })
    r.raise_for_status()
    return r.json()["response"].strip()


_hf = {}
def answer_with_finetuned(question, chunks):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if not _hf:
        _hf["tok"] = AutoTokenizer.from_pretrained(config.BASE_MODEL)
        base = AutoModelForCausalLM.from_pretrained(config.BASE_MODEL, torch_dtype=torch.float16, device_map="auto")
        _hf["model"] = PeftModel.from_pretrained(base, config.LORA_DIR)
    tok, model = _hf["tok"], _hf["model"]
    messages = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_prompt(question, chunks)}]
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    ids = tok(text, return_tensors="pt", add_special_tokens=False)["input_ids"].to(model.device)
    out = model.generate(ids, max_new_tokens=200, do_sample=False)
    return tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True).strip()


STOPWORDS = set("""what which who how much many does do is are the a an of in for to under and or
can i my me give gives get scheme yojana என்ன எவ்வளவு யார் எப்படி எந்த திட்டத்தில் திட்டம் உள்ள""".split())

def answer_simple(question, chunks, min_score=0.5):
    q_words = [w for w in tokenize(question) if w not in STOPWORDS and len(w) > 2]
    best, best_score = None, 0.0
    for c in chunks:
        for sent in re.split(r"(?<=[.!?])(?<!Rs\.)(?<!ரூ\.)\s+", c["text"]):
            s = (c["scheme"] + " " + sent).lower()
            section = c["section"].lower()
            hits = sum(1 for w in q_words if w[:5] in s)
            hits += sum(1.5 for w in q_words if w[:5] in section)
            score = hits / max(len(q_words), 1)
            if score > best_score:
                best, best_score = (sent, c["chunk_id"]), score
    if not best or best_score < min_score:
        return config.REFUSAL_TEXT
    return f"{best[0]} [{best[1]}]"


def generate_answer(question, chunks):
    backend = config.LLM_BACKEND
    if backend == "ollama":
        try:
            return answer_with_ollama(question, chunks), "ollama"
        except Exception:
            backend = "simple"
    if backend == "hf_lora":
        return answer_with_finetuned(question, chunks), "hf_lora"
    return answer_simple(question, chunks), "simple"


def ask(question, retriever):
    chunks = retriever.search(question)
    answer, backend = generate_answer(question, chunks)
    return {"question": question, "answer": answer, "citations": get_citations(answer),
            "retrieved": chunks, "backend": backend}


def show(result):
    print(f"\nQ: {result['question']}\nA: {result['answer']}   (backend: {result['backend']})")
    print("Sources:")
    for c in result["retrieved"]:
        mark = "*" if c["chunk_id"] in result["citations"] else " "
        print(f"  {mark} [{c['chunk_id']}] {c['source_file']} p.{c['page']} - {c['section']}")


if __name__ == "__main__":
    retriever = Retriever()
    if len(sys.argv) > 1:
        show(ask(" ".join(sys.argv[1:]), retriever))
    else:
        print("Ask a question (Tamil or English). Empty line to quit.")
        while (q := input("\n> ").strip()):
            show(ask(q, retriever))
