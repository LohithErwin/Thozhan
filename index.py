import json
import os
import pickle
import re

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

import config


def load_chunks():
    with open(config.CHUNKS_FILE, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def chunk_to_search_text(c):
    return f"{c['scheme']} - {c['section']}: {c['text']}"


def tokenize(text):
    return re.findall(r"[^\s.,;:!?()\[\]\"'/-]+", text.lower())


class Embedder:

    def __init__(self):
        self.kind = None
        self.model = None

    def fit(self, texts):
        try:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(config.EMBED_MODEL)
            self.kind = "sentence-transformers"
        except Exception as e:
            print(f"  (Could not load {config.EMBED_MODEL}: {type(e).__name__}: {e})")
            print("  (Using TF-IDF instead. Fix: pip install -U sentence-transformers transformers torch)")
            from sklearn.feature_extraction.text import TfidfVectorizer
            self.model = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4))
            self.model.fit(texts)
            self.kind = "tfidf"
        return self

    def encode(self, texts, is_query=False):
        if self.kind == "sentence-transformers":
            prefix = "query: " if is_query else "passage: "
            vecs = self.model.encode([prefix + t for t in texts], normalize_embeddings=True)
        else:
            vecs = self.model.transform(texts).toarray()
            vecs = vecs / (np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-9)
        return np.asarray(vecs, dtype="float32")

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump({"kind": self.kind, "tfidf": self.model if self.kind == "tfidf" else None}, f)

    @staticmethod
    def load(path):
        e = Embedder()
        with open(path, "rb") as f:
            d = pickle.load(f)
        e.kind = d["kind"]
        if e.kind == "tfidf":
            e.model = d["tfidf"]
        else:
            from sentence_transformers import SentenceTransformer
            e.model = SentenceTransformer(config.EMBED_MODEL)
        return e


def main():
    os.makedirs(config.INDEX_DIR, exist_ok=True)
    chunks = load_chunks()
    texts = [chunk_to_search_text(c) for c in chunks]

    embedder = Embedder().fit(texts)
    vectors = embedder.encode(texts)
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    faiss.write_index(index, os.path.join(config.INDEX_DIR, "faiss.index"))
    embedder.save(os.path.join(config.INDEX_DIR, "embedder.pkl"))

    bm25 = BM25Okapi([tokenize(t) for t in texts])
    with open(os.path.join(config.INDEX_DIR, "bm25.pkl"), "wb") as f:
        pickle.dump(bm25, f)

    print(f"Indexed {len(chunks)} chunks | embeddings: {embedder.kind} | dim={vectors.shape[1]}")


if __name__ == "__main__":
    main()
