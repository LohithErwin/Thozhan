import json
import random
import re

import config
from index import load_chunks
from ask import SYSTEM_PROMPT, build_prompt
from eval import numbers_in

random.seed(42)


def pairs_from_ollama(chunk):
    import requests
    prompt = (
        "Write 2 question-answer pairs that can be answered ONLY from this text. "
        f"Write them in {'Tamil' if chunk['lang'] == 'ta' else 'English'}. "
        'Return ONLY JSON like [{"question": "...", "answer": "..."}].\n\n'
        f"Scheme: {chunk['scheme']}\nText: {chunk['text']}"
    )
    r = requests.post(config.OLLAMA_URL, timeout=120, json={
        "model": config.OLLAMA_MODEL, "prompt": prompt, "stream": False, "format": "json"})
    r.raise_for_status()
    data = json.loads(r.json()["response"])
    if isinstance(data, dict):
        data = next((v for v in data.values() if isinstance(v, list)), [data])
    return [(d["question"], d["answer"]) for d in data if "question" in d and "answer" in d]


def pairs_from_template(chunk):
    sentences = re.split(r"(?<=[.!?])(?<!Rs\.)(?<!ரூ\.)\s+", chunk["text"])
    answer = " ".join(sentences[:2])
    if chunk["lang"] == "ta":
        q = f"{chunk['scheme']} - {chunk['section']} பற்றி என்ன கூறப்பட்டுள்ளது?"
    else:
        q = f"What does {chunk['scheme']} say about {chunk['section'].lower()}?"
    return [(q, answer)]


def is_grounded(answer, chunk):
    return numbers_in(answer) <= numbers_in(chunk["text"])


def main():
    chunks = load_chunks()
    gold_questions = {json.loads(l)["question"].strip().lower()
                      for l in open(config.GOLD_FILE, encoding="utf-8") if l.strip()}

    try:
        pairs_from_ollama(chunks[0])
        make_pairs, method = pairs_from_ollama, "ollama"
    except Exception:
        make_pairs, method = pairs_from_template, "template"
    print(f"Generating pairs with: {method}")

    pairs, dropped = [], 0
    for c in chunks:
        try:
            raw = make_pairs(c)
        except Exception:
            raw = pairs_from_template(c)
        for q, a in raw:
            if q.strip().lower() in gold_questions or not is_grounded(a, c):
                dropped += 1
                continue
            pairs.append({"question": q, "answer": f"{a} [{c['chunk_id']}]", "source_chunk_id": c["chunk_id"],
                          "scheme": c["scheme"], "lang": c["lang"], "type": "answer"})

    n_refusals = max(1, len(pairs) // 4)
    for p in random.sample(pairs, n_refusals):
        pairs.append({**p, "answer": config.REFUSAL_TEXT, "type": "refusal"})

    by_id = {c["chunk_id"]: c for c in chunks}
    train = []
    for p in pairs:
        src = by_id[p["source_chunk_id"]]
        others = [c for c in chunks if c["scheme"] != src["scheme"]]
        if p["type"] == "answer":
            context = [src] + random.sample(others, min(2, len(others)))
        else:
            context = random.sample(others, min(3, len(others)))
        random.shuffle(context)
        train.append({
            "source_chunk_id": p["source_chunk_id"],
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_prompt(p["question"], context)},
                {"role": "assistant", "content": p["answer"]},
            ],
        })

    with open(config.PAIRS_FILE, "w", encoding="utf-8") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    with open(config.TRAIN_FILE, "w", encoding="utf-8") as f:
        for t in train:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")

    n_ans = sum(p["type"] == "answer" for p in pairs)
    print(f"{n_ans} answer pairs + {len(pairs) - n_ans} refusal pairs  (dropped {dropped})")
    print(f"-> {config.PAIRS_FILE}\n-> {config.TRAIN_FILE}")


if __name__ == "__main__":
    main()
