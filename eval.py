import argparse
import csv
import json
import os
import re
from datetime import datetime

import config
from ask import Retriever, ask, is_refusal


def normalise(text):
    return text.lower().replace(",", "")


def numbers_in(text):
    return set(re.findall(r"\d+(?:\.\d+)?", normalise(text)))


def score_one(item, result):
    answer = result["answer"]
    retrieved_ids = [c["chunk_id"] for c in result["retrieved"]]
    cited_text = " ".join(c["text"] for c in result["retrieved"] if c["chunk_id"] in result["citations"])
    refused = is_refusal(answer)

    s = {"refused": refused}
    if item["answerable"]:
        s["retrieval_hit"] = any(g in retrieved_ids for g in item["gold_chunks"])
        s["correct"] = (not refused) and all(normalise(f) in normalise(answer) for f in item["answer_facts"])
        s["citation_ok"] = any(g in result["citations"] for g in item["gold_chunks"])
        allowed = numbers_in(cited_text) | numbers_in(item["question"])
        s["hallucinated"] = (not refused) and bool(numbers_in(answer.split("[")[0]) - allowed) \
            if result["citations"] else (not refused)
    else:
        s["correct"] = refused

    if item["answerable"]:
        if not s["retrieval_hit"]:   s["failure"] = "retrieval_miss"
        elif refused:                s["failure"] = "false_refusal"
        elif s["hallucinated"]:      s["failure"] = "hallucination"
        elif not s["correct"]:       s["failure"] = "wrong_answer"
        elif not s["citation_ok"]:   s["failure"] = "bad_citation"
        else:                        s["failure"] = ""
    else:
        s["failure"] = "" if refused else "missed_refusal"
    return s


def pct(values):
    return round(100 * sum(values) / len(values), 1) if values else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="v1", help="name for this run, e.g. v1_hybrid")
    args = ap.parse_args()
    os.makedirs(config.RESULTS_DIR, exist_ok=True)

    gold = [json.loads(l) for l in open(config.GOLD_FILE, encoding="utf-8") if l.strip()]
    retriever = Retriever()

    rows = []
    for item in gold:
        result = ask(item["question"], retriever)
        s = score_one(item, result)
        rows.append((item, result, s))
        status = "OK  " if not s["failure"] else "FAIL"
        print(f"{status} {item['id']} {s['failure']:<15} {item['question'][:50]}")

    ans = [s for it, _, s in rows if it["answerable"]]
    unans = [s for it, _, s in rows if not it["answerable"]]
    summary = {
        "version": args.version,
        "time": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "backend": rows[0][1]["backend"] if rows else "",
        "n_questions": len(rows),
        "answer_correctness": pct([s["correct"] for s in ans]),
        "citation_accuracy": pct([s["citation_ok"] for s in ans]),
        "hallucination_rate": pct([s["hallucinated"] for s in ans]),
        "correct_refusals": pct([s["correct"] for s in unans]),
        "false_refusals": pct([s["refused"] for s in ans]),
        "retrieval_hit_rate": pct([s["retrieval_hit"] for s in ans]),
    }

    fail_path = os.path.join(config.RESULTS_DIR, f"{args.version}_failures.csv")
    with open(fail_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "category", "failure", "question", "answer", "gold_chunks", "retrieved", "cited"])
        for it, res, s in rows:
            if s["failure"]:
                w.writerow([it["id"], it["category"], s["failure"], it["question"], res["answer"],
                            " ".join(it["gold_chunks"]), " ".join(c["chunk_id"] for c in res["retrieved"]),
                            " ".join(res["citations"])])

    board = os.path.join(config.RESULTS_DIR, "scoreboard.csv")
    new_file = not os.path.exists(board)
    with open(board, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary))
        if new_file:
            w.writeheader()
        w.writerow(summary)

    counts = {}
    for _, _, s in rows:
        if s["failure"]:
            counts[s["failure"]] = counts.get(s["failure"], 0) + 1

    print("\n=== Summary ===")
    for k, v in summary.items():
        print(f"  {k:<20} {v}{'%' if isinstance(v, float) else ''}")
    print("  failures by type:  ", counts or "none")
    print(f"\nFailure log -> {fail_path}\nScoreboard  -> {board}")


if __name__ == "__main__":
    main()
