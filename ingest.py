import json
import os
import re

from bs4 import BeautifulSoup
from pypdf import PdfReader

import config


def detect_lang(text):
    return "ta" if re.search(r"[஀-௿]", text) else "en"


def clean_title(title):
    return re.sub(r"\((sample|மாதிரி)[^)]*\)", "", title, flags=re.I).strip()


def read_html(path):
    soup = BeautifulSoup(open(path, encoding="utf-8").read(), "html.parser")
    h1 = soup.find("h1")
    scheme = clean_title(h1.get_text() if h1 else os.path.basename(path))

    sections = []
    for h2 in soup.find_all("h2"):
        parts = []
        for sib in h2.find_next_siblings():
            if sib.name in ("h1", "h2"):
                break
            parts.append(sib.get_text(" ", strip=True))
        sections.append((1, h2.get_text(strip=True), " ".join(parts)))
    return scheme, sections


def looks_like_heading(line):
    return 0 < len(line.split()) <= 5 and not line.endswith(".")


def read_pdf(path):
    pages = [p.extract_text() or "" for p in PdfReader(path).pages]
    lines = pages[0].strip().splitlines()
    scheme = clean_title(lines[0]) if lines else os.path.basename(path)

    sections = []
    current = None
    for page_no, page_text in enumerate(pages, start=1):
        for line in page_text.splitlines():
            line = line.strip()
            if not line or line.startswith(lines[0]):
                continue
            if looks_like_heading(line):
                if current:
                    sections.append((current[0], current[1], " ".join(current[2])))
                current = [page_no, line, []]
            elif current:
                current[2].append(line)
    if current:
        sections.append((current[0], current[1], " ".join(current[2])))
    return scheme, sections


def split_long(text, max_words):
    words = text.split()
    return [" ".join(words[i:i + max_words]) for i in range(0, len(words), max_words)] or [""]


def main():
    os.makedirs(os.path.dirname(config.CHUNKS_FILE), exist_ok=True)
    chunks = []
    for fname in sorted(os.listdir(config.DOCS_DIR)):
        path = os.path.join(config.DOCS_DIR, fname)
        if fname.lower().endswith(".pdf"):
            scheme, sections = read_pdf(path)
        elif fname.lower().endswith((".html", ".htm")):
            scheme, sections = read_html(path)
        else:
            continue

        doc_id = os.path.splitext(fname)[0]
        for s_no, (page, section, text) in enumerate(sections, start=1):
            for c_no, piece in enumerate(split_long(text, config.MAX_WORDS_PER_CHUNK), start=1):
                chunk_id = f"{doc_id}_p{page}_s{s_no}"
                if c_no > 1:
                    chunk_id += f"_c{c_no}"
                chunks.append({
                    "chunk_id": chunk_id,
                    "scheme": scheme,
                    "source_file": fname,
                    "page": page,
                    "section": section,
                    "text": piece,
                    "lang": detect_lang(piece),
                })
        print(f"  {fname}: {len(sections)} sections")

    with open(config.CHUNKS_FILE, "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    print(f"Wrote {len(chunks)} chunks -> {config.CHUNKS_FILE}")


if __name__ == "__main__":
    main()
