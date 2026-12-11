#!/usr/bin/env python3
"""Arabic document Q&A — the retrieval half of RAG, in one file.

    python3 rag.py index docs/                    # .md .txt .html files, or a JSON list of {"doc","text"}
    python3 rag.py ask "موقعي انرفض في أدسنس وش السبب؟"
    python3 rag.py prompt "..." > prompt.txt      # sources + instructions for any LLM
    python3 rag.py ask "..." --engine fts         # no model download: SQLite FTS5 only

Engines: embed (EmbeddingGemma, best: 29/30 first hit), fts (keywords), hybrid (both, RRF).
Everything lives in one SQLite file (rag.sqlite by default).
"""
from __future__ import annotations

import argparse
import html
import json
import os
import re
import sqlite3
import sys

import numpy as np

MODEL = "google/embeddinggemma-300m"
Q_PREFIX = "task: search result | query: "         # EmbeddingGemma's own prompts
D_PREFIX = "title: none | text: "

TASHKEEL = re.compile("[ً-ْٰـ]")
NORM = str.maketrans("أإآٱةى", "ااااهي")
PREFIX = re.compile(r"(?<!\w)(?:و?(?:ال|[بكف]ال|لل))(?=\w{2})")


def norm(s: str) -> str:
    return TASHKEEL.sub("", s).translate(NORM)


def stems(s: str) -> str:
    return PREFIX.sub("", norm(s))


def read_docs(path: str) -> list[tuple[str, str]]:
    if os.path.isfile(path) and path.endswith(".json"):
        return [(r["doc"], r["text"]) for r in json.load(open(path, encoding="utf-8"))]
    out = []
    for root, _, files in os.walk(path):
        for f in sorted(files):
            if f.endswith((".md", ".txt", ".html", ".htm")):
                p = os.path.join(root, f)
                text = open(p, encoding="utf-8", errors="replace").read()
                if f.endswith((".html", ".htm")):
                    text = re.sub(r"(?is)<(script|style|pre).*?</\1>", " ", text)
                    text = re.sub(r"(?i)</(p|h[1-6]|li|div|tr)>", "\n\n", text)
                    text = html.unescape(re.sub(r"<[^>]+>", " ", text))
                out.append((os.path.relpath(p, path), text))
    return out


def chunk(text: str, size: int = 900) -> list[str]:
    """Paragraph-aware chunks of about `size` characters; a heading stays with what follows."""
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    out, cur = [], ""
    for p in paras:
        p = re.sub(r"\s+", " ", p)
        if cur and len(cur) + len(p) > size and len(cur) > size // 3:
            out.append(cur)
            cur = ""
        cur = f"{cur}\n{p}".strip()
        while len(cur) > size * 1.6:                      # a very long paragraph
            cut = cur.rfind(" ", 0, size)
            out.append(cur[:cut])
            cur = cur[cut:].strip()
    if cur:
        out.append(cur)
    return out


class Rag:
    def __init__(self, db_path: str = "rag.sqlite"):
        self.db = sqlite3.connect(db_path)
        self.db.execute("CREATE TABLE IF NOT EXISTS chunks (id INTEGER PRIMARY KEY, doc TEXT, text TEXT, vec BLOB)")
        self.db.execute("CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(stems)")
        self._model = None

    @property
    def model(self):
        if self._model is None:
            from fastembed import TextEmbedding           # pip install fastembed
            self._model = TextEmbedding(MODEL, threads=os.cpu_count())
        return self._model

    def index(self, docs: list[tuple[str, str]], embed: bool = True) -> int:
        rows = [(d, c) for d, t in docs for c in chunk(t)]
        vecs = self.model.embed([D_PREFIX + c for _, c in rows], batch_size=16) if embed else (None for _ in rows)
        for (doc, text), v in zip(rows, vecs):
            blob = None if v is None else (v / np.linalg.norm(v)).astype(np.float32).tobytes()
            cur = self.db.execute("INSERT INTO chunks (doc, text, vec) VALUES (?, ?, ?)", (doc, text, blob))
            self.db.execute("INSERT INTO chunks_fts (rowid, stems) VALUES (?, ?)", (cur.lastrowid, stems(text)))
        self.db.commit()
        return len(rows)

    def _embed_rank(self, q: str, n: int) -> list[int]:
        rows = self.db.execute("SELECT id, vec FROM chunks WHERE vec IS NOT NULL").fetchall()
        if not rows:
            return []
        qv = next(iter(self.model.embed([Q_PREFIX + q])))
        qv = qv / np.linalg.norm(qv)
        m = np.frombuffer(b"".join(r[1] for r in rows), dtype=np.float32).reshape(len(rows), -1)
        order = np.argsort(-(m @ qv))[:n]
        return [rows[i][0] for i in order]

    def _fts_rank(self, q: str, n: int) -> list[int]:
        words = [w for w in re.findall(r"\w+", stems(q)) if len(w) > 1]
        if not words:
            return []
        expr = " OR ".join('"%s"*' % w for w in words)    # quoted: no FTS syntax from users
        return [r[0] for r in self.db.execute(
            "SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH ? ORDER BY bm25(chunks_fts) LIMIT ?", (expr, n))]

    def search(self, q: str, k: int = 5, engine: str = "embed") -> list[tuple[str, str]]:
        n = 40
        if engine == "fts":
            ids = self._fts_rank(q, n)
        elif engine == "embed":
            ids = self._embed_rank(q, n)
        else:                                             # reciprocal rank fusion
            score: dict[int, float] = {}
            for ranked in (self._embed_rank(q, n), self._fts_rank(q, n)):
                for r, i in enumerate(ranked):
                    score[i] = score.get(i, 0) + 1 / (60 + r + 1)
            ids = sorted(score, key=score.get, reverse=True)
        out, seen = [], set()
        for i in ids:
            doc, text = self.db.execute("SELECT doc, text FROM chunks WHERE id = ?", (i,)).fetchone()
            if (doc, text) not in seen:
                seen.add((doc, text))
                out.append((doc, text))
            if len(out) == k:
                break
        return out


def prompt(question: str, hits: list[tuple[str, str]]) -> str:
    sources = "\n\n".join(f"[{n}] ({doc})\n{text}" for n, (doc, text) in enumerate(hits, 1))
    return ("أجب بالعربية من المصادر أدناه فقط، واذكر رقم المصدر هكذا [1]. "
            "إن لم يكن الجواب في المصادر فقل إنك لا تعرف، ولا تخمّن.\n\n"
            f"المصادر:\n{sources}\n\nالسؤال: {question}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["index", "ask", "prompt"])
    ap.add_argument("arg")
    ap.add_argument("--db", default="rag.sqlite")
    ap.add_argument("--engine", default="embed", choices=["embed", "fts", "hybrid"])
    ap.add_argument("-k", type=int, default=5)
    a = ap.parse_args()
    rag = Rag(a.db)
    if a.cmd == "index":
        n = rag.index(read_docs(a.arg), embed=a.engine != "fts")
        print(f"{n} chunks indexed into {a.db}")
        return 0
    hits = rag.search(a.arg, a.k, a.engine)
    if a.cmd == "prompt":
        print(prompt(a.arg, hits))
    else:
        for doc, text in hits:
            print(f"{doc}\n   {text[:110]}…\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
