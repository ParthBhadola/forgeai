"""Load a document folder, chunk it and search it (dense, BM25 or hybrid).

Design notes:
- Never crash on a bad file: every file gets an inventory entry with a status.
- Chunks never cross page boundaries, so citations stay precise.
- CSV rows are atomic chunks (a row is one record; splitting it is meaningless).
- Hybrid = reciprocal rank fusion of dense + BM25. BM25 catches exact tokens
  (part numbers, policy codes) that embeddings blur; dense catches paraphrases.
- Exact-ID pinning: if the query holds an identifier (letters + digits, e.g.
  ME-2679) found in only a few chunks, those chunks go first. Measured reason:
  dense did not rank ME-2679 in its top 3, and hybrid won by a single rank.
- BM25Plus, not BM25Okapi: Okapi's IDF goes negative on small corpora
  (a word in most chunks scores <= 0), so BM25 silently returned nothing.
- The embedding model loads lazily, so BM25-only use needs no model download.
"""
from __future__ import annotations

import os

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from pypdf import PdfReader
from rank_bm25 import BM25Plus

from forgeai.schemas import RetrievalConfig

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
MAX_PINNED = 10  # an "ID" matching more chunks than this is too broad to be an identifier


@dataclass
class Page:
    source: str
    page: int | None   # PDF page number, CSV row number, None for text files
    text: str
    atomic: bool = False  # True = never split (CSV rows)


@dataclass
class DocInfo:
    source: str
    kind: str
    pages: int = 0
    words: int = 0
    status: str = "ok"  # ok | empty | error | unsupported
    note: str = ""


@dataclass
class Chunk:
    id: str
    source: str
    page: int | None
    text: str


@dataclass
class Hit:
    chunk: Chunk
    score: float
    rank: int


# ---------- loading ----------

def _read_pdf(path: Path, name: str) -> list[Page]:
    reader = PdfReader(str(path))
    return [Page(name, i + 1, (p.extract_text() or "").strip())
            for i, p in enumerate(reader.pages)]


def _read_csv(path: Path, name: str) -> list[Page]:
    df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding_errors="ignore")
    pages = []
    for i, row in df.iterrows():
        text = " | ".join(f"{col}: {val}" for col, val in row.items() if str(val).strip())
        pages.append(Page(name, int(i) + 1, text, atomic=True))
    return pages


def _read_text(path: Path, name: str) -> list[Page]:
    return [Page(name, None, path.read_text(encoding="utf-8", errors="ignore").strip())]


READERS = {".pdf": _read_pdf, ".csv": _read_csv, ".md": _read_text, ".txt": _read_text}


def load_folder(folder: str | Path) -> tuple[list[Page], list[DocInfo]]:
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"Document folder not found: {folder}")
    pages: list[Page] = []
    inventory: list[DocInfo] = []
    for path in sorted(folder.rglob("*")):
        if not path.is_file():
            continue
        name = path.relative_to(folder).as_posix()
        ext = path.suffix.lower()
        info = DocInfo(source=name, kind=ext.lstrip(".") or "none")
        if ext not in READERS:
            info.status, info.note = "unsupported", f"skipped {ext or 'extensionless'} file"
            inventory.append(info)
            continue
        try:
            doc_pages = READERS[ext](path, name)
        except Exception as exc:  # corrupt file, bad encoding, etc.
            info.status, info.note = "error", f"{type(exc).__name__}: {exc}"
            inventory.append(info)
            continue
        info.pages = len(doc_pages)
        info.words = sum(len(p.text.split()) for p in doc_pages)
        if info.words == 0:
            info.status, info.note = "empty", "no extractable text (scanned PDF?)"
        pages.extend(p for p in doc_pages if p.text)
        inventory.append(info)
    return pages, inventory


# ---------- chunking ----------

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+|\n{2,}")


def _units(text: str, max_words: int) -> list[list[str]]:
    """Split into sentences; hard-split any sentence longer than max_words."""
    out = []
    for sentence in _SENT_SPLIT.split(text):
        words = sentence.split()
        for i in range(0, len(words), max_words):
            if words[i:i + max_words]:
                out.append(words[i:i + max_words])
    return out


def _chunk_id(source: str, page: int | None, idx: int) -> str:
    return f"{source}#p{page}#c{idx}" if page is not None else f"{source}#c{idx}"


def chunk_pages(pages: list[Page], cfg: RetrievalConfig) -> list[Chunk]:
    chunks: list[Chunk] = []
    for pg in pages:
        if pg.atomic:
            chunks.append(Chunk(f"{pg.source}#r{pg.page}", pg.source, pg.page, pg.text))
            continue
        words: list[str] = []
        fresh, idx = 0, 0  # fresh = words not yet emitted in any chunk
        for unit in _units(pg.text, cfg.chunk_size):
            if fresh and len(words) + len(unit) > cfg.chunk_size:
                chunks.append(Chunk(_chunk_id(pg.source, pg.page, idx), pg.source,
                                    pg.page, " ".join(words)))
                idx += 1
                words = words[-cfg.chunk_overlap:] if cfg.chunk_overlap else []
                fresh = 0
            words += unit
            fresh += len(unit)
        if fresh:
            chunks.append(Chunk(_chunk_id(pg.source, pg.page, idx), pg.source,
                                pg.page, " ".join(words)))
    return chunks


# ---------- search ----------

_embedder = None


def _get_embedder():
    global _embedder
    if _embedder is None:
        from sentence_transformers import SentenceTransformer
        _embedder = SentenceTransformer(EMBED_MODEL)
    return _embedder


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


_ID_CANDIDATE = re.compile(r"[A-Za-z0-9]+(?:[-/][A-Za-z0-9]+)*")


def id_tokens(query: str) -> list[str]:
    """Identifier-like tokens: at least 4 chars, containing both a letter and a digit."""
    return [t for t in _ID_CANDIDATE.findall(query)
            if len(t) >= 4 and re.search(r"\d", t) and re.search(r"[A-Za-z]", t)]


def _rrf(ranked_lists: list[list[tuple[int, float]]], k: int = 60) -> list[tuple[int, float]]:
    """Reciprocal rank fusion: merges rankings without comparing raw scores."""
    scores: dict[int, float] = {}
    for ranked in ranked_lists:
        for rank, (idx, _) in enumerate(ranked):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores.items(), key=lambda x: -x[1])


class Index:
    def __init__(self, chunks: list[Chunk], cfg: RetrievalConfig):
        if not chunks:
            raise ValueError("No chunks to index: the folder has no readable text")
        self.chunks = chunks
        self.cfg = cfg
        self._bm25 = BM25Plus([_tokenize(c.text) for c in chunks])
        self._faiss = None

    def _ensure_dense(self):
        if self._faiss is None:
            import faiss
            emb = _get_embedder().encode([c.text for c in self.chunks], batch_size=32,
                                         normalize_embeddings=True, show_progress_bar=False)
            emb = np.asarray(emb, dtype="float32")
            self._faiss = faiss.IndexFlatIP(emb.shape[1])  # inner product = cosine (normalized)
            self._faiss.add(emb)

    def _dense(self, query: str, n: int) -> list[tuple[int, float]]:
        self._ensure_dense()
        q = _get_embedder().encode([QUERY_PREFIX + query], normalize_embeddings=True)
        scores, ids = self._faiss.search(np.asarray(q, dtype="float32"), n)
        return [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i != -1]

    def _sparse(self, query: str, n: int) -> list[tuple[int, float]]:
        q_tokens = _tokenize(query)
        if not q_tokens:
            return []
        scores = self._bm25.get_scores(q_tokens)
        # BM25Plus gives every doc a small floor score; keep only docs sharing a query term.
        vocab = set(q_tokens)
        order = np.argsort(scores)[::-1][:n]
        return [(int(i), float(scores[i])) for i in order
                if vocab & set(_tokenize(self.chunks[i].text))]

    def _pin_exact_ids(self, query: str, ranked: list[tuple[int, float]]) -> list[tuple[int, float]]:
        ids = id_tokens(query)
        if not ids:
            return ranked
        patterns = [re.compile(r"(?<![A-Za-z0-9])" + re.escape(t) + r"(?![A-Za-z0-9])", re.I)
                    for t in ids]
        exact = {i for i, c in enumerate(self.chunks) if any(p.search(c.text) for p in patterns)}
        if not exact or len(exact) > MAX_PINNED:
            return ranked
        scores = dict(ranked)
        pinned = sorted(exact, key=lambda i: -scores.get(i, 0.0))
        return [(i, scores.get(i, 0.0)) for i in pinned] + \
               [(i, s) for i, s in ranked if i not in exact]

    def search(self, query: str, top_k: int | None = None, mode: str | None = None) -> list[Hit]:
        k = top_k or self.cfg.top_k
        mode = mode or self.cfg.mode
        n = min(len(self.chunks), max(k * 4, 20))
        if mode == "dense":
            ranked = self._dense(query, n)
        elif mode == "bm25":
            ranked = self._sparse(query, n)
        else:
            ranked = _rrf([self._dense(query, n), self._sparse(query, n)])
            ranked = self._pin_exact_ids(query, ranked)
        return [Hit(self.chunks[i], score, r + 1) for r, (i, score) in enumerate(ranked[:k])]

    def best_similarity(self, query: str) -> float:
        """Top cosine similarity for a query. The groundability guard uses this."""
        hits = self._dense(query, 1)
        return hits[0][1] if hits else 0.0


def build_index(folder: str | Path, cfg: RetrievalConfig | None = None):
    cfg = cfg or RetrievalConfig()
    pages, inventory = load_folder(folder)
    return Index(chunk_pages(pages, cfg), cfg), inventory


if __name__ == "__main__":
    import sys

    folder, query = sys.argv[1], sys.argv[2]
    index, inventory = build_index(folder)
    for d in inventory:
        print(f"[{d.status:11}] {d.source} ({d.kind}, {d.pages} pages, {d.words} words) {d.note}")
    print(f"\n{len(index.chunks)} chunks. Query: {query}  (ids: {id_tokens(query)})\n")
    for mode in ("bm25", "dense", "hybrid"):
        print(f"--- {mode} ---")
        for h in index.search(query, mode=mode, top_k=3):
            print(f"{h.rank}. [{h.chunk.id}] {h.score:.3f}  {h.chunk.text[:90]}...")