import pytest

from forgeai.retrieval import Page, build_index, chunk_pages, id_tokens, load_folder
from forgeai.schemas import RetrievalConfig


def _make_docs(tmp_path):
    (tmp_path / "leave.md").write_text(
        "Employees get 24 days of annual leave. Unused leave carries over up to 10 days.",
        encoding="utf-8")
    (tmp_path / "travel.txt").write_text(
        "Shore staff may claim travel allowance of 500 rupees per day.", encoding="utf-8")
    (tmp_path / "parts.csv").write_text(
        "part_no,name,price\nP-4471,Fuel injector,12000\nP-9902,Piston ring,3500\n",
        encoding="utf-8")
    (tmp_path / "broken.pdf").write_bytes(b"not really a pdf")
    (tmp_path / "image.png").write_bytes(b"\x89PNG")


def test_inventory_never_crashes(tmp_path):
    _make_docs(tmp_path)
    _, inventory = load_folder(tmp_path)
    status = {d.source: d.status for d in inventory}
    assert status["leave.md"] == "ok"
    assert status["parts.csv"] == "ok"
    assert status["broken.pdf"] == "error"
    assert status["image.png"] == "unsupported"


def test_csv_rows_are_atomic(tmp_path):
    _make_docs(tmp_path)
    index, _ = build_index(tmp_path)
    csv_chunks = [c for c in index.chunks if c.source == "parts.csv"]
    assert len(csv_chunks) == 2
    assert csv_chunks[0].id == "parts.csv#r1"


def test_chunks_respect_size_and_overlap():
    text = " ".join(f"Sentence number {i} is here." for i in range(200))  # 1000 words
    cfg = RetrievalConfig(chunk_size=100, chunk_overlap=20)
    chunks = chunk_pages([Page("doc.md", None, text)], cfg)
    assert len(chunks) > 1
    assert all(len(c.text.split()) <= 100 for c in chunks)
    first, second = chunks[0].text.split(), chunks[1].text.split()
    assert first[-20:] == second[:20]  # overlap carried over


def test_bm25_finds_exact_part_number(tmp_path):
    _make_docs(tmp_path)
    index, _ = build_index(tmp_path)
    hits = index.search("price of P-4471", mode="bm25", top_k=1)
    assert hits[0].chunk.id == "parts.csv#r1"


def test_bm25_works_on_single_document(tmp_path):
    (tmp_path / "only.md").write_text("Employees get 24 days of annual leave.", encoding="utf-8")
    index, _ = build_index(tmp_path)
    hits = index.search("annual leave days", mode="bm25", top_k=1)
    assert hits, "BM25 must return a hit even when the corpus has one chunk"


def test_bm25_ignores_chunks_with_no_shared_words(tmp_path):
    (tmp_path / "a.md").write_text("Annual leave is 24 days.", encoding="utf-8")
    (tmp_path / "b.md").write_text("Fuel injector costs 12000.", encoding="utf-8")
    index, _ = build_index(tmp_path)
    hits = index.search("annual leave", mode="bm25", top_k=5)
    assert [h.chunk.source for h in hits] == ["a.md"]


def test_id_tokens_detects_identifiers_only():
    assert id_tokens("lead time for ME-2679") == ["ME-2679"]
    assert id_tokens("how many days of annual leave") == []
    assert id_tokens("24 days leave") == []  # pure numbers are not IDs


def test_hybrid_pins_exact_part_number(tmp_path):
    pytest.importorskip("sentence_transformers")
    _make_docs(tmp_path)
    index, _ = build_index(tmp_path)
    hits = index.search("what is the price of P-9902", mode="hybrid", top_k=3)
    assert hits[0].chunk.id == "parts.csv#r2"