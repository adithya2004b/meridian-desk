"""Ingest: idempotency and change handling, with fakes (no model, no database needed)."""
import hashlib

import pytest

from desk.ingest import ingest

LONG = ("Returns must be requested within 30 days of delivery. " * 40)       # ~2000 chars -> 3 chunks


class FakeEmbedder:
    def __init__(self):
        self.embedded: list[str] = []

    def embed_documents(self, texts):
        self.embedded += list(texts)
        return [[b / 255 for b in hashlib.sha1(t.encode()).digest()[:4]] for t in texts]

    def embed_query(self, text):
        return self.embed_documents([text])[0]


class FakeStore:
    def __init__(self):
        self.rows: dict[str, tuple[str, str]] = {}      # id -> (hash, text)

    def hashes(self):
        return {i: h for i, (h, _) in self.rows.items()}

    def upsert(self, chunks, vectors, hashes):
        for c, h in zip(chunks, hashes):
            self.rows[c.id] = (h, c.text)

    def delete(self, ids):
        for i in ids:
            self.rows.pop(i, None)

    def count(self):
        return len(self.rows)


def test_first_run_adds_everything():
    store, emb = FakeStore(), FakeEmbedder()
    s = ingest(store, emb, {"returns.md": LONG, "shipping.md": "Ships in 2 days."})
    assert (s.added, s.updated, s.unchanged, s.removed) == (4, 0, 0, 0)
    assert store.count() == s.total == 4
    assert "returns.md#3" in store.rows


def test_rerun_is_idempotent_and_embeds_nothing():
    store, emb = FakeStore(), FakeEmbedder()
    docs = {"returns.md": LONG, "shipping.md": "Ships in 2 days."}
    ingest(store, emb, docs)
    before, calls = dict(store.rows), len(emb.embedded)
    s = ingest(store, emb, docs)
    assert (s.added, s.updated, s.removed, s.unchanged) == (0, 0, 0, 4)
    assert store.rows == before and len(emb.embedded) == calls and store.count() == 4


def test_edit_re_embeds_only_the_changed_chunk():
    store, emb = FakeStore(), FakeEmbedder()
    ingest(store, emb, {"shipping.md": "Ships in 2 days.", "warranty.md": "One year."})
    emb.embedded.clear()
    s = ingest(store, emb, {"shipping.md": "Ships in 5 days.", "warranty.md": "One year."})
    assert (s.updated, s.unchanged, s.added) == (1, 1, 0)
    assert emb.embedded == ["Ships in 5 days."]


def test_shrinking_or_removing_a_document_deletes_stale_chunks():
    store, emb = FakeStore(), FakeEmbedder()
    ingest(store, emb, {"returns.md": LONG, "old.md": "Obsolete."})
    s = ingest(store, emb, {"returns.md": "Short now."})
    assert (s.removed, s.updated, s.added) == (3, 1, 0)   # returns#2, returns#3, old#1 removed
    assert set(store.rows) == {"returns.md#1"}
    assert store.rows["returns.md#1"][1] == "Short now."


def test_chroma_adapter_roundtrip(tmp_path):
    pytest.importorskip("chromadb")
    from desk.vectorstore import ChromaStore
    store, emb = ChromaStore(tmp_path / "vs"), FakeEmbedder()
    docs = {"returns.md": LONG, "shipping.md": "Ships in 2 days."}
    first = ingest(store, emb, docs)
    again = ingest(ChromaStore(tmp_path / "vs"), emb, docs)      # fresh handle: persisted on disk
    assert first.added == 4 and store.count() == 4
    assert (again.unchanged, again.added, again.updated) == (4, 0, 0)
