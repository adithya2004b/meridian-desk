"""Ch4: policies -> chunks -> embeddings -> vector store. Idempotent: re-running changes nothing."""
from __future__ import annotations

import argparse
import hashlib
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, Sequence

from desk.chunking import Chunk, chunk_document

POLICIES_DIR = Path("data/policies")
STORE_DIR = Path("vectorstore")
COLLECTION = "policies"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"


class Embedder(Protocol):
    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...


class Store(Protocol):
    def hashes(self) -> dict[str, str]: ...        # chunk id -> content hash, for everything stored
    def metadata(self) -> dict[str, dict[str, str]]: ...
    def update_metadata(self, chunks: Sequence[Chunk]) -> None: ...
    def upsert(self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]],
               hashes: Sequence[str]) -> None: ...
    def delete(self, ids: Sequence[str]) -> None: ...
    def count(self) -> int: ...



@dataclass(frozen=True)
class IngestStats:
    added: int
    updated: int
    unchanged: int
    removed: int
    total: int


def content_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def load_docs(directory: Path) -> dict[str, str]:
    return {p.name: p.read_text(encoding="utf-8") for p in sorted(directory.glob("*.md"))}


def ingest(store: Store, embedder: Embedder, docs: dict[str, str]) -> IngestStats:
    """Make the store match `docs`. Only new/changed chunks are embedded; stale ones are deleted.

    Idempotent because a chunk's id is stable (doc#n) and upsert replaces by id, so running
    twice cannot create duplicates; unchanged chunks are skipped via their content hash.
    """
    chunks = [c for name in sorted(docs) for c in chunk_document(name, docs[name])]
    wanted = {c.id: content_hash(c.text) for c in chunks}
    stored = store.hashes()
    stored_metadata = store.metadata()

    todo = [c for c in chunks if stored.get(c.id) != wanted[c.id]]

    metadata_updates = [
        c for c in chunks
        if stored.get(c.id) == wanted[c.id]
        and stored_metadata.get(c.id) != {
            "policy_id": c.policy_id,
            "effective_date": c.effective_date,
        }
    ]
    added = sum(c.id not in stored for c in todo)
    stale = [i for i in stored if i not in wanted]          # chunk no longer exists

    if todo:
        vectors = embedder.embed_documents([c.text for c in todo])
        store.upsert(todo, vectors, [wanted[c.id] for c in todo])
    if metadata_updates:
        store.update_metadata(metadata_updates)
    if stale:
        store.delete(stale)
    updated = len(todo) - added + len(metadata_updates)
    unchanged = len(chunks) - len(todo) - len(metadata_updates)

    return IngestStats(
        added, updated, unchanged, len(stale), len(chunks)
    )


def main(argv: list[str] | None = None) -> int:
    from desk.vectorstore import ChromaStore, FastEmbedder

    p = argparse.ArgumentParser(prog="python -m desk.ingest", description="Index data/policies.")
    p.add_argument("--dir", type=Path, default=POLICIES_DIR)
    p.add_argument("--store", type=Path, default=STORE_DIR)
    args = p.parse_args(argv)
    docs = load_docs(args.dir)
    if not docs:
        print(f"no .md files in {args.dir}", file=sys.stderr)
        return 2
    store = ChromaStore(args.store)
    s = ingest(store, FastEmbedder(), docs)
    print(f"{len(docs)} documents -> {s.total} chunks: added={s.added} updated={s.updated} "
          f"unchanged={s.unchanged} removed={s.removed} | store now holds {store.count()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
