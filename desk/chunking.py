"""Ch4: naive fixed-size chunking (Ch5 replaces this with structure-aware chunking)."""
from __future__ import annotations

from dataclasses import dataclass

# D13: the PDF suggests ~500 tokens, but every Meridian policy is < 2000 chars, so that would
# make each document a single chunk. 800 chars (~200 tokens) makes chunking actually happen.
CHUNK_CHARS = 800      # ~200 tokens at ~4 chars/token (same estimate as D9)
OVERLAP_CHARS = 80     # ~20 tokens


@dataclass(frozen=True)
class Chunk:
    doc: str       # file name, e.g. "returns.md"
    index: int     # 1-based position within the document
    text: str

    @property
    def id(self) -> str:
        return f"{self.doc}#{self.index}"      # also the citation label


def chunk_text(text: str, *, size: int = CHUNK_CHARS, overlap: int = OVERLAP_CHARS) -> list[str]:
    """Slide a window of `size` chars, stepping `size - overlap`. Cuts anywhere, on purpose."""
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError("need size > 0 and 0 <= overlap < size")
    chunks: list[str] = []
    start = 0
    while start < len(text):
        piece = text[start:start + size].strip()
        if piece:
            chunks.append(piece)
        if start + size >= len(text):
            break
        start += size - overlap
    return chunks


def chunk_document(doc: str, text: str, *, size: int = CHUNK_CHARS,
                   overlap: int = OVERLAP_CHARS) -> list[Chunk]:
    return [Chunk(doc, i, t) for i, t in enumerate(chunk_text(text, size=size, overlap=overlap), 1)]
