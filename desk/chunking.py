
"""ch05: Structure-aware Markdown chunking for Meridian policy documents."""
from __future__ import annotations

import re
from dataclasses import dataclass

CHUNK_CHARS = 800
OVERLAP_CHARS = 80


@dataclass(frozen=True)
class Chunk:
    doc: str
    index: int
    text: str
    policy_id: str = "Not specified"
    effective_date: str = "Not specified"
    @property
    def id(self) -> str:
        return f"{self.doc}#{self.index}"


def chunk_text(text: str, *, size: int = CHUNK_CHARS,
               overlap: int = OVERLAP_CHARS) -> list[str]:
    """Legacy fixed-window chunker, retained for compatibility."""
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


def _extract_metadata(doc: str, text: str) -> tuple[str, str, str]:
    title_match = re.search(r"(?m)^#\s+(.+?)\s*$", text)

    policy_match = re.search(
        r"(?im)^\*\*Policy ID:\*\*\s*(.+?)\s*$", text
    )

    date_match = re.search(
        r"(?im)^\*\*Effective date:\*\*\s*(.+?)\s*$", text
    )

    title = title_match.group(1).strip() if title_match else (
        doc.removesuffix(".md").replace("-", " ").title()
    )

    policy_id = policy_match.group(1).strip() if policy_match else "Not specified"
    effective_date = date_match.group(1).strip() if date_match else "Not specified"

    return title, policy_id, effective_date




def _extract_sections(text: str) -> list[tuple[str, str]]:
    """Split at H2 headings. H3 headings remain inside their H2 section."""
    sections: list[tuple[str, list[str]]] = []
    current_name = "General"
    current_lines: list[str] = []

    for line in text.splitlines():
        if re.match(r"^##\s+", line):
            if current_lines:
                sections.append((current_name, current_lines))
            current_name = re.sub(r"^##\s+", "", line).strip()
            current_lines = []
            continue

        # Document-level metadata belongs in the context header, not the body.
        if re.match(r"^#\s+", line):
            continue
        if re.match(r"^\*\*(Policy ID|Effective date|Owner):\*\*", line, re.I):
            continue

        current_lines.append(line)

    if current_lines:
        sections.append((current_name, current_lines))

    # Remove empty sections while preserving their order.
    return [
        (name, "\n".join(lines).strip())
        for name, lines in sections
        if "\n".join(lines).strip()
    ]


def _is_table_start(lines: list[str], index: int) -> bool:
    if index + 1 >= len(lines):
        return False
    return (
        "|" in lines[index]
        and re.match(r"^\s*\|?[\s:|-]+\|[\s:|-]*$", lines[index + 1]) is not None
    )


def _is_list_item(line: str) -> bool:
    return re.match(r"^\s*(?:[-*+]|\d+[.)])\s+", line) is not None


def _blocks(section_text: str) -> list[tuple[str, str]]:
    """Identify paragraphs, lists, tables and fenced code as separate blocks."""
    lines = section_text.splitlines()
    result: list[tuple[str, str]] = []
    i = 0

    while i < len(lines):
        if not lines[i].strip():
            i += 1
            continue

        # Keep fenced code blocks intact.
        if re.match(r"^\s*(```|~~~)", lines[i]):
            fence = re.match(r"^\s*(```|~~~)", lines[i]).group(1)
            block = [lines[i]]
            i += 1
            while i < len(lines):
                block.append(lines[i])
                if re.match(rf"^\s*{re.escape(fence)}", lines[i]):
                    i += 1
                    break
                i += 1
            result.append(("protected", "\n".join(block)))
            continue

        # Keep Markdown tables intact.
        if _is_table_start(lines, i):
            block = [lines[i], lines[i + 1]]
            i += 2
            while i < len(lines) and lines[i].strip() and "|" in lines[i]:
                block.append(lines[i])
                i += 1
            result.append(("protected", "\n".join(block)))
            continue

        # Keep consecutive list items and their continuation lines together.
        if _is_list_item(lines[i]):
            block = [lines[i]]
            i += 1
            while i < len(lines):
                if not lines[i].strip():
                    if i + 1 < len(lines) and _is_list_item(lines[i + 1]):
                        block.append(lines[i])
                        i += 1
                        continue
                    break
                if _is_list_item(lines[i]) or lines[i].startswith(("  ", "\t")):
                    block.append(lines[i])
                    i += 1
                    continue
                break
            result.append(("protected", "\n".join(block).strip()))
            continue

        # Otherwise collect a paragraph until the next block boundary.
        block = [lines[i]]
        i += 1
        while i < len(lines) and lines[i].strip():
            if (
                re.match(r"^\s*(```|~~~)", lines[i])
                or _is_list_item(lines[i])
                or _is_table_start(lines, i)
            ):
                break
            block.append(lines[i])
            i += 1
        result.append(("paragraph", "\n".join(block).strip()))

    return result


def _split_oversized_paragraph(text: str, budget: int) -> list[str]:
    """Split long paragraphs at sentence boundaries, then word boundaries."""
    if len(text) <= budget:
        return [text]

    sentences = re.split(r"(?<=[.!?])\s+", text)
    pieces: list[str] = []
    current = ""

    for sentence in sentences:
        if len(sentence) > budget:
            if current:
                pieces.append(current)
                current = ""

            words = sentence.split()
            word_piece = ""
            for word in words:
                candidate = f"{word_piece} {word}".strip()
                if len(candidate) <= budget:
                    word_piece = candidate
                else:
                    if word_piece:
                        pieces.append(word_piece)
                    # Last resort: split an unusually long individual token.
                    while len(word) > budget:
                        pieces.append(word[:budget])
                        word = word[budget:]
                    word_piece = word
            if word_piece:
                pieces.append(word_piece)
            continue

        candidate = f"{current} {sentence}".strip()
        if len(candidate) <= budget:
            current = candidate
        else:
            if current:
                pieces.append(current)
            current = sentence

    if current:
        pieces.append(current)

    return pieces


def _make_section_chunks(
    section_text: str, header: str, size: int
) -> list[str]:
    header_length = len(header) + 2
    budget = max(1, size - header_length)
    blocks = _blocks(section_text)

    chunks: list[str] = []
    current: list[str] = []
    current_length = 0

    def flush() -> None:
        nonlocal current, current_length
        if current:
            chunks.append(header + "\n\n" + "\n\n".join(current))
            current = []
            current_length = 0

    for block_type, block_text in blocks:
        parts = (
            _split_oversized_paragraph(block_text, budget)
            if block_type == "paragraph"
            else [block_text]
        )

        for part in parts:
            added_length = len(part) + (2 if current else 0)
            if current and current_length + added_length > budget:
                flush()

            # Tables, lists and code blocks stay intact even if oversized.
            current.append(part)
            current_length += len(part) + (2 if len(current) > 1 else 0)

            if current_length > budget:
                flush()

    flush()
    return chunks


def chunk_document(
    doc: str,
    text: str,
    *,
    size: int = CHUNK_CHARS,
    overlap: int = OVERLAP_CHARS,
) -> list[Chunk]:
    """Create context-rich chunks, primarily one per H2 section.

    `overlap` remains in the signature for compatibility with the previous
    implementation. Structural chunks use section and block boundaries
    instead of fixed character overlap.
    """
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError("need size > 0 and 0 <= overlap < size")

    title, policy_id, effective_date = _extract_metadata(doc, text)
    sections = _extract_sections(text)
    output: list[Chunk] = []

    for section_name, section_text in sections:
        header = (
            f"Document: {title}\n"
            f"Section: {section_name}\n"
            f"Effective date: {effective_date}"
        )
        for chunk_text_value in _make_section_chunks(section_text, header, size):
            output.append(
                Chunk(
                    doc=doc,
                    index=len(output) + 1,
                    text=chunk_text_value,
                    policy_id=policy_id,
                    effective_date=effective_date,
                )
            )

    return output
