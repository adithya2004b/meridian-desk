import pytest

from desk.chunking import chunk_document, chunk_text


def test_short_text_is_one_chunk():
    assert chunk_text("hello world", size=100, overlap=10) == ["hello world"]


def test_empty_and_whitespace_give_no_chunks():
    assert chunk_text("") == [] and chunk_text("   \n  ") == []


def test_consecutive_chunks_overlap():
    text = "".join(chr(97 + i % 26) for i in range(500))
    a, b = chunk_text(text, size=200, overlap=50)[:2]
    assert a[-50:] == b[:50]


def test_nothing_is_lost_and_tail_is_included():
    text = "0123456789" * 95 + "END"
    chunks = chunk_text(text, size=200, overlap=40)
    assert chunks[0].startswith(text[:20]) and chunks[-1].endswith("END")
    assert all(len(c) <= 200 for c in chunks)



def test_ids_are_stable_one_based_citation_labels():
    text = "x" * 450

    chunks = chunk_document("returns.md", text, size=200, overlap=50)

    assert [c.id for c in chunks] == [
        f"returns.md#{i}" for i in range(1, 5)
    ]
    assert chunks == chunk_document(
        "returns.md", text, size=200, overlap=50
    )

    # Each chunk contains the document context header.
    assert all("Document: Returns" in c.text for c in chunks)

    # No characters are lost when splitting this unbroken paragraph.
    bodies = [c.text.split("\n\n", 1)[1] for c in chunks]
    assert "".join(bodies) == text



@pytest.mark.parametrize("size, overlap", [(0, 0), (100, 100), (100, -1), (-5, 0)])
def test_bad_parameters_rejected(size, overlap):
    with pytest.raises(ValueError):
        chunk_text("abc", size=size, overlap=overlap)


def test_h2_sections_get_separate_chunks_and_h3_stays_inside():
    text = """# Returns Policy

**Policy ID:** RET-001
**Effective date:** 2026-01-15
**Owner:** Operations

## 1. Eligibility

Customers can return eligible products within 30 days.

### 1.1 Conditions

Products must be unused and in original packaging.

## 2. Refunds

Approved refunds are processed within 5 business days.
"""

    chunks = chunk_document("returns.md", text)

    assert len(chunks) == 2
    assert "Section: 1. Eligibility" in chunks[0].text
    assert "### 1.1 Conditions" in chunks[0].text
    assert "Section: 2. Refunds" in chunks[1].text

    for chunk in chunks:
        assert "Document: Returns Policy" in chunk.text
        assert "Effective date: 2026-01-15" in chunk.text


def test_table_is_kept_intact_even_when_oversized():
    table = """| Product | Description |
|---|---|
| Product A | """ + ("Detailed product information " * 40) + """|
| Product B | Another product description |"""

    text = f"""# Product Policy

**Effective date:** 2026-01-01

## 1. Products

{table}
"""

    chunks = chunk_document("products.md", text, size=200)

    assert len(chunks) == 1
    assert "| Product | Description |" in chunks[0].text
    assert "| Product B | Another product description |" in chunks[0].text


def test_oversized_paragraph_splits_and_repeats_context():
    paragraph = " ".join(
        f"Sentence number {i} explains an important policy requirement."
        for i in range(1, 6)
    )

    text = f"""# Returns Policy

**Effective date:** 2026-01-15

## 1. Requirements

{paragraph}
"""

    chunks = chunk_document("returns.md", text, size=180)

    assert len(chunks) > 1
    assert all("Document: Returns Policy" in c.text for c in chunks)
    assert all("Section: 1. Requirements" in c.text for c in chunks)
    assert all("Effective date: 2026-01-15" in c.text for c in chunks)

    reconstructed = " ".join(
        c.text.split("\n\n", 1)[1] for c in chunks
    )
    assert reconstructed == paragraph


def test_document_without_h2_uses_general_section():
    text = """# Shipping Policy

Ships within 2 business days.
"""

    chunks = chunk_document("shipping.md", text)

    assert len(chunks) == 1
    assert "Document: Shipping Policy" in chunks[0].text
    assert "Section: General" in chunks[0].text
    assert "Effective date: Not specified" in chunks[0].text
    assert "Ships within 2 business days." in chunks[0].text
