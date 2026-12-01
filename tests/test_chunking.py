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
    chunks = chunk_document("returns.md", "x" * 450, size=200, overlap=50)
    assert [c.id for c in chunks] == ["returns.md#1", "returns.md#2", "returns.md#3"]
    assert chunks == chunk_document("returns.md", "x" * 450, size=200, overlap=50)


@pytest.mark.parametrize("size, overlap", [(0, 0), (100, 100), (100, -1), (-5, 0)])
def test_bad_parameters_rejected(size, overlap):
    with pytest.raises(ValueError):
        chunk_text("abc", size=size, overlap=overlap)
