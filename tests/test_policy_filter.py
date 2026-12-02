from desk.policy_filter import filter_policy_hits
from desk.retrieve import Hit


def make_hits():
    ids = [
        "returns.md#1",
        "returns.md#2",
        "returns.md#3",
        "returns.md#4",
        "returns-opened-items.md#1",
        "returns-opened-items.md#2",
        "returns-opened-items.md#3",
        "returns-opened-items.md#4",
    ]
    return [
        Hit(id=chunk_id, doc=chunk_id.split("#")[0],
            text="Policy content", score=1.0)
        for chunk_id in ids
    ]


def test_opened_item_question_excludes_superseded_chunk():
    hits = filter_policy_hits(
        "How many days can opened items be returned?",
        make_hits(),
    )

    ids = {hit.id for hit in hits}

    assert "returns.md#2" not in ids
    assert "returns-opened-items.md#2" in ids
    assert "returns.md#3" in ids


def test_unopened_item_question_keeps_standard_policy():
    hits = filter_policy_hits(
        "What is the return window for unopened items?",
        make_hits(),
    )

    ids = {hit.id for hit in hits}

    assert "returns.md#2" in ids
    assert not any(
        chunk_id.startswith("returns-opened-items.md#")
        for chunk_id in ids
    )


def test_explicit_standard_policy_keeps_older_policy():
    hits = filter_policy_hits(
        "What restocking fee applies under the standard Returns Policy?",
        make_hits(),
    )

    ids = {hit.id for hit in hits}

    assert "returns.md#2" in ids
    assert "returns-opened-items.md#2" in ids


def test_non_opened_question_keeps_other_policy_chunks():
    hits = filter_policy_hits(
        "How soon must returned items be shipped after an RMA?",
        make_hits(),
    )

    assert len(hits) == len(make_hits())


def test_unsealed_question_uses_newer_policy():
    hits = filter_policy_hits(
        "What rules apply to unsealed products?",
        make_hits(),
    )

    ids = {hit.id for hit in hits}

    assert "returns.md#2" not in ids
    assert "returns-opened-items.md#2" in ids
