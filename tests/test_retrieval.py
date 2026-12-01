"""Tests for retrieval evaluation metrics."""
import pytest
import json
from types import SimpleNamespace

from evals.retrieval import evaluate, score_question, main



def test_perfect_retrieval():
    result = score_question(
        ["chunk-a", "chunk-b"],
        ["chunk-a", "chunk-x", "chunk-b"],
    )

    assert result["recall"] == 1.0
    assert result["reciprocal_rank"] == 1.0
    assert result["first_rank"] == 1


def test_partial_recall_and_rank():
    result = score_question(
        ["chunk-a", "chunk-b"],
        ["chunk-x", "chunk-a", "chunk-y"],
    )

    assert result["recall"] == 0.5
    assert result["reciprocal_rank"] == 0.5
    assert result["first_rank"] == 2


def test_no_relevant_chunks_retrieved():
    result = score_question(
        ["chunk-a"],
        ["chunk-b", "chunk-c"],
    )

    assert result["recall"] == 0.0
    assert result["reciprocal_rank"] == 0.0
    assert result["first_rank"] is None


def test_relevant_chunk_outside_top_k_is_missed():
    result = score_question(
        ["chunk-a"],
        ["chunk-b", "chunk-c", "chunk-d"],
        k=2,
    )

    assert result["recall"] == 0.0
    assert result["reciprocal_rank"] == 0.0


def test_evaluate_averages_question_scores():
    golden = [
        {
            "id": 1,
            "question": "Question one?",
            "relevant_chunk_ids": ["chunk-a"],
        },
        {
            "id": 2,
            "question": "Question two?",
            "relevant_chunk_ids": ["chunk-b"],
        },
    ]

    def fake_search(question, k):
        if question == "Question one?":
            return ["chunk-a"]
        return ["chunk-x", "chunk-b"]

    report = evaluate(golden, fake_search)

    assert report["total_questions"] == 2
    assert report["recall_at_k"] == 1.0
    assert report["mrr"] == 0.75


def test_invalid_k_is_rejected():
    with pytest.raises(ValueError):
        score_question(["chunk-a"], ["chunk-a"], k=0)


def test_empty_relevant_ids_are_rejected():
    with pytest.raises(ValueError):
        score_question([], ["chunk-a"])

def test_main_saves_json_report(tmp_path, monkeypatch, capsys):
    gold_path = tmp_path / "gold.json"
    output_path = tmp_path / "results" / "report.json"

    golden = [
        {
            "id": 1,
            "question": "What are the payment terms?",
            "relevant_chunk_ids": ["credit-terms.md#1"],
        }
    ]
    gold_path.write_text(json.dumps(golden), encoding="utf-8")

    class FakeStore:
        def count(self):
            return 1

    monkeypatch.setattr(
        "desk.vectorstore.ChromaStore",
        FakeStore,
    )
    monkeypatch.setattr(
        "desk.vectorstore.FastEmbedder",
        lambda: object(),
    )
    monkeypatch.setattr(
        "desk.retrieve.retrieve",
        lambda store, embedder, question, k: [
            SimpleNamespace(id="credit-terms.md#1")
        ],
    )

    exit_code = main([
        "--gold", str(gold_path),
        "--output", str(output_path),
    ])

    assert exit_code == 0
    assert output_path.exists()

    report = json.loads(output_path.read_text(encoding="utf-8"))
    assert report["total_questions"] == 1
    assert report["recall_at_k"] == 1.0
    assert report["mrr"] == 1.0
    assert "Saved evaluation report" in capsys.readouterr().out
