"""Challenge 5: evaluate chunk retrieval using Recall@5 and MRR."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from statistics import mean
from typing import Callable, Sequence
from desk.retrieve import retrieve
from desk.policy_filter import filter_policy_hits, is_policy_scoped_query

GOLDEN_SET = Path("evals/retrieval_golden.json")
K = 5


def score_question(
    relevant_ids: Sequence[str],
    retrieved_ids: Sequence[str],
    k: int = K,
) -> dict:
    """Calculate Recall@k and reciprocal rank for one question."""
    if k <= 0:
        raise ValueError("k must be greater than zero")
    if not relevant_ids:
        raise ValueError("each question must have at least one relevant chunk")

    relevant = set(relevant_ids)
    top_k = list(retrieved_ids[:k])

    found = relevant.intersection(top_k)
    recall = len(found) / len(relevant)

    first_rank = next(
        (rank for rank, chunk_id in enumerate(top_k, start=1)
         if chunk_id in relevant),
        None,
    )
    reciprocal_rank = 1 / first_rank if first_rank is not None else 0.0

    return {
        "recall": recall,
        "reciprocal_rank": reciprocal_rank,
        "first_rank": first_rank,
        "found": sorted(found),
    }


def evaluate(
    golden: list[dict],
    search: Callable[[str, int], Sequence[str]],
    k: int = K,
) -> dict:
    """Evaluate all golden questions using a supplied retrieval function."""
    if not golden:
        raise ValueError("golden dataset cannot be empty")

    results = []

    for item in golden:
        retrieved_ids = search(item["question"], k)
        scores = score_question(
            item["relevant_chunk_ids"],
            retrieved_ids,
            k,
        )
        results.append({
            "id": item["id"],
            "question": item["question"],
            "relevant_chunk_ids": item["relevant_chunk_ids"],
            "retrieved_ids": list(retrieved_ids[:k]),
            **scores,
        })

    return {
        "k": k,
        "total_questions": len(results),
        "recall_at_k": mean(r["recall"] for r in results),
        "mrr": mean(r["reciprocal_rank"] for r in results),
        "results": results,
    }


def render(report: dict) -> str:
    """Format the aggregate metrics and per-question results."""
    k = report["k"]
    lines = [
        "RETRIEVAL EVALUATION",
        f"Retriever: {report.get('retriever', 'unspecified')}",
        f"Questions: {report['total_questions']}",
        f"Recall@{k}: {report['recall_at_k']:.3f}",
        f"MRR:       {report['mrr']:.3f}",
        "",
        "PER-QUESTION RESULTS",
    ]

    for result in report["results"]:
        rank = result["first_rank"] or "MISS"
        lines.append(
            f"  Q{result['id']:02} | "
            f"Recall={result['recall']:.2f} | "
            f"First relevant rank={rank} | "
            f"{result['question']}"
        )

    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate Meridian policy retrieval."
    )
    parser.add_argument(
        "--gold",
        type=Path,
        default=GOLDEN_SET,
        help="Path to the retrieval golden dataset.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to save the evaluation report as JSON.",
    )
    parser.add_argument(
        "--retriever",
        choices=["dense", "hybrid"],
        default="dense",
        help="Retrieval strategy to evaluate (default: dense).",
    )
    parser.add_argument(
        "--rerank",
        action="store_true",
        help="Rerank hybrid candidates using a cross-encoder.",
    )
    args = parser.parse_args(argv)
    if args.rerank and args.retriever != "hybrid":
        parser.error("--rerank requires --retriever hybrid")

    if not args.gold.exists():
        print(f"Golden dataset not found: {args.gold}", file=sys.stderr)
        return 2

    try:
        golden = json.loads(args.gold.read_text(encoding="utf-8"))

        if not isinstance(golden, list):
            raise ValueError("golden dataset must be a JSON list")

        ids = [item["id"] for item in golden]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate question IDs found")

        for item in golden:
            if not item["question"].strip():
                raise ValueError(f"question {item['id']} is empty")
            if not item["relevant_chunk_ids"]:
                raise ValueError(
                    f"question {item['id']} has no relevant chunk IDs"
                )

    except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        print(f"Invalid golden dataset: {exc}", file=sys.stderr)
        return 2

    from desk.retrieve import retrieve
    from desk.vectorstore import ChromaStore, FastEmbedder

    store = ChromaStore()
    if store.count() == 0:
        print("Vector store is empty. Run: desk ingest", file=sys.stderr)
        return 2

    embedder = FastEmbedder()

    if args.retriever == "hybrid":
        from desk.hybrid import HybridRetriever

        retriever = HybridRetriever(
            store,
            embedder,
            candidate_k=20,
        )

        if args.rerank:
            from fastembed.rerank.cross_encoder import TextCrossEncoder
            from desk.rerank import RerankingRetriever

            model = TextCrossEncoder(
                model_name="Xenova/ms-marco-MiniLM-L-6-v2"
            )

            retriever = RerankingRetriever(
                retriever,
                model,
                candidate_k=20,
            )

        def search(question: str, k: int) -> list[str]:
            return [
                hit.id
                for hit in retriever.retrieve(question, k=k)
            ]

    else:
        def search(question: str, k: int) -> list[str]:
            candidate_k = (
                store.count()
                if is_policy_scoped_query(question)
                else k
            )

            candidates = retrieve(
                store,
                embedder,
                question,
                k=candidate_k,
            )

            filtered_hits = filter_policy_hits(question, candidates)

            return [hit.id for hit in filtered_hits[:k]]

    report = evaluate(golden, search, k=K)
    report["retriever"] = (
        f"{args.retriever}+rerank"
        if args.rerank
        else args.retriever
    )
    print(render(report))

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(f"\nSaved evaluation report to: {args.output}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
