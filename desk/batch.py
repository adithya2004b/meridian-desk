"""Ch3: extract every email in a folder and write one JSON line per email."""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from desk.extract import extract_with_repair
from desk.retry import LLMCallFailed
from desk.usage import estimate_cost_usd

EMAILS_DIR = Path("data/emails")
DEFAULT_OUT = Path("out/results.jsonl")


@dataclass
class BatchSummary:
    counts: dict[str, int] = field(default_factory=lambda: {"ok": 0, "needs_review": 0, "error": 0})
    repaired: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float | None = 0.0
    wall_s: float = 0.0

    @property
    def total(self) -> int:
        return sum(self.counts.values())


def process_email(client, model: str, path: Path, prices: tuple[float | None, float | None], *,
                  sleep: Callable[[float], None] = time.sleep,
                  log: Callable[[str], None] = lambda m: print(m, file=sys.stderr)) -> dict:
    """One email -> one JSON-ready record. Never raises for a single email's failure."""
    email_text = path.read_text(encoding="utf-8")
    try:
        r = extract_with_repair(client, model, email_text, sleep=sleep, log=log)
    except LLMCallFailed as exc:
        # The API failed, not the email: mark it re-runnable, keep going with the rest.
        return {"email": path.stem, "status": "error", "reason": f"llm_call_failed: {exc}",
                "order": None, "repairs": 0, "input_tokens": 0, "output_tokens": 0,
                "latency_s": 0.0, "cost_usd": 0.0, "last_raw": None}
    return {
        "email": path.stem,
        "status": r.status,
        "reason": r.reason,
        "order": r.order.model_dump(mode="json") if r.order else None,
        "repairs": r.repairs,
        "input_tokens": r.input_tokens,
        "output_tokens": r.output_tokens,
        "latency_s": round(r.latency_s, 3),
        "cost_usd": estimate_cost_usd(r.input_tokens, r.output_tokens, *prices),
        "last_raw": r.last_raw if r.status == "needs_review" else None,
    }


def run_batch(client, model: str, paths: list[Path], out: Path,
              prices: tuple[float | None, float | None], *,
              sleep: Callable[[float], None] = time.sleep,
              log: Callable[[str], None] = lambda m: print(m, file=sys.stderr)) -> BatchSummary:
    summary = BatchSummary()
    out.parent.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    # Written line by line and flushed: a crash at email 20 still leaves 19 results on disk.
    with out.open("w", encoding="utf-8") as f:
        for i, path in enumerate(paths, 1):
            rec = process_email(client, model, path, prices, sleep=sleep, log=log)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            summary.counts[rec["status"]] += 1
            summary.repaired += rec["repairs"] > 0 and rec["status"] == "ok"
            summary.input_tokens += rec["input_tokens"]
            summary.output_tokens += rec["output_tokens"]
            if summary.cost_usd is not None and rec["cost_usd"] is not None:
                summary.cost_usd += rec["cost_usd"]
            else:
                summary.cost_usd = None
            log(f"[{i:>2}/{len(paths)}] {path.stem}: {rec['status']}"
                + (f" ({rec['reason']})" if rec["reason"] else ""))
    summary.wall_s = time.perf_counter() - start
    return summary


def format_summary(s: BatchSummary, out: Path) -> str:
    cost = f"${s.cost_usd:.4f} (${s.cost_usd / s.total:.5f}/email)" if s.cost_usd is not None and s.total else "n/a"
    return (f"{s.total} emails -> {out}\n"
            f"  ok={s.counts['ok']} (repaired {s.repaired})  needs_review={s.counts['needs_review']}"
            f"  error={s.counts['error']}\n"
            f"  tokens in={s.input_tokens} out={s.output_tokens}  cost={cost}\n"
            f"  wall time={s.wall_s:.1f}s ({s.wall_s / max(s.total, 1):.2f}s/email)")


def main(argv: list[str] | None = None) -> int:
    from desk.config import ConfigError, load_settings
    from desk.llm import make_client

    p = argparse.ArgumentParser(prog="python -m desk.batch",
                                description="Extract every email into a JSONL file.")
    p.add_argument("--emails", type=Path, default=EMAILS_DIR)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--limit", type=int, default=None, help="only the first N emails (smoke test)")
    args = p.parse_args(argv)

    try:
        settings = load_settings()
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 2
    paths = sorted(args.emails.glob("email_*.txt"))[: args.limit]
    if not paths:
        print(f"no email_*.txt files in {args.emails}", file=sys.stderr)
        return 2

    prices = (settings.price_in_per_1m, settings.price_out_per_1m)
    summary = run_batch(make_client(settings), settings.model, paths, args.out, prices)
    print(format_summary(summary, args.out))
    return 3 if summary.counts["error"] else 0


if __name__ == "__main__":
    sys.exit(main())
