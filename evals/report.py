"""Ch3 accuracy report: compare out/results.jsonl with the gold labels. No API calls."""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

LABELS = Path("evals/labels")
RESULTS = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("out/results.jsonl")


def norm(s: str | None) -> str:
    return re.sub(r"\s+", " ", s or "").strip().lower()


def tokens(s: str | None) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", norm(s)))


def desc_match(a: str | None, b: str | None) -> bool:
    ta, tb = tokens(a), tokens(b)
    return bool(ta and tb) and len(ta & tb) / len(ta | tb) >= 0.5


def items_match(g: dict, p: dict) -> bool:
    if g["sku"] or p["sku"]:
        return g["sku"] == p["sku"]
    return desc_match(g["description"], p["description"])


def pair_requests(gold: list[dict], pred: list[dict]) -> list[tuple[dict, dict]]:
    """Greedy: same intent first, preferring the same order_id. Each request used once."""
    pairs, used = [], set()
    for g in gold:
        best, best_score = None, -1
        for i, p in enumerate(pred):
            if i in used or p["intent"] != g["intent"]:
                continue
            score = 1 + (g["order_id"] == p["order_id"])
            if score > best_score:
                best, best_score = i, score
        if best is not None:
            used.add(best)
            pairs.append((g, pred[best]))
    return pairs


def pair_items(gold: list[dict], pred: list[dict]) -> list[tuple[dict, dict]]:
    pairs, used = [], set()
    for g in gold:
        for i, p in enumerate(pred):
            if i not in used and items_match(g, p):
                used.add(i)
                pairs.append((g, p))
                break
    return pairs


class Tally:
    def __init__(self) -> None:
        self.n = self.hit = 0

    def add(self, ok: bool) -> None:
        self.n += 1
        self.hit += bool(ok)

    def __str__(self) -> str:
        return f"{self.hit}/{self.n} = {self.hit / self.n:.0%}" if self.n else "n/a"


def evaluate(gold_by: dict[str, dict], rows: dict[str, dict]) -> dict:
    m = {k: Tally() for k in ("customer", "urgency", "n_requests", "order_id",
                              "requested_date", "item_qty", "item_unit")}
    intent_pred = intent_gold = intent_hit = 0
    item_pred = item_gold = item_hit = 0
    calib: list[tuple[float, bool]] = []
    missing, not_ok, notes = [], [], []

    for name, gold in sorted(gold_by.items()):
        row = rows.get(name)
        if row is None:
            missing.append(name)
            continue
        if row["status"] != "ok":
            not_ok.append(name)
            continue
        pred = row["order"]
        m["customer"].add(norm(gold["customer"]) == norm(pred["customer"]))
        m["urgency"].add(gold["urgency"] == pred["urgency"])
        m["n_requests"].add(len(gold["requests"]) == len(pred["requests"]))

        gi = Counter(r["intent"] for r in gold["requests"])
        pi = Counter(r["intent"] for r in pred["requests"])
        intent_hit += sum((gi & pi).values())
        intent_gold += sum(gi.values())
        intent_pred += sum(pi.values())

        paired = pair_requests(gold["requests"], pred["requests"])
        paired_ids = {id(p) for _, p in paired}
        for p in pred["requests"]:
            if id(p) not in paired_ids:
                calib.append((p["confidence"], False))      # an extra request is wrong by definition
        for g, p in paired:
            ok_id = g["order_id"] == p["order_id"]
            ok_date = g["requested_date"] == p["requested_date"]
            m["order_id"].add(ok_id)
            m["requested_date"].add(ok_date)
            ip = pair_items(g["line_items"], p["line_items"])
            item_hit += len(ip)
            item_gold += len(g["line_items"])
            item_pred += len(p["line_items"])
            items_ok = len(ip) == len(g["line_items"]) == len(p["line_items"])
            for gi_, pi_ in ip:
                q, u = gi_["quantity"] == pi_["quantity"], gi_["unit"] == pi_["unit"]
                m["item_qty"].add(q)
                m["item_unit"].add(u)
                items_ok &= q and u
            calib.append((p["confidence"], ok_id and ok_date and items_ok))
            if not (ok_id and ok_date and items_ok):
                notes.append(f"{name}: {g['intent']} request differs from gold")
    return {"m": m, "intent": (intent_hit, intent_pred, intent_gold),
            "items": (item_hit, item_pred, item_gold), "calib": calib,
            "missing": missing, "not_ok": not_ok, "notes": notes}


def ratio(a: int, b: int) -> str:
    return f"{a}/{b} = {a / b:.0%}" if b else "n/a"


def render(r: dict) -> str:
    h, p, g = r["intent"]
    ih, ip, ig = r["items"]
    out = ["FIELD-LEVEL ACCURACY (labelled emails with status ok)"]
    for k, t in r["m"].items():
        out.append(f"  {k:<15}{t}")
    out += ["", "INTENT (multiset over requests)",
            f"  precision      {ratio(h, p)}   (of predicted requests, how many right)",
            f"  recall         {ratio(h, g)}   (of gold requests, how many found)",
            "", "LINE ITEMS (matched by SKU, else description overlap)",
            f"  precision      {ratio(ih, ip)}",
            f"  recall         {ratio(ih, ig)}"]
    right = [c for c, ok in r["calib"] if ok]
    wrong = [c for c, ok in r["calib"] if not ok]
    mean = lambda xs: f"{sum(xs) / len(xs):.2f}" if xs else "n/a"
    out += ["", "CONFIDENCE CALIBRATION",
            f"  correct requests   n={len(right):<3} mean confidence {mean(right)}",
            f"  wrong requests     n={len(wrong):<3} mean confidence {mean(wrong)}"]
    if len(wrong) < 3:
        out.append("  (too few errors to say anything about calibration)")
    for label, key in (("MISSING RESULTS", "missing"), ("NOT OK (needs_review/error)", "not_ok"),
                       ("DIFFERENCES", "notes")):
        if r[key]:
            out += ["", f"{label}:"] + [f"  {x}" for x in r[key]]
    return "\n".join(out)


def main() -> int:
    if not RESULTS.exists():
        print(f"{RESULTS} not found. Run: python -m desk.batch", file=sys.stderr)
        return 2
    gold = {f.stem: json.loads(f.read_text(encoding="utf-8")) for f in sorted(LABELS.glob("email_*.json"))}
    rows = {r["email"]: r for r in map(json.loads, RESULTS.read_text(encoding="utf-8").splitlines())}
    print(render(evaluate(gold, rows)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
