"""Accuracy report: known inputs -> known numbers (no network)."""
import copy

from evals.report import evaluate, pair_requests

def li(sku=None, desc=None, qty=None, unit=None):
    return {"sku": sku, "description": desc, "quantity": qty, "unit": unit}

def rq(intent, order_id=None, items=(), date=None, conf=1.0):
    return {"intent": intent, "order_id": order_id, "line_items": list(items),
            "summary": "", "requested_date": date, "confidence": conf}

def order(reqs, customer="Acme", urgency="normal"):
    return {"customer": customer, "urgency": urgency, "requests": reqs}

def row(o, status="ok"):
    return {"email": "x", "status": status, "order": o}

GOLD = {"email_01": order([rq("order", items=[li("MS-FST-0220", qty=20, unit="pack"),
                                              li(desc="brass valves", qty=40)], date="2026-12-05")]),
        "email_02": order([rq("status", "MS-10001"), rq("complaint", "MS-10002")])}

def test_perfect_prediction():
    rows = {k: row(copy.deepcopy(v)) for k, v in GOLD.items()}
    r = evaluate(GOLD, rows)
    assert all(t.hit == t.n for t in r["m"].values())
    assert r["intent"] == (3, 3, 3) and r["items"] == (2, 2, 2)
    assert all(ok for _, ok in r["calib"])

def test_errors_are_counted_separately():
    pred = copy.deepcopy(GOLD)
    pred["email_01"]["requests"][0]["line_items"][0]["quantity"] = 21        # wrong quantity
    pred["email_01"]["requests"][0]["line_items"].append(li(desc="gloves", qty=2))  # extra item
    pred["email_02"]["requests"] = [rq("status", "MS-10001", conf=0.9)]       # missed the complaint
    pred["email_02"]["customer"] = "acme  "                                   # case/space only: still correct
    r = evaluate(GOLD, {k: row(v) for k, v in pred.items()})
    assert str(r["m"]["item_qty"]) == "1/2 = 50%"
    assert r["items"] == (2, 3, 2)                       # 2 right of 3 predicted; 2 of 2 gold found
    assert r["intent"] == (2, 2, 3)                      # precision 100%, recall 67%
    assert str(r["m"]["n_requests"]) == "1/2 = 50%"
    assert str(r["m"]["customer"]) == "2/2 = 100%"

def test_extra_request_counts_as_wrong_in_calibration():
    pred = copy.deepcopy(GOLD)
    pred["email_02"]["requests"].append(rq("other", conf=0.95))
    r = evaluate(GOLD, {k: row(v) for k, v in pred.items()})
    assert (0.95, False) in r["calib"]
    assert r["intent"] == (3, 4, 3)

def test_not_ok_and_missing_are_excluded_not_counted_wrong():
    r = evaluate(GOLD, {"email_01": row(None, status="needs_review")})
    assert r["not_ok"] == ["email_01"] and r["missing"] == ["email_02"]
    assert r["m"]["customer"].n == 0

def test_pairing_prefers_matching_order_id():
    g = [rq("complaint", "MS-10002")]
    p = [rq("complaint", "MS-10001"), rq("complaint", "MS-10002")]
    assert pair_requests(g, p)[0][1]["order_id"] == "MS-10002"
