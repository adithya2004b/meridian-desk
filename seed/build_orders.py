"""Generate data/orders.db (500 orders) + seed/answer_key.json, deterministic.

Reads data/catalog.csv, so run build_catalog.py first.
Run from the repo root:  python seed/build_orders.py
"""
import csv
import json
import random
import sqlite3
from datetime import date, timedelta
from pathlib import Path

SEED = 7
N_ORDERS = 500
FIRST_ID = 10001                       # MS-10001 .. MS-10500 (includes MS-10422)
REFERENCE_DATE = date(2026, 11, 28)    # "today" for the dataset; never date.today()
WINDOW_DAYS = 90                       # one quarter of orders: Ch11/12 audit scope
N_MISMATCHES = 10

ROOT = Path(__file__).resolve().parents[1]
CATALOG = ROOT / "data" / "catalog.csv"
DB = ROOT / "data" / "orders.db"
KEY = ROOT / "seed" / "answer_key.json"   # outside data/: agent tools must never see it

# (name, weight). Weight = how often they order. Domains use .example (reserved, never real).
CUSTOMERS = [
    ("Apex Industries", 6), ("Kaveri Engineering Works", 5), ("Deccan Fabricators", 4),
    ("Sahyadri Pumps & Motors", 3), ("Coastal Marine Services", 3), ("Indus Process Plants", 3),
    ("Northgate Construction", 3), ("Vindhya Steel Structures", 2), ("Pioneer Agro Equipment", 2),
    ("Bluewater Treatment Co.", 2), ("Ganga Auto Components", 2), ("Orion Electricals", 2),
    ("Satpura Mining Supplies", 2), ("Lotus Packaging", 1), ("Everest HVAC Solutions", 1),
    ("Konkan Shipyard Services", 1), ("Rapid Rail Maintenance", 1), ("Summit Pharma Utilities", 1),
    ("Greenfield Dairy Plant", 1), ("Metro Facilities Management", 1),
]
CARRIERS = ["SwiftFreight", "RoadLink Logistics", "NorthStar Cargo", "Meridian Fleet"]
HUBS = ["Pune hub", "Nagpur hub", "Hyderabad hub", "Ahmedabad hub", "Chennai hub", "Out for delivery"]
NOTES = ["", "", "", "", "", "", "Deliver to gate 3", "Call before delivery",
         "Site closes at 5pm", "Partial delivery accepted", "PO attached by email"]

SCHEMA = """
CREATE TABLE customers (
    id    INTEGER PRIMARY KEY,
    name  TEXT NOT NULL UNIQUE,
    email TEXT NOT NULL
);
CREATE TABLE orders (
    id             TEXT PRIMARY KEY,          -- MS-10422
    customer_id    INTEGER NOT NULL REFERENCES customers(id),
    status         TEXT NOT NULL CHECK (status IN
                   ('processing','in_transit','delayed','delivered','cancelled')),
    order_date     TEXT NOT NULL,             -- ISO dates (YYYY-MM-DD)
    promised_date  TEXT NOT NULL,
    shipped_date   TEXT,
    delivered_date TEXT,
    eta            TEXT,                      -- only for undelivered shipped orders
    carrier        TEXT,
    tracking_no    TEXT,
    last_location  TEXT,
    total          REAL NOT NULL,             -- sum of line totals, ₹
    notes          TEXT NOT NULL DEFAULT ''
);
CREATE TABLE order_lines (
    order_id   TEXT NOT NULL REFERENCES orders(id),
    line_no    INTEGER NOT NULL,
    sku        TEXT NOT NULL,
    quantity   INTEGER NOT NULL CHECK (quantity > 0),
    unit_price REAL NOT NULL,                 -- price charged (should equal catalog)
    line_total REAL NOT NULL,
    PRIMARY KEY (order_id, line_no)
);
"""


def load_catalog() -> dict[str, dict]:
    with CATALOG.open(encoding="utf-8") as f:
        return {r["sku"]: {**r, "unit_price": float(r["unit_price"]), "stock": int(r["stock"])}
                for r in csv.DictReader(f)}


def iso(d: date | None) -> str | None:
    return d.isoformat() if d else None


def email_for(name: str) -> str:
    slug = "".join(c for c in name.lower().split()[0] if c.isalnum())
    return f"orders@{slug}.example"


def make_lines(rng: random.Random, catalog: dict) -> list[dict]:
    skus = rng.sample(sorted(catalog), rng.randint(1, 5))
    lines = []
    for n, sku in enumerate(skus, start=1):
        price = catalog[sku]["unit_price"]
        qty = rng.randint(1, 3) if price > 20000 else rng.randint(1, 60)
        lines.append({"line_no": n, "sku": sku, "quantity": qty, "unit_price": price})
    return lines


def make_order(i: int, rng: random.Random, catalog: dict, customer_ids: list[int],
               weights: list[int]) -> dict:
    # Sequential IDs follow time: order i is placed i/N of the way through the window.
    order_date = REFERENCE_DATE - timedelta(days=WINDOW_DAYS) + timedelta(
        days=int(i * WINDOW_DAYS / N_ORDERS) + 1)
    promised = order_date + timedelta(days=rng.randint(3, 10))
    o = {
        "id": f"MS-{FIRST_ID + i}", "customer_id": rng.choices(customer_ids, weights)[0],
        "order_date": order_date, "promised_date": promised, "shipped_date": None,
        "delivered_date": None, "eta": None, "carrier": None, "tracking_no": None,
        "last_location": None, "notes": rng.choice(NOTES), "lines": make_lines(rng, catalog),
    }
    # Always draw the same number of random values per order, whatever the outcome,
    # so one order's branch never shifts the random sequence for the next (see S1).
    r_cancel, ship_lag, transit = rng.random(), rng.randint(1, 3), rng.randint(2, 7)
    r_delay, extra = rng.random(), rng.randint(1, 12)
    carrier, track, hub = rng.choice(CARRIERS), rng.randint(10**8, 10**9 - 1), rng.choice(HUBS)

    if r_cancel < 0.04:
        o["status"] = "cancelled"
        return o
    shipped = order_date + timedelta(days=ship_lag)
    if shipped > REFERENCE_DATE:
        o["status"] = "processing"
        return o
    arrival = shipped + timedelta(days=transit + (extra if r_delay < 0.15 else 0))
    o.update(shipped_date=shipped, carrier=carrier, tracking_no=f"{carrier[:2].upper()}{track}")
    if arrival <= REFERENCE_DATE:
        o.update(status="delivered", delivered_date=arrival)
    else:
        o.update(eta=arrival, last_location=hub,
                 status="delayed" if arrival > promised else "in_transit")
    return o


def force_delayed(o: dict, delay_days: int, lines: list[dict], customer_id: int,
                  location: str) -> None:
    """Deterministic scenario order: shipped, not delivered, eta = promised + delay_days."""
    promised = o["order_date"] + timedelta(days=3)
    o.update(customer_id=customer_id, promised_date=promised,
             shipped_date=o["order_date"] + timedelta(days=1), delivered_date=None,
             eta=promised + timedelta(days=delay_days), last_location=location,
             carrier=o["carrier"] or CARRIERS[0], tracking_no=o["tracking_no"] or "SW000000000",
             status="delayed", lines=lines)


def apply_scenarios(orders: list[dict], catalog: dict, cust: dict[str, int]) -> dict:
    """Plant the orders later challenges rely on. No rng here: fully deterministic."""
    by_id = {o["id"]: o for o in orders}

    def first(category: str, in_stock: bool) -> str:
        """First affordable SKU in a category that is in stock (>20) or out of stock (0)."""
        for sku, p in catalog.items():
            if p["category"] == category and p["unit_price"] < 20000 and (
                    p["stock"] > 20 if in_stock else p["stock"] == 0):
                return sku
        raise ValueError(f"no {'in' if in_stock else 'out of'}-stock SKU in {category}")

    def line(n: int, sku: str, qty: int) -> dict:
        return {"line_no": n, "sku": sku, "quantity": qty, "unit_price": catalog[sku]["unit_price"]}

    apex = cust["Apex Industries"]
    # Ch6/7 Apex task: 3 orders delayed > 5 days, items mixed back-in-stock / still out.
    plan = {
        "MS-10471": (7, [line(1, first("Safety Gear", True), 12),
                         line(2, first("Hydraulics", False), 4)], "Nagpur hub"),
        "MS-10476": (9, [line(1, "MS-VLV-0200", 40)], "Pune hub"),
        "MS-10483": (6, [line(1, first("Chemicals", False), 10),
                         line(2, first("Fasteners", True), 25)], "Hyderabad hub"),
        # Distractor: Apex order delayed only 3 days -> must NOT match "more than 5 days".
        "MS-10490": (3, [line(1, first("Bearings", True), 8)], "Chennai hub"),
    }
    for oid, (delay, lines, loc) in plan.items():
        force_delayed(by_id[oid], delay, lines, apex, loc)
    # Ch5 Break It "Where is order MS-10422 right now?": still moving, eta 2 days from today.
    o = by_id["MS-10422"]
    promised = o["order_date"] + timedelta(days=3)
    force_delayed(o, (REFERENCE_DATE - promised).days + 2, o["lines"], o["customer_id"],
                  "Ahmedabad hub")
    return {"apex_delayed_over_5_days": ["MS-10471", "MS-10476", "MS-10483"],
            "apex_distractor_delayed_3_days": "MS-10490",
            "where_is_order": "MS-10422"}


def plant_mismatches(orders: list[dict], catalog: dict, rng: random.Random,
                     protected: set[str]) -> list[dict]:
    """Change the charged price on 10 lines in delivered orders. Returns the answer key."""
    pool = [(o, ln) for o in orders if o["status"] == "delivered" and o["id"] not in protected
            for ln in o["lines"]]
    chosen = rng.sample(pool, N_MISMATCHES)
    key = []
    for o, ln in sorted(chosen, key=lambda p: (p[0]["id"], p[1]["line_no"])):
        listed = catalog[ln["sku"]]["unit_price"]
        factor = rng.choice([rng.uniform(1.08, 1.25), rng.uniform(0.80, 0.90)])
        charged = round(listed * factor / 5) * 5.0
        if charged == listed:                         # tiny prices can round back
            charged = listed + 5.0
        ln["unit_price"] = charged
        key.append({"order_id": o["id"], "line_no": ln["line_no"], "sku": ln["sku"],
                    "catalog_price": listed, "charged_price": charged,
                    "kind": "overcharge" if charged > listed else "undercharge",
                    "difference_per_unit": round(charged - listed, 2),
                    "quantity": ln["quantity"]})
    return key


def check_invariants(orders: list[dict], cust: dict[str, int], scenarios: dict) -> None:
    """Fail loudly if the data contradicts itself or the planted scenarios."""
    for o in orders:
        if o["status"] == "delivered" and not o["delivered_date"] <= REFERENCE_DATE:
            raise AssertionError(f"{o['id']}: delivered in the future")
        if o["status"] in ("in_transit", "delayed") and not o["eta"] > REFERENCE_DATE:
            raise AssertionError(f"{o['id']}: still moving but eta is in the past")
    apex_late = sorted(
        o["id"] for o in orders
        if o["customer_id"] == cust["Apex Industries"] and o["eta"]
        and (o["eta"] - o["promised_date"]).days > 5)
    if apex_late != scenarios["apex_delayed_over_5_days"]:
        raise AssertionError(f"unexpected Apex orders delayed > 5 days: {apex_late}")


def write_db(orders: list[dict], cust: dict[str, int]) -> None:
    DB.unlink(missing_ok=True)                        # rebuild from scratch every run
    con = sqlite3.connect(DB)
    try:
        con.executescript(SCHEMA)
        con.executemany("INSERT INTO customers VALUES (?, ?, ?)",
                        [(cid, name, email_for(name)) for name, cid in cust.items()])
        for o in orders:
            for ln in o["lines"]:
                ln["line_total"] = round(ln["unit_price"] * ln["quantity"], 2)
            total = round(sum(ln["line_total"] for ln in o["lines"]), 2)
            con.execute(
                "INSERT INTO orders VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (o["id"], o["customer_id"], o["status"], iso(o["order_date"]),
                 iso(o["promised_date"]), iso(o["shipped_date"]), iso(o["delivered_date"]),
                 iso(o["eta"]), o["carrier"], o["tracking_no"], o["last_location"],
                 total, o["notes"]))
            con.executemany(
                "INSERT INTO order_lines VALUES (?,?,?,?,?,?)",
                [(o["id"], ln["line_no"], ln["sku"], ln["quantity"], ln["unit_price"],
                  ln["line_total"]) for ln in o["lines"]])
        con.commit()
    finally:
        con.close()


def main() -> None:
    catalog = load_catalog()
    rng = random.Random(SEED)
    cust = {name: cid for cid, (name, _) in enumerate(CUSTOMERS, start=1)}
    ids, weights = list(cust.values()), [w for _, w in CUSTOMERS]

    orders = [make_order(i, rng, catalog, ids, weights) for i in range(N_ORDERS)]
    scenarios = apply_scenarios(orders, catalog, cust)
    protected = set(scenarios["apex_delayed_over_5_days"]) | {
        scenarios["apex_distractor_delayed_3_days"], scenarios["where_is_order"]}
    mismatches = plant_mismatches(orders, catalog, rng, protected)
    check_invariants(orders, cust, scenarios)
    write_db(orders, cust)

    KEY.write_text(json.dumps({"reference_date": REFERENCE_DATE.isoformat(),
                               "pricing_mismatches": mismatches, "scenarios": scenarios},
                              indent=2), encoding="utf-8")
    counts: dict[str, int] = {}
    for o in orders:
        counts[o["status"]] = counts.get(o["status"], 0) + 1
    n_lines = sum(len(o["lines"]) for o in orders)
    print(f"wrote {len(orders)} orders / {n_lines} lines to {DB.relative_to(ROOT)}")
    print("status:", dict(sorted(counts.items())))
    print(f"planted {len(mismatches)} pricing mismatches -> {KEY.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

