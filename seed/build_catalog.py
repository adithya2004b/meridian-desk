"""Generate data/catalog.csv: 200 Meridian products, deterministic (fixed seed).

Run from the repo root:  python seed/build_catalog.py
"""
import csv
import itertools
import json
import random
from pathlib import Path

SEED = 42
PER_CATEGORY = 20
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "catalog.csv"

# Each category: dims map attribute -> {value: price multiplier}.
# One product = one combination of values. Price = base x multipliers x small noise.
CATEGORIES: list[dict] = [
    {"code": "VLV", "name": "Valves", "hazardous": False, "base": 900,
     "template": "{material} {type} Valve {size_in}in",
     "dims": {"type": {"Ball": 1.0, "Gate": 1.2, "Check": 1.1, "Butterfly": 1.4},
              "material": {"Brass": 1.0, "Stainless Steel": 1.8, "Cast Iron": 0.8, "PVC": 0.4},
              "size_in": {0.5: 0.5, 1: 0.8, 2: 1.6, 3: 2.6}}},
    {"code": "PIP", "name": "Pipe Fittings", "hazardous": False, "base": 180,
     "template": "{material} {type} {size_in}in",
     "dims": {"type": {"Elbow 90°": 1.0, "Tee": 1.2, "Coupling": 0.8, "Reducer": 1.1, "Union": 1.5},
              "material": {"Stainless": 2.0, "Galvanised": 1.0, "PVC": 0.3},
              "size_in": {0.5: 0.6, 1: 1.0, 2: 1.9}}},
    {"code": "FST", "name": "Fasteners", "hazardous": False, "base": 450,
     "template": "{type} {thread} {finish} (pack of 100)",
     "dims": {"type": {"Hex Bolt": 1.0, "Socket Cap Screw": 1.3, "Hex Nut": 0.4, "Flat Washer": 0.2},
              "thread": {"M8": 0.7, "M10": 1.0, "M12": 1.4, "M16": 2.2},
              "finish": {"Zinc": 1.0, "Stainless": 2.1}}},
    {"code": "PPE", "name": "Safety Gear", "hazardous": False, "base": 350,
     "template": "{item} Size {size}",
     "dims": {"item": {"Heat-Resistant Gloves": 1.6, "Cut-Resistant Gloves": 1.2,
                       "Nitrile Gloves (box of 100)": 1.0, "Coveralls": 2.4,
                       "Hi-Vis Vest": 0.9, "Safety Boots": 6.0, "Welding Jacket": 5.0},
              "size": {"S": 1.0, "M": 1.0, "L": 1.0, "XL": 1.05}}},
    {"code": "HYD", "name": "Hydraulics", "hazardous": False, "base": 1200,
     "template": "{type} {size_in}in {rating_bar} bar",
     "dims": {"type": {"Hydraulic Hose 2m": 1.0, "Quick Coupler": 0.6,
                       "Hydraulic Filter": 0.9, "Pressure Gauge": 0.8},
              "size_in": {"1/4": 0.8, "3/8": 1.0, "1/2": 1.3},
              "rating_bar": {210: 1.0, 350: 1.5}}},
    {"code": "ELC", "name": "Electrical", "hazardous": False, "base": 2500,
     "template": "{type} {conductor_mm2}mm² (100m)",
     "dims": {"type": {"Flexible Cable 2-core": 0.8, "Industrial Cable 3-core": 1.0,
                       "Industrial Cable 4-core": 1.3, "Armoured Cable 4-core": 2.2},
              "conductor_mm2": {1.5: 0.7, 2.5: 1.0, 4: 1.5, 6: 2.1, 10: 3.2}}},
    {"code": "TOL", "name": "Tools", "hazardous": False, "base": 1500,
     "template": "{grade} {tool}",
     "dims": {"tool": {"Torque Wrench": 2.5, "Pipe Wrench": 0.7, "Adjustable Spanner": 0.4,
                       "Socket Set": 1.6, "Angle Grinder": 2.2, "Cordless Drill": 3.5,
                       "Impact Driver": 3.0},
              "grade": {"Standard": 1.0, "Heavy Duty": 1.6, "Professional": 2.3}}},
    {"code": "CHM", "name": "Chemicals", "hazardous": True, "base": 400,
     "template": "{product} {pack}",
     "dims": {"product": {"Degreaser Solvent": 1.0, "Industrial Adhesive": 1.6,
                          "Thread Sealant": 1.3, "Anti-Corrosion Coating": 1.1, "Cutting Oil": 0.9},
              "pack": {"1L": 1.0, "5L": 4.2, "20L": 15.0, "200L drum": 130.0}}},
    {"code": "BRG", "name": "Bearings", "hazardous": False, "base": 220,
     "template": "Ball Bearing {series}-{seal}",
     "dims": {"series": {6201: 0.8, 6202: 0.9, 6203: 1.0, 6204: 1.2,
                         6205: 1.4, 6206: 1.7, 6305: 2.0, 6306: 2.4},
              "seal": {"2RS": 1.1, "ZZ": 1.0, "Open": 0.85}}},
    {"code": "PMP", "name": "Pumps", "hazardous": False, "base": 9000,
     "template": "{type} {power_hp}HP",
     "dims": {"type": {"Centrifugal Pump": 1.0, "Submersible Pump": 1.3,
                       "Diaphragm Pump": 1.6, "Gear Pump": 1.4},
              "power_hp": {0.5: 0.6, 1: 1.0, 2: 1.7, 3: 2.3, 5: 3.5}}},
]

# Products later challenges refer to by SKU: must exist with fixed values.
ANCHORS = {
    # MS-VLV-0200: Ch3 "2-inch brass valve", Ch4 exact-SKU search, Ch5 "340 units at ₹1,875".
    "VLV": {"name": "Brass Ball Valve 2in", "index": 10, "unit_price": 1875.0},
}


def candidates(cat: dict) -> list[dict]:
    """Every combination of the category's attribute values, with its price multiplier."""
    names = list(cat["dims"])
    out = []
    for combo in itertools.product(*(cat["dims"][n].items() for n in names)):
        attrs = {n: value for n, (value, _) in zip(names, combo)}
        mult = 1.0
        for _, m in combo:
            mult *= m
        out.append({"name": cat["template"].format(**attrs), "attrs": attrs, "mult": mult})
    return out


def pick(cat: dict, rng: random.Random) -> list[dict]:
    pool = candidates(cat)
    if len(pool) < PER_CATEGORY:
        raise ValueError(f"{cat['code']}: only {len(pool)} combinations, need {PER_CATEGORY}")
    rng.shuffle(pool)
    chosen = pool[:PER_CATEGORY]
    anchor = ANCHORS.get(cat["code"])
    if anchor:
        item = next((p for p in pool if p["name"] == anchor["name"]), None)
        if item is None:
            raise ValueError(f"anchor {anchor['name']!r} cannot be generated by {cat['code']}")
        if item in chosen:
            chosen.remove(item)
        else:
            chosen.pop()
        chosen.insert(anchor["index"], item)
    return chosen


def price(base: float, mult: float, rng: random.Random) -> float:
    raw = base * mult * rng.uniform(0.92, 1.08)
    return max(5.0, round(raw / 5) * 5.0)  # nearest ₹5, like real price lists


def stock(rng: random.Random) -> int:
    r = rng.random()
    if r < 0.12:
        return 0                       # out of stock
    if r < 0.27:
        return rng.randint(1, 20)      # low stock
    return rng.randint(21, 600)


def build(rng: random.Random) -> list[dict]:
    rows = []
    for cat in CATEGORIES:
        anchor = ANCHORS.get(cat["code"])
        for i, p in enumerate(pick(cat, rng)):
            unit_price = price(cat["base"], p["mult"], rng)  # always draw: keeps rng sequence stable
            if anchor and i == anchor["index"]:
                unit_price = anchor["unit_price"]
            rows.append({
                "sku": f"MS-{cat['code']}-{100 + 10 * i:04d}",
                "name": p["name"],
                "category": cat["name"],
                "unit_price": f"{unit_price:.2f}",
                "stock": stock(rng),
                "hazardous": str(cat["hazardous"]).lower(),
                "specs": json.dumps(p["attrs"], sort_keys=True, ensure_ascii=False),
            })
    return rows


def main() -> None:
    rows = build(random.Random(SEED))
    for field in ("sku", "name"):
        values = [r[field] for r in rows]
        if len(set(values)) != len(values):
            raise ValueError(f"duplicate {field} values in generated catalog")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    out_of_stock = sum(r["stock"] == 0 for r in rows)
    hazardous = sum(r["hazardous"] == "true" for r in rows)
    print(f"wrote {len(rows)} products to {OUT.relative_to(ROOT)} "
          f"| out of stock: {out_of_stock} | hazardous: {hazardous}")


if __name__ == "__main__":
    main()
