"""Check that the seed data exists and every planted trap is really there.

Run from the repo root after generating:  python seed/validate_seed.py
Exit code 0 = all checks pass, 1 = at least one failed.
"""
import csv
import json
import re
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
results: list[tuple[bool, str]] = []


def check(ok: bool, label: str) -> None:
    results.append((bool(ok), label))


def catalog_checks() -> dict[str, dict]:
    rows = list(csv.DictReader((DATA / "catalog.csv").open(encoding="utf-8")))
    cat = {r["sku"]: r for r in rows}
    check(len(rows) == 200, f"catalog has 200 products ({len(rows)})")
    check(len(cat) == len(rows), "catalog SKUs are unique")
    check(all(re.fullmatch(r"MS-[A-Z]{3}-\d{4}", s) for s in cat), "all SKUs match MS-XXX-0000")
    v = cat.get("MS-VLV-0200", {})
    check(v.get("name") == "Brass Ball Valve 2in" and v.get("unit_price") == "1875.00",
          "anchor MS-VLV-0200 = Brass Ball Valve 2in at ₹1,875")
    check(all(json.loads(r["specs"]) for r in rows), "every specs value is valid, non-empty JSON")
    check(any(r["stock"] == "0" for r in rows), "some products are out of stock")
    check({r["category"] for r in rows if r["hazardous"] == "true"} == {"Chemicals"},
          "hazardous flag set exactly on the Chemicals category")
    return cat


def orders_checks(cat: dict[str, dict]) -> None:
    con = sqlite3.connect(DATA / "orders.db")
    q = lambda sql, *a: con.execute(sql, a).fetchall()
    check(q("select count(*) from orders")[0][0] == 500, "orders.db has 500 orders")
    check(not q("select sku from order_lines where sku not in (%s)" % ",".join("?" * len(cat)), *cat),
          "every order line references a real catalog SKU")
    check(q("""select count(*) from orders o where abs(total -
               (select sum(line_total) from order_lines where order_id = o.id)) > 0.001""")[0][0] == 0,
          "every order total equals the sum of its lines")

    mismatches = {(o, n) for o, n, s, p in q("select order_id, line_no, sku, unit_price from order_lines")
                  if float(cat[s]["unit_price"]) != p}
    key = json.loads((ROOT / "seed" / "answer_key.json").read_text(encoding="utf-8"))
    planted = {(m["order_id"], m["line_no"]) for m in key["pricing_mismatches"]}
    check(len(mismatches) == 10 and mismatches == planted,
          f"exactly 10 pricing mismatches, all in the answer key ({len(mismatches)} found)")

    late = [r[0] for r in q("""select o.id from orders o join customers c on c.id = o.customer_id
            where c.name = 'Apex Industries' and o.eta is not null
            and julianday(o.eta) - julianday(o.promised_date) > 5 order by o.id""")]
    check(late == ["MS-10471", "MS-10476", "MS-10483"], f"Apex orders delayed > 5 days: {late}")
    stock = [int(cat[s]["stock"]) for (s,) in q(
        "select sku from order_lines where order_id in ('MS-10471','MS-10476','MS-10483')")]
    check(any(s == 0 for s in stock) and any(s > 0 for s in stock),
          "Apex delayed orders mix in-stock and out-of-stock items")
    row = q("select status, last_location, eta from orders where id = 'MS-10422'")
    check(row and row[0][0] in ("in_transit", "delayed") and row[0][1],
          f"MS-10422 is moving and has a location {row}")
    con.close()


def policy_checks() -> None:
    docs = {p.name: p.read_text(encoding="utf-8") for p in sorted((DATA / "policies").glob("*.md"))}
    check(10 <= len(docs) <= 15, f"10-15 policy documents ({len(docs)})")
    check(all(re.search(r"\*\*Effective date:\*\* \d{4}-\d{2}-\d{2}", t) for t in docs.values()),
          "every policy has an effective date")
    tables = [n for n, t in docs.items() if re.search(r"^\|.*\|\s*$", t, re.M)]
    check(len(tables) >= 2, f"at least two documents contain tables ({tables})")
    old, new = docs.get("returns.md", ""), docs.get("returns-opened-items.md", "")
    check("2025-04-01" in old and "**30 days**" in old and "15% restocking" in old
          and "2026-08-01" in new and "**14 days**" in new and "20% restocking" in new,
          "returns contradiction present (30 days/15% vs 14 days/20%, different dates)")
    check(re.search(r"\| 250–499 \| 12% \|", docs.get("bulk-pricing.md", "")),
          "bulk table gives 12% for 250-499 units")
    check("more than 5 calendar days" in docs.get("shipping-delays.md", ""), "delay clause §3.2 present")
    check("above ₹5,000" in docs.get("refunds.md", ""), "refund approval threshold ₹5,000 present")


def email_checks(cat: dict[str, dict]) -> None:
    files = sorted((DATA / "emails").glob("email_*.txt"))
    check(len(files) == 30, f"30 emails ({len(files)})")
    con = sqlite3.connect(DATA / "orders.db")
    order_ids = {r[0] for r in con.execute("select id from orders")}
    on_record = {r[0] for r in con.execute("select email from customers")}
    con.close()
    bad_orders, bad_skus, bad_headers, off_record = [], [], [], []
    for f in files:
        text = f.read_text(encoding="utf-8")
        if not all(re.search(rf"^{h}: .+", text, re.M) for h in ("From", "To", "Date", "Subject")):
            bad_headers.append(f.name)
        bad_orders += [(f.name, o) for o in re.findall(r"MS-\d{5}", text) if o not in order_ids]
        bad_skus += [(f.name, s) for s in re.findall(r"MS-[A-Z]{3}-\d{4}", text) if s not in cat]
        sender = re.search(r"^From: .*<(.+?)>", text, re.M)
        if sender and sender.group(1) not in on_record:
            off_record.append(f.name)
    check(not bad_headers, f"every email has From/To/Date/Subject {bad_headers}")
    check(not bad_orders, f"every order ID mentioned exists {bad_orders}")
    check(not bad_skus, f"every SKU mentioned exists {bad_skus}")
    check(off_record == ["email_25.txt"], f"only the confidentiality trap is off-record {off_record}")


def main() -> int:
    cat = catalog_checks()
    orders_checks(cat)
    policy_checks()
    email_checks(cat)
    for ok, label in results:
        print(f"{'PASS' if ok else 'FAIL'}  {label}")
    failed = sum(not ok for ok, _ in results)
    print(f"\n{len(results) - failed}/{len(results)} checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
