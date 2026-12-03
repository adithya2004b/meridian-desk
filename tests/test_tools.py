import csv
import json
import sqlite3

import pytest

from desk.tools import get_order, search_orders, search_catalog, check_stock, calculate, search_policies


@pytest.fixture
def orders_db(tmp_path):
    """Create a small temporary database for tool tests."""
    db_path = tmp_path / "test_orders.db"

    with sqlite3.connect(db_path) as connection:
        connection.executescript(
            """
            CREATE TABLE customers (
                id INTEGER PRIMARY KEY,
                name TEXT,
                email TEXT
            );

            CREATE TABLE orders (
                id TEXT PRIMARY KEY,
                customer_id INTEGER,
                status TEXT,
                order_date TEXT,
                promised_date TEXT,
                shipped_date TEXT,
                delivered_date TEXT,
                eta TEXT,
                carrier TEXT,
                tracking_no TEXT,
                last_location TEXT,
                total REAL,
                notes TEXT
            );

            CREATE TABLE order_lines (
                order_id TEXT,
                line_no INTEGER,
                sku TEXT,
                quantity INTEGER,
                unit_price REAL,
                line_total REAL
            );

            INSERT INTO customers VALUES (
                1, 'Test Customer', 'test@example.com'
            );

            INSERT INTO orders VALUES (
                'TEST-100',
                1,
                'shipped',
                '2026-08-01',
                '2026-08-10',
                '2026-08-03',
                NULL,
                '2026-08-09',
                'Test Carrier',
                'TRACK-123',
                'Bengaluru',
                200.00,
                NULL
            );

            INSERT INTO order_lines VALUES (
                'TEST-100', 1, 'SKU-001', 2, 100.00, 200.00
            );
            """
        )

    return db_path


def test_get_existing_order(orders_db):
    result = get_order("TEST-100", orders_db)

    assert result["order"]["order_id"] == "TEST-100"
    assert result["order"]["customer_name"] == "Test Customer"
    assert result["order"]["customer_email"] == "test@example.com"
    assert result["order"]["status"] == "shipped"

    assert len(result["items"]) == 1
    assert result["items"][0]["sku"] == "SKU-001"
    assert result["items"][0]["quantity"] == 2


def test_get_unknown_order(orders_db):
    result = get_order("UNKNOWN-999", orders_db)

    assert result["error"]["code"] == "order_not_found"


def test_get_order_with_empty_id(orders_db):
    result = get_order("   ", orders_db)

    assert result["error"]["code"] == "invalid_order_id"


@pytest.fixture
def catalog_csv(tmp_path):
    """Create a small temporary product catalog."""
    catalog_path = tmp_path / "test_catalog.csv"

    rows = [
        {
            "sku": "SKU-001",
            "name": "Stainless Steel Gate Valve",
            "category": "Valves",
            "unit_price": "500.00",
            "stock": "10",
            "hazardous": "false",
            "specs": json.dumps({"material": "Stainless Steel"}),
        },
        {
            "sku": "SKU-002",
            "name": "Brass Ball Valve",
            "category": "Valves",
            "unit_price": "300.00",
            "stock": "5",
            "hazardous": "false",
            "specs": json.dumps({"material": "Brass"}),
        },
        {
            "sku": "SKU-003",
            "name": "Industrial Cleaning Chemical",
            "category": "Chemicals",
            "unit_price": "800.00",
            "stock": "20",
            "hazardous": "true",
            "specs": json.dumps({"type": "Chemical"}),
        },
    ]

    with open(catalog_path, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    return catalog_path


def test_search_catalog_by_name(catalog_csv):
    result = search_catalog("Stainless Steel Gate Valve", catalog_path=catalog_csv)

    assert result["count"] == 1
    assert result["results"][0]["sku"] == "SKU-001"
    assert result["results"][0]["specs"]["material"] == "Stainless Steel"


def test_search_catalog_by_sku(catalog_csv):
    result = search_catalog("SKU-002", catalog_path=catalog_csv)

    assert result["count"] == 1
    assert result["results"][0]["name"] == "Brass Ball Valve"


def test_search_catalog_with_category_filter(catalog_csv):
    result = search_catalog(
        "valve",
        {"category": "Valves"},
        catalog_path=catalog_csv,
    )

    assert result["count"] == 2
    assert all(item["category"] == "Valves" for item in result["results"])

def test_search_catalog_ignores_empty_category_filter(catalog_csv):
    result = search_catalog(
        "chemical",
        {"category": ""},
        catalog_path=catalog_csv,
    )

    assert result["count"] == 1
    assert result["results"][0]["hazardous"] is True

    # An explicit False must still filter out hazardous products.
    filtered_result = search_catalog(
        "chemical",
        {"category": "", "hazardous": False},
        catalog_path=catalog_csv,
    )

    assert filtered_result["count"] == 0

def test_search_catalog_with_hazardous_filter(catalog_csv):
    result = search_catalog(
        "chemical",
        {"hazardous": True},
        catalog_path=catalog_csv,
    )

    assert result["count"] == 1
    assert result["results"][0]["hazardous"] is True


def test_search_catalog_with_empty_query(catalog_csv):
    result = search_catalog("", catalog_path=catalog_csv)

    assert result["error"]["code"] == "invalid_query"


def test_check_stock_for_available_product(catalog_csv):
    result = check_stock("SKU-001", catalog_csv)

    assert result["sku"] == "SKU-001"
    assert result["stock"] == 10
    assert result["in_stock"] is True


def test_check_stock_normalizes_sku(catalog_csv):
    result = check_stock("  sku-001  ", catalog_csv)

    assert result["sku"] == "SKU-001"
    assert result["in_stock"] is True


def test_check_stock_for_out_of_stock_product(catalog_csv):
    with open(catalog_csv, "a", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "sku", "name", "category", "unit_price",
                "stock", "hazardous", "specs",
            ],
        )
        writer.writerow({
            "sku": "SKU-004",
            "name": "Out of Stock Valve",
            "category": "Valves",
            "unit_price": "100.00",
            "stock": "0",
            "hazardous": "false",
            "specs": json.dumps({}),
        })

    result = check_stock("SKU-004", catalog_csv)

    assert result["stock"] == 0
    assert result["in_stock"] is False


def test_check_stock_for_unknown_sku(catalog_csv):
    result = check_stock("UNKNOWN-999", catalog_csv)

    assert result["error"]["code"] == "product_not_found"


def test_check_stock_with_empty_sku(catalog_csv):
    result = check_stock("   ", catalog_csv)

    assert result["error"]["code"] == "invalid_sku"


def test_calculate_basic_arithmetic():
    result = calculate("100 + 200")

    assert result["result"] == 300


def test_calculate_discount():
    result = calculate("24645 * 0.88")

    assert result["result"] == pytest.approx(21687.6)


def test_calculate_division_by_zero():
    result = calculate("10 / 0")

    assert result["error"]["code"] == "division_by_zero"


def test_calculate_rejects_unsafe_expression():
    result = calculate("__import__('os').system('whoami')")

    assert result["error"]["code"] == "invalid_expression"


def test_calculate_empty_expression():
    result = calculate("")

    assert result["error"]["code"] == "invalid_expression"


class FakePolicyRetriever:
    """Fake retriever that avoids loading the real vector database."""

    def __init__(self, hits):
        self.hits = hits
        self.last_query = None
        self.last_k = None

    def retrieve(self, question, k):
        self.last_query = question
        self.last_k = k
        return self.hits


def test_search_policies_returns_relevant_chunks():
    from desk.retrieve import Hit

    hits = [
        Hit(
            id="returns.md#1",
            doc="returns.md",
            text="Products can be returned within 30 days.",
            score=0.95,
        ),
        Hit(
            id="returns.md#2",
            doc="returns.md",
            text="Opened products may have a restocking fee.",
            score=0.85,
        ),
    ]

    retriever = FakePolicyRetriever(hits)

    result = search_policies("What is the return policy?", retriever)

    assert result["count"] == 2
    assert result["results"][0]["id"] == "returns.md#1"
    assert result["results"][0]["text"] == hits[0].text
    assert retriever.last_query == "What is the return policy?"
    assert retriever.last_k == 5


def test_search_policies_with_empty_query():
    retriever = FakePolicyRetriever([])

    result = search_policies("   ", retriever)

    assert result["error"]["code"] == "invalid_query"


def test_search_policies_with_no_matching_chunks():
    retriever = FakePolicyRetriever([])

    result = search_policies("Unknown policy topic", retriever)

    assert result == {
        "count": 0,
        "results": [],
    }


def test_search_policies_with_invalid_limit():
    retriever = FakePolicyRetriever([])

    result = search_policies("Return policy", retriever, k=0)

    assert result["error"]["code"] == "invalid_limit"


def test_search_orders_returns_customer_orders_and_projected_delay(orders_db):
    result = search_orders("Test Customer", orders_db)

    assert result["count"] == 1
    order = result["orders"][0]
    assert order["order_id"] == "TEST-100"
    assert order["customer_email"] == "test@example.com"
    assert order["delay_basis"] == "projected"
    assert order["delay_days"] == -1
    assert order["items"][0]["sku"] == "SKU-001"


def test_search_orders_uses_actual_delay_for_delivered_orders(orders_db):
    with sqlite3.connect(orders_db) as connection:
        connection.execute(
            "UPDATE orders SET delivered_date = ? WHERE id = ?",
            ("2026-08-15", "TEST-100"),
        )

    result = search_orders("Test Customer", orders_db)
    order = result["orders"][0]

    assert order["delay_basis"] == "actual"
    assert order["delay_days"] == 5


def test_search_orders_returns_empty_list_for_unknown_customer(orders_db):
    result = search_orders("Unknown Customer", orders_db)

    assert result["count"] == 0
    assert result["orders"] == []


def test_search_orders_rejects_empty_customer_name(orders_db):
    result = search_orders("   ", orders_db)

    assert result["error"]["code"] == "invalid_customer_name"

def test_search_orders_filters_by_minimum_delay(orders_db):
    with sqlite3.connect(orders_db) as connection:
        connection.execute(
            "UPDATE orders SET eta = ? WHERE id = ?",
            ("2026-08-16", "TEST-100"),
        )

    result = search_orders(
        "Test Customer",
        orders_db,
        min_delay_days=5,
    )

    assert result["count"] == 1
    assert result["orders"][0]["delay_days"] == 6


def test_search_orders_excludes_orders_at_delay_threshold(orders_db):
    with sqlite3.connect(orders_db) as connection:
        connection.execute(
            "UPDATE orders SET delivered_date = ? WHERE id = ?",
            ("2026-08-15", "TEST-100"),
        )

    result = search_orders(
        "Test Customer",
        orders_db,
        min_delay_days=5,
    )

    assert result["count"] == 0
    assert result["orders"] == []


def test_search_orders_rejects_negative_delay_threshold(orders_db):
    result = search_orders(
        "Test Customer",
        orders_db,
        min_delay_days=-1,
    )

    assert result["error"]["code"] == "invalid_min_delay_days"
