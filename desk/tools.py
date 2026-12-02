"""Business tools used by Desk's tool-calling workflow."""

import ast
import csv
import math
import json
import sqlite3
from pathlib import Path
from typing import Any


DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "data" / "orders.db"


def get_order(
    order_id: str,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> dict[str, Any]:
    """Retrieve an order, its customer, and its line items."""

    order_id = order_id.strip()

    if not order_id:
        return {
            "error": {
                "code": "invalid_order_id",
                "message": "Order ID cannot be empty.",
            }
        }

    database_uri = f"{Path(db_path).resolve().as_uri()}?mode=ro"

    with sqlite3.connect(database_uri, uri=True) as connection:
        connection.row_factory = sqlite3.Row

        order = connection.execute(
            """
            SELECT
                o.id AS order_id,
                o.status,
                o.order_date,
                o.promised_date,
                o.shipped_date,
                o.delivered_date,
                o.eta,
                o.carrier,
                o.tracking_no,
                o.last_location,
                o.total,
                c.name AS customer_name,
                c.email AS customer_email
            FROM orders AS o
            JOIN customers AS c ON c.id = o.customer_id
            WHERE o.id = ?
            """,
            (order_id,),
        ).fetchone()

        if order is None:
            return {
                "error": {
                    "code": "order_not_found",
                    "message": f"No order found with ID {order_id}.",
                }
            }

        items = connection.execute(
            """
            SELECT sku, quantity, unit_price, line_total
            FROM order_lines
            WHERE order_id = ?
            ORDER BY line_no
            """,
            (order_id,),
        ).fetchall()

    return {
        "order": dict(order),
        "items": [dict(item) for item in items],
    }


DEFAULT_CATALOG_PATH = Path(__file__).resolve().parent.parent / "data" / "catalog.csv"


def search_catalog(
    query: str,
    filters: dict[str, Any] | None = None,
    catalog_path: str | Path = DEFAULT_CATALOG_PATH,
) -> dict[str, Any]:
    """Search products by SKU, name, or category with optional filters."""

    query = query.strip().lower()
    filters = dict(filters or {})

    category = filters.get("category")
    if category is not None:
        category = str(category).strip()
    if category:
        filters["category"] = category
    else:
        filters.pop("category", None)

    if not query:
        return {
            "error": {
                "code": "invalid_query",
                "message": "Search query cannot be empty.",
            }
        }

    results = []

    with open(catalog_path, mode="r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)

        for row in reader:
            searchable_text = (
                f"{row['sku']} {row['name']} {row['category']}"
            ).lower()

            if query not in searchable_text:
                continue

            if "category" in filters:
                if row["category"].lower() != str(filters["category"]).lower():
                    continue

            hazardous = row["hazardous"].strip().lower() == "true"

            if "hazardous" in filters:
                if hazardous != filters["hazardous"]:
                    continue

            product = {
                "sku": row["sku"],
                "name": row["name"],
                "category": row["category"],
                "unit_price": float(row["unit_price"]),
                "stock": int(row["stock"]),
                "hazardous": hazardous,
                "specs": json.loads(row["specs"]),
            }

            results.append(product)

    return {
        "count": len(results),
        "results": results,
    }


def check_stock(
    sku: str,
    catalog_path: str | Path = DEFAULT_CATALOG_PATH,
) -> dict[str, Any]:
    """Check available stock for an exact product SKU."""

    sku = sku.strip().upper()

    if not sku:
        return {
            "error": {
                "code": "invalid_sku",
                "message": "SKU cannot be empty.",
            }
        }

    with open(catalog_path, mode="r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)

        for row in reader:
            if row["sku"].strip().upper() == sku:
                stock = int(row["stock"])

                return {
                    "sku": row["sku"],
                    "name": row["name"],
                    "stock": stock,
                    "in_stock": stock > 0,
                }

    return {
        "error": {
            "code": "product_not_found",
            "message": f"No product found with SKU {sku}.",
        }
    }


def calculate(expression: str) -> dict[str, Any]:
    """Safely evaluate a basic arithmetic expression."""

    if not isinstance(expression, str) or not expression.strip():
        return {
            "error": {
                "code": "invalid_expression",
                "message": "Expression cannot be empty.",
            }
        }

    expression = expression.strip()

    if len(expression) > 200:
        return {
            "error": {
                "code": "expression_too_long",
                "message": "Expression exceeds the maximum length of 200 characters.",
            }
        }

    allowed_operators = {
        ast.Add: lambda a, b: a + b,
        ast.Sub: lambda a, b: a - b,
        ast.Mult: lambda a, b: a * b,
        ast.Div: lambda a, b: a / b,
        ast.FloorDiv: lambda a, b: a // b,
        ast.Mod: lambda a, b: a % b,
        ast.Pow: lambda a, b: a ** b,
    }

    def evaluate(node):
        if isinstance(node, ast.Expression):
            return evaluate(node.body)

        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(
                node.value, (int, float)
            ):
                raise ValueError("Only numeric values are allowed.")

            return node.value

        if isinstance(node, ast.BinOp):
            operator_type = type(node.op)

            if operator_type not in allowed_operators:
                raise ValueError("Unsupported arithmetic operator.")

            left = evaluate(node.left)
            right = evaluate(node.right)

            if isinstance(node.op, ast.Pow) and abs(right) > 10:
                raise ValueError("Exponent magnitude cannot exceed 10.")

            return allowed_operators[operator_type](left, right)

        if isinstance(node, ast.UnaryOp) and isinstance(
            node.op, (ast.UAdd, ast.USub)
        ):
            value = evaluate(node.operand)
            return value if isinstance(node.op, ast.UAdd) else -value

        raise ValueError("Expression contains unsupported operations.")

    try:
        tree = ast.parse(expression, mode="eval")

        if len(list(ast.walk(tree))) > 50:
            raise ValueError("Expression is too complex.")

        result = evaluate(tree)

        if not math.isfinite(result) or abs(result) > 1e100:
            raise ValueError("Calculation result is outside the allowed range.")

        return {
            "expression": expression,
            "result": result,
        }

    except ZeroDivisionError:
        return {
            "error": {
                "code": "division_by_zero",
                "message": "Cannot divide by zero.",
            }
        }

    except (SyntaxError, ValueError, TypeError, OverflowError):
        return {
            "error": {
                "code": "invalid_expression",
                "message": "Invalid or unsupported arithmetic expression.",
            }
        }


def search_policies(
    query: str,
    retriever: Any,
    k: int = 5,
) -> dict[str, Any]:
    """Search policy documents using the existing Challenge 5 retriever."""

    if not isinstance(query, str) or not query.strip():
        return {
            "error": {
                "code": "invalid_query",
                "message": "Policy search query cannot be empty.",
            }
        }

    if k <= 0:
        return {
            "error": {
                "code": "invalid_limit",
                "message": "Result limit must be greater than zero.",
            }
        }

    hits = retriever.retrieve(query.strip(), k=k)

    return {
        "count": len(hits),
        "results": [
            {
                "id": hit.id,
                "text": hit.text,
            }
            for hit in hits
        ],
    }
