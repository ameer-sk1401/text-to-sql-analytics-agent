#!/usr/bin/env python3
"""Prepare question-SQL SFT data for QLoRA fine-tuning.

By default this generates deterministic synthetic pairs from the demo schema.
For real training, replace or augment the generated file with licensed,
reviewed question-SQL pairs from your target domain.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.schema.catalog import full_schema_text

SYSTEM = "You are a careful Text-to-SQL agent. Return exactly one read-only DuckDB SQL query."


def to_chat(question: str, sql: str) -> dict:
    return {
        "messages": [
            {"role": "system", "content": SYSTEM},
            {
                "role": "user",
                "content": f"Schema:\n{full_schema_text()}\n\nQuestion: {question}\nSQL:",
            },
            {"role": "assistant", "content": sql},
        ],
        "question": question,
        "sql": sql,
    }


def generate_pairs(count: int, seed: int = 42) -> list[tuple[str, str]]:
    rng = random.Random(seed)
    statuses = ["completed", "pending", "cancelled", "refunded"]
    categories = ["electronics", "furniture", "education"]
    methods = ["card", "paypal", "bank_transfer"]
    segments = ["consumer", "business"]
    pairs: list[tuple[str, str]] = []

    templates = [
        ("What is revenue by month?", "SELECT date_trunc('month', order_date) AS month, SUM(total) AS revenue FROM orders WHERE status = 'completed' GROUP BY 1 ORDER BY 1"),
        ("How many orders are in each status?", "SELECT status, COUNT(*) AS order_count FROM orders GROUP BY status ORDER BY order_count DESC"),
        ("Which customers spend the most?", "SELECT c.name AS customer, SUM(o.total) AS revenue FROM customers c JOIN orders o ON o.customer_id = c.customer_id WHERE o.status = 'completed' GROUP BY c.name ORDER BY revenue DESC LIMIT 5"),
        ("What are the top products by revenue?", "SELECT p.name AS product, SUM(oi.quantity * oi.unit_price) AS revenue FROM order_items oi JOIN products p ON p.product_id = oi.product_id JOIN orders o ON o.order_id = oi.order_id WHERE o.status = 'completed' GROUP BY p.name ORDER BY revenue DESC LIMIT 5"),
        ("What is the average order value?", "SELECT AVG(total) AS average_order_value FROM orders WHERE status = 'completed'"),
    ]
    pairs.extend(templates)

    while len(pairs) < count:
        kind = rng.randrange(10)
        if kind == 0:
            status = rng.choice(statuses)
            pairs.append((f"How many {status} orders are there?", f"SELECT COUNT(*) AS order_count FROM orders WHERE status = '{status}'"))
        elif kind == 1:
            status = rng.choice(statuses)
            pairs.append((f"What is total revenue from {status} orders?", f"SELECT SUM(total) AS revenue FROM orders WHERE status = '{status}'"))
        elif kind == 2:
            category = rng.choice(categories)
            pairs.append((f"What is revenue for {category} products?", f"SELECT SUM(oi.quantity * oi.unit_price) AS revenue FROM order_items oi JOIN products p ON p.product_id = oi.product_id JOIN orders o ON o.order_id = oi.order_id WHERE p.category = '{category}' AND o.status = 'completed'"))
        elif kind == 3:
            method = rng.choice(methods)
            pairs.append((f"How much was paid by {method}?", f"SELECT SUM(amount) AS revenue FROM payments WHERE payment_method = '{method}'"))
        elif kind == 4:
            segment = rng.choice(segments)
            pairs.append((f"What is revenue from {segment} customers?", f"SELECT SUM(o.total) AS revenue FROM customers c JOIN orders o ON o.customer_id = c.customer_id WHERE c.segment = '{segment}' AND o.status = 'completed'"))
        elif kind == 5:
            limit = rng.choice([3, 5, 10])
            pairs.append((f"Show the top {limit} customers by revenue", f"SELECT c.name AS customer, SUM(o.total) AS revenue FROM customers c JOIN orders o ON o.customer_id = c.customer_id WHERE o.status = 'completed' GROUP BY c.name ORDER BY revenue DESC LIMIT {limit}"))
        elif kind == 6:
            pairs.append(("How many customers are in each country?", "SELECT country, COUNT(*) AS customer_count FROM customers GROUP BY country ORDER BY customer_count DESC"))
        elif kind == 7:
            pairs.append(("Which product categories generate the most revenue?", "SELECT p.category, SUM(oi.quantity * oi.unit_price) AS revenue FROM order_items oi JOIN products p ON p.product_id = oi.product_id JOIN orders o ON o.order_id = oi.order_id WHERE o.status = 'completed' GROUP BY p.category ORDER BY revenue DESC"))
        elif kind == 8:
            pairs.append(("How much revenue came from each payment method?", "SELECT payment_method, SUM(amount) AS revenue FROM payments GROUP BY payment_method ORDER BY revenue DESC"))
        else:
            pairs.append(("Which customers are repeat customers?", "SELECT c.name AS customer, COUNT(*) AS order_count FROM customers c JOIN orders o ON o.customer_id = c.customer_id GROUP BY c.name HAVING COUNT(*) > 1 ORDER BY order_count DESC"))

    rng.shuffle(pairs)
    return pairs[:count]


def load_pairs(path: str) -> list[tuple[str, str]]:
    pairs = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        data = json.loads(line)
        pairs.append((data["question"], data.get("sql") or data.get("gold_sql") or data["SQL"]))
    return pairs


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare SFT JSONL data.")
    parser.add_argument("--count", type=int, default=8000)
    parser.add_argument("--input", default=None, help="Optional existing question/SQL JSONL")
    parser.add_argument("--output", default="data/sft/train.jsonl")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    pairs = load_pairs(args.input) if args.input else generate_pairs(args.count, args.seed)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for question, sql in pairs:
            handle.write(json.dumps(to_chat(question, sql)) + "\n")
    print(f"Wrote {len(pairs)} SFT examples to {output}")


if __name__ == "__main__":
    main()
