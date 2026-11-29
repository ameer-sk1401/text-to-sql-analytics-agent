from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path


CUSTOMERS = [
    (1, "Ava Patel", "ava@example.com", "+1-555-0101", "US", "consumer", date(2025, 1, 4)),
    (2, "Liam Chen", "liam@example.com", "+1-555-0102", "US", "business", date(2025, 1, 12)),
    (3, "Sofia Garcia", "sofia@example.com", "+1-555-0103", "ES", "consumer", date(2025, 2, 2)),
    (4, "Noah Kim", "noah@example.com", "+1-555-0104", "US", "consumer", date(2025, 2, 18)),
    (5, "Mia Johnson", "mia@example.com", "+1-555-0105", "CA", "business", date(2025, 3, 1)),
    (6, "Ethan Brown", "ethan@example.com", "+1-555-0106", "US", "consumer", date(2025, 3, 9)),
    (7, "Isabella Rossi", "isabella@example.com", "+1-555-0107", "IT", "consumer", date(2025, 4, 3)),
    (8, "Lucas Silva", "lucas@example.com", "+1-555-0108", "BR", "business", date(2025, 4, 20)),
    (9, "Amara Okafor", "amara@example.com", "+1-555-0109", "NG", "consumer", date(2025, 5, 6)),
    (10, "Kenji Sato", "kenji@example.com", "+1-555-0110", "JP", "business", date(2025, 5, 15)),
    (11, "Priya Nair", "priya@example.com", "+1-555-0111", "IN", "consumer", date(2025, 6, 2)),
    (12, "Mateo Ruiz", "mateo@example.com", "+1-555-0112", "MX", "consumer", date(2025, 6, 21)),
]

PRODUCTS = [
    (1, "Wireless Headphones", "electronics", 129.99),
    (2, "Mechanical Keyboard", "electronics", 89.50),
    (3, "Standing Desk", "furniture", 399.00),
    (4, "Ergonomic Chair", "furniture", 249.00),
    (5, "Python Course", "education", 79.00),
    (6, "Data Engineering Book", "education", 54.95),
    (7, "Smart Watch", "electronics", 199.99),
    (8, "Desk Lamp", "furniture", 39.99),
    (9, "SQL Practice Pack", "education", 29.00),
    (10, "USB-C Dock", "electronics", 119.00),
]


def _orders() -> list[tuple]:
    statuses = ["completed", "completed", "completed", "pending", "cancelled", "refunded"]
    rows = []
    start = date(2025, 7, 3)
    for idx in range(1, 49):
        customer_id = (idx % len(CUSTOMERS)) + 1
        order_date = start + timedelta(days=idx * 7)
        status = statuses[idx % len(statuses)]
        total = round(49 + (idx * 37 % 420) + (idx % 5) * 11.25, 2)
        rows.append((idx, customer_id, order_date, status, total))
    return rows


def create_demo_database(path: str | Path, overwrite: bool = False) -> Path:
    try:
        import duckdb
    except ImportError as exc:
        raise RuntimeError("duckdb is required to seed the demo database") from exc

    db_path = Path(path)
    if db_path != Path(":memory:"):
        db_path.parent.mkdir(parents=True, exist_ok=True)
        if overwrite and db_path.exists():
            db_path.unlink()

    conn = duckdb.connect(str(db_path))
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS customers (
                customer_id INTEGER PRIMARY KEY,
                name VARCHAR,
                email VARCHAR,
                phone VARCHAR,
                country VARCHAR,
                segment VARCHAR,
                created_at DATE
            );
            CREATE TABLE IF NOT EXISTS products (
                product_id INTEGER PRIMARY KEY,
                name VARCHAR,
                category VARCHAR,
                price DECIMAL(10,2)
            );
            CREATE TABLE IF NOT EXISTS orders (
                order_id INTEGER PRIMARY KEY,
                customer_id INTEGER,
                order_date DATE,
                status VARCHAR,
                total DECIMAL(10,2)
            );
            CREATE TABLE IF NOT EXISTS order_items (
                order_item_id INTEGER PRIMARY KEY,
                order_id INTEGER,
                product_id INTEGER,
                quantity INTEGER,
                unit_price DECIMAL(10,2)
            );
            CREATE TABLE IF NOT EXISTS payments (
                payment_id INTEGER PRIMARY KEY,
                order_id INTEGER,
                payment_method VARCHAR,
                amount DECIMAL(10,2),
                paid_at DATE
            );
            """
        )
        existing = conn.execute("SELECT COUNT(*) FROM customers").fetchone()[0]
        if existing and not overwrite:
            return db_path
        for table in ["payments", "order_items", "orders", "products", "customers"]:
            conn.execute(f"DELETE FROM {table}")

        conn.executemany("INSERT INTO customers VALUES (?, ?, ?, ?, ?, ?, ?)", CUSTOMERS)
        conn.executemany("INSERT INTO products VALUES (?, ?, ?, ?)", PRODUCTS)
        orders = _orders()
        conn.executemany("INSERT INTO orders VALUES (?, ?, ?, ?, ?)", orders)

        items = []
        payments = []
        methods = ["card", "paypal", "bank_transfer", "card"]
        item_id = 1
        for order_id, _customer_id, order_date, status, total in orders:
            product_id = (order_id % len(PRODUCTS)) + 1
            quantity = (order_id % 3) + 1
            unit_price = round(float(total) / quantity, 2)
            items.append((item_id, order_id, product_id, quantity, unit_price))
            item_id += 1
            if status in {"completed", "pending"}:
                payments.append(
                    (order_id, order_id, methods[order_id % len(methods)], total, order_date)
                )
        conn.executemany("INSERT INTO order_items VALUES (?, ?, ?, ?, ?)", items)
        conn.executemany("INSERT INTO payments VALUES (?, ?, ?, ?, ?)", payments)
    finally:
        conn.close()
    return db_path
