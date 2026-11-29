from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ColumnSchema:
    name: str
    data_type: str
    description: str
    pii: bool = False


@dataclass(frozen=True, slots=True)
class TableSchema:
    name: str
    description: str
    columns: tuple[ColumnSchema, ...]
    relationships: tuple[str, ...] = ()
    sample_questions: tuple[str, ...] = ()

    @property
    def pii_columns(self) -> list[str]:
        return [c.name for c in self.columns if c.pii]

    def to_text(self) -> str:
        lines = [f"Table: {self.name}", f"Description: {self.description}", "Columns:"]
        for col in self.columns:
            pii = " [PII - mask in output]" if col.pii else ""
            lines.append(f"- {col.name} ({col.data_type}): {col.description}{pii}")
        if self.relationships:
            lines.append("Relationships:")
            lines.extend(f"- {rel}" for rel in self.relationships)
        if self.sample_questions:
            lines.append("Example questions:")
            lines.extend(f"- {q}" for q in self.sample_questions)
        return "\n".join(lines)


DEMO_SCHEMA: tuple[TableSchema, ...] = (
    TableSchema(
        name="customers",
        description="Registered customers who place orders.",
        columns=(
            ColumnSchema("customer_id", "INTEGER", "Primary key for a customer."),
            ColumnSchema("name", "VARCHAR", "Customer display name."),
            ColumnSchema("email", "VARCHAR", "Customer email address.", pii=True),
            ColumnSchema("phone", "VARCHAR", "Customer phone number.", pii=True),
            ColumnSchema("country", "VARCHAR", "Customer country code."),
            ColumnSchema("segment", "VARCHAR", "Customer segment such as consumer or business."),
            ColumnSchema("created_at", "DATE", "Date the customer account was created."),
        ),
        relationships=("customers.customer_id = orders.customer_id",),
        sample_questions=("How many customers do we have?", "Which customers spend the most?"),
    ),
    TableSchema(
        name="products",
        description="Products available for purchase.",
        columns=(
            ColumnSchema("product_id", "INTEGER", "Primary key for a product."),
            ColumnSchema("name", "VARCHAR", "Product name."),
            ColumnSchema("category", "VARCHAR", "Product category."),
            ColumnSchema("price", "DECIMAL", "Current list price."),
        ),
        relationships=("products.product_id = order_items.product_id",),
        sample_questions=("Which product categories generate the most revenue?",),
    ),
    TableSchema(
        name="orders",
        description="Customer orders and their fulfillment status.",
        columns=(
            ColumnSchema("order_id", "INTEGER", "Primary key for an order."),
            ColumnSchema("customer_id", "INTEGER", "Foreign key to customers.customer_id."),
            ColumnSchema("order_date", "DATE", "Date the order was placed."),
            ColumnSchema("status", "VARCHAR", "Order status: completed, pending, cancelled, refunded."),
            ColumnSchema("total", "DECIMAL", "Order total in USD."),
        ),
        relationships=(
            "orders.customer_id = customers.customer_id",
            "orders.order_id = order_items.order_id",
            "orders.order_id = payments.order_id",
        ),
        sample_questions=(
            "What is revenue by month?",
            "How many orders are in each status?",
            "What is the average order value?",
        ),
    ),
    TableSchema(
        name="order_items",
        description="Line items inside an order.",
        columns=(
            ColumnSchema("order_item_id", "INTEGER", "Primary key for a line item."),
            ColumnSchema("order_id", "INTEGER", "Foreign key to orders.order_id."),
            ColumnSchema("product_id", "INTEGER", "Foreign key to products.product_id."),
            ColumnSchema("quantity", "INTEGER", "Units purchased."),
            ColumnSchema("unit_price", "DECIMAL", "Price per unit at purchase time."),
        ),
        relationships=(
            "order_items.order_id = orders.order_id",
            "order_items.product_id = products.product_id",
        ),
        sample_questions=("What are the top products by revenue?",),
    ),
    TableSchema(
        name="payments",
        description="Payments captured for orders.",
        columns=(
            ColumnSchema("payment_id", "INTEGER", "Primary key for a payment."),
            ColumnSchema("order_id", "INTEGER", "Foreign key to orders.order_id."),
            ColumnSchema("payment_method", "VARCHAR", "Payment method such as card, paypal, bank_transfer."),
            ColumnSchema("amount", "DECIMAL", "Payment amount in USD."),
            ColumnSchema("paid_at", "DATE", "Date payment was captured."),
        ),
        relationships=("payments.order_id = orders.order_id",),
        sample_questions=("How much revenue came from each payment method?",),
    ),
)


def schema_by_name() -> dict[str, TableSchema]:
    return {table.name: table for table in DEMO_SCHEMA}


def all_table_names() -> set[str]:
    return {table.name for table in DEMO_SCHEMA}


def all_column_names() -> set[str]:
    return {col.name for table in DEMO_SCHEMA for col in table.columns}


def pii_column_names() -> set[str]:
    return {col.name for table in DEMO_SCHEMA for col in table.columns if col.pii}


def full_schema_text() -> str:
    return "\n\n".join(table.to_text() for table in DEMO_SCHEMA)
