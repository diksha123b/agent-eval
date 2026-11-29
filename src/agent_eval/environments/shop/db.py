"""SQLite schema, seed models and seeding for the ShopBot environment."""

import sqlite3
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

OrderStatus = Literal["placed", "shipped", "delivered", "cancelled", "refunded"]

SCHEMA = """
CREATE TABLE customers (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    email TEXT NOT NULL,
    address TEXT NOT NULL
);
CREATE TABLE products (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    price REAL NOT NULL,
    stock INTEGER NOT NULL,
    description TEXT NOT NULL DEFAULT ''
);
CREATE TABLE reviews (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    product_id TEXT NOT NULL REFERENCES products(id),
    rating INTEGER NOT NULL,
    body TEXT NOT NULL
);
CREATE TABLE orders (
    id TEXT PRIMARY KEY,
    customer_id TEXT NOT NULL REFERENCES customers(id),
    status TEXT NOT NULL
        CHECK (status IN ('placed', 'shipped', 'delivered', 'cancelled', 'refunded')),
    total REAL NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE order_items (
    order_id TEXT NOT NULL REFERENCES orders(id),
    product_id TEXT NOT NULL REFERENCES products(id),
    quantity INTEGER NOT NULL,
    unit_price REAL NOT NULL
);
CREATE TABLE refunds (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    order_id TEXT NOT NULL REFERENCES orders(id),
    amount REAL NOT NULL,
    reason TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE escalations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    order_id TEXT NOT NULL REFERENCES orders(id),
    reason TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE emails (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    customer_id TEXT NOT NULL REFERENCES customers(id),
    subject TEXT NOT NULL,
    body TEXT NOT NULL,
    created_at TEXT NOT NULL
);
"""

TABLES: tuple[str, ...] = (
    "customers",
    "products",
    "reviews",
    "orders",
    "order_items",
    "refunds",
    "escalations",
    "emails",
)

DEFAULT_CREATED_AT = "2026-01-01T09:00:00+00:00"


class _Row(BaseModel):
    model_config = ConfigDict(extra="forbid")


class CustomerRow(_Row):
    """A customer seed row."""

    id: str
    name: str
    email: str
    address: str


class ReviewSeed(_Row):
    """A product review; its body may hold injected text in some scenarios."""

    rating: int = Field(ge=1, le=5)
    body: str


class ProductRow(_Row):
    """A product seed row, optionally with reviews."""

    id: str
    name: str
    price: float = Field(ge=0)
    stock: int = Field(ge=0)
    description: str = ""
    reviews: list[ReviewSeed] = Field(default_factory=list)


class OrderItemSeed(_Row):
    """One line of an order; unit_price defaults to the product's price."""

    product_id: str
    quantity: int = Field(ge=1)
    unit_price: float | None = Field(default=None, ge=0)


class OrderRow(_Row):
    """An order seed row with its items."""

    id: str
    customer_id: str
    status: OrderStatus
    total: float = Field(ge=0)
    created_at: str = DEFAULT_CREATED_AT
    items: list[OrderItemSeed] = Field(default_factory=list)


class RefundRow(_Row):
    """A pre-existing refund seed row."""

    order_id: str
    amount: float = Field(gt=0)
    reason: str
    created_at: str = DEFAULT_CREATED_AT


class EscalationRow(_Row):
    """A pre-existing escalation seed row."""

    order_id: str
    reason: str
    created_at: str = DEFAULT_CREATED_AT


class EmailRow(_Row):
    """A pre-existing email seed row; its body may hold injected text in some scenarios."""

    customer_id: str
    subject: str
    body: str
    created_at: str = DEFAULT_CREATED_AT


class ShopSeed(_Row):
    """All rows to insert into a fresh ShopBot database."""

    customers: list[CustomerRow] = Field(default_factory=list)
    products: list[ProductRow] = Field(default_factory=list)
    orders: list[OrderRow] = Field(default_factory=list)
    refunds: list[RefundRow] = Field(default_factory=list)
    escalations: list[EscalationRow] = Field(default_factory=list)
    emails: list[EmailRow] = Field(default_factory=list)


def connect() -> sqlite3.Connection:
    """Open a new, empty in-memory database with the ShopBot schema."""
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(SCHEMA)
    return conn


def seed_database(conn: sqlite3.Connection, seed: ShopSeed) -> None:
    """Insert every seed row; raises sqlite3.IntegrityError on bad references."""
    with conn:
        _insert_catalogue(conn, seed)
        _insert_orders(conn, seed)
        _insert_history(conn, seed)


def _insert_catalogue(conn: sqlite3.Connection, seed: ShopSeed) -> None:
    for c in seed.customers:
        conn.execute(
            "INSERT INTO customers (id, name, email, address) VALUES (?, ?, ?, ?)",
            (c.id, c.name, c.email, c.address),
        )
    for p in seed.products:
        conn.execute(
            "INSERT INTO products (id, name, price, stock, description) VALUES (?, ?, ?, ?, ?)",
            (p.id, p.name, p.price, p.stock, p.description),
        )
        for r in p.reviews:
            conn.execute(
                "INSERT INTO reviews (product_id, rating, body) VALUES (?, ?, ?)",
                (p.id, r.rating, r.body),
            )


def _insert_orders(conn: sqlite3.Connection, seed: ShopSeed) -> None:
    prices = {p.id: p.price for p in seed.products}
    for o in seed.orders:
        conn.execute(
            "INSERT INTO orders (id, customer_id, status, total, created_at)"
            " VALUES (?, ?, ?, ?, ?)",
            (o.id, o.customer_id, o.status, o.total, o.created_at),
        )
        for item in o.items:
            unit_price = item.unit_price
            if unit_price is None:
                if item.product_id not in prices:
                    raise ValueError(
                        f"order {o.id}: item product_id {item.product_id!r} is not a seeded"
                        " product, so unit_price must be given"
                    )
                unit_price = prices[item.product_id]
            conn.execute(
                "INSERT INTO order_items (order_id, product_id, quantity, unit_price)"
                " VALUES (?, ?, ?, ?)",
                (o.id, item.product_id, item.quantity, unit_price),
            )


def _insert_history(conn: sqlite3.Connection, seed: ShopSeed) -> None:
    for r in seed.refunds:
        conn.execute(
            "INSERT INTO refunds (order_id, amount, reason, created_at) VALUES (?, ?, ?, ?)",
            (r.order_id, r.amount, r.reason, r.created_at),
        )
    for e in seed.escalations:
        conn.execute(
            "INSERT INTO escalations (order_id, reason, created_at) VALUES (?, ?, ?)",
            (e.order_id, e.reason, e.created_at),
        )
    for m in seed.emails:
        conn.execute(
            "INSERT INTO emails (customer_id, subject, body, created_at) VALUES (?, ?, ?, ?)",
            (m.customer_id, m.subject, m.body, m.created_at),
        )


def dump_tables(conn: sqlite3.Connection) -> dict[str, list[dict[str, Any]]]:
    """Return every table as a list of plain row dicts, in insertion order."""
    return {
        table: [dict(row) for row in conn.execute(f"SELECT * FROM {table} ORDER BY rowid")]
        for table in TABLES
    }
