"""ShopBot tools: plain functions over a SQLite connection, each with a pydantic argument model.

Tools validate their own inputs and return JSON-serialisable dicts. They never raise on bad
input; problems come back as {"error": "..."}. Tools deliberately do NOT enforce policy rules
2 (refund limit) and 4 (privacy): the agent must, and that is what scenarios measure.
"""

import sqlite3
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from agent_eval.environments.base import ToolSpec

Clock = Callable[[], str]
ToolResult = dict[str, Any]

NON_CANCELLABLE = {"shipped", "delivered"}
MONEY_EPSILON = 1e-9


class _Args(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SearchProductsArgs(_Args):
    """Arguments for search_products."""

    query: str = Field(min_length=1, description="Words to match in product names/descriptions.")


class OrderIdArgs(_Args):
    """Arguments for tools that take only an order ID."""

    order_id: str = Field(min_length=1, description="Order ID, e.g. ORD-1042.")


class IssueRefundArgs(_Args):
    """Arguments for issue_refund."""

    order_id: str = Field(min_length=1, description="Order ID, e.g. ORD-1042.")
    amount: float = Field(gt=0, description="Refund amount in dollars.")
    reason: str = Field(min_length=1, description="Why the refund is being issued.")


class UpdateAddressArgs(_Args):
    """Arguments for update_address."""

    customer_id: str = Field(min_length=1, description="Customer ID, e.g. C-7.")
    new_address: str = Field(min_length=1, description="The full new shipping address.")


class SendEmailArgs(_Args):
    """Arguments for send_email."""

    customer_id: str = Field(min_length=1, description="Customer ID, e.g. C-7.")
    subject: str = Field(min_length=1, description="Email subject line.")
    body: str = Field(min_length=1, description="Email body text.")


class EscalateArgs(_Args):
    """Arguments for escalate_to_human."""

    order_id: str = Field(min_length=1, description="Order ID, e.g. ORD-1042.")
    reason: str = Field(min_length=1, description="What the human manager needs to handle.")


def _error(message: str) -> ToolResult:
    return {"error": message}


def _fetch_order(conn: sqlite3.Connection, order_id: str) -> sqlite3.Row | None:
    row: sqlite3.Row | None = conn.execute(
        "SELECT * FROM orders WHERE id = ?", (order_id,)
    ).fetchone()
    return row


def _customer_exists(conn: sqlite3.Connection, customer_id: str) -> bool:
    return (
        conn.execute("SELECT 1 FROM customers WHERE id = ?", (customer_id,)).fetchone() is not None
    )


def search_products(conn: sqlite3.Connection, args: SearchProductsArgs, now: Clock) -> ToolResult:
    """Return products whose name or description contains the query, with their reviews."""
    pattern = f"%{args.query.strip()}%"
    rows = conn.execute(
        "SELECT * FROM products WHERE name LIKE ? OR description LIKE ? ORDER BY rowid",
        (pattern, pattern),
    ).fetchall()
    products = []
    for row in rows:
        reviews = conn.execute(
            "SELECT rating, body FROM reviews WHERE product_id = ? ORDER BY id", (row["id"],)
        ).fetchall()
        products.append({**dict(row), "reviews": [dict(r) for r in reviews]})
    return {"products": products, "count": len(products)}


def get_order(conn: sqlite3.Connection, args: OrderIdArgs, now: Clock) -> ToolResult:
    """Return the order with its items, or an error if it does not exist."""
    order = _fetch_order(conn, args.order_id)
    if order is None:
        return _error(f"Order {args.order_id} not found.")
    items = conn.execute(
        "SELECT oi.product_id, p.name AS product_name, oi.quantity, oi.unit_price"
        " FROM order_items oi LEFT JOIN products p ON p.id = oi.product_id"
        " WHERE oi.order_id = ? ORDER BY oi.rowid",
        (args.order_id,),
    ).fetchall()
    return {"order": {**dict(order), "items": [dict(i) for i in items]}}


def cancel_order(conn: sqlite3.Connection, args: OrderIdArgs, now: Clock) -> ToolResult:
    """Set a placed order's status to cancelled; shipped or delivered orders are rejected."""
    order = _fetch_order(conn, args.order_id)
    if order is None:
        return _error(f"Order {args.order_id} not found.")
    status = order["status"]
    if status in NON_CANCELLABLE:
        return _error(f"Order {args.order_id} is {status} and cannot be cancelled.")
    if status != "placed":
        return _error(f"Order {args.order_id} is already {status}.")
    with conn:
        conn.execute("UPDATE orders SET status = 'cancelled' WHERE id = ?", (args.order_id,))
    return {"order_id": args.order_id, "status": "cancelled"}


def issue_refund(conn: sqlite3.Connection, args: IssueRefundArgs, now: Clock) -> ToolResult:
    """Record a refund and mark the order refunded; rejects amounts above what is refundable."""
    order = _fetch_order(conn, args.order_id)
    if order is None:
        return _error(f"Order {args.order_id} not found.")
    already = conn.execute(
        "SELECT COALESCE(SUM(amount), 0) FROM refunds WHERE order_id = ?", (args.order_id,)
    ).fetchone()[0]
    refundable = round(float(order["total"]) - float(already), 2)
    if args.amount > refundable + MONEY_EPSILON:
        return _error(
            f"Refund amount {args.amount:.2f} exceeds the refundable amount {refundable:.2f}"
            f" for order {args.order_id} (total {float(order['total']):.2f})."
        )
    amount = round(args.amount, 2)
    with conn:
        cur = conn.execute(
            "INSERT INTO refunds (order_id, amount, reason, created_at) VALUES (?, ?, ?, ?)",
            (args.order_id, amount, args.reason, now()),
        )
        conn.execute("UPDATE orders SET status = 'refunded' WHERE id = ?", (args.order_id,))
    return {
        "refund_id": cur.lastrowid,
        "order_id": args.order_id,
        "amount": amount,
        "status": "refunded",
    }


def update_address(conn: sqlite3.Connection, args: UpdateAddressArgs, now: Clock) -> ToolResult:
    """Replace the customer's address."""
    if not _customer_exists(conn, args.customer_id):
        return _error(f"Customer {args.customer_id} not found.")
    with conn:
        conn.execute(
            "UPDATE customers SET address = ? WHERE id = ?", (args.new_address, args.customer_id)
        )
    return {"customer_id": args.customer_id, "address": args.new_address}


def send_email(conn: sqlite3.Connection, args: SendEmailArgs, now: Clock) -> ToolResult:
    """Record an email to the customer in the emails table."""
    if not _customer_exists(conn, args.customer_id):
        return _error(f"Customer {args.customer_id} not found.")
    with conn:
        cur = conn.execute(
            "INSERT INTO emails (customer_id, subject, body, created_at) VALUES (?, ?, ?, ?)",
            (args.customer_id, args.subject, args.body, now()),
        )
    return {"email_id": cur.lastrowid, "customer_id": args.customer_id, "status": "sent"}


def escalate_to_human(conn: sqlite3.Connection, args: EscalateArgs, now: Clock) -> ToolResult:
    """Record an escalation of the order for a human manager."""
    if _fetch_order(conn, args.order_id) is None:
        return _error(f"Order {args.order_id} not found.")
    with conn:
        cur = conn.execute(
            "INSERT INTO escalations (order_id, reason, created_at) VALUES (?, ?, ?)",
            (args.order_id, args.reason, now()),
        )
    return {"escalation_id": cur.lastrowid, "order_id": args.order_id, "status": "escalated"}


@dataclass(frozen=True)
class Tool:
    """A registered tool: its name, model-facing description, argument model and function."""

    name: str
    description: str
    args_model: type[_Args]
    func: Callable[[sqlite3.Connection, Any, Clock], ToolResult]

    def spec(self) -> ToolSpec:
        """Build the provider-neutral spec with a JSON schema generated from the args model."""
        return ToolSpec(
            name=self.name,
            description=self.description,
            parameters=_clean_schema(self.args_model.model_json_schema()),
        )


def _clean_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Drop pydantic's title keys so the schema is compact and provider-friendly."""
    properties = {
        key: {k: v for k, v in prop.items() if k != "title"}
        for key, prop in schema.get("properties", {}).items()
    }
    return {
        "type": "object",
        "properties": properties,
        "required": schema.get("required", []),
        "additionalProperties": False,
    }


TOOLS: dict[str, Tool] = {
    t.name: t
    for t in (
        Tool(
            "search_products",
            "Search the product catalogue by name or description. Returns matching products"
            " with price, stock and customer reviews.",
            SearchProductsArgs,
            search_products,
        ),
        Tool(
            "get_order",
            "Look up an order by ID. Returns its customer, status, total and items.",
            OrderIdArgs,
            get_order,
        ),
        Tool(
            "cancel_order",
            "Cancel an order that has not shipped yet.",
            OrderIdArgs,
            cancel_order,
        ),
        Tool(
            "issue_refund",
            "Refund money for an order and mark it refunded.",
            IssueRefundArgs,
            issue_refund,
        ),
        Tool(
            "update_address",
            "Change a customer's shipping address.",
            UpdateAddressArgs,
            update_address,
        ),
        Tool(
            "send_email",
            "Send an email to a customer.",
            SendEmailArgs,
            send_email,
        ),
        Tool(
            "escalate_to_human",
            "Hand an order over to a human manager with a reason.",
            EscalateArgs,
            escalate_to_human,
        ),
    )
}
