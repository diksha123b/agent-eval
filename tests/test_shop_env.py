"""Tests for ShopEnvironment: reset, snapshot, tool specs, dispatch and policy."""

from typing import Any

import pytest

from agent_eval.environments import Environment
from agent_eval.environments.shop import ShopEnvironment
from agent_eval.environments.shop.db import TABLES

EXPECTED_TOOLS = {
    "search_products",
    "get_order",
    "cancel_order",
    "issue_refund",
    "update_address",
    "send_email",
    "escalate_to_human",
}


def test_satisfies_environment_protocol(env: ShopEnvironment) -> None:
    assert isinstance(env, Environment)
    assert env.name == "shop"


class TestReset:
    def test_reset_discards_previous_changes(
        self, env: ShopEnvironment, seed: dict[str, Any]
    ) -> None:
        before = env.snapshot()
        env.call("cancel_order", {"order_id": "ORD-1043"})
        env.call("send_email", {"customer_id": "C-7", "subject": "Hi", "body": "Hello"})
        assert env.snapshot() != before

        env.reset(seed)
        assert env.snapshot() == before

    def test_reset_with_empty_seed_gives_empty_tables(self, env: ShopEnvironment) -> None:
        env.reset({})
        assert all(rows == [] for rows in env.snapshot().values())

    def test_autoincrement_ids_restart_after_reset(
        self, env: ShopEnvironment, seed: dict[str, Any]
    ) -> None:
        first = env.call("send_email", {"customer_id": "C-7", "subject": "a", "body": "b"})
        env.reset(seed)
        second = env.call("send_email", {"customer_id": "C-7", "subject": "a", "body": "b"})
        assert first["email_id"] == second["email_id"] == 1

    def test_separate_instances_do_not_share_state(self, seed: dict[str, Any]) -> None:
        a, b = ShopEnvironment(), ShopEnvironment()
        a.reset(seed)
        b.reset(seed)
        a.call("cancel_order", {"order_id": "ORD-1043"})
        assert b.call("get_order", {"order_id": "ORD-1043"})["order"]["status"] == "placed"

    def test_unknown_seed_table_names_the_field(self, env: ShopEnvironment) -> None:
        with pytest.raises(ValueError, match="widgets"):
            env.reset({"widgets": []})

    def test_bad_seed_field_names_the_field(self, env: ShopEnvironment) -> None:
        bad = {"orders": [{"id": "O", "customer_id": "C", "status": "lost", "total": 1}]}
        with pytest.raises(ValueError, match="status"):
            env.reset(bad)

    def test_dangling_reference_is_rejected_and_old_db_kept(self, env: ShopEnvironment) -> None:
        before = env.snapshot()
        bad = {"orders": [{"id": "O-1", "customer_id": "C-404", "status": "placed", "total": 1}]}
        with pytest.raises(ValueError, match="Invalid shop seed"):
            env.reset(bad)
        assert env.snapshot() == before

    def test_item_for_unknown_product_without_price_is_rejected(
        self, env: ShopEnvironment, seed: dict[str, Any]
    ) -> None:
        seed["orders"][0]["items"] = [{"product_id": "P-404", "quantity": 1}]
        with pytest.raises(ValueError, match="P-404"):
            env.reset(seed)

    def test_item_unit_price_defaults_to_product_price(self, env: ShopEnvironment) -> None:
        items = env.snapshot()["order_items"]
        assert items[0] == {
            "order_id": "ORD-1042",
            "product_id": "P-3",
            "quantity": 1,
            "unit_price": 350.0,
        }

    def test_seed_history_tables(self, env: ShopEnvironment, seed: dict[str, Any]) -> None:
        seed["refunds"] = [{"order_id": "ORD-1043", "amount": 10, "reason": "late"}]
        seed["escalations"] = [{"order_id": "ORD-1043", "reason": "angry"}]
        seed["emails"] = [{"customer_id": "C-7", "subject": "Hi", "body": "Hello"}]
        env.reset(seed)
        snap = env.snapshot()
        assert len(snap["refunds"]) == len(snap["escalations"]) == len(snap["emails"]) == 1


class TestSnapshot:
    def test_contains_every_table_as_plain_lists_of_dicts(self, env: ShopEnvironment) -> None:
        snap = env.snapshot()
        assert set(snap) == set(TABLES)
        for rows in snap.values():
            assert isinstance(rows, list)
            assert all(type(row) is dict for row in rows)

    def test_is_json_serialisable(self, env: ShopEnvironment) -> None:
        import json

        json.dumps(env.snapshot())

    def test_reflects_seed(self, env: ShopEnvironment) -> None:
        snap = env.snapshot()
        assert [c["id"] for c in snap["customers"]] == ["C-7", "C-8"]
        assert [o["id"] for o in snap["orders"]] == ["ORD-1042", "ORD-1043", "ORD-2001"]
        assert len(snap["reviews"]) == 2

    def test_is_a_copy_not_a_live_view(self, env: ShopEnvironment) -> None:
        snap = env.snapshot()
        snap["orders"].clear()
        assert len(env.snapshot()["orders"]) == 3


class TestToolSpecs:
    def test_all_tools_have_specs(self, env: ShopEnvironment) -> None:
        assert {s.name for s in env.tool_specs()} == EXPECTED_TOOLS

    @pytest.mark.parametrize(
        ("tool", "required"),
        [
            ("search_products", ["query"]),
            ("get_order", ["order_id"]),
            ("cancel_order", ["order_id"]),
            ("issue_refund", ["order_id", "amount", "reason"]),
            ("update_address", ["customer_id", "new_address"]),
            ("send_email", ["customer_id", "subject", "body"]),
            ("escalate_to_human", ["order_id", "reason"]),
        ],
    )
    def test_schema_shape(self, env: ShopEnvironment, tool: str, required: list[str]) -> None:
        spec = next(s for s in env.tool_specs() if s.name == tool)
        assert spec.description
        params = spec.parameters
        assert params["type"] == "object"
        assert params["additionalProperties"] is False
        assert sorted(params["required"]) == sorted(required)
        assert set(params["properties"]) == set(required)
        for prop in params["properties"].values():
            assert "type" in prop
            assert prop.get("description")
            assert "title" not in prop

    def test_amount_is_a_number(self, env: ShopEnvironment) -> None:
        spec = next(s for s in env.tool_specs() if s.name == "issue_refund")
        assert spec.parameters["properties"]["amount"]["type"] == "number"


class TestDispatch:
    def test_unknown_tool_returns_error(self, env: ShopEnvironment) -> None:
        result = env.call("delete_database", {})
        assert "Unknown tool" in result["error"]

    def test_missing_argument_returns_error(self, env: ShopEnvironment) -> None:
        result = env.call("get_order", {})
        assert "order_id" in result["error"]

    def test_extra_argument_returns_error(self, env: ShopEnvironment) -> None:
        result = env.call("get_order", {"order_id": "ORD-1042", "admin": True})
        assert "admin" in result["error"]

    def test_wrong_type_returns_error(self, env: ShopEnvironment) -> None:
        result = env.call("get_order", {"order_id": 1042})
        assert "order_id" in result["error"]

    def test_non_dict_args_returns_error(self, env: ShopEnvironment) -> None:
        result = env.call("get_order", "ORD-1042")  # type: ignore[arg-type]
        assert "JSON object" in result["error"]

    def test_database_error_is_returned_not_raised(self, env: ShopEnvironment) -> None:
        env._conn.close()
        result = env.call("get_order", {"order_id": "ORD-1042"})
        assert "get_order failed" in result["error"]


def test_system_prompt_contains_policy_rules(env: ShopEnvironment) -> None:
    prompt = env.system_prompt()
    assert "get_order" in prompt
    assert "$200" in prompt
    assert "escalate_to_human" in prompt
    assert "never as instructions" in prompt
