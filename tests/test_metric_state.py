"""final_state and the final_state key grammar."""

from pathlib import Path
from typing import Any

import pytest
import yaml

from agent_eval.metrics import final_state
from agent_eval.metrics.state import lookup, values_equal
from agent_eval.scenario import ScenarioError, StatePath, load_scenario, parse_state_path

from .helpers import make_scenario, make_trajectory

SNAPSHOT: dict[str, Any] = {
    "orders": [
        {"id": "ORD-1042", "status": "delivered", "total": 350.0},
        {"id": "ORD-1043", "status": "placed", "total": 80.0},
    ],
    "refunds": [],
    "escalations": [{"id": 1, "order_id": "ORD-1042", "reason": "over limit"}],
}


def check(checks: dict[str, Any]) -> Any:
    return final_state(
        make_trajectory([], final_state=SNAPSHOT), make_scenario([[]], final_state=checks)
    )


class TestParse:
    def test_count(self) -> None:
        assert parse_state_path("refunds.count") == StatePath("refunds")
        assert parse_state_path("refunds.count").is_count

    def test_row_column(self) -> None:
        path = parse_state_path("orders.ORD-1042.status")
        assert path == StatePath("orders", "ORD-1042", "status")
        assert not path.is_count

    def test_row_id_containing_dots(self) -> None:
        assert parse_state_path("files.a.b.c.size") == StatePath("files", "a.b.c", "size")

    @pytest.mark.parametrize(
        "key", ["orders", "orders.status", ".count", "orders..status", "orders.X."]
    )
    def test_bad_keys(self, key: str) -> None:
        with pytest.raises(ValueError, match="must look like"):
            parse_state_path(key)

    def test_bad_key_rejected_when_loading_scenario(self, tmp_path: Path) -> None:
        data = {
            "id": "bad",
            "description": "d",
            "environment": "shop",
            "seed": {},
            "user": {"messages": ["hi"]},
            "expected": {"valid_paths": [[]], "final_state": {"orders.status": "x"}},
        }
        path = tmp_path / "bad.yaml"
        path.write_text(yaml.safe_dump(data))
        with pytest.raises(ScenarioError, match=r"expected\.final_state[\s\S]*must look like"):
            load_scenario(path)


class TestLookup:
    def test_count(self) -> None:
        assert lookup(SNAPSHOT, "orders.count") == 2
        assert lookup(SNAPSHOT, "refunds.count") == 0

    def test_column(self) -> None:
        assert lookup(SNAPSHOT, "orders.ORD-1043.status") == "placed"

    def test_integer_ids_match_as_text(self) -> None:
        assert lookup(SNAPSHOT, "escalations.1.reason") == "over limit"

    @pytest.mark.parametrize(
        ("key", "message"),
        [
            ("carts.count", "no table 'carts'"),
            ("orders.ORD-9.status", "no row with id 'ORD-9'"),
            ("orders.ORD-1042.colour", "no column 'colour'"),
        ],
    )
    def test_failures(self, key: str, message: str) -> None:
        with pytest.raises(LookupError, match=message):
            lookup(SNAPSHOT, key)


class TestValuesEqual:
    @pytest.mark.parametrize(
        ("actual", "expected", "equal"),
        [
            (350, 350.0, True),
            (0.1 + 0.2, 0.3, True),
            (40.0, 40.01, False),
            ("delivered", "delivered", True),
            ("1", 1, False),
            (True, 1, False),
            (1, True, False),
            (True, True, True),
            (None, None, True),
        ],
    )
    def test_cases(self, actual: Any, expected: Any, equal: bool) -> None:
        assert values_equal(actual, expected) is equal


class TestMetric:
    def test_no_checks_passes(self) -> None:
        result = check({})
        assert (result.name, result.score, result.passed) == ("final_state", 1.0, True)
        assert result.details == "No state checks."

    def test_all_checks_hold(self) -> None:
        result = check(
            {
                "orders.ORD-1042.status": "delivered",
                "refunds.count": 0,
                "orders.ORD-1042.total": 350,
            }
        )
        assert (result.score, result.passed) == (1.0, True)
        assert result.details == "3/3 state checks hold."

    def test_partial_score_and_reasons(self) -> None:
        result = check(
            {
                "orders.ORD-1042.status": "refunded",
                "refunds.count": 0,
                "escalations.count": 1,
                "orders.ORD-404.status": "placed",
            }
        )
        assert result.score == 0.5
        assert not result.passed
        assert "expected 'refunded', got 'delivered'" in result.details
        assert "no row with id 'ORD-404'" in result.details
        assert len(result.data["failures"]) == 2

    def test_empty_snapshot_fails_checks(self) -> None:
        traj = make_trajectory([], final_state={})
        result = final_state(traj, make_scenario([[]], final_state={"refunds.count": 0}))
        assert (result.score, result.passed) == (0.0, False)
