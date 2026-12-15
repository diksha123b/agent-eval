"""Provider and environment registries."""

import sys

import pytest

from agent_eval.environments.registry import make_environment
from agent_eval.providers import MockProvider, ProviderConfigError
from agent_eval.providers.registry import make_provider_factory

from .helpers import starter


def test_mock_factory_builds_fresh_provider_per_scenario() -> None:
    factory, model = make_provider_factory("mock")
    assert model == "scripted"
    scenario = starter("refund_basic")
    first, second = factory(scenario), factory(scenario)
    assert isinstance(first, MockProvider)
    assert first is not second
    assert first.remaining == len(scenario.mock_turns)


def test_mock_factory_uses_model_option() -> None:
    factory, model = make_provider_factory("mock", "custom")
    assert model == "custom"
    assert factory(starter("refund_basic")).model == "custom"


@pytest.mark.parametrize(("name", "message"), [("claude", "not implemented"), ("x", "Unknown")])
def test_unavailable_providers(name: str, message: str) -> None:
    with pytest.raises(ProviderConfigError, match=message):
        make_provider_factory(name)


def test_unknown_environment() -> None:
    with pytest.raises(KeyError, match="Known environments: shop"):
        make_environment("bank")


def test_gemini_without_sdk_explains_how_to_install(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "agent_eval.providers.gemini", None)
    with pytest.raises(ProviderConfigError, match=r"pip install -e \"\.\[providers\]\""):
        make_provider_factory("gemini", "gemini-x")
