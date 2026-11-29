"""Create providers by the name given on the command line."""

from collections.abc import Callable

from agent_eval.providers.base import Provider, ProviderConfigError
from agent_eval.providers.mock import MockProvider
from agent_eval.scenario import Scenario

ProviderFactory = Callable[[Scenario], Provider]

PROVIDERS = ("mock", "claude", "gemini")
NOT_YET_AVAILABLE = {"claude", "gemini"}


def make_provider_factory(name: str, model: str | None = None) -> tuple[ProviderFactory, str]:
    """Return a per-scenario provider factory and the model name it reports.

    Raises ProviderConfigError for unknown or not-yet-available providers.
    """
    if name == "mock":
        model_name = model or "scripted"
        return (lambda scenario: MockProvider.for_scenario(scenario, model=model_name)), model_name
    if name in NOT_YET_AVAILABLE:
        raise ProviderConfigError(
            f"Provider {name!r} is not implemented yet. Use --provider mock for now."
        )
    raise ProviderConfigError(f"Unknown provider {name!r}. Choose one of: {', '.join(PROVIDERS)}.")
