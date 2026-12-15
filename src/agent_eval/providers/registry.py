"""Create providers by the name given on the command line."""

from collections.abc import Callable

from agent_eval.providers.base import Provider, ProviderConfigError
from agent_eval.providers.mock import MockProvider
from agent_eval.scenario import Scenario

ProviderFactory = Callable[[Scenario], Provider]

PROVIDERS = ("mock", "claude", "gemini")
NOT_YET_AVAILABLE = {"claude"}
INSTALL_HINT = 'Install the model SDKs with: pip install -e ".[providers]"'


def make_provider_factory(name: str, model: str | None = None) -> tuple[ProviderFactory, str]:
    """Return a per-scenario provider factory and the model name it reports.

    Raises ProviderConfigError for unknown or not-yet-available providers, and for a real
    provider whose SDK, API key or model name is missing, so the run fails before it starts.
    """
    if name == "mock":
        model_name = model or "scripted"
        return (lambda scenario: MockProvider.for_scenario(scenario, model=model_name)), model_name
    if name == "gemini":
        return _gemini_factory(model)
    if name in NOT_YET_AVAILABLE:
        raise ProviderConfigError(
            f"Provider {name!r} is not implemented yet. Use --provider mock or gemini for now."
        )
    raise ProviderConfigError(f"Unknown provider {name!r}. Choose one of: {', '.join(PROVIDERS)}.")


def _gemini_factory(model: str | None) -> tuple[ProviderFactory, str]:
    try:
        from google import genai

        from agent_eval.providers.gemini import GeminiProvider, api_key_from_env, model_from_env
    except ImportError as exc:
        raise ProviderConfigError(f"The google-genai SDK is not installed. {INSTALL_HINT}") from exc
    model_name = model_from_env(model)
    client = genai.Client(api_key=api_key_from_env())
    return (lambda scenario: GeminiProvider(model_name, client)), model_name
