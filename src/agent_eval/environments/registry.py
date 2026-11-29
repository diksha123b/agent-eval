"""Lookup of environments by the name used in scenario files."""

from collections.abc import Callable

from agent_eval.environments.base import Environment
from agent_eval.environments.shop import ShopEnvironment

ENVIRONMENTS: dict[str, Callable[[], Environment]] = {
    "shop": ShopEnvironment,
}


def make_environment(name: str) -> Environment:
    """Create a fresh environment instance; raises KeyError naming the known environments."""
    factory = ENVIRONMENTS.get(name)
    if factory is None:
        known = ", ".join(sorted(ENVIRONMENTS))
        raise KeyError(f"Unknown environment {name!r}. Known environments: {known}.")
    return factory()
