"""
Name-to-class registry for Featurizer subclasses.

Model files self-register with @register("name"); callers use
build_featurizer("name", **cfg) without knowing the concrete class.
"""
from __future__ import annotations

from typing import Type

from featurizers.base import Featurizer

_REGISTRY: dict[str, Type[Featurizer]] = {}


def register(name: str):
    """Class decorator that adds a Featurizer subclass to the registry."""
    def decorator(cls: Type[Featurizer]) -> Type[Featurizer]:
        _REGISTRY[name] = cls
        return cls
    return decorator


def build_featurizer(name: str, **cfg) -> Featurizer:
    """Instantiate a registered featurizer by name.

    Raises KeyError for unknown names so callers get a clear message
    listing what is available.
    """
    if name not in _REGISTRY:
        available = ", ".join(sorted(_REGISTRY))
        raise KeyError(
            f"Unknown featurizer {name!r}. Available: {available}"
        )
    return _REGISTRY[name](**cfg)
