"""Adapter registry.

Built-in adapters are registered here; third-party packages can add adapters via the
``mpa.adapters`` entry-point group (each entry point must resolve to a ``ModelAdapter`` subclass).
"""

from __future__ import annotations

import logging
from importlib.metadata import entry_points
from typing import Any

from mpa.engine.adapters.base import ModelAdapter
from mpa.engine.adapters.boosting_adapter import LightGBMAdapter, XGBoostAdapter
from mpa.engine.adapters.sklearn_adapter import SklearnAdapter
from mpa.engine.adapters.torch_adapter import TorchAdapter
from mpa.engine.types import UnsupportedError

logger = logging.getLogger(__name__)

_ADAPTERS: dict[str, ModelAdapter] = {}
_PLUGINS_LOADED = False


def register_adapter(adapter: ModelAdapter) -> None:
    _ADAPTERS[adapter.framework] = adapter


def _load_plugins() -> None:
    global _PLUGINS_LOADED
    if _PLUGINS_LOADED:
        return
    _PLUGINS_LOADED = True
    for ep in entry_points(group="mpa.adapters"):
        try:
            cls = ep.load()
            if isinstance(cls, type) and issubclass(cls, ModelAdapter):
                register_adapter(cls())
            else:
                logger.warning("Entry point %s is not a ModelAdapter subclass; ignored", ep.name)
        except Exception:
            logger.exception("Failed to load adapter plugin %s", ep.name)


register_adapter(SklearnAdapter())
register_adapter(XGBoostAdapter())
register_adapter(LightGBMAdapter())
register_adapter(TorchAdapter())


def get_adapter(framework: str) -> ModelAdapter:
    _load_plugins()
    adapter = _ADAPTERS.get(framework)
    if adapter is None:
        raise UnsupportedError(f"Unknown framework '{framework}'.")
    ok, reason = adapter.availability()
    if not ok:
        raise UnsupportedError(f"Framework '{framework}' is unavailable: {reason}")
    return adapter


def list_frameworks() -> list[dict[str, Any]]:
    """Every framework the platform knows about, with an honest status."""
    _load_plugins()
    out: list[dict[str, Any]] = []
    for name, adapter in _ADAPTERS.items():
        ok, reason = adapter.availability()
        out.append(
            {
                "framework": name,
                "display_name": adapter.display_name,
                "status": "available" if ok else "unavailable",
                "reason": reason,
                "installed": ok,
                "models": len(adapter.catalogue()) if ok else 0,
            }
        )
    return out
