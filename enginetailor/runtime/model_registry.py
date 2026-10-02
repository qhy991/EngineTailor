"""Discoverable model-family construction boundary for the Runtime Host."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable


class ModelRegistryError(ValueError):
    """A model family is missing or violates the executable contract."""


@dataclass(frozen=True)
class LoadedModelFamily:
    model: object
    eos_token_ids: frozenset[int]

    def __post_init__(self) -> None:
        if not self.eos_token_ids or any(
            isinstance(value, bool) or not isinstance(value, int) or value < 0
            for value in self.eos_token_ids
        ):
            raise ModelRegistryError("eos_token_ids must contain token integers")


ModelFamilyLoader = Callable[[Any, Any, str, Any | None], LoadedModelFamily]


@runtime_checkable
class ModelFamilyPlugin(Protocol):
    """One model-family constructor behind a discoverable plugin boundary."""

    name: str

    def load(
        self,
        cfg: Any,
        weights: Any,
        device: str,
        execution_plan: Any | None,
    ) -> LoadedModelFamily: ...


@dataclass(frozen=True)
class _CallableModelFamilyPlugin:
    name: str
    loader: ModelFamilyLoader

    def load(
        self,
        cfg: Any,
        weights: Any,
        device: str,
        execution_plan: Any | None,
    ) -> LoadedModelFamily:
        return self.loader(cfg, weights, device, execution_plan)


_PLUGINS: dict[str, ModelFamilyPlugin] = {}


def register_model_family_plugin(plugin: ModelFamilyPlugin) -> None:
    if not isinstance(plugin, ModelFamilyPlugin):
        raise ModelRegistryError("model-family plugin violates the contract")
    name = plugin.name
    if not isinstance(name, str) or not name or name != name.strip():
        raise ModelRegistryError("model-family name must be canonical")
    existing = _PLUGINS.get(name)
    if existing is not None and existing is not plugin:
        raise ModelRegistryError(f"model family is already registered: {name}")
    _PLUGINS[name] = plugin


def register_model_family(name: str, loader: ModelFamilyLoader) -> None:
    if not isinstance(name, str) or not name or name != name.strip():
        raise ModelRegistryError("model-family name must be canonical")
    if not callable(loader):
        raise ModelRegistryError("model-family loader must be callable")
    existing = _PLUGINS.get(name)
    if isinstance(existing, _CallableModelFamilyPlugin) and existing.loader is loader:
        return
    if existing is not None:
        raise ModelRegistryError(f"model family is already registered: {name}")
    register_model_family_plugin(_CallableModelFamilyPlugin(name, loader))


def known_model_families() -> frozenset[str]:
    return frozenset(_PLUGINS)


def load_model_family(
    name: str,
    cfg: Any,
    weights: Any,
    device: str,
    execution_plan: Any | None = None,
) -> LoadedModelFamily:
    if execution_plan is not None and execution_plan.target.arch != name:
        raise ModelRegistryError(
            f"execution plan arch {execution_plan.target.arch!r} != {name!r}"
        )
    try:
        plugin = _PLUGINS[name]
    except KeyError as exc:
        choices = ", ".join(sorted(_PLUGINS)) or "<none>"
        raise ModelRegistryError(
            f"unsupported model family {name!r}; registered: {choices}"
        ) from exc
    loaded = plugin.load(cfg, weights, device, execution_plan)
    if not isinstance(loaded, LoadedModelFamily):
        raise ModelRegistryError(
            f"model-family loader {name!r} returned an invalid result"
        )
    return loaded


def _load_qwen3(cfg, weights, device: str, execution_plan) -> LoadedModelFamily:
    from ..models.qwen3.model import Qwen3

    model = Qwen3(
        cfg,
        weights,
        device,
        model_plan=(execution_plan.model if execution_plan is not None else None),
    )
    return LoadedModelFamily(model=model, eos_token_ids=frozenset({151645, 151643}))


def _load_llama(cfg, weights, device: str, execution_plan) -> LoadedModelFamily:
    from ..models.llama.model import Llama

    model = Llama(
        cfg,
        weights,
        device,
        model_plan=(execution_plan.model if execution_plan is not None else None),
        graph_plan=(execution_plan.graph if execution_plan is not None else None),
    )
    return LoadedModelFamily(
        model=model,
        eos_token_ids=frozenset({128001, 128008, 128009}),
    )


register_model_family("qwen3", _load_qwen3)
register_model_family("llama", _load_llama)
