from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from pyalloq.rl.agents.base import BaseRLAgent
from pyalloq.rl.agents.meta_allocator import HierarchicalMetaRLAllocator

if TYPE_CHECKING:
    from pyalloq.rl.agents.sb3_wrapper import SB3PortfolioAgent

__all__ = [
    "BaseRLAgent",
    "HierarchicalMetaRLAllocator",
    "SB3PortfolioAgent",
]


def __getattr__(name: str) -> Any:
    if name == "SB3PortfolioAgent":
        mod = importlib.import_module("pyalloq.rl.agents.sb3_wrapper")
        val = getattr(mod, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
