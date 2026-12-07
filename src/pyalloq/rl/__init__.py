from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from pyalloq.rl.agents import (
    BaseRLAgent,
    HierarchicalMetaRLAllocator,
)
from pyalloq.rl.envs import (
    MetaPortfolioEnv,
    POMDPPortfolioEnv,
    PortfolioGymEnv,
    ScenarioPortfolioEnv,
)
from pyalloq.rl.exploratory_mv import (
    ExploratoryRegimeMVAllocator,
    ExploratoryRegimeRLAllocator,
    WonhamRegimeFilter,
)
from pyalloq.rl.rewards import (
    BaseRewardFunction,
    CARAUtilReward,
    DifferentialSharpeReward,
    StepwiseSortinoReward,
)
from pyalloq.rl.thermodynamics import (
    SignatureMMDDiagnostics,
    SignatureMMDRegimeGate,
    ThermodynamicDiagnostics,
    WassersteinRegimeGate,
)
from pyalloq.rl.wrappers import (
    DictFlattenWrapper,
    EndogenousLiquidityImpactWrapper,
    FeatureNormalizationWrapper,
    make_dict_space,
)

if TYPE_CHECKING:
    from pyalloq.dl.policy import BasePolicyNetwork, UnifiedE2EPolicyNetwork
    from pyalloq.rl.agents.sb3_wrapper import SB3PortfolioAgent
    from pyalloq.rl.allocator import RLAllocator
    from pyalloq.rl.trajectory import DeepHedgingTrajectoryTrainer, TrajectoryPolicyNet

_LAZY_TORCH_EXPORTS: dict[str, tuple[str, str]] = {
    "BasePolicyNetwork": ("pyalloq.dl.policy", "BasePolicyNetwork"),
    "UnifiedE2EPolicyNetwork": ("pyalloq.dl.policy", "UnifiedE2EPolicyNetwork"),
    "SB3PortfolioAgent": ("pyalloq.rl.agents.sb3_wrapper", "SB3PortfolioAgent"),
    "RLAllocator": ("pyalloq.rl.allocator", "RLAllocator"),
    "DeepHedgingTrajectoryTrainer": (
        "pyalloq.rl.trajectory",
        "DeepHedgingTrajectoryTrainer",
    ),
    "TrajectoryPolicyNet": ("pyalloq.rl.trajectory", "TrajectoryPolicyNet"),
}

__all__ = [
    "BasePolicyNetwork",
    "BaseRLAgent",
    "BaseRewardFunction",
    "CARAUtilReward",
    "DeepHedgingTrajectoryTrainer",
    "DictFlattenWrapper",
    "DifferentialSharpeReward",
    "EndogenousLiquidityImpactWrapper",
    "ExploratoryRegimeMVAllocator",
    "ExploratoryRegimeRLAllocator",
    "FeatureNormalizationWrapper",
    "HierarchicalMetaRLAllocator",
    "MetaPortfolioEnv",
    "POMDPPortfolioEnv",
    "PortfolioGymEnv",
    "RLAllocator",
    "SB3PortfolioAgent",
    "ScenarioPortfolioEnv",
    "SignatureMMDDiagnostics",
    "SignatureMMDRegimeGate",
    "StepwiseSortinoReward",
    "ThermodynamicDiagnostics",
    "TrajectoryPolicyNet",
    "UnifiedE2EPolicyNetwork",
    "WassersteinRegimeGate",
    "WonhamRegimeFilter",
    "make_dict_space",
]


def __getattr__(name: str) -> Any:
    target = _LAZY_TORCH_EXPORTS.get(name)
    if target is not None:
        mod_path, attr_name = target
        mod = importlib.import_module(mod_path)
        val = getattr(mod, attr_name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
