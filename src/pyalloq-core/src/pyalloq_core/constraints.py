"""Shared combinatorial portfolio constraint specifications."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CombinatorialConstraintSpec:
    """Mixed-integer combinatorial constraints for single-period portfolio allocators.

    Defines institutional cardinality limits, buy-in holding thresholds, active
    position caps, and minimum-trade deadbands solved jointly inside the optimizer.
    Discrete share and round-lot sizing remains in `DiscreteShareAllocator`.

    Attributes:
        max_assets: Hard cardinality upper bound ``sum(z) <= max_assets``.
        min_assets: Hard cardinality lower bound ``sum(z) >= min_assets``.
        min_position: Minimum absolute weight threshold ``|w_i| >= min_position`` when active.
        max_position: Optional active-position cap tightening ``weight_bounds``.
        min_trade: Trade deadband requiring either ``w_i == w_prev_i`` or
            ``|w_i - w_prev_i| >= min_trade`` when ``current_weights`` is provided.
        max_trades: Maximum number of assets traded relative to ``current_weights``.
        mip_solver: Optional explicit CVXPY solver override for MIP / MIQP solves.
        oa_max_iter: Maximum Outer-Approximation iterations when no native MIQP solver exists.
        oa_tol: Relative convergence tolerance for Outer-Approximation optimality gap.
        dinkelbach_max_iter: Maximum Dinkelbach fractional iterations for ``MAX_SHARPE``.
        dinkelbach_tol: Convergence tolerance for Dinkelbach iterations.
        zero_tol: Threshold below which solved weights/trades snap cleanly to zero.
    """

    max_assets: int | None = None
    min_assets: int | None = None
    min_position: float | None = None
    max_position: float | None = None
    min_trade: float | None = None
    max_trades: int | None = None
    mip_solver: str | None = None
    oa_max_iter: int = 30
    oa_tol: float = 1e-5
    dinkelbach_max_iter: int = 15
    dinkelbach_tol: float = 1e-6
    zero_tol: float = 1e-6

    def __post_init__(self) -> None:
        if self.max_assets is not None and self.max_assets < 1:
            raise ValueError("`max_assets` must be >= 1.")
        if self.min_assets is not None and self.min_assets < 0:
            raise ValueError("`min_assets` must be >= 0.")
        if (
            self.min_assets is not None
            and self.max_assets is not None
            and self.min_assets > self.max_assets
        ):
            raise ValueError("`min_assets` cannot exceed `max_assets`.")
        if self.min_position is not None and self.min_position < 0.0:
            raise ValueError("`min_position` must be >= 0.")
        if self.max_position is not None and self.max_position <= 0.0:
            raise ValueError("`max_position` must be > 0.")
        if (
            self.min_position is not None
            and self.max_position is not None
            and self.min_position > self.max_position
        ):
            raise ValueError("`min_position` cannot exceed `max_position`.")
        if self.min_trade is not None and self.min_trade < 0.0:
            raise ValueError("`min_trade` must be >= 0.")
        if self.max_trades is not None and self.max_trades < 0:
            raise ValueError("`max_trades` must be >= 0.")
        if self.oa_max_iter < 1:
            raise ValueError("`oa_max_iter` must be >= 1.")
        if self.oa_tol <= 0.0:
            raise ValueError("`oa_tol` must be > 0.")
        if self.dinkelbach_max_iter < 1:
            raise ValueError("`dinkelbach_max_iter` must be >= 1.")
        if self.dinkelbach_tol <= 0.0:
            raise ValueError("`dinkelbach_tol` must be > 0.")
        if self.zero_tol < 0.0:
            raise ValueError("`zero_tol` must be >= 0.")

    @property
    def has_active_position_binaries(self) -> bool:
        """Whether cardinality or buy-in constraints require active-asset binaries."""
        return (
            self.max_assets is not None
            or (self.min_assets is not None and self.min_assets > 0)
            or (self.min_position is not None and self.min_position > 0.0)
        )

    @property
    def has_trade_binaries(self) -> bool:
        """Whether minimum-trade deadbands or max-trades require trade binaries."""
        return (
            self.min_trade is not None and self.min_trade > 0.0
        ) or self.max_trades is not None

    @property
    def has_binary_constraints(self) -> bool:
        """Whether any position or trade binary variables can be activated."""
        return self.has_active_position_binaries or self.has_trade_binaries

    def is_active_for(self, has_current_weights: bool) -> bool:
        """Whether combinatorial binary constraints are active for a given solve."""
        if self.has_active_position_binaries:
            return True
        return has_current_weights and self.has_trade_binaries
