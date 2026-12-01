"""Canonical public configuration for MUSTER."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class MusterConfig:
    """Inference controls for the reported M=3/H=4 setting.

    ``route_horizon`` counts the seed page, so H=4 permits the seed and at
    most three additional pages on each route.
    """

    initial_seeds: int = 3
    route_horizon: int = 4
    initial_pool_k: int = 8
    final_k: int = 8
    visual_neighbors: int = 8
    auxiliary_routes: int = 0
    semantic_top_k: int = 3
    traversal_structural_weight: float = 0.25
    final_structural_weight: float = 0.0
    fusion: str = "residual_noisy_or"
    edge_types: tuple[str, ...] = ("adjacent", "reference", "semantic")

    def validate(self) -> None:
        if self.initial_seeds < 1:
            raise ValueError("initial_seeds must be positive")
        if self.route_horizon < 1:
            raise ValueError("route_horizon must be positive")
        if self.initial_pool_k < self.initial_seeds:
            raise ValueError("initial_pool_k must be at least initial_seeds")
        if self.final_k < 1:
            raise ValueError("final_k must be positive")
        if self.auxiliary_routes != 0:
            raise ValueError("the released protocol uses auxiliary_routes=0")
        if self.fusion != "residual_noisy_or":
            raise ValueError("the released protocol uses residual_noisy_or")
        unknown = set(self.edge_types) - {"adjacent", "reference", "semantic"}
        if unknown:
            raise ValueError(f"unknown edge types: {sorted(unknown)}")

    def to_dict(self) -> dict:
        self.validate()
        return asdict(self)


DEFAULT_CONFIG = MusterConfig()
