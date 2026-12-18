"""Theorem 1 analytical bounds and discrete-event multi-agent MESI simulator."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
import random
from typing import Any, Callable, Sequence

from .coordinator import ArtifactRegistry, CoordinatorService
from .runtime import AgentRuntime, InMemoryEventBus
from .states import MESIState
from .strategies import (
    AccessCountStrategy,
    BroadcastBaseline,
    EagerStrategy,
    LazyStrategy,
    LeaseStrategy,
    SyncStrategy,
)
from .verifier import InvariantChecker

CANONICAL_SEEDS: tuple[int, ...] = (20260305, 20260306, 20260307, 20260308)


def _validate_non_negative_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must be >= 0, got {value}")
    return value


def _validate_probability(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number in [0.0, 1.0]")
    val = float(value)
    if not math.isfinite(val) or val < 0.0 or val > 1.0:
        raise ValueError(f"{name} must be finite and in [0.0, 1.0], got {value}")
    return val


def broadcast_cost(
    num_agents: int,
    num_steps: int,
    artifact_sizes: Sequence[int],
) -> int:
    """Compute ``T_broadcast = n * S * sum_{i=1}^m |d_i|``."""
    n = _validate_non_negative_int(num_agents, "num_agents")
    s = _validate_non_negative_int(num_steps, "num_steps")
    sizes = [_validate_non_negative_int(sz, "artifact_size") for sz in artifact_sizes]
    if n == 0 or s == 0 or not sizes:
        return 0
    return n * s * sum(sizes)


def coherent_upper_bound(
    num_agents: int,
    write_counts: Sequence[int],
    artifact_sizes: Sequence[int],
) -> int:
    """Compute Theorem 1 upper bound ``sum_{i=1}^m n * (n + W(d_i)) * |d_i|``."""
    n = _validate_non_negative_int(num_agents, "num_agents")
    writes = [_validate_non_negative_int(w, "write_count") for w in write_counts]
    sizes = [_validate_non_negative_int(sz, "artifact_size") for sz in artifact_sizes]
    if len(writes) != len(sizes):
        raise ValueError("write_counts and artifact_sizes must have identical length")
    if n == 0 or not sizes:
        return 0
    return sum(n * (n + w) * sz for w, sz in zip(writes, sizes))


def savings_lower_bound(
    num_agents: int,
    num_steps: int,
    write_counts: Sequence[int],
    artifact_sizes: Sequence[int],
) -> float:
    """Compute Theorem 1 relative token-savings lower bound ``1 - T_upper / T_broadcast``."""
    b_cost = broadcast_cost(num_agents, num_steps, artifact_sizes)
    u_cost = coherent_upper_bound(num_agents, write_counts, artifact_sizes)
    if b_cost == 0:
        return 0.0
    return (b_cost - u_cost) / b_cost


def uniform_savings_lower_bound(
    num_agents: int,
    num_steps: int,
    volatility: float,
) -> float:
    """Compute simplified uniform-artifact lower bound ``1 - n/S - V``."""
    n = _validate_non_negative_int(num_agents, "num_agents")
    s = _validate_non_negative_int(num_steps, "num_steps")
    v = _validate_probability(volatility, "volatility")
    if n == 0 or s == 0:
        return 0.0
    cliff = (s - n) / s
    if v == cliff:
        return 0.0
    return float(Fraction(s - n, s) - Fraction(str(v)))


def analytical_volatility_cliff(num_agents: int, num_steps: int) -> float:
    """Compute analytical volatility cliff ``V* = 1 - n / S``."""
    n = _validate_non_negative_int(num_agents, "num_agents")
    s = _validate_non_negative_int(num_steps, "num_steps")
    if s == 0:
        return 0.0
    return (s - n) / s


@dataclass(frozen=True)
class SimulationConfig:
    """Configuration for a single discrete-event multi-agent coherence run."""

    num_agents: int = 4
    num_artifacts: int = 3
    artifact_size_tokens: int = 4096
    artifact_sizes: tuple[int, ...] | None = None
    num_steps: int = 40
    volatility: float = 0.10
    action_probability: float = 0.75
    artifact_access_probability: float = 0.65
    invalidation_token_cost: int = 12
    sub_writes_per_turn: int = 2
    k_ver: int = 3
    k_steps: int = 3
    seed: int = 20260305

    def __post_init__(self) -> None:
        _validate_non_negative_int(self.num_agents, "num_agents")
        _validate_non_negative_int(self.num_artifacts, "num_artifacts")
        _validate_non_negative_int(self.artifact_size_tokens, "artifact_size_tokens")
        _validate_non_negative_int(self.num_steps, "num_steps")
        _validate_probability(self.volatility, "volatility")
        _validate_probability(self.action_probability, "action_probability")
        _validate_probability(
            self.artifact_access_probability, "artifact_access_probability"
        )
        _validate_non_negative_int(
            self.invalidation_token_cost, "invalidation_token_cost"
        )
        sub_w = _validate_non_negative_int(self.sub_writes_per_turn, "sub_writes_per_turn")
        if sub_w < 1:
            raise ValueError("sub_writes_per_turn must be >= 1")
        kv = _validate_non_negative_int(self.k_ver, "k_ver")
        if kv < 1:
            raise ValueError("k_ver must be >= 1")
        ks = _validate_non_negative_int(self.k_steps, "k_steps")
        if ks < 1:
            raise ValueError("k_steps must be >= 1")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise TypeError("seed must be an integer")
        if self.artifact_sizes is not None:
            for sz in self.artifact_sizes:
                _validate_non_negative_int(sz, "artifact_sizes element")
            if len(self.artifact_sizes) != self.num_artifacts:
                raise ValueError(
                    "len(artifact_sizes) must equal num_artifacts when provided"
                )

    def resolved_artifact_sizes(self) -> tuple[int, ...]:
        if self.artifact_sizes is not None:
            return tuple(self.artifact_sizes)
        return (self.artifact_size_tokens,) * self.num_artifacts


@dataclass(frozen=True)
class SimulationRunResult:
    """Quantitative telemetry produced by one discrete-event simulation run."""

    strategy_name: str
    seed: int
    num_agents: int
    num_artifacts: int
    num_steps: int
    volatility: float
    broadcast_tokens: int
    coherent_upper_bound_tokens: int
    sync_tokens: int
    fetch_tokens: int
    invalidation_tokens: int
    fetch_count: int
    invalidation_count: int
    cache_hits: int
    cache_misses: int
    total_writes: int
    token_savings_ratio: float
    theorem1_lower_bound: float
    meets_theorem1_bound: bool
    invariant_violations: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "strategy_name": self.strategy_name,
            "seed": self.seed,
            "num_agents": self.num_agents,
            "num_artifacts": self.num_artifacts,
            "num_steps": self.num_steps,
            "volatility": self.volatility,
            "broadcast_tokens": self.broadcast_tokens,
            "coherent_upper_bound_tokens": self.coherent_upper_bound_tokens,
            "sync_tokens": self.sync_tokens,
            "fetch_tokens": self.fetch_tokens,
            "invalidation_tokens": self.invalidation_tokens,
            "fetch_count": self.fetch_count,
            "invalidation_count": self.invalidation_count,
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
            "total_writes": self.total_writes,
            "token_savings_ratio": round(self.token_savings_ratio, 6),
            "theorem1_lower_bound": round(self.theorem1_lower_bound, 6),
            "meets_theorem1_bound": self.meets_theorem1_bound,
            "invariant_violations": self.invariant_violations,
        }


@dataclass(frozen=True)
class ScenarioSummary:
    """Aggregated multi-seed summary for a canonical benchmark scenario."""

    scenario_id: str
    volatility: float
    expected_lower_bound: float
    mean_savings_ratio: float
    min_savings_ratio: float
    max_savings_ratio: float
    mean_sync_tokens: float
    broadcast_tokens: int
    all_seeds_pass: bool
    seed_results: tuple[SimulationRunResult, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenario_id": self.scenario_id,
            "volatility": self.volatility,
            "expected_lower_bound": round(self.expected_lower_bound, 6),
            "mean_savings_ratio": round(self.mean_savings_ratio, 6),
            "min_savings_ratio": round(self.min_savings_ratio, 6),
            "max_savings_ratio": round(self.max_savings_ratio, 6),
            "mean_sync_tokens": round(self.mean_sync_tokens, 2),
            "broadcast_tokens": self.broadcast_tokens,
            "all_seeds_pass": self.all_seeds_pass,
            "seeds": [r.to_dict() for r in self.seed_results],
        }


@dataclass(frozen=True)
class PointerWorkloadResult:
    """Comparison of Eager inline pre-population vs Lazy pointer cold-miss dereferencing."""

    num_agents: int
    num_artifacts: int
    num_steps: int
    volatility: float
    cold_miss_rate: float
    pointer_tokens: int
    broadcast_tokens: int
    eager_prepopulated_tokens: int
    eager_prepopulated_fetches: int
    eager_prepopulated_hit_rate: float
    lazy_pointer_tokens: int
    lazy_pointer_fetches: int
    lazy_pointer_cold_misses: int
    lazy_pointer_hit_rate: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_agents": self.num_agents,
            "num_artifacts": self.num_artifacts,
            "num_steps": self.num_steps,
            "volatility": self.volatility,
            "cold_miss_rate": self.cold_miss_rate,
            "pointer_tokens": self.pointer_tokens,
            "broadcast_tokens": self.broadcast_tokens,
            "eager_prepopulated_tokens": self.eager_prepopulated_tokens,
            "eager_prepopulated_fetches": self.eager_prepopulated_fetches,
            "eager_prepopulated_hit_rate": round(self.eager_prepopulated_hit_rate, 6),
            "lazy_pointer_tokens": self.lazy_pointer_tokens,
            "lazy_pointer_fetches": self.lazy_pointer_fetches,
            "lazy_pointer_cold_misses": self.lazy_pointer_cold_misses,
            "lazy_pointer_hit_rate": round(self.lazy_pointer_hit_rate, 6),
        }


class SimulationEngine:
    """Deterministic discrete-event multi-agent artifact synchronization simulator."""

    def run(
        self,
        config: SimulationConfig,
        strategy_factory: Callable[[], SyncStrategy] | None = None,
    ) -> SimulationRunResult:
        """Execute one deterministic discrete-event simulation under ``strategy_factory``."""
        strategy = (
            strategy_factory()
            if strategy_factory is not None
            else LazyStrategy(invalidation_token_cost=config.invalidation_token_cost)
        )
        sizes = config.resolved_artifact_sizes()
        write_budget_per_artifact = int(round(config.volatility * config.num_steps))
        write_counts = [write_budget_per_artifact for _ in range(config.num_artifacts)]

        b_tokens = broadcast_cost(config.num_agents, config.num_steps, sizes)
        u_tokens = coherent_upper_bound(config.num_agents, write_counts, sizes)
        lower_bound = savings_lower_bound(
            config.num_agents, config.num_steps, write_counts, sizes
        )

        if (
            config.num_agents == 0
            or config.num_artifacts == 0
            or config.num_steps == 0
        ):
            return SimulationRunResult(
                strategy_name=strategy.name,
                seed=config.seed,
                num_agents=config.num_agents,
                num_artifacts=config.num_artifacts,
                num_steps=config.num_steps,
                volatility=config.volatility,
                broadcast_tokens=b_tokens,
                coherent_upper_bound_tokens=u_tokens,
                sync_tokens=0,
                fetch_tokens=0,
                invalidation_tokens=0,
                fetch_count=0,
                invalidation_count=0,
                cache_hits=0,
                cache_misses=0,
                total_writes=0,
                token_savings_ratio=0.0,
                theorem1_lower_bound=lower_bound,
                meets_theorem1_bound=True,
                invariant_violations=0,
            )

        rng = random.Random(config.seed)
        registry = ArtifactRegistry()
        bus = InMemoryEventBus()
        coordinator = CoordinatorService(
            registry=registry,
            strategy=strategy,
            event_sink=bus,
        )

        artifact_ids: list[str] = []
        for idx, sz in enumerate(sizes):
            aid = f"artifact_{idx}"
            artifact_ids.append(aid)
            coordinator.register_artifact(
                artifact_id=aid,
                content=f"initial:{aid}:v0",
                size_tokens=sz,
                author_id="bootstrap",
                initial_version=0,
            )

        runtimes = [
            AgentRuntime(f"agent_{idx}", coordinator, bus)
            for idx in range(config.num_agents)
        ]
        checker = InvariantChecker(
            k_ver=config.k_ver,
            k_steps=config.k_steps,
        )

        # Pre-schedule exact W(d_i) = round(V * S) write steps per artifact.
        scheduled_write_steps: dict[str, set[int]] = {}
        all_steps = list(range(1, config.num_steps + 1))
        for aid in artifact_ids:
            chosen = rng.sample(all_steps, k=min(write_budget_per_artifact, len(all_steps)))
            scheduled_write_steps[aid] = set(chosen)

        total_writes = 0
        violation_count = 0

        for step in all_steps:
            coordinator.advance_step(1)
            if strategy.is_broadcast_baseline():
                coordinator.broadcast_step()

            active_indices = [
                idx
                for idx in range(config.num_agents)
                if rng.random() < config.action_probability
            ]

            # Conditional artifact access sets R(a, s) subseteq D for active agents.
            access_map: dict[int, set[str]] = {}
            for idx in active_indices:
                chosen_artifacts = {
                    aid
                    for aid in artifact_ids
                    if rng.random() < config.artifact_access_probability
                }
                if not chosen_artifacts:
                    chosen_artifacts.add(artifact_ids[rng.randrange(len(artifact_ids))])
                access_map[idx] = chosen_artifacts

            for aid in artifact_ids:
                is_write_step = step in scheduled_write_steps[aid]
                if not is_write_step:
                    for idx in active_indices:
                        if aid in access_map[idx]:
                            runtimes[idx].read(aid)
                            violation_count += len(
                                checker.verify_coordinator(
                                    coordinator,
                                    runtimes=runtimes,
                                    read_agent_id=runtimes[idx].agent_id,
                                    artifact_id=aid,
                                )
                            )
                else:
                    candidate_pool = (
                        active_indices
                        if active_indices
                        else list(range(config.num_agents))
                    )
                    writer_idx = candidate_pool[rng.randrange(len(candidate_pool))]
                    writer = runtimes[writer_idx]

                    if strategy.is_broadcast_baseline():
                        # Direct authority update rebroadcast on next step.
                        if writer.get_state(aid) is not MESIState.S:
                            writer.fetch(aid)
                        writer.upgrade(aid)
                        writer.write(aid, f"payload:{aid}:step={step}:w={writer.agent_id}")
                        writer.commit(aid)
                        total_writes += 1
                    else:
                        if writer.get_state(aid) is not MESIState.S:
                            writer.read(aid)
                        writer.upgrade(aid)
                        writer.write(
                            aid, f"draft:{aid}:step={step}:sub=0:w={writer.agent_id}"
                        )

                        # Interleaved peer reads during active write lease before final Commit.
                        for idx in active_indices:
                            if idx != writer_idx and aid in access_map[idx]:
                                runtimes[idx].read(aid)
                                violation_count += len(
                                    checker.verify_coordinator(
                                        coordinator,
                                        runtimes=runtimes,
                                        read_agent_id=runtimes[idx].agent_id,
                                        artifact_id=aid,
                                    )
                                )

                        for sub in range(1, config.sub_writes_per_turn):
                            writer.write(
                                aid,
                                f"refined:{aid}:step={step}:sub={sub}:w={writer.agent_id}",
                            )
                        writer.commit(aid)
                        total_writes += 1
                        violation_count += len(
                            checker.verify_coordinator(
                                coordinator,
                                runtimes=runtimes,
                                artifact_id=aid,
                            )
                        )

        if strategy.is_broadcast_baseline():
            sync_tokens = coordinator.broadcast_tokens
            fetch_tokens = 0
            invalidation_tokens = 0
        else:
            sync_tokens = coordinator.total_sync_tokens
            fetch_tokens = coordinator.fetch_tokens
            invalidation_tokens = coordinator.invalidation_tokens

        savings = 0.0 if b_tokens == 0 else (b_tokens - sync_tokens) / b_tokens
        total_hits = sum(rt.cache_hits for rt in runtimes)
        total_misses = sum(rt.cache_misses for rt in runtimes)

        return SimulationRunResult(
            strategy_name=strategy.name,
            seed=config.seed,
            num_agents=config.num_agents,
            num_artifacts=config.num_artifacts,
            num_steps=config.num_steps,
            volatility=config.volatility,
            broadcast_tokens=b_tokens,
            coherent_upper_bound_tokens=u_tokens,
            sync_tokens=sync_tokens,
            fetch_tokens=fetch_tokens,
            invalidation_tokens=invalidation_tokens,
            fetch_count=coordinator.fetch_count,
            invalidation_count=coordinator.invalidation_count,
            cache_hits=total_hits,
            cache_misses=total_misses,
            total_writes=total_writes,
            token_savings_ratio=savings,
            theorem1_lower_bound=lower_bound,
            meets_theorem1_bound=(savings + 1e-12 >= lower_bound),
            invariant_violations=violation_count,
        )

    def run_canonical_scenarios(
        self,
        seeds: Sequence[int] = CANONICAL_SEEDS,
    ) -> tuple[ScenarioSummary, ...]:
        """Run Canonical Scenarios A-D across V in {0.05, 0.10, 0.25, 0.50}."""
        specs = (
            ("A", 0.05, 0.85),
            ("B", 0.10, 0.80),
            ("C", 0.25, 0.65),
            ("D", 0.50, 0.40),
        )
        summaries: list[ScenarioSummary] = []
        for scenario_id, vol, expected_lb in specs:
            runs: list[SimulationRunResult] = []
            for seed in seeds:
                cfg = SimulationConfig(
                    num_agents=4,
                    num_artifacts=3,
                    artifact_size_tokens=4096,
                    num_steps=40,
                    volatility=vol,
                    action_probability=0.75,
                    invalidation_token_cost=12,
                    seed=seed,
                )
                runs.append(
                    self.run(
                        cfg,
                        lambda: LazyStrategy(invalidation_token_cost=12),
                    )
                )
            ratios = [r.token_savings_ratio for r in runs]
            mean_ratio = sum(ratios) / len(ratios)
            mean_tokens = sum(r.sync_tokens for r in runs) / len(runs)
            all_pass = all(
                r.token_savings_ratio >= expected_lb and r.invariant_violations == 0
                for r in runs
            )
            summaries.append(
                ScenarioSummary(
                    scenario_id=scenario_id,
                    volatility=vol,
                    expected_lower_bound=expected_lb,
                    mean_savings_ratio=mean_ratio,
                    min_savings_ratio=min(ratios),
                    max_savings_ratio=max(ratios),
                    mean_sync_tokens=mean_tokens,
                    broadcast_tokens=runs[0].broadcast_tokens,
                    all_seeds_pass=all_pass,
                    seed_results=tuple(runs),
                )
            )
        return tuple(summaries)

    def run_volatility_cliff_sweep(
        self,
        *,
        volatilities: Sequence[float] = (0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 1.00),
        seed: int = 20260305,
    ) -> dict[str, Any]:
        """Sweep volatility V across [0.01, 1.00] around analytical cliff V* = 1 - n/S."""
        points: list[dict[str, Any]] = []
        for vol in volatilities:
            cfg = SimulationConfig(
                num_agents=4,
                num_artifacts=3,
                artifact_size_tokens=4096,
                num_steps=40,
                volatility=vol,
                action_probability=0.75,
                invalidation_token_cost=12,
                seed=seed,
            )
            lazy_res = self.run(cfg, lambda: LazyStrategy(invalidation_token_cost=12))
            eager_res = self.run(cfg, lambda: EagerStrategy(invalidation_token_cost=12))
            points.append(
                {
                    "volatility": vol,
                    "theorem1_lower_bound": round(lazy_res.theorem1_lower_bound, 6),
                    "lazy_savings_ratio": round(lazy_res.token_savings_ratio, 6),
                    "eager_savings_ratio": round(eager_res.token_savings_ratio, 6),
                    "lazy_sync_tokens": lazy_res.sync_tokens,
                    "eager_sync_tokens": eager_res.sync_tokens,
                    "broadcast_tokens": lazy_res.broadcast_tokens,
                    "lazy_positive_savings": lazy_res.token_savings_ratio > 0.0,
                }
            )
        return {
            "analytical_cliff": round(analytical_volatility_cliff(4, 40), 6),
            "seed": seed,
            "points": points,
        }

    def run_strategy_comparison(
        self,
        *,
        volatility: float = 0.10,
        seed: int = 20260305,
    ) -> dict[str, Any]:
        """Compare Broadcast, Eager, Lazy, Lease (10 steps), Access-Count (k=8), and Pointer workload."""
        cfg = SimulationConfig(
            num_agents=4,
            num_artifacts=3,
            artifact_size_tokens=4096,
            num_steps=40,
            volatility=volatility,
            action_probability=0.75,
            invalidation_token_cost=12,
            seed=seed,
        )
        factories: tuple[tuple[str, Callable[[], SyncStrategy]], ...] = (
            ("broadcast", lambda: BroadcastBaseline()),
            ("eager", lambda: EagerStrategy(invalidation_token_cost=12)),
            ("lazy", lambda: LazyStrategy(invalidation_token_cost=12)),
            ("lease_10_steps", lambda: LeaseStrategy(ttl_steps=10, invalidation_token_cost=12)),
            (
                "access_count_k8",
                lambda: AccessCountStrategy(max_reads=8, invalidation_token_cost=12),
            ),
        )
        results: dict[str, dict[str, Any]] = {}
        for label, factory in factories:
            run_res = self.run(cfg, factory)
            results[label] = run_res.to_dict()

        pointer_res = self.run_pointer_semantics_workload(
            volatility=volatility,
            seed=seed,
            cold_miss_rate=0.75,
        )
        return {
            "volatility": volatility,
            "seed": seed,
            "strategies": results,
            "pointer_workload": pointer_res.to_dict(),
        }

    def run_pointer_semantics_workload(
        self,
        *,
        num_agents: int = 4,
        num_artifacts: int = 3,
        artifact_size_tokens: int = 4096,
        num_steps: int = 40,
        volatility: float = 0.10,
        action_probability: float = 0.75,
        cold_miss_rate: float = 0.75,
        pointer_tokens: int = 16,
        seed: int = 20260305,
    ) -> PointerWorkloadResult:
        """Compare Eager inline pre-population vs Lazy on-demand pointer dereferencing."""
        _validate_non_negative_int(num_agents, "num_agents")
        _validate_non_negative_int(num_artifacts, "num_artifacts")
        _validate_non_negative_int(artifact_size_tokens, "artifact_size_tokens")
        _validate_non_negative_int(num_steps, "num_steps")
        _validate_probability(volatility, "volatility")
        _validate_probability(action_probability, "action_probability")
        _validate_probability(cold_miss_rate, "cold_miss_rate")
        _validate_non_negative_int(pointer_tokens, "pointer_tokens")
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise TypeError("seed must be an integer")

        sizes = [artifact_size_tokens] * num_artifacts
        b_tokens = broadcast_cost(num_agents, num_steps, sizes)
        if num_agents == 0 or num_artifacts == 0 or num_steps == 0:
            return PointerWorkloadResult(
                num_agents=num_agents,
                num_artifacts=num_artifacts,
                num_steps=num_steps,
                volatility=volatility,
                cold_miss_rate=cold_miss_rate,
                pointer_tokens=pointer_tokens,
                broadcast_tokens=b_tokens,
                eager_prepopulated_tokens=0,
                eager_prepopulated_fetches=0,
                eager_prepopulated_hit_rate=0.0,
                lazy_pointer_tokens=0,
                lazy_pointer_fetches=0,
                lazy_pointer_cold_misses=0,
                lazy_pointer_hit_rate=0.0,
            )

        rng = random.Random(seed)
        write_budget = int(round(volatility * num_steps))
        all_steps = list(range(1, num_steps + 1))

        # Build identical deterministic workload schedule for both regimes.
        artifact_ids = [f"artifact_{i}" for i in range(num_artifacts)]
        write_steps = {
            aid: set(rng.sample(all_steps, k=min(write_budget, len(all_steps))))
            for aid in artifact_ids
        }
        step_events: list[tuple[list[int], dict[str, int | None], dict[tuple[int, str], bool]]] = []
        for step in all_steps:
            active = [i for i in range(num_agents) if rng.random() < action_probability]
            writers: dict[str, int | None] = {}
            for aid in artifact_ids:
                if step in write_steps[aid]:
                    pool = active if active else list(range(num_agents))
                    writers[aid] = pool[rng.randrange(len(pool))]
                else:
                    writers[aid] = None
            evictions: dict[tuple[int, str], bool] = {
                (i, aid): (rng.random() < cold_miss_rate)
                for i in range(num_agents)
                for aid in artifact_ids
            }
            step_events.append((active, writers, evictions))

        # Regime 1: Eager pre-populated inline cache (initial warm fill + eager invalidation).
        eager_reg = ArtifactRegistry()
        eager_coord = CoordinatorService(
            registry=eager_reg,
            strategy=EagerStrategy(invalidation_token_cost=12),
        )
        for aid in artifact_ids:
            eager_reg.register(
                artifact_id=aid,
                content=f"inline:{aid}:v0",
                size_tokens=artifact_size_tokens,
            )
        eager_agents = [
            AgentRuntime(f"agent_{i}", eager_coord) for i in range(num_agents)
        ]
        # Pre-populate inline caches before step 1.
        for rt in eager_agents:
            for aid in artifact_ids:
                rt.fetch(aid)

        for step_idx, (active, writers, _) in enumerate(step_events, start=1):
            eager_coord.advance_step(1)
            for aid in artifact_ids:
                w_idx = writers[aid]
                if w_idx is not None:
                    w_rt = eager_agents[w_idx]
                    if w_rt.get_state(aid) is not MESIState.S:
                        w_rt.read(aid)
                    w_rt.upgrade(aid)
                    w_rt.write(aid, f"inline:{aid}:s={step_idx}")
                    w_rt.commit(aid)
                for idx in active:
                    if idx != w_idx:
                        eager_agents[idx].read(aid)

        eager_hits = sum(rt.cache_hits for rt in eager_agents)
        eager_misses = sum(rt.cache_misses for rt in eager_agents)
        eager_total_reads = eager_hits + eager_misses
        eager_hit_rate = (
            eager_hits / eager_total_reads if eager_total_reads > 0 else 0.0
        )

        # Regime 2: Lazy pointer-semantics (16-token pointers + unpinned cold misses on dereference).
        lazy_reg = ArtifactRegistry()
        lazy_coord = CoordinatorService(
            registry=lazy_reg,
            strategy=LazyStrategy(invalidation_token_cost=12),
        )
        for aid in artifact_ids:
            lazy_reg.register(
                artifact_id=aid,
                content=f"ptr:{aid}:v0",
                size_tokens=artifact_size_tokens,
            )
        lazy_agents = [
            AgentRuntime(f"agent_{i}", lazy_coord) for i in range(num_agents)
        ]
        pointer_overhead_tokens = 0
        cold_miss_evictions = 0

        for step_idx, (active, writers, evictions) in enumerate(step_events, start=1):
            lazy_coord.advance_step(1)
            # Lightweight pointer tokens distributed per active agent per artifact handle.
            pointer_overhead_tokens += len(active) * num_artifacts * pointer_tokens

            for aid in artifact_ids:
                # Unpinned pointer payloads experience cold-miss eviction prior to dereference.
                for idx in active:
                    if (
                        lazy_agents[idx].get_state(aid) is MESIState.S
                        and evictions[(idx, aid)]
                    ):
                        lazy_coord.expire_agent_entry(
                            lazy_agents[idx].agent_id,
                            aid,
                            reason="pointer_context_eviction",
                        )
                        cold_miss_evictions += 1

                w_idx = writers[aid]
                if w_idx is not None:
                    w_rt = lazy_agents[w_idx]
                    if w_rt.get_state(aid) is not MESIState.S:
                        w_rt.read(aid)
                    w_rt.upgrade(aid)
                    w_rt.write(aid, f"ptr:{aid}:s={step_idx}")
                    w_rt.commit(aid)

                for idx in active:
                    if idx != w_idx:
                        lazy_agents[idx].read(aid)

        lazy_hits = sum(rt.cache_hits for rt in lazy_agents)
        lazy_misses = sum(rt.cache_misses for rt in lazy_agents)
        lazy_total_reads = lazy_hits + lazy_misses
        lazy_hit_rate = lazy_hits / lazy_total_reads if lazy_total_reads > 0 else 0.0
        lazy_total_tokens = lazy_coord.total_sync_tokens + pointer_overhead_tokens

        return PointerWorkloadResult(
            num_agents=num_agents,
            num_artifacts=num_artifacts,
            num_steps=num_steps,
            volatility=volatility,
            cold_miss_rate=cold_miss_rate,
            pointer_tokens=pointer_tokens,
            broadcast_tokens=b_tokens,
            eager_prepopulated_tokens=eager_coord.total_sync_tokens,
            eager_prepopulated_fetches=eager_coord.fetch_count,
            eager_prepopulated_hit_rate=eager_hit_rate,
            lazy_pointer_tokens=lazy_total_tokens,
            lazy_pointer_fetches=lazy_coord.fetch_count,
            lazy_pointer_cold_misses=cold_miss_evictions,
            lazy_pointer_hit_rate=lazy_hit_rate,
        )

    def run_scaling_sweeps(
        self,
        *,
        agent_counts: Sequence[int] = (2, 4, 8, 16),
        artifact_sizes: Sequence[int] = (4096, 8192, 32768, 65536),
        step_counts: Sequence[int] = (5, 10, 20, 40, 50, 100),
        volatility: float = 0.10,
        seed: int = 20260305,
    ) -> dict[str, list[dict[str, Any]]]:
        """Execute scaling sweeps across agent count n, artifact size |d|, and steps S."""
        by_agents: list[dict[str, Any]] = []
        for n in agent_counts:
            cfg = SimulationConfig(
                num_agents=n,
                num_artifacts=3,
                artifact_size_tokens=4096,
                num_steps=40,
                volatility=volatility,
                seed=seed,
            )
            res = self.run(cfg)
            by_agents.append(res.to_dict())

        by_sizes: list[dict[str, Any]] = []
        for sz in artifact_sizes:
            cfg = SimulationConfig(
                num_agents=4,
                num_artifacts=3,
                artifact_size_tokens=sz,
                num_steps=40,
                volatility=volatility,
                seed=seed,
            )
            res = self.run(cfg)
            by_sizes.append(res.to_dict())

        by_steps: list[dict[str, Any]] = []
        for s in step_counts:
            cfg = SimulationConfig(
                num_agents=4,
                num_artifacts=3,
                artifact_size_tokens=4096,
                num_steps=s,
                volatility=volatility,
                seed=seed,
            )
            res = self.run(cfg)
            by_steps.append(res.to_dict())

        return {
            "by_agents": by_agents,
            "by_artifact_sizes": by_sizes,
            "by_steps": by_steps,
        }
