"""Use Case 3: Context-Window Pointer-Eviction & Strategy Capacity Planner.

Combines four production capacity-planning capabilities built directly on top of
``mesi_token_coherence``:
1. Exact Theorem 1 analytical budget and volatility-cliff (``V* = 1 - n/S``) classification
   using exact rational comparison (eliminating floating-point boundary drift such as
   ``1 - 7/10``).
2. Live context-window pointer-eviction audit on ``CoordinatorService`` / ``AgentRuntime``
   plus calibrated ``SimulationEngine.run_pointer_semantics_workload`` comparisons across
   pinned (``cold_miss_rate=0.0``), target, and aggressive-eviction (``cold_miss_rate=1.0``)
   regimes to recommend Eager inline pre-population vs Lazy pointer dereferencing.
3. Full empirical 5-strategy comparison (``BroadcastBaseline``, ``EagerStrategy``,
   ``LazyStrategy``, ``LeaseStrategy``, ``AccessCountStrategy``) with concrete cost savings.
4. Bounded BFS formal safety gate (``BFSStateSpaceExplorer``) over ``lazy``, ``eager``, and
   the ``broken_upgrade`` negative control confirming the verifier detects SWMR faults.
"""

from __future__ import annotations

import copy
from fractions import Fraction
import math
import random
from types import MappingProxyType
from typing import Any, Mapping, Sequence

from mesi_token_coherence.coordinator import ArtifactRegistry, CoordinatorService
from mesi_token_coherence.runtime import AgentRuntime
from mesi_token_coherence.simulator import (
    SimulationConfig,
    SimulationEngine,
    analytical_volatility_cliff,
    broadcast_cost,
    coherent_upper_bound,
    savings_lower_bound,
    uniform_savings_lower_bound,
)
from mesi_token_coherence.states import MESIState
from mesi_token_coherence.strategies import (
    AccessCountStrategy,
    BroadcastBaseline,
    EagerStrategy,
    LazyStrategy,
    LeaseStrategy,
)
from mesi_token_coherence.verifier import BFSStateSpaceExplorer, InvariantChecker

DEFAULT_WORKLOAD_PROFILES: tuple[Mapping[str, Any], ...] = (
    MappingProxyType(
        {
            "profile_id": "read_heavy_docs",
            "num_agents": 4,
            "num_artifacts": 3,
            "artifact_size_tokens": 4096,
            "num_steps": 40,
            "volatility": 0.10,
        }
    ),
    MappingProxyType(
        {
            "profile_id": "exact_cliff_boundary",
            "num_agents": 7,
            "num_artifacts": 2,
            "artifact_size_tokens": 4096,
            "num_steps": 10,
            "volatility": 0.30,
        }
    ),
    MappingProxyType(
        {
            "profile_id": "high_churn_workspace",
            "num_agents": 4,
            "num_artifacts": 3,
            "artifact_size_tokens": 4096,
            "num_steps": 20,
            "volatility": 0.85,
        }
    ),
)

_STRATEGY_TIE_BREAK_ORDER: Mapping[str, int] = MappingProxyType(
    {
        "lazy": 0,
        "eager": 1,
        "lease_10_steps": 2,
        "access_count_k8": 3,
        "broadcast": 4,
    }
)


def _validate_positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be a positive integer, got {type(value).__name__}")
    if value < 1:
        raise ValueError(f"{name} must be >= 1, got {value}")
    return value


def _validate_non_negative_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must be >= 0, got {value}")
    return value


def _validate_probability(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a finite number in [0.0, 1.0]")
    val = float(value)
    if not math.isfinite(val) or val < 0.0 or val > 1.0:
        raise ValueError(f"{name} must be finite and in [0.0, 1.0], got {value}")
    return val


def _classify_volatility_regime(
    num_agents: int,
    num_steps: int,
    volatility: float,
) -> str:
    """Classify volatility strictly against exact rational ``V* = (S - n) / S``."""
    cliff_exact = Fraction(num_steps - num_agents, num_steps)
    # Match exact cliff float (e.g. 2/3) or exact decimal representation (e.g. 0.3 == 3/10).
    if volatility == (num_steps - num_agents) / num_steps:
        return "at_cliff"
    vol_exact = Fraction(str(volatility))
    if vol_exact < cliff_exact:
        return "below_cliff"
    if vol_exact == cliff_exact:
        return "at_cliff"
    return "above_cliff"


def _audit_live_pointer_eviction(
    *,
    num_agents: int,
    num_artifacts: int,
    artifact_size_tokens: int,
    num_steps: int,
    cold_miss_rate: float,
    pointer_tokens: int,
    seed: int,
) -> dict[str, Any]:
    """Run a live CoordinatorService + AgentRuntime pointer-eviction audit.

    Explicitly verifies that every ``pointer_context_eviction`` transitions ``S -> I``,
    only counts genuine ``S -> I`` evictions (never already-``I`` slots), and causes the
    very next read of an evicted slot to miss and fetch ``artifact_size_tokens``.
    """
    rng = random.Random(seed)
    reg = ArtifactRegistry()
    coord = CoordinatorService(registry=reg, strategy=LazyStrategy(invalidation_token_cost=12))
    artifact_ids = [f"ctx_doc_{i}" for i in range(num_artifacts)]
    for aid in artifact_ids:
        coord.register_artifact(
            artifact_id=aid,
            content=f"context_payload:{aid}:v0",
            size_tokens=artifact_size_tokens,
            author_id="context_store",
        )
    agents = [AgentRuntime(f"worker_{i}", coord) for i in range(num_agents)]
    checker = InvariantChecker(k_ver=3, k_steps=3)

    eviction_count = 0
    post_eviction_misses_verified = 0
    unevicted_hits_verified = 0
    pointer_overhead_tokens = 0
    invariant_violations = 0

    for _ in range(num_steps):
        coord.advance_step(1)
        pointer_overhead_tokens += num_agents * num_artifacts * pointer_tokens
        for aid in artifact_ids:
            for agent in agents:
                was_shared = agent.get_state(aid) is MESIState.S
                evicted_this_step = False
                if was_shared and rng.random() < cold_miss_rate:
                    coord.expire_agent_entry(
                        agent.agent_id,
                        aid,
                        reason="pointer_context_eviction",
                    )
                    eviction_count += 1
                    evicted_this_step = True
                    # Eviction must transition local & directory state strictly to I.
                    if (
                        agent.get_state(aid) is not MESIState.I
                        or coord.get_state(agent.agent_id, aid) is not MESIState.I
                    ):
                        raise RuntimeError(
                            f"pointer_context_eviction failed to transition {agent.agent_id} to I"
                        )

                read_res = agent.read(aid)
                if evicted_this_step:
                    if not read_res.cache_hit and read_res.sync_tokens == artifact_size_tokens:
                        post_eviction_misses_verified += 1
                elif was_shared:
                    if read_res.cache_hit and read_res.sync_tokens == 0:
                        unevicted_hits_verified += 1

                invariant_violations += len(
                    checker.verify_coordinator(
                        coord,
                        runtimes=agents,
                        read_agent_id=agent.agent_id,
                        artifact_id=aid,
                    )
                )

    total_hits = sum(a.cache_hits for a in agents)
    total_misses = sum(a.cache_misses for a in agents)
    total_reads = total_hits + total_misses
    return {
        "cold_miss_rate": cold_miss_rate,
        "eviction_count": eviction_count,
        "post_eviction_misses_verified": post_eviction_misses_verified,
        "unevicted_hits_verified": unevicted_hits_verified,
        "fetch_count": coord.fetch_count,
        "fetch_tokens": coord.fetch_tokens,
        "pointer_overhead_tokens": pointer_overhead_tokens,
        "total_tokens": coord.total_sync_tokens + pointer_overhead_tokens,
        "cache_hits": total_hits,
        "cache_misses": total_misses,
        "hit_rate": round(total_hits / total_reads, 6) if total_reads > 0 else 0.0,
        "all_evictions_caused_refetch": (post_eviction_misses_verified == eviction_count),
        "invariant_violations": invariant_violations,
    }


def _normalize_profiles(
    profiles: Sequence[Mapping[str, Any]] | None,
) -> tuple[dict[str, Any], ...]:
    source = DEFAULT_WORKLOAD_PROFILES if profiles is None else profiles
    if not isinstance(source, Sequence) or isinstance(source, (str, bytes)):
        raise TypeError("workload_profiles must be a sequence of profile mappings")
    if len(source) == 0:
        raise ValueError("workload_profiles must contain at least one profile")
    normalized: list[dict[str, Any]] = []
    seen: set[str] = set()
    for idx, raw in enumerate(source):
        if not isinstance(raw, Mapping):
            raise TypeError(f"workload_profiles[{idx}] must be a mapping")
        pid = raw.get("profile_id")
        if not isinstance(pid, str) or not pid.strip():
            raise ValueError(f"workload_profiles[{idx}].profile_id must be a non-empty string")
        if pid in seen:
            raise ValueError(f"Duplicate profile_id: {pid!r}")
        seen.add(pid)
        normalized.append(
            {
                "profile_id": pid,
                "num_agents": _validate_positive_int(
                    raw.get("num_agents"), f"workload_profiles[{idx}].num_agents"
                ),
                "num_artifacts": _validate_positive_int(
                    raw.get("num_artifacts"), f"workload_profiles[{idx}].num_artifacts"
                ),
                "artifact_size_tokens": _validate_positive_int(
                    raw.get("artifact_size_tokens"),
                    f"workload_profiles[{idx}].artifact_size_tokens",
                ),
                "num_steps": _validate_positive_int(
                    raw.get("num_steps"), f"workload_profiles[{idx}].num_steps"
                ),
                "volatility": _validate_probability(
                    raw.get("volatility"), f"workload_profiles[{idx}].volatility"
                ),
            }
        )
    return tuple(normalized)


def run_capacity_and_eviction_planner(
    *,
    num_agents: int = 4,
    num_artifacts: int = 3,
    artifact_size_tokens: int = 4096,
    num_steps: int = 30,
    volatility: float = 0.10,
    cold_miss_rate: float = 0.75,
    pointer_tokens: int = 16,
    invalidation_token_cost: int = 12,
    seed: int = 20260305,
    workload_profiles: Sequence[Mapping[str, Any]] | None = None,
    include_bfs_gate: bool = True,
) -> dict[str, Any]:
    """Plan coherence strategy, pointer-eviction policy, and formal safety gate."""
    n = _validate_positive_int(num_agents, "num_agents")
    m = _validate_positive_int(num_artifacts, "num_artifacts")
    size_tok = _validate_positive_int(artifact_size_tokens, "artifact_size_tokens")
    steps = _validate_positive_int(num_steps, "num_steps")
    vol = _validate_probability(volatility, "volatility")
    cmr = _validate_probability(cold_miss_rate, "cold_miss_rate")
    ptr_tok = _validate_non_negative_int(pointer_tokens, "pointer_tokens")
    inv_cost = _validate_non_negative_int(invalidation_token_cost, "invalidation_token_cost")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer")
    if not isinstance(include_bfs_gate, bool):
        raise TypeError("include_bfs_gate must be a boolean")
    profiles = _normalize_profiles(workload_profiles)

    engine = SimulationEngine()

    # 1. Exact Theorem 1 analytical bounds & volatility-cliff classification across profiles.
    profile_analyses: list[dict[str, Any]] = []
    for prof in profiles:
        p_n = prof["num_agents"]
        p_m = prof["num_artifacts"]
        p_sz = prof["artifact_size_tokens"]
        p_s = prof["num_steps"]
        p_v = prof["volatility"]
        writes = [int(round(p_v * p_s))] * p_m
        sizes = [p_sz] * p_m
        cliff = analytical_volatility_cliff(p_n, p_s)
        uniform_lb = uniform_savings_lower_bound(p_n, p_s, p_v)
        discrete_lb = savings_lower_bound(p_n, p_s, writes, sizes)
        profile_analyses.append(
            {
                "profile_id": prof["profile_id"],
                "num_agents": p_n,
                "num_artifacts": p_m,
                "artifact_size_tokens": p_sz,
                "num_steps": p_s,
                "volatility": p_v,
                "analytical_cliff": cliff,
                "uniform_savings_lower_bound": uniform_lb,
                "discrete_savings_lower_bound": discrete_lb,
                "broadcast_tokens": broadcast_cost(p_n, p_s, sizes),
                "coherent_upper_bound_tokens": coherent_upper_bound(p_n, writes, sizes),
                "cliff_regime": _classify_volatility_regime(p_n, p_s, p_v),
            }
        )

    # 2. Full 5-strategy empirical matrix for the target deployment configuration.
    sim_cfg = SimulationConfig(
        num_agents=n,
        num_artifacts=m,
        artifact_size_tokens=size_tok,
        num_steps=steps,
        volatility=vol,
        action_probability=0.75,
        invalidation_token_cost=inv_cost,
        seed=seed,
    )
    strategy_factories = (
        ("broadcast", lambda: BroadcastBaseline()),
        ("eager", lambda: EagerStrategy(invalidation_token_cost=inv_cost)),
        ("lazy", lambda: LazyStrategy(invalidation_token_cost=inv_cost)),
        ("lease_10_steps", lambda: LeaseStrategy(ttl_steps=10, invalidation_token_cost=inv_cost)),
        (
            "access_count_k8",
            lambda: AccessCountStrategy(max_reads=8, invalidation_token_cost=inv_cost),
        ),
    )
    strategy_results: dict[str, dict[str, Any]] = {}
    for label, factory in strategy_factories:
        strategy_results[label] = engine.run(sim_cfg, factory).to_dict()

    # Deterministic tie-breaking by (sync_tokens, operational simplicity, label).
    ranked_strategies = sorted(
        strategy_results.keys(),
        key=lambda k: (
            strategy_results[k]["sync_tokens"],
            _STRATEGY_TIE_BREAK_ORDER.get(k, 99),
            k,
        ),
    )
    recommended_strategy = ranked_strategies[0]
    broadcast_tok = strategy_results["broadcast"]["sync_tokens"]
    rec_tok = strategy_results[recommended_strategy]["sync_tokens"]
    rec_savings_ratio = (
        (broadcast_tok - rec_tok) / broadcast_tok if broadcast_tok > 0 else 0.0
    )

    # 3. Pointer-semantics context eviction calibration (0.0 pinned vs target vs 1.0 full)
    #    plus live CoordinatorService + AgentRuntime eviction audit.
    calib_steps = min(steps, 12)
    pointer_pinned = engine.run_pointer_semantics_workload(
        num_agents=n,
        num_artifacts=m,
        artifact_size_tokens=size_tok,
        num_steps=calib_steps,
        volatility=0.0,
        action_probability=1.0,
        cold_miss_rate=0.0,
        pointer_tokens=ptr_tok,
        seed=seed,
    ).to_dict()
    pointer_full_evict = engine.run_pointer_semantics_workload(
        num_agents=n,
        num_artifacts=m,
        artifact_size_tokens=size_tok,
        num_steps=calib_steps,
        volatility=0.0,
        action_probability=1.0,
        cold_miss_rate=1.0,
        pointer_tokens=ptr_tok,
        seed=seed,
    ).to_dict()
    pointer_target = engine.run_pointer_semantics_workload(
        num_agents=n,
        num_artifacts=m,
        artifact_size_tokens=size_tok,
        num_steps=steps,
        volatility=vol,
        action_probability=0.75,
        cold_miss_rate=cmr,
        pointer_tokens=ptr_tok,
        seed=seed,
    ).to_dict()

    live_eviction_audit = _audit_live_pointer_eviction(
        num_agents=n,
        num_artifacts=m,
        artifact_size_tokens=size_tok,
        num_steps=calib_steps,
        cold_miss_rate=cmr,
        pointer_tokens=ptr_tok,
        seed=seed,
    )
    live_pinned_audit = _audit_live_pointer_eviction(
        num_agents=n,
        num_artifacts=m,
        artifact_size_tokens=size_tok,
        num_steps=calib_steps,
        cold_miss_rate=0.0,
        pointer_tokens=ptr_tok,
        seed=seed,
    )

    pointer_recommendation = (
        "eager_prepopulated"
        if pointer_target["eager_prepopulated_tokens"] <= pointer_target["lazy_pointer_tokens"]
        else "lazy_pointer"
    )

    # 4. Bounded BFS formal safety gate (Lazy + Eager pass; BrokenUpgrade fails in 3 steps).
    bfs_gate: dict[str, Any] | None = None
    if include_bfs_gate:
        explorer = BFSStateSpaceExplorer(num_agents=3, k_ver=3, k_steps=3)
        lazy_bfs = explorer.explore("lazy")
        eager_bfs = explorer.explore("eager")
        broken_bfs = explorer.explore("broken_upgrade")
        bfs_gate = {
            "bounds": {"num_agents": 3, "k_ver": 3, "k_steps": 3},
            "lazy_passed": lazy_bfs.passed,
            "lazy_explored_states": lazy_bfs.explored_states,
            "lazy_violations": len(lazy_bfs.violations),
            "eager_passed": eager_bfs.passed,
            "eager_explored_states": eager_bfs.explored_states,
            "eager_violations": len(eager_bfs.violations),
            "broken_upgrade_detected": (
                not broken_bfs.passed
                and len(broken_bfs.violations) >= 1
                and broken_bfs.violations[0].invariant == "SWMR"
            ),
            "broken_upgrade_counterexample_length": len(broken_bfs.counterexample_trace),
            "broken_upgrade_actions": [
                step.action for step in broken_bfs.counterexample_trace
            ],
            "safety_gate_passed": (
                lazy_bfs.passed
                and eager_bfs.passed
                and not broken_bfs.passed
                and len(broken_bfs.counterexample_trace) == 3
            ),
        }

    expected_full_evictions = (calib_steps - 1) * n * m
    expected_full_fetches = calib_steps * n * m
    expected_pinned_fetches = n * m

    result = {
        "use_case": "capacity_and_eviction_planner",
        "config": {
            "num_agents": n,
            "num_artifacts": m,
            "artifact_size_tokens": size_tok,
            "num_steps": steps,
            "volatility": vol,
            "cold_miss_rate": cmr,
            "pointer_tokens": ptr_tok,
            "invalidation_token_cost": inv_cost,
            "seed": seed,
            "analytical_cliff": analytical_volatility_cliff(n, steps),
            "cliff_regime": _classify_volatility_regime(n, steps, vol),
        },
        "profile_analyses": profile_analyses,
        "strategy_matrix": {
            "strategies": strategy_results,
            "ranked_by_tokens": ranked_strategies,
            "recommended_strategy": recommended_strategy,
            "recommended_savings_vs_broadcast": round(rec_savings_ratio, 6),
            "all_coherent_zero_violations": all(
                strategy_results[k]["invariant_violations"] == 0
                for k in ("eager", "lazy", "lease_10_steps", "access_count_k8")
            ),
        },
        "pointer_eviction": {
            "target_workload": pointer_target,
            "recommended_pointer_mode": pointer_recommendation,
            "calibration": {
                "steps": calib_steps,
                "pinned_zero_eviction": pointer_pinned,
                "full_eviction": pointer_full_evict,
                "pinned_exact_zero_cold_misses": (
                    pointer_pinned["lazy_pointer_cold_misses"] == 0
                    and pointer_pinned["lazy_pointer_fetches"] == expected_pinned_fetches
                ),
                "full_eviction_exact_counts": (
                    pointer_full_evict["lazy_pointer_cold_misses"] == expected_full_evictions
                    and pointer_full_evict["lazy_pointer_fetches"] == expected_full_fetches
                    and pointer_full_evict["lazy_pointer_hit_rate"] == 0.0
                ),
            },
            "live_audit_target": live_eviction_audit,
            "live_audit_pinned": live_pinned_audit,
        },
        "bfs_safety_gate": bfs_gate,
    }
    return copy.deepcopy(result)
