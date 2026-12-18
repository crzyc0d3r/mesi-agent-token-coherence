"""Reproducible offline benchmarks for MESI artifact coherence use cases.

Measures real wall-clock execution time (``time.perf_counter``) after warmup and
isolated peak heap allocations (``tracemalloc`` in a separate post-GC pass so
tracing overhead never perturbs latency numbers). Supports ``--runs``,
``--warmup``, ``--seed``, and ``--json``.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import statistics
import sys
import time
import tracemalloc
from typing import Any, Callable, Sequence, TypeVar

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from mesi_token_coherence.simulator import SimulationConfig, SimulationEngine
from mesi_token_coherence.strategies import BroadcastBaseline, EagerStrategy, LazyStrategy
from mesi_token_coherence.verifier import BFSStateSpaceExplorer
from use_cases.capacity_and_eviction_planner import run_capacity_and_eviction_planner
from use_cases.code_review_pipeline import (
    DEFAULT_CODE_REVIEW_ARTIFACTS,
    _execute_regime,
    run_code_review_pipeline,
)
from use_cases.incident_failover_guard import run_incident_failover_guard

T = TypeVar("T")


def _parse_positive_int(raw: str) -> int:
    try:
        val = int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Invalid integer: {raw!r}") from exc
    if val < 1:
        raise argparse.ArgumentTypeError(f"Value must be >= 1, got {val}")
    return val


def _parse_non_negative_int(raw: str) -> int:
    try:
        val = int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Invalid integer: {raw!r}") from exc
    if val < 0:
        raise argparse.ArgumentTypeError(f"Value must be >= 0, got {val}")
    return val


def _parse_seed(raw: str) -> int:
    try:
        return int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Invalid integer seed: {raw!r}") from exc


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (pct / 100.0) * (len(ordered) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return ordered[lo]
    return ordered[lo] + (pos - lo) * (ordered[hi] - ordered[lo])


def _measure_peak_memory_kb(fn: Callable[[], T]) -> tuple[float, T]:
    """Measure peak Python heap delta in KiB in an isolated un-timed pass."""
    gc.collect()
    was_tracing = tracemalloc.is_tracing()
    if was_tracing:
        tracemalloc.reset_peak()
        current_before, _ = tracemalloc.get_traced_memory()
        result = fn()
        _, peak_after = tracemalloc.get_traced_memory()
        delta_bytes = max(0, peak_after - current_before)
        return delta_bytes / 1024.0, result

    tracemalloc.start()
    try:
        result = fn()
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return peak_bytes / 1024.0, result


def _summarize_samples(
    samples_ms: Sequence[float],
    peak_memory_kb: float,
    *,
    ops_per_call: int = 1,
    ops_unit: str = "runs",
) -> dict[str, Any]:
    mean_ms = statistics.fmean(samples_ms)
    p50_ms = _percentile(samples_ms, 50.0)
    p95_ms = _percentile(samples_ms, 95.0)
    ops_per_sec = (ops_per_call * 1000.0 / mean_ms) if mean_ms > 0.0 else 0.0
    return {
        "runs": len(samples_ms),
        "ops_per_call": ops_per_call,
        "ops_unit": ops_unit,
        "mean_ms": round(mean_ms, 4),
        "p50_ms": round(p50_ms, 4),
        "p95_ms": round(p95_ms, 4),
        "min_ms": round(min(samples_ms), 4),
        "max_ms": round(max(samples_ms), 4),
        "ops_per_sec": round(ops_per_sec, 2),
        "peak_memory_kb": round(peak_memory_kb, 2),
    }


def _time_callable(
    fn: Callable[[], T],
    validator: Callable[[T], None],
    *,
    runs: int,
    warmup: int,
    ops_per_call: int = 1,
    ops_unit: str = "runs",
) -> tuple[dict[str, Any], T]:
    last_result: T | None = None
    for _ in range(warmup):
        out = fn()
        validator(out)
        last_result = out

    samples_ms: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        out = fn()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        validator(out)
        samples_ms.append(elapsed_ms)
        last_result = out

    peak_kb, mem_out = _measure_peak_memory_kb(fn)
    validator(mem_out)
    assert last_result is not None
    return (
        _summarize_samples(
            samples_ms, peak_kb, ops_per_call=ops_per_call, ops_unit=ops_unit
        ),
        last_result,
    )


def _bench_code_review_regimes(*, runs: int, warmup: int) -> dict[str, Any]:
    """Interleaved A/B/C timing of Lazy vs Eager vs Broadcast code-review pipeline."""
    artifacts = tuple(dict(item) for item in DEFAULT_CODE_REVIEW_ARTIFACTS)

    def _run_lazy() -> dict[str, Any]:
        return _execute_regime(
            regime_name="lazy",
            strategy=LazyStrategy(invalidation_token_cost=12),
            artifacts=artifacts,
            sprint_count=3,
            draft_iterations=4,
        )

    def _run_eager() -> dict[str, Any]:
        return _execute_regime(
            regime_name="eager",
            strategy=EagerStrategy(invalidation_token_cost=12),
            artifacts=artifacts,
            sprint_count=3,
            draft_iterations=4,
        )

    def _run_broadcast() -> dict[str, Any]:
        return _execute_regime(
            regime_name="broadcast",
            strategy=BroadcastBaseline(),
            artifacts=artifacts,
            sprint_count=3,
            draft_iterations=4,
        )

    def _validate_coherent(res: dict[str, Any]) -> None:
        if res["invariant_violations"] != 0:
            raise AssertionError(f"Expected 0 invariant violations, got {res['invariant_violations']}")
        if res["sync_tokens"] <= 0:
            raise AssertionError("Expected positive sync_tokens")

    def _validate_broadcast(res: dict[str, Any]) -> None:
        if res["sync_tokens"] <= 0 or res["broadcast_steps_executed"] <= 0:
            raise AssertionError("Broadcast regime produced empty token metrics")

    for _ in range(warmup):
        _validate_coherent(_run_lazy())
        _validate_coherent(_run_eager())
        _validate_broadcast(_run_broadcast())

    regime_runners = (
        ("lazy", _run_lazy, _validate_coherent),
        ("eager", _run_eager, _validate_coherent),
        ("broadcast", _run_broadcast, _validate_broadcast),
    )
    samples_by_regime: dict[str, list[float]] = {"lazy": [], "eager": [], "broadcast": []}
    outputs_by_regime: dict[str, dict[str, Any]] = {}

    for run_idx in range(runs):
        offset = run_idx % len(regime_runners)
        ordered = regime_runners[offset:] + regime_runners[:offset]
        for name, runner, validator in ordered:
            t0 = time.perf_counter()
            out = runner()
            samples_by_regime[name].append((time.perf_counter() - t0) * 1000.0)
            validator(out)
            outputs_by_regime[name] = out

    lazy_ms = samples_by_regime["lazy"]
    eager_ms = samples_by_regime["eager"]
    bcast_ms = samples_by_regime["broadcast"]
    lazy_out = outputs_by_regime["lazy"]
    eager_out = outputs_by_regime["eager"]
    bcast_out = outputs_by_regime["broadcast"]

    lazy_peak_kb, lazy_mem = _measure_peak_memory_kb(_run_lazy)
    _validate_coherent(lazy_mem)
    eager_peak_kb, eager_mem = _measure_peak_memory_kb(_run_eager)
    _validate_coherent(eager_mem)
    bcast_peak_kb, bcast_mem = _measure_peak_memory_kb(_run_broadcast)
    _validate_broadcast(bcast_mem)

    # Also verify full end-to-end use-case wrapper metrics match.
    full_uc1 = run_code_review_pipeline(sprint_count=3, draft_iterations=4)
    if full_uc1["regimes"]["lazy"]["sync_tokens"] != lazy_out["sync_tokens"]:
        raise AssertionError("UC1 Lazy token count diverged from isolated regime run")
    if full_uc1["regimes"]["eager"]["sync_tokens"] != eager_out["sync_tokens"]:
        raise AssertionError("UC1 Eager token count diverged from isolated regime run")
    if full_uc1["regimes"]["broadcast"]["sync_tokens"] != bcast_out["sync_tokens"]:
        raise AssertionError("UC1 Broadcast token count diverged from isolated regime run")

    lazy_stats = _summarize_samples(
        lazy_ms, lazy_peak_kb, ops_per_call=lazy_out["total_steps"], ops_unit="protocol_steps"
    )
    eager_stats = _summarize_samples(
        eager_ms, eager_peak_kb, ops_per_call=eager_out["total_steps"], ops_unit="protocol_steps"
    )
    bcast_stats = _summarize_samples(
        bcast_ms, bcast_peak_kb, ops_per_call=bcast_out["total_steps"], ops_unit="protocol_steps"
    )

    b_tokens = bcast_out["sync_tokens"]
    return {
        "benchmark": "code_review_pipeline",
        "use_case": "code_review_pipeline",
        "slug": "code_review_pipeline",
        "description": "5-agent patch & spec review pipeline (3 sprints, 4 drafts/sprint; interleaved Lazy/Eager/Broadcast; coherent timings include inline InvariantChecker audits)",
        **lazy_stats,
        "regimes": {
            "lazy": {**lazy_stats, "sync_tokens": lazy_out["sync_tokens"]},
            "eager": {**eager_stats, "sync_tokens": eager_out["sync_tokens"]},
            "broadcast": {**bcast_stats, "sync_tokens": bcast_out["sync_tokens"]},
        },
        "domain_metrics": {
            "lazy_sync_tokens": lazy_out["sync_tokens"],
            "eager_sync_tokens": eager_out["sync_tokens"],
            "broadcast_tokens": b_tokens,
            "lazy_savings_vs_broadcast": round((b_tokens - lazy_out["sync_tokens"]) / b_tokens, 6),
            "eager_savings_vs_broadcast": round((b_tokens - eager_out["sync_tokens"]) / b_tokens, 6),
            "lazy_vs_eager_token_delta": eager_out["sync_tokens"] - lazy_out["sync_tokens"],
            "eager_mid_lease_swmr_enforced": full_uc1["comparison"]["eager_mid_lease_swmr_enforced"],
            "invariant_violations": lazy_out["invariant_violations"] + eager_out["invariant_violations"],
        },
    }


def _bench_incident_failover(*, runs: int, warmup: int) -> dict[str, Any]:
    def _validate(out: dict[str, Any]) -> None:
        if not out["audit"]["all_safety_checks_passed"]:
            raise AssertionError("Incident failover guard safety check failed")
        if out["audit"]["total_invariant_violations"] != 0:
            raise AssertionError("Expected 0 invariant violations in incident failover guard")
        if out["crash_failover"]["total_stale_commit_rejections"] != 3:
            raise AssertionError("Expected exactly 3 stale commit rejections")

    stats, sample_out = _time_callable(
        run_incident_failover_guard,
        _validate,
        runs=runs,
        warmup=warmup,
        ops_per_call=1,
        ops_unit="failover_scenarios",
    )
    return {
        "benchmark": "incident_failover_guard",
        "use_case": "incident_failover_guard",
        "slug": "incident_failover_guard",
        "description": "4-agent crash recovery, fencing rejection, v1<v2 bus replay defense, and Lease/AccessCount TTL enforcement",
        **stats,
        "domain_metrics": {
            "lease_expiry_count": sample_out["crash_failover"]["lease_expiry_count"],
            "stale_commit_rejections": sample_out["crash_failover"]["total_stale_commit_rejections"],
            "v1_version": sample_out["replay_defense"]["v1_committed_version"],
            "v2_version": sample_out["replay_defense"]["v2_committed_version"],
            "canonical_v2_preserved": sample_out["replay_defense"]["canonical_content_preserved_at_v2"],
            "invariant_violations": sample_out["audit"]["total_invariant_violations"],
        },
    }


def _bench_scaling_sweep(*, runs: int, warmup: int, seed: int) -> dict[str, Any]:
    """Multi-scale discrete-event scaling across n in (2, 4, 8, 16) agents (Lazy vs Broadcast)."""
    engine = SimulationEngine()
    agent_counts = (2, 4, 8, 16)
    configs = {
        n: SimulationConfig(
            num_agents=n,
            num_artifacts=3,
            artifact_size_tokens=4096,
            num_steps=20,
            volatility=0.10,
            action_probability=0.75,
            invalidation_token_cost=12,
            seed=seed,
        )
        for n in agent_counts
    }

    scales: list[dict[str, Any]] = []
    agg_samples_ms: list[float] = [0.0 for _ in range(runs)]
    agg_peak_kb = 0.0

    for n in agent_counts:
        cfg = configs[n]

        def _run_lazy_scale() -> Any:
            return engine.run(cfg, lambda: LazyStrategy(invalidation_token_cost=12))

        def _run_bcast_scale() -> Any:
            return engine.run(cfg, lambda: BroadcastBaseline())

        def _validate_lazy(res: Any) -> None:
            if res.invariant_violations != 0:
                raise AssertionError(f"Lazy scaling n={n} had invariant violations")
            if not res.meets_theorem1_bound:
                raise AssertionError(f"Lazy scaling n={n} missed Theorem 1 bound")

        def _validate_bcast(res: Any) -> None:
            if res.sync_tokens != res.broadcast_tokens or res.sync_tokens <= 0:
                raise AssertionError(f"Broadcast scaling n={n} returned unexpected token count")

        for _ in range(warmup):
            _validate_lazy(_run_lazy_scale())
            _validate_bcast(_run_bcast_scale())

        lazy_ms: list[float] = []
        bcast_ms: list[float] = []
        lazy_res = None
        bcast_res = None
        for idx in range(runs):
            if idx % 2 == 0:
                t0 = time.perf_counter()
                lazy_res = _run_lazy_scale()
                dt_lazy = (time.perf_counter() - t0) * 1000.0
                _validate_lazy(lazy_res)

                t0 = time.perf_counter()
                bcast_res = _run_bcast_scale()
                dt_bcast = (time.perf_counter() - t0) * 1000.0
                _validate_bcast(bcast_res)
            else:
                t0 = time.perf_counter()
                bcast_res = _run_bcast_scale()
                dt_bcast = (time.perf_counter() - t0) * 1000.0
                _validate_bcast(bcast_res)

                t0 = time.perf_counter()
                lazy_res = _run_lazy_scale()
                dt_lazy = (time.perf_counter() - t0) * 1000.0
                _validate_lazy(lazy_res)

            lazy_ms.append(dt_lazy)
            agg_samples_ms[idx] += dt_lazy
            bcast_ms.append(dt_bcast)

        lazy_peak_kb, lazy_mem = _measure_peak_memory_kb(_run_lazy_scale)
        _validate_lazy(lazy_mem)
        bcast_peak_kb, bcast_mem = _measure_peak_memory_kb(_run_bcast_scale)
        _validate_bcast(bcast_mem)
        agg_peak_kb = max(agg_peak_kb, lazy_peak_kb)

        assert lazy_res is not None and bcast_res is not None
        lazy_stats = _summarize_samples(
            lazy_ms, lazy_peak_kb, ops_per_call=cfg.num_steps, ops_unit="simulation_steps"
        )
        bcast_stats = _summarize_samples(
            bcast_ms, bcast_peak_kb, ops_per_call=cfg.num_steps, ops_unit="simulation_steps"
        )
        scales.append(
            {
                "num_agents": n,
                "num_steps": cfg.num_steps,
                "lazy_mean_ms": lazy_stats["mean_ms"],
                "lazy_p95_ms": lazy_stats["p95_ms"],
                "lazy_ops_per_sec": lazy_stats["ops_per_sec"],
                "lazy_peak_memory_kb": lazy_stats["peak_memory_kb"],
                "broadcast_mean_ms": bcast_stats["mean_ms"],
                "broadcast_p95_ms": bcast_stats["p95_ms"],
                "broadcast_peak_memory_kb": bcast_stats["peak_memory_kb"],
                "lazy_sync_tokens": lazy_res.sync_tokens,
                "broadcast_tokens": bcast_res.sync_tokens,
                "token_savings_ratio": round(lazy_res.token_savings_ratio, 6),
                "theorem1_lower_bound": round(lazy_res.theorem1_lower_bound, 6),
                "invariant_violations": lazy_res.invariant_violations,
            }
        )

    total_steps = sum(configs[n].num_steps for n in agent_counts)
    summary = _summarize_samples(
        agg_samples_ms, agg_peak_kb, ops_per_call=total_steps, ops_unit="simulation_steps"
    )
    return {
        "benchmark": "mesi_agent_scaling_sweep",
        "slug": "mesi_agent_scaling_sweep",
        "description": "Multi-scale Lazy vs Broadcast sweep across n in {2, 4, 8, 16} agents (m=3, |d|=4096, S=20, V=0.10; timings include per-read InvariantChecker audits; top-level ops/s aggregates all 80 steps)",
        **summary,
        "scales": scales,
        "domain_metrics": {
            "agent_counts": list(agent_counts),
            "n2_savings_ratio": scales[0]["token_savings_ratio"],
            "n16_savings_ratio": scales[-1]["token_savings_ratio"],
            "all_scales_zero_violations": all(s["invariant_violations"] == 0 for s in scales),
        },
    }


def _bench_capacity_planner_and_bfs(*, runs: int, warmup: int, seed: int) -> dict[str, Any]:
    """Benchmark UC3 capacity & pointer-eviction planner (simulation + BFS safety gate)."""
    explorer = BFSStateSpaceExplorer(num_agents=3, k_ver=3, k_steps=3)

    def _run_planner_no_bfs() -> dict[str, Any]:
        return run_capacity_and_eviction_planner(
            num_agents=4,
            num_artifacts=3,
            artifact_size_tokens=4096,
            num_steps=30,
            volatility=0.10,
            cold_miss_rate=0.75,
            seed=seed,
            include_bfs_gate=False,
        )

    def _validate_planner(out: dict[str, Any]) -> None:
        if not out["strategy_matrix"]["all_coherent_zero_violations"]:
            raise AssertionError("Capacity planner strategy matrix had invariant violations")
        if not out["pointer_eviction"]["calibration"]["pinned_exact_zero_cold_misses"]:
            raise AssertionError("Pinned pointer calibration failed")
        if not out["pointer_eviction"]["calibration"]["full_eviction_exact_counts"]:
            raise AssertionError("Full-eviction pointer calibration failed")

    def _run_bfs_suite() -> dict[str, Any]:
        lazy_res = explorer.explore("lazy")
        eager_res = explorer.explore("eager")
        broken_res = explorer.explore("broken_upgrade")
        return {
            "lazy_passed": lazy_res.passed,
            "lazy_states": lazy_res.explored_states,
            "lazy_transitions": lazy_res.explored_transitions,
            "eager_passed": eager_res.passed,
            "eager_states": eager_res.explored_states,
            "eager_transitions": eager_res.explored_transitions,
            "broken_passed": broken_res.passed,
            "broken_ce_len": len(broken_res.counterexample_trace),
        }

    def _validate_bfs(out: dict[str, Any]) -> None:
        if not out["lazy_passed"] or not out["eager_passed"]:
            raise AssertionError("BFS safety check failed for Lazy or Eager")
        if out["broken_passed"] or out["broken_ce_len"] != 3:
            raise AssertionError("BFS BrokenUpgrade negative control failed")

    planner_stats, planner_out = _time_callable(
        _run_planner_no_bfs,
        _validate_planner,
        runs=runs,
        warmup=warmup,
        ops_per_call=1,
        ops_unit="capacity_plans",
    )
    bfs_stats, bfs_out = _time_callable(
        _run_bfs_suite,
        _validate_bfs,
        runs=runs,
        warmup=warmup,
        ops_per_call=1,
        ops_unit="bfs_gate_suites",
    )

    pw = planner_out["pointer_eviction"]["target_workload"]
    return {
        "benchmark": "capacity_and_eviction_planner",
        "use_case": "capacity_and_eviction_planner",
        "slug": "capacity_and_eviction_planner",
        "description": "Capacity & pointer-eviction planner (5-strategy matrix + live eviction audit) plus bounded BFS safety gate (n=3, K_ver=3, K_steps=3)",
        **planner_stats,
        "bfs_gate_timing": bfs_stats,
        "domain_metrics": {
            "recommended_strategy": planner_out["strategy_matrix"]["recommended_strategy"],
            "recommended_savings_vs_broadcast": planner_out["strategy_matrix"][
                "recommended_savings_vs_broadcast"
            ],
            "recommended_pointer_mode": planner_out["pointer_eviction"]["recommended_pointer_mode"],
            "eager_prepopulated_tokens": pw["eager_prepopulated_tokens"],
            "lazy_pointer_tokens": pw["lazy_pointer_tokens"],
            "bfs_lazy_states": bfs_out["lazy_states"],
            "bfs_eager_states": bfs_out["eager_states"],
            "bfs_broken_counterexample_len": bfs_out["broken_ce_len"],
        },
    }


def run_benchmarks(
    *,
    runs: int = 5,
    warmup: int = 1,
    seed: int = 20260305,
) -> dict[str, Any]:
    """Execute the full offline benchmark suite and return structured measurements."""
    if isinstance(runs, bool) or not isinstance(runs, int) or runs < 1:
        raise ValueError("runs must be an integer >= 1")
    if isinstance(warmup, bool) or not isinstance(warmup, int) or warmup < 0:
        raise ValueError("warmup must be an integer >= 0")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer")

    b1 = _bench_code_review_regimes(runs=runs, warmup=warmup)
    b2 = _bench_incident_failover(runs=runs, warmup=warmup)
    b3 = _bench_scaling_sweep(runs=runs, warmup=warmup, seed=seed)
    b4 = _bench_capacity_planner_and_bfs(runs=runs, warmup=warmup, seed=seed)

    return {
        "suite": "mesi_token_coherence_use_cases",
        "config": {
            "runs": runs,
            "warmup": warmup,
            "seed": seed,
            "python_version": sys.version.split()[0],
        },
        "benchmarks": [b1, b2, b3, b4],
    }


def _print_table(report: dict[str, Any]) -> None:
    cfg = report["config"]
    print(
        f"=== MESI Artifact Coherence Offline Benchmarks "
        f"(runs={cfg['runs']}, warmup={cfg['warmup']}, seed={cfg['seed']}) ==="
    )
    print(
        f"{'Benchmark':<32} {'Mean ms':>9} {'P50 ms':>9} "
        f"{'P95 ms':>9} {'Ops/s':>9} {'Unit':<18} {'Peak KiB':>9}"
    )
    print("-" * 101)
    for row in report["benchmarks"]:
        print(
            f"{row['benchmark']:<32} {row['mean_ms']:>9.3f} {row['p50_ms']:>9.3f} "
            f"{row['p95_ms']:>9.3f} {row['ops_per_sec']:>9.1f} {row['ops_unit']:<18} {row['peak_memory_kb']:>9.1f}"
        )
        if row["benchmark"] == "capacity_and_eviction_planner":
            bfs = row["bfs_gate_timing"]
            print(
                f"{'  -> bfs_safety_gate (n=3)':<32} {bfs['mean_ms']:>9.3f} {bfs['p50_ms']:>9.3f} "
                f"{bfs['p95_ms']:>9.3f} {bfs['ops_per_sec']:>9.1f} {bfs['ops_unit']:<18} {bfs['peak_memory_kb']:>9.1f}"
            )
    print()

    b1 = report["benchmarks"][0]
    dm1 = b1["domain_metrics"]
    print(
        f"Code Review Tokens : lazy={dm1['lazy_sync_tokens']:,} "
        f"({dm1['lazy_savings_vs_broadcast'] * 100:.2f}% savings) | "
        f"eager={dm1['eager_sync_tokens']:,} | broadcast={dm1['broadcast_tokens']:,}"
    )
    b3 = report["benchmarks"][2]
    print("Agent Scaling Sweep (Lazy vs Broadcast, S=20, V=0.10):")
    for sc in b3["scales"]:
        print(
            f"  n={sc['num_agents']:<2d} lazy={sc['lazy_mean_ms']:>7.3f} ms "
            f"({sc['lazy_sync_tokens']:>7,d} tok, {sc['token_savings_ratio'] * 100:>6.2f}% savings) | "
            f"bcast={sc['broadcast_mean_ms']:>7.3f} ms ({sc['broadcast_tokens']:>9,d} tok)"
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python benchmarks/bench_use_cases.py",
        description="Run reproducible offline benchmarks for MESI artifact coherence use cases.",
    )
    parser.add_argument("--runs", type=_parse_positive_int, default=5)
    parser.add_argument("--warmup", type=_parse_non_negative_int, default=1)
    parser.add_argument("--seed", type=_parse_seed, default=20260305)
    parser.add_argument("--json", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    report = run_benchmarks(runs=args.runs, warmup=args.warmup, seed=args.seed)
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    else:
        _print_table(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
