"""Command-line interface for MESI artifact cache coherence verification and benchmarks."""

from __future__ import annotations

import argparse
import json
import math
import sys
from typing import Any, Sequence

from .simulator import CANONICAL_SEEDS, SimulationEngine
from .verifier import BFSStateSpaceExplorer


def _parse_seed(raw: str) -> int:
    try:
        return int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Invalid integer seed: {raw!r}") from exc


def _parse_volatility(raw: str) -> float:
    try:
        val = float(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Invalid float volatility: {raw!r}") from exc
    if not math.isfinite(val) or val < 0.0 or val > 1.0:
        raise argparse.ArgumentTypeError(
            f"Volatility must be finite and in [0.0, 1.0], got {raw!r}"
        )
    return val


def _parse_positive_int(raw: str) -> int:
    try:
        val = int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Invalid integer: {raw!r}") from exc
    if val < 1:
        raise argparse.ArgumentTypeError(f"Value must be >= 1, got {val}")
    return val


def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="mesi-token-coherence",
        description=(
            "MESI Artifact Cache Coherence Engine: bounded model checker and "
            "discrete-event multi-agent token-savings simulator."
        ),
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON output.",
    )

    subparsers = parser.add_subparsers(dest="command")

    p_scenarios = subparsers.add_parser(
        "scenarios",
        help="Run Canonical Scenarios A-D across seeds 20260305-20260308.",
    )
    p_scenarios.add_argument("--json", action="store_true", dest="sub_json")

    p_cliff = subparsers.add_parser(
        "cliff",
        help="Run volatility cliff sweep across V in [0.01, 1.00].",
    )
    p_cliff.add_argument("--seed", type=_parse_seed, default=20260305)
    p_cliff.add_argument("--json", action="store_true", dest="sub_json")

    p_strategies = subparsers.add_parser(
        "strategies",
        help="Compare Broadcast, Eager, Lazy, Lease, Access-Count, and Pointer workloads.",
    )
    p_strategies.add_argument("--seed", type=_parse_seed, default=20260305)
    p_strategies.add_argument("--volatility", type=_parse_volatility, default=0.10)
    p_strategies.add_argument("--json", action="store_true", dest="sub_json")

    p_scaling = subparsers.add_parser(
        "scaling",
        help="Run scaling sweeps across agent count n, artifact size |d|, and steps S.",
    )
    p_scaling.add_argument("--seed", type=_parse_seed, default=20260305)
    p_scaling.add_argument("--volatility", type=_parse_volatility, default=0.10)
    p_scaling.add_argument("--json", action="store_true", dest="sub_json")

    p_verify = subparsers.add_parser(
        "verify",
        help="Run bounded BFS state-space verifier (Lazy, Eager, and BrokenUpgrade).",
    )
    p_verify.add_argument("--agents", type=_parse_positive_int, default=3)
    p_verify.add_argument("--k-ver", type=_parse_positive_int, default=3)
    p_verify.add_argument("--k-steps", type=_parse_positive_int, default=3)
    p_verify.add_argument("--json", action="store_true", dest="sub_json")

    p_all = subparsers.add_parser(
        "all",
        help="Run verification, canonical scenarios A-D, and strategy comparison.",
    )
    p_all.add_argument("--seed", type=_parse_seed, default=20260305)
    p_all.add_argument("--json", action="store_true", dest="sub_json")

    return parser


def _run_verification_payload(
    *,
    num_agents: int = 3,
    k_ver: int = 3,
    k_steps: int = 3,
) -> dict[str, Any]:
    explorer = BFSStateSpaceExplorer(
        num_agents=num_agents,
        k_ver=k_ver,
        k_steps=k_steps,
    )
    lazy_res = explorer.explore("lazy")
    eager_res = explorer.explore("eager")
    broken_res = explorer.explore("broken_upgrade")
    return {
        "bounds": {"num_agents": num_agents, "k_ver": k_ver, "k_steps": k_steps},
        "lazy": {
            "passed": lazy_res.passed,
            "explored_states": lazy_res.explored_states,
            "explored_transitions": lazy_res.explored_transitions,
            "violations": len(lazy_res.violations),
        },
        "eager": {
            "passed": eager_res.passed,
            "explored_states": eager_res.explored_states,
            "explored_transitions": eager_res.explored_transitions,
            "violations": len(eager_res.violations),
        },
        "broken_upgrade": {
            "passed": broken_res.passed,
            "violations": len(broken_res.violations),
            "counterexample_length": len(broken_res.counterexample_trace),
            "counterexample_actions": [
                step.action for step in broken_res.counterexample_trace
            ],
            "violated_invariant": (
                broken_res.violations[0].invariant if broken_res.violations else None
            ),
        },
    }


def _print_scenarios_table(summaries: Sequence[Any]) -> None:
    print("=== Canonical Scenarios A-D (n=4, m=3, |d|=4096, S=40, seeds=20260305-20260308) ===")
    print(
        f"{'Scenario':<10} {'Volatility':>10} {'Thm1 Bound':>12} "
        f"{'Mean Savings':>14} {'Min Savings':>13} {'Mean Tokens':>13} {'Status':>8}"
    )
    for s in summaries:
        status = "PASS" if s.all_seeds_pass else "FAIL"
        print(
            f"{s.scenario_id:<10} {s.volatility:>10.2f} "
            f"{s.expected_lower_bound * 100:>11.1f}% "
            f"{s.mean_savings_ratio * 100:>13.2f}% "
            f"{s.min_savings_ratio * 100:>12.2f}% "
            f"{s.mean_sync_tokens:>13.0f} {status:>8}"
        )


def _print_cliff_table(payload: dict[str, Any]) -> None:
    print(f"=== Volatility Cliff Sweep (Analytical Cliff V* = {payload['analytical_cliff']:.2f}) ===")
    print(
        f"{'V':>6} {'Thm1 Bound':>12} {'Lazy Savings':>14} "
        f"{'Eager Savings':>15} {'Lazy Tokens':>13}"
    )
    for pt in payload["points"]:
        print(
            f"{pt['volatility']:>6.2f} "
            f"{pt['theorem1_lower_bound'] * 100:>11.1f}% "
            f"{pt['lazy_savings_ratio'] * 100:>13.2f}% "
            f"{pt['eager_savings_ratio'] * 100:>14.2f}% "
            f"{pt['lazy_sync_tokens']:>13d}"
        )


def _print_strategies_table(payload: dict[str, Any]) -> None:
    print(f"=== Strategy Comparison (V = {payload['volatility']:.2f}, seed = {payload['seed']}) ===")
    print(f"{'Strategy':<18} {'Sync Tokens':>13} {'Savings':>11} {'Fetches':>9} {'Invalids':>10}")
    for name, data in payload["strategies"].items():
        print(
            f"{name:<18} {data['sync_tokens']:>13d} "
            f"{data['token_savings_ratio'] * 100:>10.2f}% "
            f"{data['fetch_count']:>9d} {data['invalidation_count']:>10d}"
        )
    pw = payload["pointer_workload"]
    print("\n=== Pointer-Semantics Cold-Miss Workload ===")
    print(
        f"Eager pre-populated : {pw['eager_prepopulated_tokens']:,} tokens "
        f"({pw['eager_prepopulated_fetches']} fetches, hit rate {pw['eager_prepopulated_hit_rate'] * 100:.1f}%)"
    )
    print(
        f"Lazy pointer-on-dem : {pw['lazy_pointer_tokens']:,} tokens "
        f"({pw['lazy_pointer_fetches']} fetches, {pw['lazy_pointer_cold_misses']} cold evictions, "
        f"hit rate {pw['lazy_pointer_hit_rate'] * 100:.1f}%)"
    )


def _print_scaling_table(payload: dict[str, list[dict[str, Any]]]) -> None:
    print("=== Scaling Sweep: Agent Count n ===")
    for row in payload["by_agents"]:
        print(
            f"  n={row['num_agents']:<3d} sync={row['sync_tokens']:>9,d} "
            f"broadcast={row['broadcast_tokens']:>11,d} "
            f"savings={row['token_savings_ratio'] * 100:>6.2f}%"
        )
    print("=== Scaling Sweep: Artifact Size |d| ===")
    for row in payload["by_artifact_sizes"]:
        sz = row["broadcast_tokens"] // (row["num_agents"] * row["num_steps"] * row["num_artifacts"])
        print(
            f"  |d|={sz:<6d} sync={row['sync_tokens']:>10,d} "
            f"broadcast={row['broadcast_tokens']:>12,d} "
            f"savings={row['token_savings_ratio'] * 100:>6.2f}%"
        )
    print("=== Scaling Sweep: Reasoning Steps S ===")
    for row in payload["by_steps"]:
        print(
            f"  S={row['num_steps']:<4d} sync={row['sync_tokens']:>9,d} "
            f"broadcast={row['broadcast_tokens']:>11,d} "
            f"savings={row['token_savings_ratio'] * 100:>6.2f}%"
        )


def _print_verification(payload: dict[str, Any]) -> None:
    b = payload["bounds"]
    print(
        f"=== Bounded BFS Model Check (n={b['num_agents']}, "
        f"K_ver={b['k_ver']}, K_steps={b['k_steps']}) ==="
    )
    print(
        f"Lazy MESI         : passed={payload['lazy']['passed']} "
        f"(states={payload['lazy']['explored_states']}, "
        f"transitions={payload['lazy']['explored_transitions']}, "
        f"violations={payload['lazy']['violations']})"
    )
    print(
        f"Eager MESI        : passed={payload['eager']['passed']} "
        f"(states={payload['eager']['explored_states']}, "
        f"transitions={payload['eager']['explored_transitions']}, "
        f"violations={payload['eager']['violations']})"
    )
    bu = payload["broken_upgrade"]
    print(
        f"BrokenUpgrade Neg : passed={bu['passed']} "
        f"(violated={bu['violated_invariant']} in {bu['counterexample_length']} transitions: "
        f"{' -> '.join(bu['counterexample_actions'])})"
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Entrypoint returning POSIX process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    command = args.command or "all"
    emit_json = bool(getattr(args, "json", False) or getattr(args, "sub_json", False))

    engine = SimulationEngine()

    if command == "scenarios":
        summaries = engine.run_canonical_scenarios(CANONICAL_SEEDS)
        if emit_json:
            print(
                json.dumps(
                    {"scenarios": [s.to_dict() for s in summaries]},
                    indent=2,
                    sort_keys=True,
                )
            )
        else:
            _print_scenarios_table(summaries)
        return 0 if all(s.all_seeds_pass for s in summaries) else 1

    if command == "cliff":
        payload = engine.run_volatility_cliff_sweep(seed=args.seed)
        if emit_json:
            print(json.dumps(payload, indent=2, sort_keys=True))
        else:
            _print_cliff_table(payload)
        return 0

    if command == "strategies":
        payload = engine.run_strategy_comparison(
            volatility=args.volatility,
            seed=args.seed,
        )
        if emit_json:
            print(json.dumps(payload, indent=2, sort_keys=True))
        else:
            _print_strategies_table(payload)
        return 0

    if command == "scaling":
        payload = engine.run_scaling_sweeps(
            volatility=args.volatility,
            seed=args.seed,
        )
        if emit_json:
            print(json.dumps(payload, indent=2, sort_keys=True))
        else:
            _print_scaling_table(payload)
        return 0

    if command == "verify":
        payload = _run_verification_payload(
            num_agents=args.agents,
            k_ver=args.k_ver,
            k_steps=args.k_steps,
        )
        if emit_json:
            print(json.dumps(payload, indent=2, sort_keys=True))
        else:
            _print_verification(payload)
        ok = (
            payload["lazy"]["passed"]
            and payload["eager"]["passed"]
            and not payload["broken_upgrade"]["passed"]
        )
        return 0 if ok else 1

    # Default / "all"
    seed = getattr(args, "seed", 20260305)
    ver_payload = _run_verification_payload()
    summaries = engine.run_canonical_scenarios(CANONICAL_SEEDS)
    strat_payload = engine.run_strategy_comparison(volatility=0.10, seed=seed)

    if emit_json:
        print(
            json.dumps(
                {
                    "verification": ver_payload,
                    "scenarios": [s.to_dict() for s in summaries],
                    "strategy_comparison": strat_payload,
                },
                indent=2,
                sort_keys=True,
            )
        )
    else:
        _print_verification(ver_payload)
        print()
        _print_scenarios_table(summaries)
        print()
        _print_strategies_table(strat_payload)

    ok = (
        ver_payload["lazy"]["passed"]
        and ver_payload["eager"]["passed"]
        and not ver_payload["broken_upgrade"]["passed"]
        and all(s.all_seeds_pass for s in summaries)
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
