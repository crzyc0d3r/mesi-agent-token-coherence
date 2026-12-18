"""CLI entrypoint for running practical MESI artifact coherence use cases."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Sequence

from .capacity_and_eviction_planner import run_capacity_and_eviction_planner
from .code_review_pipeline import run_code_review_pipeline
from .incident_failover_guard import run_incident_failover_guard


def _parse_seed(raw: str) -> int:
    try:
        return int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Invalid integer seed: {raw!r}") from exc


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m use_cases",
        description="Run practical offline multi-agent MESI coherence use cases.",
    )
    parser.add_argument(
        "--case",
        choices=("all", "code-review", "incident-failover", "capacity-planner"),
        default="all",
        help="Select which practical use case to execute (default: all).",
    )
    parser.add_argument(
        "--seed",
        type=_parse_seed,
        default=20260305,
        help="Deterministic seed for capacity-planner workload simulation.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable deterministic JSON output.",
    )
    return parser


def _print_human_summary(entries: Sequence[dict[str, Any]]) -> None:
    by_slug = {entry["slug"]: entry["result"] for entry in entries}
    if "code_review_pipeline" in by_slug:
        uc1 = by_slug["code_review_pipeline"]
        regimes = uc1["regimes"]
        comp = uc1["comparison"]
        print("=== Use Case 1: Collaborative Multi-Agent Patch & Spec Review Pipeline ===")
        print(
            f"  Lazy tokens        : {regimes['lazy']['sync_tokens']:,} "
            f"(savings vs broadcast: {comp['lazy_savings_vs_broadcast'] * 100:.2f}%)"
        )
        print(
            f"  Eager tokens       : {regimes['eager']['sync_tokens']:,} "
            f"(savings vs broadcast: {comp['eager_savings_vs_broadcast'] * 100:.2f}%)"
        )
        print(f"  Broadcast tokens   : {regimes['broadcast']['sync_tokens']:,}")
        print(
            f"  Eager mid-lease SWMR enforced: {comp['eager_mid_lease_swmr_enforced']} | "
            f"Zero cold-peer invalidations: {comp['zero_cold_peer_invalidations']}"
        )
        print()

    if "incident_failover_guard" in by_slug:
        uc2 = by_slug["incident_failover_guard"]
        cf = uc2["crash_failover"]
        rd = uc2["replay_defense"]
        aud = uc2["audit"]
        print("=== Use Case 2: Crash-Resilient Incident Runbook & Replay Guard ===")
        print(
            f"  Crash rollback OK  : reverted={cf['uncommitted_payload_reverted']} "
            f"monotonic_v={cf['monotonic_version_preserved']} "
            f"stale_rejects={cf['total_stale_commit_rejections']}"
        )
        print(
            f"  Stale v1<v2 replay : preserved_v2={rd['canonical_version_preserved_at_v2']} "
            f"content_ok={rd['canonical_content_preserved_at_v2']} "
            f"spoof_blocked={rd['cross_agent_spoof_rejected']}"
        )
        print(
            f"  Bounded staleness  : lease_step_state={uc2['bounded_staleness']['lease_policy']['state_after_step_ttl']} "
            f"access_cap_state={uc2['bounded_staleness']['access_count_policy']['state_after_access_cap']} "
            f"violations={aud['total_invariant_violations']}"
        )
        print()

    if "capacity_and_eviction_planner" in by_slug:
        uc3 = by_slug["capacity_and_eviction_planner"]
        sm = uc3["strategy_matrix"]
        pe = uc3["pointer_eviction"]
        bfs = uc3["bfs_safety_gate"]
        print("=== Use Case 3: Context-Window Pointer-Eviction & Capacity Planner ===")
        print(
            f"  Recommended strat  : {sm['recommended_strategy']} "
            f"(savings vs broadcast: {sm['recommended_savings_vs_broadcast'] * 100:.2f}%)"
        )
        print(
            f"  Pointer mode rec   : {pe['recommended_pointer_mode']} "
            f"(eager={pe['target_workload']['eager_prepopulated_tokens']:,} tok vs "
            f"lazy_ptr={pe['target_workload']['lazy_pointer_tokens']:,} tok)"
        )
        if bfs is not None:
            print(
                f"  BFS safety gate    : passed={bfs['safety_gate_passed']} "
                f"(lazy_states={bfs['lazy_explored_states']}, "
                f"broken_ce_len={bfs['broken_upgrade_counterexample_length']})"
            )


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    entries: list[dict[str, Any]] = []
    if args.case in ("all", "code-review"):
        entries.append(
            {
                "slug": "code_review_pipeline",
                "title": "Collaborative Multi-Agent Patch and Spec Review Pipeline",
                "result": run_code_review_pipeline(),
            }
        )
    if args.case in ("all", "incident-failover"):
        entries.append(
            {
                "slug": "incident_failover_guard",
                "title": "Crash-Resilient Incident Runbook Coordination and Replay Guard",
                "result": run_incident_failover_guard(),
            }
        )
    if args.case in ("all", "capacity-planner"):
        entries.append(
            {
                "slug": "capacity_and_eviction_planner",
                "title": "Context-Window Pointer-Eviction and Strategy Capacity Planner",
                "result": run_capacity_and_eviction_planner(seed=args.seed),
            }
        )

    if args.json:
        print(
            json.dumps(
                {"use_cases": entries},
                indent=2,
                sort_keys=True,
                allow_nan=False,
            )
        )
    else:
        _print_human_summary(entries)
    return 0


if __name__ == "__main__":
    sys.exit(main())
