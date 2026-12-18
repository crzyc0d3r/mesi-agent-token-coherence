"""Unit, edge-case, core-regression, CLI, and benchmark tests for practical use cases."""

from __future__ import annotations

import copy
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tracemalloc
import unittest
from unittest.mock import patch

from benchmarks.bench_use_cases import main as bench_main
from benchmarks.bench_use_cases import run_benchmarks
from mesi_token_coherence.coordinator import ArtifactRegistry, CoordinatorService
from mesi_token_coherence.runtime import AgentRuntime, InMemoryEventBus
from mesi_token_coherence.simulator import (
    SimulationEngine,
    analytical_volatility_cliff,
    savings_lower_bound,
    uniform_savings_lower_bound,
)
from mesi_token_coherence.states import MESIState
from mesi_token_coherence.strategies import EagerStrategy, LazyStrategy
from mesi_token_coherence.types import (
    ProtocolMessage,
    ProtocolViolationError,
    StaleLeaseFencingError,
    compute_sha256,
)
from mesi_token_coherence.verifier import (
    AgentCacheView,
    ArtifactStateSnapshot,
    InvariantChecker,
)
from use_cases import (
    DEFAULT_CODE_REVIEW_ARTIFACTS,
    DEFAULT_INCIDENT_ARTIFACTS,
    DEFAULT_WORKLOAD_PROFILES,
    run_capacity_and_eviction_planner,
    run_code_review_pipeline,
    run_incident_failover_guard,
)
from use_cases.__main__ import main as use_cases_main


class TestUseCase1CodeReviewPipeline(unittest.TestCase):
    def test_code_review_pipeline_lazy_vs_eager_vs_broadcast_and_mid_lease_swmr(self) -> None:
        result = run_code_review_pipeline(sprint_count=3, draft_iterations=4)
        self.assertEqual(result["use_case"], "code_review_pipeline")

        lazy = result["regimes"]["lazy"]
        eager = result["regimes"]["eager"]
        bcast = result["regimes"]["broadcast"]
        comp = result["comparison"]

        # Exact Broadcast cost matches n * S * sum(|d_i|) and coherent regimes save >85%.
        expected_bcast = (
            len(result["config"]["agents"])
            * bcast["broadcast_steps_executed"]
            * result["config"]["total_artifact_tokens"]
        )
        self.assertEqual(bcast["sync_tokens"], expected_bcast)
        self.assertLess(lazy["sync_tokens"], eager["sync_tokens"])
        self.assertLess(eager["sync_tokens"], bcast["sync_tokens"])
        self.assertGreater(comp["lazy_savings_vs_broadcast"], 0.85)
        self.assertGreater(comp["lazy_vs_eager_token_savings"], 0)
        self.assertTrue(comp["zero_invariant_violations"])
        self.assertEqual(lazy["invariant_violations"], 0)
        self.assertEqual(eager["invariant_violations"], 0)

        # Write-burst collapsing: Lazy collapses 4 drafts/sprint into 1 version bump;
        # Eager increments version on every draft write before Commit.
        self.assertEqual(lazy["draft_versions_before_commit"], [0, 1, 2])
        self.assertEqual(lazy["committed_versions_patch"], [1, 2, 3])
        self.assertEqual(eager["draft_versions_before_commit"], [4, 8, 12])
        self.assertEqual(eager["committed_versions_patch"], [4, 8, 12])

        # Direct unmasked Eager mid-lease SWMR read-through check:
        # Both peers stay strictly in I in both local cache and coordinator directory,
        # all 3 mid-lease reads per sprint miss (including the 2nd consecutive read by reviewer),
        # and each miss transfers patch_diff.py (6144 tokens).
        self.assertTrue(comp["eager_mid_lease_swmr_enforced"])
        self.assertEqual(len(eager["mid_lease_peer_states"]), 3)
        for snap in eager["mid_lease_peer_states"]:
            self.assertEqual(snap["coder"], "M")
            self.assertEqual(snap["reviewer"], "I")
            self.assertEqual(snap["reviewer_dir"], "I")
            self.assertEqual(snap["qa_runner"], "I")
            self.assertEqual(snap["qa_runner_dir"], "I")
        self.assertEqual(eager["mid_lease_cache_hits"], 0)
        self.assertEqual(eager["mid_lease_cache_misses"], 9)
        self.assertEqual(eager["mid_lease_second_read_misses"], 3)
        self.assertEqual(eager["mid_lease_fetch_tokens"], 9 * 6144)

        # After Commit, Eager peers re-enter S and hit cleanly on follow-up reads.
        self.assertEqual(eager["post_commit_refetch_states"], ["S", "S", "S"])
        self.assertEqual(eager["post_commit_second_read_hits"], 3)

        # Contrast with Lazy: mid-lease peer reads hit S at 0 extra sync tokens.
        self.assertTrue(comp["lazy_mid_lease_reads_served_from_shared"])
        for snap in lazy["mid_lease_peer_states"]:
            self.assertEqual(snap["coder"], "M")
            self.assertEqual(snap["reviewer"], "S")
            self.assertEqual(snap["qa_runner"], "S")
        self.assertEqual(lazy["mid_lease_cache_hits"], 9)
        self.assertEqual(lazy["mid_lease_cache_misses"], 0)
        self.assertEqual(lazy["mid_lease_fetch_tokens"], 0)

        # Cold peer isolation, mid-lease content isolation, FIFO contention recovery,
        # monotonic fencing + causal VectorClock progression, and SHA-256 integrity.
        self.assertTrue(comp["zero_cold_peer_invalidations"])
        self.assertTrue(comp["mid_lease_content_isolated"])
        self.assertTrue(comp["vector_clocks_causally_monotonic"])
        self.assertEqual(lazy["mid_lease_uncommitted_leaks"], 0)
        self.assertEqual(eager["mid_lease_uncommitted_leaks"], 0)
        self.assertEqual(lazy["cold_peer_invalidation_signals"], 0)
        self.assertEqual(eager["cold_peer_invalidation_signals"], 0)
        self.assertEqual(lazy["fifo_conflicts_observed"], 3)
        self.assertEqual(eager["fifo_conflicts_observed"], 3)
        self.assertEqual(lazy["rejected_invalid_retries"], 3)
        self.assertEqual(eager["rejected_invalid_retries"], 3)
        self.assertTrue(lazy["fencing_tokens_strictly_monotonic"])
        self.assertTrue(eager["fencing_tokens_strictly_monotonic"])
        self.assertTrue(lazy["vector_clocks_causally_monotonic"])
        self.assertTrue(eager["vector_clocks_causally_monotonic"])

        expected_writers = {
            "architecture_spec.md": {"coder", "security_auditor"},
            "patch_diff.py": {"coder"},
            "test_matrix.json": {"qa_runner"},
        }
        for regime in (lazy, eager):
            for aid, info in regime["final_artifacts"].items():
                self.assertTrue(info["matches_content"])
                self.assertGreaterEqual(info["version"], 3)
                vc = info["vector_clock"]
                self.assertTrue(expected_writers[aid].issubset(set(vc.keys())))
                for writer_id in expected_writers[aid]:
                    self.assertGreaterEqual(vc[writer_id], 3)
                self.assertTrue(
                    set(vc.keys()).issubset(set(result["config"]["agents"]))
                )

    def test_code_review_pipeline_defensive_copy_and_input_validation(self) -> None:
        first = run_code_review_pipeline(sprint_count=1, draft_iterations=2)
        snapshot = copy.deepcopy(first)
        first["regimes"]["lazy"]["sync_tokens"] = -999
        first["config"]["agents"].append("mutated")
        second = run_code_review_pipeline(sprint_count=1, draft_iterations=2)
        self.assertEqual(second, snapshot)

        with self.assertRaises(ValueError):
            run_code_review_pipeline(sprint_count=0)
        with self.assertRaises(TypeError):
            run_code_review_pipeline(sprint_count=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            run_code_review_pipeline(draft_iterations=0)
        with self.assertRaises(ValueError):
            run_code_review_pipeline(invalidation_token_cost=-1)
        with self.assertRaises(ValueError):
            run_code_review_pipeline(artifacts=[{"artifact_id": "a", "size_tokens": 100, "initial_content": "x"}])
        with self.assertRaises(ValueError):
            run_code_review_pipeline(
                artifacts=[
                    {"artifact_id": "dup", "size_tokens": 100, "initial_content": "a"},
                    {"artifact_id": "dup", "size_tokens": 100, "initial_content": "b"},
                    {"artifact_id": "c", "size_tokens": 100, "initial_content": "c"},
                ]
            )


class TestUseCase2IncidentFailoverGuard(unittest.TestCase):
    def test_incident_failover_crash_recovery_stale_v1_after_v2_replay_and_ttls(self) -> None:
        result = run_incident_failover_guard()
        self.assertEqual(result["use_case"], "incident_failover_guard")

        cf = result["crash_failover"]
        rd = result["replay_defense"]
        bs = result["bounded_staleness"]
        aud = result["audit"]

        # Phase A: Orphaned M-state crash recovery preserves MonotonicVersion while reverting content.
        self.assertEqual(cf["expired_artifacts"], ["runbook_state.yaml"])
        self.assertEqual(cf["lease_expiry_count"], 1)
        self.assertEqual(cf["version_before_crash_expiry"], 2)
        self.assertEqual(cf["version_after_crash_expiry"], 2)
        self.assertTrue(cf["monotonic_version_preserved"])
        self.assertTrue(cf["uncommitted_payload_reverted"])
        self.assertTrue(cf["all_agents_invalidated_on_expiry"])
        self.assertTrue(cf["zombie_post_expiry_rejected"])
        self.assertEqual(cf["zombie_post_expiry_code"], "STALE_LEASE_FENCING")
        self.assertTrue(cf["zombie_mid_lease_rejected"])
        self.assertLess(cf["zombie_fencing_token"], cf["failover_fencing_token"])
        self.assertLess(cf["failover_fencing_token"], cf["v2_fencing_token"])
        self.assertEqual(cf["total_stale_commit_rejections"], 3)

        # Phase B: Stale committed-token replay AFTER v2 > v1 must return idempotent v1 receipt
        # without reverting canonical v2 content/version or invalidating synced peers.
        self.assertTrue(rd["v2_strictly_greater_than_v1"])
        self.assertEqual(rd["v1_committed_version"], 3)
        self.assertEqual(rd["v2_committed_version"], 4)
        self.assertEqual(rd["same_epoch_replay_version"], 3)
        self.assertEqual(rd["comms_state_after_stale_inv_v1"], "S")
        self.assertEqual(rd["stale_v1_after_v2_replay_version"], 3)
        self.assertEqual(rd["stale_v1_after_v2_replay_token"], cf["failover_fencing_token"])
        self.assertTrue(rd["canonical_version_preserved_at_v2"])
        self.assertTrue(rd["canonical_content_preserved_at_v2"])
        self.assertTrue(rd["comms_preserved_in_shared_at_v2"])
        self.assertTrue(rd["zero_extra_invalidations_on_stale_replay"])
        self.assertTrue(rd["cross_agent_spoof_rejected"])
        self.assertEqual(rd["version_history"], sorted(rd["version_history"]))

        # Phase C: LeaseStrategy (step + time TTL) and AccessCountStrategy expiry enforcement.
        lp = bs["lease_policy"]
        self.assertEqual(lp["initial_miss_tokens"], 4096)
        self.assertTrue(lp["hit_before_step_ttl"])
        self.assertEqual(lp["state_after_step_ttl"], "I")
        self.assertTrue(lp["refetch_after_step_ttl_miss"])
        self.assertEqual(lp["state_after_time_ttl"], "I")
        self.assertTrue(lp["refetch_after_time_ttl_miss"])
        self.assertEqual(lp["total_fetch_count"], 3)
        self.assertEqual(lp["invariant_violations"], 0)

        ap = bs["access_count_policy"]
        self.assertEqual(ap["initial_miss_tokens"], 4096)
        self.assertEqual(ap["local_hits_before_expiry"], 3)
        self.assertEqual(ap["state_after_access_cap"], "I")
        self.assertTrue(ap["refetch_after_cap_miss"])
        self.assertEqual(ap["total_fetch_count"], 2)
        self.assertEqual(ap["invariant_violations"], 0)

        self.assertEqual(aud["total_invariant_violations"], 0)
        self.assertTrue(aud["all_safety_checks_passed"])

    def test_direct_stale_committed_token_replay_after_v2_with_conflicting_payload(self) -> None:
        reg = ArtifactRegistry()
        bus = InMemoryEventBus()
        coord = CoordinatorService(registry=reg, strategy=LazyStrategy(), event_sink=bus)
        coord.register_artifact(artifact_id="doc", content="v0", size_tokens=1024)
        a0 = AgentRuntime("a0", coord, bus)
        a1 = AgentRuntime("a1", coord, bus)

        a0.read("doc")
        g1 = a0.upgrade("doc")
        a0.write("doc", "payload_v1")
        r1 = a0.commit("doc")
        self.assertEqual(r1.committed_version, 1)

        a1.read("doc")
        g2 = a1.upgrade("doc")
        a1.write("doc", "payload_v2")
        r2 = a1.commit("doc")
        self.assertEqual(r2.committed_version, 2)
        self.assertGreater(g2.fencing_token, g1.fencing_token)

        # Replay a0's old committed token AFTER v2 > v1 with a different content_override:
        # must return cached v1 receipt and NEVER overwrite canonical v2.
        replayed = coord.commit(
            agent_id="a0",
            artifact_id="doc",
            fencing_token=g1.fencing_token,
            content_override="stale_attempt_should_be_ignored",
        )
        self.assertEqual(replayed, r1)
        self.assertEqual(reg.get_version("doc"), 2)
        self.assertEqual(reg.get_content("doc"), "payload_v2")
        self.assertEqual(reg.get_metadata("doc").checksum, compute_sha256("payload_v2"))

        # Spoofing a0's committed token from a1 must raise StaleLeaseFencingError.
        with self.assertRaises(StaleLeaseFencingError):
            coord.commit(
                agent_id="a1",
                artifact_id="doc",
                fencing_token=g1.fencing_token,
                content_override="spoofed",
            )

    def test_incident_failover_validation(self) -> None:
        with self.assertRaises(ValueError):
            run_incident_failover_guard(lease_timeout_seconds=0.0)
        with self.assertRaises(ValueError):
            run_incident_failover_guard(lease_timeout_seconds=float("nan"))
        with self.assertRaises(TypeError):
            run_incident_failover_guard(lease_ttl_steps=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            run_incident_failover_guard(access_max_reads=0)
        with self.assertRaises(ValueError):
            run_incident_failover_guard(invalidation_token_cost=-1)


class TestUseCase3CapacityAndEvictionPlanner(unittest.TestCase):
    def test_capacity_planner_exact_cliff_pointer_eviction_and_bfs_gate(self) -> None:
        result = run_capacity_and_eviction_planner(
            num_agents=4,
            num_artifacts=3,
            artifact_size_tokens=4096,
            num_steps=30,
            volatility=0.10,
            cold_miss_rate=0.75,
            seed=20260305,
            include_bfs_gate=True,
        )
        self.assertEqual(result["use_case"], "capacity_and_eviction_planner")

        # 1. Exact rational volatility cliff classification including exact 1 - 7/10 = 0.3 boundary.
        by_pid = {p["profile_id"]: p for p in result["profile_analyses"]}
        cliff_prof = by_pid["exact_cliff_boundary"]
        self.assertEqual(cliff_prof["analytical_cliff"], 0.3)
        self.assertEqual(cliff_prof["uniform_savings_lower_bound"], 0.0)
        self.assertEqual(cliff_prof["cliff_regime"], "at_cliff")
        self.assertEqual(by_pid["read_heavy_docs"]["cliff_regime"], "below_cliff")
        self.assertEqual(by_pid["high_churn_workspace"]["cliff_regime"], "above_cliff")

        # 2. 5-strategy empirical matrix ranking and zero violations.
        sm = result["strategy_matrix"]
        self.assertEqual(sm["recommended_strategy"], "lazy")
        self.assertTrue(sm["all_coherent_zero_violations"])
        strats = sm["strategies"]
        self.assertLess(strats["lazy"]["sync_tokens"], strats["eager"]["sync_tokens"])
        self.assertLess(strats["eager"]["sync_tokens"], strats["broadcast"]["sync_tokens"])
        self.assertGreater(sm["recommended_savings_vs_broadcast"], 0.80)

        # 3. Pointer-eviction calibration directly kills eviction bypass & unconditional counting.
        pe = result["pointer_eviction"]
        cal = pe["calibration"]
        calib_steps = cal["steps"]
        self.assertEqual(calib_steps, 12)
        self.assertTrue(cal["pinned_exact_zero_cold_misses"])
        self.assertTrue(cal["full_eviction_exact_counts"])

        pinned = cal["pinned_zero_eviction"]
        self.assertEqual(pinned["lazy_pointer_cold_misses"], 0)
        self.assertEqual(pinned["lazy_pointer_fetches"], 4 * 3)
        self.assertAlmostEqual(pinned["lazy_pointer_hit_rate"], 11 / 12, places=5)

        full = cal["full_eviction"]
        self.assertEqual(full["lazy_pointer_cold_misses"], 11 * 4 * 3)
        self.assertEqual(full["lazy_pointer_fetches"], 12 * 4 * 3)
        self.assertEqual(full["lazy_pointer_hit_rate"], 0.0)

        # Live CoordinatorService + AgentRuntime pointer eviction audit checks actual S->I eviction.
        live_target = pe["live_audit_target"]
        self.assertGreater(live_target["eviction_count"], 0)
        self.assertEqual(live_target["post_eviction_misses_verified"], live_target["eviction_count"])
        self.assertTrue(live_target["all_evictions_caused_refetch"])
        self.assertEqual(live_target["fetch_count"], 4 * 3 + live_target["eviction_count"])
        self.assertEqual(live_target["invariant_violations"], 0)

        live_pinned = pe["live_audit_pinned"]
        self.assertEqual(live_pinned["eviction_count"], 0)
        self.assertEqual(live_pinned["post_eviction_misses_verified"], 0)
        self.assertEqual(live_pinned["unevicted_hits_verified"], 11 * 4 * 3)
        self.assertEqual(live_pinned["fetch_count"], 4 * 3)
        self.assertEqual(live_pinned["invariant_violations"], 0)

        # Under 75% cold-miss rate, Eager pre-populated beats Lazy pointer dereferencing,
        # and Eager pre-population genuinely incurs initial warm-fill fetch cost.
        self.assertEqual(pe["recommended_pointer_mode"], "eager_prepopulated")
        pw_target = pe["target_workload"]
        self.assertGreaterEqual(pw_target["eager_prepopulated_fetches"], 4 * 3)
        self.assertGreaterEqual(pw_target["eager_prepopulated_tokens"], 4 * 3 * 4096)
        self.assertGreater(
            pw_target["eager_prepopulated_hit_rate"],
            pw_target["lazy_pointer_hit_rate"],
        )
        self.assertGreater(
            pw_target["lazy_pointer_tokens"],
            pw_target["eager_prepopulated_tokens"],
        )

        # 4. Bounded BFS formal safety gate (Lazy & Eager pass; BrokenUpgrade fails in 3 transitions).
        bfs = result["bfs_safety_gate"]
        self.assertIsNotNone(bfs)
        assert bfs is not None
        self.assertEqual(bfs["bounds"], {"num_agents": 3, "k_ver": 3, "k_steps": 3})
        self.assertTrue(bfs["safety_gate_passed"])
        self.assertTrue(bfs["lazy_passed"])
        self.assertTrue(bfs["eager_passed"])
        self.assertTrue(bfs["broken_upgrade_detected"])
        self.assertEqual(bfs["broken_upgrade_counterexample_length"], 3)

    def test_capacity_planner_low_eviction_lazy_pointer_crossover_and_strategy_tie_break(self) -> None:
        # Low-eviction short-horizon crossover: Lazy on-demand pointer beats Eager pre-population
        # because Eager pays upfront step-0 pre-population across all n * m agent-artifact pairs.
        low_evict = run_capacity_and_eviction_planner(
            num_agents=4,
            num_artifacts=3,
            artifact_size_tokens=4096,
            num_steps=10,
            volatility=0.10,
            cold_miss_rate=0.0,
            seed=20260305,
            include_bfs_gate=False,
        )
        pe = low_evict["pointer_eviction"]
        pw = pe["target_workload"]
        self.assertEqual(pe["recommended_pointer_mode"], "lazy_pointer")
        self.assertEqual(pw["lazy_pointer_cold_misses"], 0)
        self.assertGreaterEqual(pw["eager_prepopulated_fetches"], 4 * 3)
        self.assertGreaterEqual(pw["eager_prepopulated_tokens"], 4 * 3 * 4096)
        self.assertGreater(pw["eager_prepopulated_fetches"], pw["lazy_pointer_fetches"])
        self.assertLess(pw["lazy_pointer_tokens"], pw["eager_prepopulated_tokens"])

        # Direct zero-activity pre-population probe kills any mutant skipping step-0 Eager fill.
        engine = SimulationEngine()
        idle_pw = engine.run_pointer_semantics_workload(
            num_agents=4,
            num_artifacts=3,
            artifact_size_tokens=4096,
            num_steps=1,
            volatility=0.0,
            action_probability=0.0,
            cold_miss_rate=0.0,
            pointer_tokens=16,
            seed=20260305,
        )
        self.assertEqual(idle_pw.eager_prepopulated_fetches, 12)
        self.assertEqual(idle_pw.eager_prepopulated_tokens, 12 * 4096)
        self.assertEqual(idle_pw.lazy_pointer_fetches, 0)
        self.assertEqual(idle_pw.lazy_pointer_tokens, 0)

        # Equal-token tie-breaking (V=1.0) prefers simpler default 'lazy' over 'access_count_k8'.
        tied = run_capacity_and_eviction_planner(
            num_agents=4,
            num_artifacts=3,
            artifact_size_tokens=4096,
            num_steps=20,
            volatility=1.0,
            cold_miss_rate=0.0,
            seed=20260305,
            include_bfs_gate=False,
        )
        self.assertEqual(tied["strategy_matrix"]["recommended_strategy"], "lazy")

    def test_pointer_workload_cold_miss_rate_monotonicity_and_validation(self) -> None:
        engine = SimulationEngine()
        pinned = engine.run_pointer_semantics_workload(
            num_agents=3,
            num_artifacts=2,
            artifact_size_tokens=2048,
            num_steps=10,
            volatility=0.0,
            action_probability=1.0,
            cold_miss_rate=0.0,
            pointer_tokens=16,
            seed=20260305,
        )
        half = engine.run_pointer_semantics_workload(
            num_agents=3,
            num_artifacts=2,
            artifact_size_tokens=2048,
            num_steps=10,
            volatility=0.0,
            action_probability=1.0,
            cold_miss_rate=0.5,
            pointer_tokens=16,
            seed=20260305,
        )
        full = engine.run_pointer_semantics_workload(
            num_agents=3,
            num_artifacts=2,
            artifact_size_tokens=2048,
            num_steps=10,
            volatility=0.0,
            action_probability=1.0,
            cold_miss_rate=1.0,
            pointer_tokens=16,
            seed=20260305,
        )
        self.assertEqual(pinned.lazy_pointer_cold_misses, 0)
        self.assertEqual(pinned.lazy_pointer_fetches, 6)
        self.assertGreater(half.lazy_pointer_cold_misses, 0)
        self.assertEqual(half.lazy_pointer_fetches, 6 + half.lazy_pointer_cold_misses)
        self.assertEqual(full.lazy_pointer_cold_misses, 54)
        self.assertEqual(full.lazy_pointer_fetches, 60)
        self.assertLess(pinned.lazy_pointer_tokens, half.lazy_pointer_tokens)
        self.assertLess(half.lazy_pointer_tokens, full.lazy_pointer_tokens)

        with self.assertRaises(ValueError):
            run_capacity_and_eviction_planner(num_agents=0, include_bfs_gate=False)
        with self.assertRaises(ValueError):
            run_capacity_and_eviction_planner(cold_miss_rate=1.5, include_bfs_gate=False)
        with self.assertRaises(TypeError):
            run_capacity_and_eviction_planner(seed=True, include_bfs_gate=False)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            run_capacity_and_eviction_planner(workload_profiles=[], include_bfs_gate=False)


class TestCoreBoundaryRegressions(unittest.TestCase):
    def test_exact_float_cliff_and_savings_lower_bound_precision(self) -> None:
        # Avoid 1.0 - 7/10 = 0.30000000000000004 float subtraction drift.
        self.assertEqual(analytical_volatility_cliff(7, 10), 0.3)
        self.assertEqual(analytical_volatility_cliff(12, 10), -0.2)
        self.assertEqual(uniform_savings_lower_bound(7, 10, 0.3), 0.0)
        self.assertLess(uniform_savings_lower_bound(7, 10, 1.0 - (7 / 10)), 0.0)
        self.assertEqual(uniform_savings_lower_bound(4, 40, 0.05), 0.85)
        self.assertEqual(uniform_savings_lower_bound(1, 3, 2 / 3), 0.0)
        # Integer numerator before division avoids 1.0 - 7/10 drift in savings_lower_bound too.
        self.assertEqual(savings_lower_bound(1, 10, [6], [1]), 0.3)

    def test_artifact_state_snapshot_rejects_duplicate_agent_ids_and_bad_views(self) -> None:
        v1 = AgentCacheView("agent_0", MESIState.S, last_sync_version=1, last_sync_step=1)
        v2 = AgentCacheView("agent_0", MESIState.M, last_sync_version=1, last_sync_step=1)
        with self.assertRaises(ValueError):
            ArtifactStateSnapshot(
                artifact_id="doc",
                artifact_version=1,
                current_step=1,
                agent_views=(v1, v2),
            )

        with self.assertRaises(ValueError):
            AgentCacheView("   ", MESIState.S, last_sync_version=0, last_sync_step=0)
        with self.assertRaises(TypeError):
            AgentCacheView("a0", "S", last_sync_version=0, last_sync_step=0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            AgentCacheView("a0", MESIState.S, last_sync_version=-1, last_sync_step=0)
        with self.assertRaises(TypeError):
            ArtifactStateSnapshot(
                artifact_id="doc",
                artifact_version=True,  # type: ignore[arg-type]
                current_step=0,
                agent_views=(),
            )

        # verify_coordinator also rejects duplicate runtime objects for the same agent_id.
        reg = ArtifactRegistry()
        coord = CoordinatorService(registry=reg, strategy=LazyStrategy())
        coord.register_artifact(artifact_id="doc", content="init", size_tokens=100)
        rt = AgentRuntime("agent_0", coord)
        checker = InvariantChecker(k_ver=3, k_steps=3)
        with self.assertRaises(ValueError):
            checker.verify_coordinator(coord, runtimes=[rt, rt], artifact_id="doc")

    def test_advance_time_and_upgrade_reject_float_inf_overflow_atomically(self) -> None:
        reg = ArtifactRegistry()
        coord = CoordinatorService(
            registry=reg,
            strategy=LazyStrategy(),
            lease_timeout_seconds=1e308,
        )
        coord.register_artifact(artifact_id="doc", content="init", size_tokens=100)
        rt = AgentRuntime("agent_0", coord)
        rt.read("doc")

        coord.advance_time(1e308)
        self.assertEqual(coord.now(), 1e308)

        # Adding another 1e308 overflows float -> must raise ValueError without mutating clock.
        with self.assertRaises(ValueError):
            coord.advance_time(1e308)
        self.assertEqual(coord.now(), 1e308)

        # Upgrading when now + lease_timeout_seconds overflows float must fail cleanly.
        with self.assertRaises(ValueError):
            rt.upgrade("doc")
        self.assertIsNone(coord.get_active_lease("doc"))
        self.assertEqual(coord.get_state("agent_0", "doc"), MESIState.S)

    def test_register_agent_endpoint_validation_and_active_lease_expiry_guard(self) -> None:
        reg = ArtifactRegistry()
        coord = CoordinatorService(registry=reg, strategy=LazyStrategy())
        coord.register_artifact(artifact_id="doc", content="init", size_tokens=100)

        for invalid_ep in ("not_an_endpoint", 123, object()):
            with self.assertRaises(TypeError):
                coord.register_agent("bad_agent", endpoint=invalid_ep)  # type: ignore[arg-type]
        self.assertEqual(coord.agent_ids(), ())

        # Partial mock missing apply_commit_sync is rejected cleanly.
        class _PartialEndpoint:
            agent_id = "partial"
            calls: list[str] = []

            def apply_invalidation(self, signal):
                self.calls.append(f"inv:{signal.artifact_id}")

            def apply_broadcast_sync(self, **kw):
                self.calls.append(f"bcast:{kw.get('artifact_id')}")

            def apply_fetch_sync(self, **kw):
                self.calls.append(f"fetch:{kw.get('artifact_id')}")

            def apply_upgrade_sync(self, **kw):
                self.calls.append(f"upgrade:{kw.get('artifact_id')}")

            def apply_write_sync(self, **kw):
                self.calls.append(f"write:{kw.get('artifact_id')}")

        with self.assertRaises(TypeError):
            coord.register_agent("partial", endpoint=_PartialEndpoint())  # type: ignore[arg-type]

        # Mismatched endpoint.agent_id is rejected with ValueError.
        a0 = AgentRuntime("agent_0", coord)
        with self.assertRaises(ValueError):
            coord.register_agent("different_id", endpoint=a0)
        self.assertEqual(coord.agent_ids(), ("agent_0",))

        # Invalid clock_fn and event_sink rejected with TypeError.
        with self.assertRaises(TypeError):
            CoordinatorService(clock_fn="not_callable")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            CoordinatorService(event_sink=object())  # type: ignore[arg-type]

        # expire_agent_entry cannot silently drop an active writer lease holder.
        a0.read("doc")
        a0.upgrade("doc")
        with self.assertRaises(ProtocolViolationError):
            coord.expire_agent_entry("agent_0", "doc")
        self.assertIsNotNone(coord.get_active_lease("doc"))

    def test_superseding_invalidate_syncs_version_floor_read_atomicity_and_immutable_defaults(self) -> None:
        # 1. Superseding INVALIDATE on an active Eager writer lease preserves version floor
        #    so subsequent peer fetches sync at artifactVersion with 0 VersionLag violations.
        reg = ArtifactRegistry()
        coord = CoordinatorService(registry=reg, strategy=EagerStrategy())
        coord.register_artifact(artifact_id="doc", content="v0", size_tokens=1024)
        a0 = AgentRuntime("a0", coord)
        a1 = AgentRuntime("a1", coord)
        checker = InvariantChecker(k_ver=3, k_steps=3)

        a0.read("doc")
        grant = a0.upgrade("doc")
        for idx in range(1, 5):
            a0.write("doc", f"draft_{idx}")
        self.assertEqual(reg.get_version("doc"), 4)

        coord.handle_invalidation_replay(
            ProtocolMessage(
                type="INVALIDATE",
                timestamp=coord.now(),
                agent_id="a1",
                artifact_id="doc",
                version=4,
                fencing_token=grant.fencing_token + 1,
                payload={"target_agent_id": "a0", "reason": "superseding_epoch"},
            )
        )
        self.assertIsNone(coord.get_active_lease("doc"))
        self.assertEqual(reg.get_metadata("doc").version, 4)
        a1_read = a1.read("doc")
        self.assertEqual(a1_read.version, 4)
        self.assertEqual(
            checker.verify_coordinator(coord, runtimes=[a0, a1], read_agent_id="a1", artifact_id="doc"),
            [],
        )

        # 2. AgentRuntime.read on an unregistered artifact leaves cache_misses unchanged.
        misses_before = a1.cache_misses
        with self.assertRaises(KeyError):
            a1.read("does_not_exist")
        self.assertEqual(a1.cache_misses, misses_before)

        # 3. broadcast_step rejects execution while an active writer lease exists.
        a1.upgrade("doc")
        with self.assertRaises(ProtocolViolationError):
            coord.broadcast_step()

        # 4. Tiny valid lease_timeout_seconds (1e-17) scales safely in UC2, while sub-ULP
        #    timeout relative to a large simulated clock is rejected in CoordinatorService.upgrade.
        tiny_uc2 = run_incident_failover_guard(lease_timeout_seconds=1e-17)
        self.assertTrue(tiny_uc2["audit"]["all_safety_checks_passed"])

        sub_ulp_coord = CoordinatorService(
            registry=ArtifactRegistry(),
            strategy=LazyStrategy(),
            lease_timeout_seconds=1e-17,
        )
        sub_ulp_coord.register_artifact(artifact_id="d", content="x", size_tokens=16)
        u0 = AgentRuntime("u0", sub_ulp_coord)
        u0.read("d")
        sub_ulp_coord.advance_time(1.0)
        with self.assertRaises(ValueError):
            u0.upgrade("d")

        # 5. Exported DEFAULT_* constants are deeply immutable MappingProxyTypes.
        with self.assertRaises(TypeError):
            DEFAULT_CODE_REVIEW_ARTIFACTS[0]["size_tokens"] = 1  # type: ignore[index]
        with self.assertRaises(TypeError):
            DEFAULT_INCIDENT_ARTIFACTS["runbook_state.yaml"]["size_tokens"] = 1  # type: ignore[index]
        with self.assertRaises(TypeError):
            DEFAULT_WORKLOAD_PROFILES[0]["num_agents"] = 99  # type: ignore[index]


class TestUseCasesCLIAndBenchmarks(unittest.TestCase):
    def test_use_cases_cli_determinism_and_cp437_ascii_output(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        outputs: list[str] = []
        for hash_seed in ("7", "424242"):
            env = dict(os.environ)
            env["PYTHONHASHSEED"] = hash_seed
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            env["PYTHONUTF8"] = "0"
            env["PYTHONIOENCODING"] = "cp437"
            proc = subprocess.run(
                [sys.executable, "-m", "use_cases", "--json"],
                cwd=str(repo_root),
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            outputs.append(proc.stdout)
        self.assertEqual(outputs[0], outputs[1])
        parsed = json.loads(outputs[0])
        self.assertIn("use_cases", parsed)
        self.assertEqual(
            [entry["slug"] for entry in parsed["use_cases"]],
            [
                "code_review_pipeline",
                "incident_failover_guard",
                "capacity_and_eviction_planner",
            ],
        )

        # Human-readable CLI output must succeed under cp437 without encoding errors.
        env_ascii = dict(os.environ)
        env_ascii["PYTHONDONTWRITEBYTECODE"] = "1"
        env_ascii["PYTHONUTF8"] = "0"
        env_ascii["PYTHONIOENCODING"] = "cp437"
        human = subprocess.run(
            [sys.executable, "-m", "use_cases"],
            cwd=str(repo_root),
            env=env_ascii,
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("Use Case 1", human.stdout)
        self.assertIn("Use Case 2", human.stdout)
        self.assertIn("Use Case 3", human.stdout)

        # Direct in-process sub-case selection works too.
        buf = io.StringIO()
        with patch("sys.stdout", buf):
            code = use_cases_main(["--case", "incident-failover", "--json"])
        self.assertEqual(code, 0)
        single = json.loads(buf.getvalue())
        self.assertEqual(
            [entry["slug"] for entry in single["use_cases"]],
            ["incident_failover_guard"],
        )

    def test_benchmark_harness_schema_runs_1_and_active_tracemalloc_safety(self) -> None:
        buf = io.StringIO()
        with patch("sys.stdout", buf):
            code = bench_main(["--runs", "1", "--warmup", "0", "--json"])
        self.assertEqual(code, 0)
        report = json.loads(buf.getvalue())
        self.assertEqual(report["config"]["runs"], 1)
        self.assertEqual(report["config"]["warmup"], 0)
        self.assertEqual(len(report["benchmarks"]), 4)
        for row in report["benchmarks"]:
            self.assertEqual(row["runs"], 1)
            self.assertGreater(row["mean_ms"], 0.0)
            self.assertGreaterEqual(row["p95_ms"], row["p50_ms"])
            self.assertGreater(row["ops_per_sec"], 0.0)
            self.assertGreaterEqual(row["peak_memory_kb"], 0.0)
            self.assertIn("ops_unit", row)
            self.assertIn("domain_metrics", row)

        by_name = {row["benchmark"]: row for row in report["benchmarks"]}
        dm_uc1 = by_name["code_review_pipeline"]["domain_metrics"]
        self.assertEqual(dm_uc1["lazy_sync_tokens"], 186_584)
        self.assertEqual(dm_uc1["eager_sync_tokens"], 241_916)
        self.assertEqual(dm_uc1["broadcast_tokens"], 1_751_040)
        self.assertTrue(dm_uc1["eager_mid_lease_swmr_enforced"])
        self.assertEqual(dm_uc1["invariant_violations"], 0)

        dm_uc2 = by_name["incident_failover_guard"]["domain_metrics"]
        self.assertEqual(dm_uc2["lease_expiry_count"], 1)
        self.assertEqual(dm_uc2["stale_commit_rejections"], 3)
        self.assertTrue(dm_uc2["canonical_v2_preserved"])
        self.assertEqual(dm_uc2["invariant_violations"], 0)

        scales = by_name["mesi_agent_scaling_sweep"]["scales"]
        self.assertEqual([s["num_agents"] for s in scales], [2, 4, 8, 16])
        for sc in scales:
            self.assertGreater(sc["token_savings_ratio"], 0.80)
            self.assertEqual(sc["invariant_violations"], 0)

        dm_uc3 = by_name["capacity_and_eviction_planner"]["domain_metrics"]
        self.assertEqual(dm_uc3["recommended_strategy"], "lazy")
        self.assertEqual(dm_uc3["bfs_broken_counterexample_len"], 3)
        self.assertGreater(dm_uc3["bfs_lazy_states"], 100)

        # Also verify run_benchmarks succeeds cleanly when tracemalloc is already tracing.
        was_tracing = tracemalloc.is_tracing()
        if not was_tracing:
            tracemalloc.start()
        try:
            traced_report = run_benchmarks(runs=1, warmup=0)
            self.assertEqual(len(traced_report["benchmarks"]), 4)
            self.assertTrue(tracemalloc.is_tracing())
        finally:
            if not was_tracing:
                tracemalloc.stop()

        with self.assertRaises(ValueError):
            run_benchmarks(runs=0)
        with self.assertRaises(ValueError):
            run_benchmarks(warmup=-1)


if __name__ == "__main__":
    unittest.main()
