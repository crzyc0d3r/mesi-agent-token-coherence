"""Unit tests for InvariantChecker and bounded BFS state-space model checking."""

from __future__ import annotations

import unittest

from mesi_token_coherence.coordinator import ArtifactRegistry, CoordinatorService
from mesi_token_coherence.runtime import AgentRuntime
from mesi_token_coherence.states import MESIState
from mesi_token_coherence.strategies import EagerStrategy, LazyStrategy
from mesi_token_coherence.verifier import (
    AgentCacheView,
    ArtifactStateSnapshot,
    BFSStateSpaceExplorer,
    InvariantChecker,
)


class TestInvariantVerifierAndModelChecker(unittest.TestCase):
    def test_bfs_bounded_model_check_lazy_and_eager_pass_with_zero_violations(self) -> None:
        explorer = BFSStateSpaceExplorer(num_agents=3, k_ver=3, k_steps=3)

        lazy_result = explorer.explore("lazy")
        self.assertTrue(lazy_result.passed)
        self.assertEqual(len(lazy_result.violations), 0)
        self.assertEqual(len(lazy_result.counterexample_trace), 0)
        self.assertGreater(lazy_result.explored_states, 100)

        eager_result = explorer.explore("eager")
        self.assertTrue(eager_result.passed)
        self.assertEqual(len(eager_result.violations), 0)
        self.assertEqual(len(eager_result.counterexample_trace), 0)
        self.assertGreater(eager_result.explored_states, 100)

        # Also verify from all-cold (I, I, I) and all-shared (S, S, S) initial states.
        for init in (
            (MESIState.I, MESIState.I, MESIState.I),
            (MESIState.S, MESIState.S, MESIState.S),
        ):
            self.assertTrue(explorer.explore("lazy", initial_states=init).passed)
            self.assertTrue(explorer.explore("eager", initial_states=init).passed)

    def test_broken_upgrade_violates_swmr_in_three_transitions(self) -> None:
        explorer = BFSStateSpaceExplorer(num_agents=3, k_ver=3, k_steps=3)
        broken = explorer.explore("broken_upgrade")
        self.assertFalse(broken.passed)
        self.assertGreaterEqual(len(broken.violations), 1)
        self.assertEqual(broken.violations[0].invariant, "SWMR")
        self.assertEqual(len(broken.counterexample_trace), 3)

    def test_repeated_reads_of_unmodified_artifact_refresh_sync_step(self) -> None:
        reg = ArtifactRegistry()
        coord = CoordinatorService(registry=reg, strategy=LazyStrategy())
        coord.register_artifact(artifact_id="stable_doc", content="immutable", size_tokens=2048)
        reader = AgentRuntime("reader", coord)
        idle_peer = AgentRuntime("idle_peer", coord)

        checker = InvariantChecker(k_ver=3, k_steps=3)
        reader.read("stable_doc")
        idle_peer.read("stable_doc")

        # Advance 40 steps (>> K_steps=3) reading unmodified artifact repeatedly.
        for _ in range(40):
            coord.advance_step(1)
            res = reader.read("stable_doc")
            self.assertTrue(res.cache_hit)
            self.assertEqual(res.last_sync_step, coord.current_step)
            violations = checker.verify_coordinator(
                coord,
                runtimes=[reader, idle_peer],
                read_agent_id="reader",
                artifact_id="stable_doc",
            )
            self.assertEqual(violations, [])

        # Idle peer reading at step 40 refreshes lastSyncStep to 40 without false violation.
        peer_hit = idle_peer.read("stable_doc")
        self.assertTrue(peer_hit.cache_hit)
        self.assertEqual(peer_hit.last_sync_step, 40)
        self.assertEqual(
            checker.verify_coordinator(
                coord,
                runtimes=[reader, idle_peer],
                read_agent_id="idle_peer",
                artifact_id="stable_doc",
            ),
            [],
        )

    def test_hundred_write_lag_detected_immediately_by_version_lag(self) -> None:
        checker = InvariantChecker(k_ver=3, k_steps=3)
        # Step gap is only 1 (<= K_steps=3), but 100 writes elapsed!
        stale_100_writes = ArtifactStateSnapshot(
            artifact_id="hot_doc",
            artifact_version=100,
            current_step=1,
            agent_views=(
                AgentCacheView(
                    agent_id="writer",
                    state=MESIState.S,
                    last_sync_version=100,
                    last_sync_step=1,
                ),
                AgentCacheView(
                    agent_id="stale_reader",
                    state=MESIState.S,
                    last_sync_version=0,
                    last_sync_step=0,
                ),
            ),
        )
        violations = checker.check_snapshot(stale_100_writes, read_agent_id="stale_reader")
        self.assertEqual(len(violations), 1)
        self.assertEqual(violations[0].invariant, "VersionLag")
        self.assertEqual(violations[0].agent_id, "stale_reader")
        assert violations[0].details is not None
        self.assertEqual(violations[0].details["version_lag"], 100)

    def test_step_since_sync_and_monotonic_version_violations_caught(self) -> None:
        checker = InvariantChecker(k_ver=3, k_steps=3)
        # Only 1 write lag (<= K_ver=3), but 9 steps elapsed (> K_steps=3).
        step_lag_snapshot = ArtifactStateSnapshot(
            artifact_id="slow_doc",
            artifact_version=1,
            current_step=9,
            agent_views=(
                AgentCacheView(
                    agent_id="lagging_agent",
                    state=MESIState.S,
                    last_sync_version=0,
                    last_sync_step=0,
                ),
            ),
        )
        violations = checker.check_snapshot(
            step_lag_snapshot,
            previous_version=2,  # Also decreased from 2 -> 1!
            read_agent_id="lagging_agent",
        )
        invariants = {v.invariant for v in violations}
        self.assertEqual(invariants, {"MonotonicVersion", "StepSinceSync"})

    def test_expanded_bfs_horizons_and_live_eager_mid_lease_peer_reads(self) -> None:
        # Explicitly verify max_version > k_ver and max_steps > k_steps in BFS exploration.
        expanded = BFSStateSpaceExplorer(
            num_agents=3,
            k_ver=3,
            k_steps=3,
            max_version=5,
            max_steps=7,
        )
        lazy_exp = expanded.explore("lazy")
        eager_exp = expanded.explore("eager")
        self.assertTrue(lazy_exp.passed)
        self.assertEqual(lazy_exp.violations, ())
        self.assertTrue(eager_exp.passed)
        self.assertEqual(eager_exp.violations, ())

        # Parameter boundary validation on BFSStateSpaceExplorer
        for bad_kwargs, expected_exc in (
            ({"max_version": 0}, ValueError),
            ({"max_version": -1}, ValueError),
            ({"max_steps": -1}, ValueError),
            ({"max_version": True}, TypeError),
            ({"max_steps": False}, TypeError),
            ({"num_agents": True}, TypeError),
        ):
            with self.assertRaises(expected_exc):
                BFSStateSpaceExplorer(**bad_kwargs)  # type: ignore[arg-type]

        with self.assertRaises(TypeError):
            expanded.explore("lazy", initial_states=["S", "I", "I"])  # type: ignore[list-item]

        # Live EagerStrategy mid-lease peer reads keep peer in I without VersionLag or StepSinceSync violations.
        reg = ArtifactRegistry()
        coord = CoordinatorService(registry=reg, strategy=EagerStrategy())
        coord.register_artifact(artifact_id="doc", content="committed_v0", size_tokens=4096)
        a0 = AgentRuntime("agent_0", coord)
        a1 = AgentRuntime("agent_1", coord)
        checker = InvariantChecker(k_ver=3, k_steps=3)

        a0.read("doc")
        a0.upgrade("doc")
        for idx in range(1, 6):
            a0.write("doc", f"uncommitted_eager_edit_{idx}")

        for _ in range(5):
            coord.advance_step(1)
            mid_read = a1.read("doc")
            self.assertFalse(mid_read.cache_hit)
            self.assertEqual(mid_read.state, MESIState.I)
            self.assertEqual(a1.get_state("doc"), MESIState.I)
            self.assertEqual(
                checker.verify_coordinator(
                    coord,
                    runtimes=[a0, a1],
                    read_agent_id="agent_1",
                    artifact_id="doc",
                ),
                [],
            )

        a0.commit("doc")
        post_commit_read = a1.read("doc")
        self.assertEqual(post_commit_read.state, MESIState.S)
        self.assertEqual(post_commit_read.version, 5)
        self.assertEqual(post_commit_read.content, "uncommitted_eager_edit_5")


if __name__ == "__main__":
    unittest.main()
