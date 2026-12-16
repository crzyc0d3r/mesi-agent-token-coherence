"""Unit tests for MESI protocol lifecycles, lease recovery, fencing, contention, and replay."""

from __future__ import annotations

import unittest

from mesi_token_coherence.clock import VectorClock
from mesi_token_coherence.coordinator import ArtifactRegistry, CoordinatorService
from mesi_token_coherence.runtime import AgentRuntime, InMemoryEventBus
from mesi_token_coherence.states import MESIState
from mesi_token_coherence.strategies import (
    AccessCountStrategy,
    BroadcastBaseline,
    EagerStrategy,
    LazyStrategy,
    LeaseStrategy,
)
from mesi_token_coherence.types import (
    ConflictError,
    ProtocolMessage,
    ProtocolViolationError,
    StaleLeaseFencingError,
    compute_sha256,
)
from mesi_token_coherence.verifier import InvariantChecker


class TestProtocolLifecyclesAndEdgeCases(unittest.TestCase):
    def _setup_cluster(
        self,
        strategy=None,
        num_agents: int = 3,
        size_tokens: int = 4096,
        lease_timeout_seconds: float = 30.0,
    ):
        reg = ArtifactRegistry()
        bus = InMemoryEventBus()
        coord = CoordinatorService(
            registry=reg,
            strategy=strategy or LazyStrategy(invalidation_token_cost=12),
            lease_timeout_seconds=lease_timeout_seconds,
            event_sink=bus,
        )
        coord.register_artifact(
            artifact_id="spec_doc",
            content="v0_content",
            size_tokens=size_tokens,
            author_id="init",
            initial_version=0,
        )
        agents = [AgentRuntime(f"agent_{i}", coord, bus) for i in range(num_agents)]
        return reg, bus, coord, agents

    def test_lazy_write_collapse_defers_invalidation_until_commit(self) -> None:
        reg, _, coord, agents = self._setup_cluster(
            strategy=LazyStrategy(invalidation_token_cost=12),
            num_agents=3,
        )
        a0, a1, a2 = agents

        # Initial cold reads populate S across a0 and a1; a2 stays cold I.
        r0 = a0.read("spec_doc")
        r1 = a1.read("spec_doc")
        self.assertFalse(r0.cache_hit)
        self.assertFalse(r1.cache_hit)
        self.assertEqual(coord.fetch_tokens, 2 * 4096)
        self.assertEqual(a2.get_state("spec_doc"), MESIState.I)

        # Upgrade under Lazy grants E to a0 WITHOUT invalidating a1 yet.
        grant = a0.upgrade("spec_doc")
        self.assertEqual(a0.get_state("spec_doc"), MESIState.E)
        self.assertEqual(a1.get_state("spec_doc"), MESIState.S)
        self.assertEqual(coord.invalidation_tokens, 0)

        # Three consecutive writes collapse in M with 0 invalidations and no canonical version bump yet.
        a0.write("spec_doc", "draft_1")
        a0.write("spec_doc", "draft_2")
        a0.write("spec_doc", "final_v1")
        self.assertEqual(a0.get_state("spec_doc"), MESIState.M)
        self.assertEqual(reg.get_version("spec_doc"), 0)
        self.assertEqual(reg.get_content("spec_doc"), "v0_content")

        # Peer a1 reading before Commit hits its committed S copy at 0 sync tokens.
        hit_during_lease = a1.read("spec_doc")
        self.assertTrue(hit_during_lease.cache_hit)
        self.assertEqual(hit_during_lease.sync_tokens, 0)
        self.assertEqual(hit_during_lease.content, "v0_content")

        # Commit increments canonical version 0 -> 1, persists SHA-256, and invalidates ONLY active S peer a1.
        receipt = a0.commit("spec_doc")
        self.assertEqual(receipt.fencing_token, grant.fencing_token)
        self.assertEqual(receipt.committed_version, 1)
        self.assertEqual(reg.get_version("spec_doc"), 1)
        self.assertEqual(reg.get_content("spec_doc"), "final_v1")
        self.assertEqual(reg.get_metadata("spec_doc").checksum, compute_sha256("final_v1"))
        self.assertEqual(a0.get_state("spec_doc"), MESIState.S)
        self.assertEqual(a1.get_state("spec_doc"), MESIState.I)
        self.assertEqual(a2.get_state("spec_doc"), MESIState.I)
        self.assertEqual(coord.invalidation_count, 1)
        self.assertEqual(coord.invalidation_tokens, 12)

    def test_eager_upgrade_invalidates_immediately_and_increments_on_write(self) -> None:
        reg, _, coord, agents = self._setup_cluster(
            strategy=EagerStrategy(invalidation_token_cost=12),
            num_agents=3,
        )
        a0, a1, a2 = agents
        a0.read("spec_doc")
        a1.read("spec_doc")
        a2.read("spec_doc")

        grant = a0.upgrade("spec_doc")
        self.assertEqual(grant.invalidated_peers, ("agent_1", "agent_2"))
        self.assertEqual(coord.invalidation_tokens, 24)
        self.assertEqual(a1.get_state("spec_doc"), MESIState.I)
        self.assertEqual(a2.get_state("spec_doc"), MESIState.I)

        v1 = a0.write("spec_doc", "eager_edit_1")
        v2 = a0.write("spec_doc", "eager_edit_2")
        self.assertEqual((v1, v2), (1, 2))
        self.assertEqual(reg.get_version("spec_doc"), 2)

        receipt = a0.commit("spec_doc")
        self.assertEqual(receipt.committed_version, 2)
        self.assertEqual(reg.get_content("spec_doc"), "eager_edit_2")
        self.assertEqual(a0.get_state("spec_doc"), MESIState.S)

    def test_orphaned_m_state_lease_ttl_recovery_and_late_commit_fencing(self) -> None:
        # Test under EagerStrategy so Write increments version before crash, proving MonotonicVersion holds!
        reg, _, coord, agents = self._setup_cluster(
            strategy=EagerStrategy(invalidation_token_cost=12),
            num_agents=2,
            lease_timeout_seconds=30.0,
        )
        a0, a1 = agents
        a0.read("spec_doc")
        a1.read("spec_doc")

        stale_grant = a0.upgrade("spec_doc")
        a0.write("spec_doc", "uncommitted_crash_payload")
        self.assertEqual(a0.get_state("spec_doc"), MESIState.M)
        version_before_expiry = reg.get_version("spec_doc")
        self.assertEqual(version_before_expiry, 1)

        # Advance time past 30s lease TTL tau -> simulated crash recovery.
        expired = coord.advance_time(30.5)
        self.assertEqual(expired, ["spec_doc"])
        self.assertEqual(coord.lease_expiry_count, 1)
        self.assertIsNone(coord.get_active_lease("spec_doc"))
        self.assertEqual(a0.get_state("spec_doc"), MESIState.I)
        self.assertEqual(a1.get_state("spec_doc"), MESIState.I)

        # Canonical content reverted to last committed payload, while artifactVersion NEVER decreased.
        self.assertEqual(reg.get_content("spec_doc"), "v0_content")
        self.assertGreaterEqual(reg.get_version("spec_doc"), version_before_expiry)

        # Late COMMIT from crashed agent a0 using expired fencing_token is rejected.
        with self.assertRaises(StaleLeaseFencingError) as ctx:
            coord.commit(
                agent_id="agent_0",
                artifact_id="spec_doc",
                fencing_token=stale_grant.fencing_token,
                content_override="zombie_overwrite",
            )
        self.assertEqual(ctx.exception.code, "STALE_LEASE_FENCING")
        self.assertEqual(coord.stale_commit_rejections, 1)
        self.assertEqual(reg.get_content("spec_doc"), "v0_content")

        # Surviving peer a1 can acquire lock without deadlock, commit new content, and reject zombie token again.
        a1.fetch("spec_doc")
        fresh_grant = a1.upgrade("spec_doc")
        self.assertGreater(fresh_grant.fencing_token, stale_grant.fencing_token)
        a1.write("spec_doc", "recovered_v2")

        with self.assertRaises(StaleLeaseFencingError):
            coord.commit(
                agent_id="agent_0",
                artifact_id="spec_doc",
                fencing_token=stale_grant.fencing_token,
                content_override="zombie_during_active_lease",
            )
        receipt = a1.commit("spec_doc")
        self.assertEqual(reg.get_content("spec_doc"), "recovered_v2")
        self.assertGreater(receipt.committed_version, version_before_expiry)

    def test_concurrent_upgrade_conflict_and_fifo_serialization(self) -> None:
        _, _, coord, agents = self._setup_cluster(
            strategy=LazyStrategy(invalidation_token_cost=12),
            num_agents=2,
        )
        a0, a1 = agents
        a0.read("spec_doc")
        a1.read("spec_doc")

        # Simultaneous UPGRADE_REQUEST envelopes processed in strict FIFO arrival order.
        fifo_results = coord.process_fifo_requests(
            [
                ProtocolMessage(
                    type="UPGRADE_REQUEST",
                    timestamp=1.0,
                    agent_id="agent_0",
                    artifact_id="spec_doc",
                    version=0,
                ),
                ProtocolMessage(
                    type="UPGRADE_REQUEST",
                    timestamp=1.0,
                    agent_id="agent_1",
                    artifact_id="spec_doc",
                    version=0,
                ),
            ]
        )
        self.assertEqual(fifo_results[0]["status"], "ok")
        self.assertEqual(fifo_results[0]["type"], "UPGRADE_GRANT")
        self.assertEqual(fifo_results[1]["status"], "error")
        self.assertEqual(fifo_results[1]["code"], "UPGRADE_CONFLICT")
        self.assertEqual(coord.get_state("agent_1", "spec_doc"), MESIState.I)
        self.assertEqual(a1.get_state("spec_doc"), MESIState.I)

        # Winner a0's local runtime cache and fencing token are automatically synchronized.
        self.assertEqual(a0.get_state("spec_doc"), MESIState.E)
        self.assertEqual(
            a0.get_cache_entry("spec_doc").active_fencing_token,
            fifo_results[0]["fencing_token"],
        )
        a0.write("spec_doc", "winner_payload")
        a0.commit("spec_doc")

        # Contending requester a1 cannot Upgrade while still in I; must Fetch first.
        with self.assertRaises(ProtocolViolationError):
            a1.upgrade("spec_doc")

        fetched = a1.fetch("spec_doc")
        self.assertEqual(fetched.content, "winner_payload")
        self.assertEqual(a1.get_state("spec_doc"), MESIState.S)
        retry_grant = a1.upgrade("spec_doc")
        self.assertEqual(a1.get_state("spec_doc"), MESIState.E)
        self.assertGreater(retry_grant.fencing_token, fifo_results[0]["fencing_token"])

    def test_idempotent_duplicate_invalidate_and_commit_replay(self) -> None:
        reg, bus, coord, agents = self._setup_cluster(
            strategy=LazyStrategy(invalidation_token_cost=12),
            num_agents=2,
        )
        a0, a1 = agents
        a0.read("spec_doc")
        a1.read("spec_doc")

        grant = a0.upgrade("spec_doc")
        a0.write("spec_doc", "committed_once")
        receipt = a0.commit("spec_doc")
        inv_tokens_after_commit = coord.invalidation_tokens
        self.assertEqual(reg.get_version("spec_doc"), 1)
        self.assertEqual(a1.get_state("spec_doc"), MESIState.I)

        # Replay duplicate INVALIDATE multiple times: stays I, no extra token charge, no corruption.
        dup_inv = ProtocolMessage(
            type="INVALIDATE",
            timestamp=2.0,
            agent_id="agent_0",
            artifact_id="spec_doc",
            version=1,
            fencing_token=grant.fencing_token,
            vector_clock=a0.vector_clock,
            payload={"target_agent_id": "agent_1", "reason": "duplicate_replay"},
        )
        bus.replay_message(dup_inv, coordinator=coord)
        bus.replay_message(dup_inv, coordinator=coord)
        self.assertEqual(a1.get_state("spec_doc"), MESIState.I)
        self.assertEqual(coord.invalidation_tokens, inv_tokens_after_commit)

        # Peer a1 fetches v1; now replay duplicate COMMIT carrying the already-committed fencing token.
        a1.read("spec_doc")
        self.assertEqual(a1.get_state("spec_doc"), MESIState.S)

        dup_commit = ProtocolMessage(
            type="COMMIT",
            timestamp=3.0,
            agent_id="agent_0",
            artifact_id="spec_doc",
            version=1,
            fencing_token=grant.fencing_token,
            vector_clock=a0.vector_clock,
            payload={"content": "committed_once"},
        )
        replay_ack = bus.replay_message(dup_commit, coordinator=coord)
        self.assertIsNotNone(replay_ack)
        assert replay_ack is not None
        self.assertEqual(replay_ack["committed_version"], receipt.committed_version)
        self.assertEqual(reg.get_version("spec_doc"), 1)
        self.assertEqual(a1.get_state("spec_doc"), MESIState.S)
        self.assertEqual(coord.invalidation_tokens, inv_tokens_after_commit)

    def test_lease_strategy_and_access_count_strategy_expirations(self) -> None:
        # LeaseStrategy with ttl_steps=3
        _, _, lease_coord, lease_agents = self._setup_cluster(
            strategy=LeaseStrategy(ttl_steps=3, ttl_seconds=10.0),
            num_agents=1,
        )
        la0 = lease_agents[0]
        la0.read("spec_doc")  # Miss -> Fetch at step 0
        self.assertEqual(la0.get_state("spec_doc"), MESIState.S)
        lease_coord.advance_step(2)
        hit = la0.read("spec_doc")
        self.assertTrue(hit.cache_hit)
        lease_coord.advance_step(1)  # Elapsed 3 steps >= ttl_steps=3
        self.assertEqual(la0.get_state("spec_doc"), MESIState.I)

        # Time-based expiration on LeaseStrategy
        la0.read("spec_doc")
        self.assertEqual(la0.get_state("spec_doc"), MESIState.S)
        lease_coord.advance_time(10.0)
        self.assertEqual(la0.get_state("spec_doc"), MESIState.I)

        # AccessCountStrategy with max_reads=2
        _, _, acc_coord, acc_agents = self._setup_cluster(
            strategy=AccessCountStrategy(max_reads=2),
            num_agents=1,
        )
        aa0 = acc_agents[0]
        miss = aa0.read("spec_doc")
        self.assertFalse(miss.cache_hit)
        self.assertEqual(aa0.get_state("spec_doc"), MESIState.S)

        hit1 = aa0.read("spec_doc")
        self.assertTrue(hit1.cache_hit)
        self.assertEqual(aa0.get_state("spec_doc"), MESIState.S)

        hit2 = aa0.read("spec_doc")
        self.assertTrue(hit2.cache_hit)
        self.assertEqual(aa0.get_state("spec_doc"), MESIState.I)
        self.assertEqual(acc_coord.get_state("agent_0", "spec_doc"), MESIState.I)

        refetch = aa0.read("spec_doc")
        self.assertFalse(refetch.cache_hit)
        self.assertEqual(refetch.sync_tokens, 4096)

    def test_zero_and_single_agent_clusters_and_hook_callbacks(self) -> None:
        # Zero agents (n=0)
        _, _, zero_coord, zero_agents = self._setup_cluster(
            strategy=BroadcastBaseline(),
            num_agents=0,
        )
        self.assertEqual(len(zero_agents), 0)
        self.assertEqual(zero_coord.broadcast_step(), 0)
        self.assertEqual(zero_coord.advance_step(5), [])

        # Single agent (n=1) with step_hook callback
        reg = ArtifactRegistry()
        coord = CoordinatorService(registry=reg, strategy=LazyStrategy())
        coord.register_artifact(artifact_id="solo", content="init", size_tokens=1024)
        events: list[tuple[str, str]] = []
        solo = AgentRuntime(
            "solo_agent",
            coord,
            step_hook=lambda aid, action, info: events.append((aid, action)),
        )
        solo.read("solo")
        solo.upgrade("solo")
        solo.write("solo", "updated")
        solo.commit("solo")
        solo.read("solo")
        self.assertEqual(coord.fetch_tokens, 1024)
        self.assertEqual(coord.invalidation_tokens, 0)
        self.assertEqual(
            [act for _, act in events],
            ["fetch", "read_miss", "upgrade", "write", "commit", "read_hit"],
        )

        # Defensive copy check on get_cache_entry and get_directory_entry
        leaked_entry = solo.get_cache_entry("solo")
        leaked_entry.state = MESIState.I
        leaked_entry.content = "corrupted"
        self.assertEqual(solo.get_state("solo"), MESIState.S)
        self.assertEqual(solo.get_cache_entry("solo").content, "updated")

        # Vector clock causal progression across agents
        self.assertGreaterEqual(solo.vector_clock["solo_agent"], 3)
        self.assertTrue(VectorClock().happens_before(solo.vector_clock))

    def test_strategy_validation_boundaries(self) -> None:
        with self.assertRaises(ValueError):
            LeaseStrategy(ttl_steps=None, ttl_seconds=None)
        with self.assertRaises(ValueError):
            LeaseStrategy(ttl_steps=0)
        with self.assertRaises(ValueError):
            LeaseStrategy(ttl_steps=5, ttl_seconds=-1.0)
        with self.assertRaises(ValueError):
            AccessCountStrategy(max_reads=0)
        with self.assertRaises(TypeError):
            AccessCountStrategy(max_reads=True)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            CoordinatorService(registry="invalid_registry")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            CoordinatorService(strategy="invalid_strategy")  # type: ignore[arg-type]

    def test_fifo_end_to_end_lifecycle_syncs_runtime_and_validates_write_stage(self) -> None:
        reg, _, coord, agents = self._setup_cluster(
            strategy=LazyStrategy(invalidation_token_cost=12),
            num_agents=2,
        )
        a0, a1 = agents

        # FIFO READ_REQUEST populates a0's local runtime cache in S so a0.read() hits at 0 extra tokens.
        r_fetch = coord.process_fifo_requests(
            [
                ProtocolMessage(
                    type="READ_REQUEST",
                    timestamp=1.0,
                    agent_id="agent_0",
                    artifact_id="spec_doc",
                    version=0,
                )
            ]
        )
        self.assertEqual(r_fetch[0]["status"], "ok")
        self.assertEqual(a0.get_state("spec_doc"), MESIState.S)
        hit0 = a0.read("spec_doc")
        self.assertTrue(hit0.cache_hit)
        self.assertEqual(coord.fetch_tokens, 4096)

        # FIFO UPGRADE_REQUEST grants fencing token and syncs a0's local cache to E.
        r_up = coord.process_fifo_requests(
            [
                ProtocolMessage(
                    type="UPGRADE_REQUEST",
                    timestamp=2.0,
                    agent_id="agent_0",
                    artifact_id="spec_doc",
                    version=0,
                )
            ]
        )
        ftok = r_up[0]["fencing_token"]
        self.assertEqual(a0.get_state("spec_doc"), MESIState.E)

        # Malformed WRITE_STAGE with non-string content is rejected without str(...) coercion.
        with self.assertRaises(TypeError):
            coord.process_fifo_requests(
                [
                    ProtocolMessage(
                        type="WRITE_STAGE",
                        timestamp=2.5,
                        agent_id="agent_0",
                        artifact_id="spec_doc",
                        version=0,
                        fencing_token=ftok,
                        payload={"content": None},
                    )
                ]
            )

        # Valid FIFO WRITE_STAGE with causal VectorClock followed by FIFO COMMIT with empty default clock
        # preserves the staged VectorClock and updates a0's local S cache with committed content & version.
        r_wc = coord.process_fifo_requests(
            [
                ProtocolMessage(
                    type="WRITE_STAGE",
                    timestamp=3.0,
                    agent_id="agent_0",
                    artifact_id="spec_doc",
                    version=0,
                    fencing_token=ftok,
                    vector_clock=VectorClock({"agent_0": 7}),
                    payload={"content": "fifo_committed_v1", "size_tokens": 5000},
                ),
                ProtocolMessage(
                    type="COMMIT",
                    timestamp=4.0,
                    agent_id="agent_0",
                    artifact_id="spec_doc",
                    version=0,
                    fencing_token=ftok,
                ),
            ]
        )
        self.assertEqual(r_wc[0]["status"], "ok")
        self.assertEqual(r_wc[1]["status"], "ok")
        self.assertEqual(reg.get_content("spec_doc"), "fifo_committed_v1")
        self.assertGreaterEqual(reg.get_vector_clock("spec_doc")["agent_0"], 7)

        post_commit_read = a0.read("spec_doc")
        self.assertTrue(post_commit_read.cache_hit)
        self.assertEqual(post_commit_read.version, 1)
        self.assertEqual(post_commit_read.content, "fifo_committed_v1")
        self.assertEqual(a1.get_state("spec_doc"), MESIState.I)

    def test_atomic_commit_validation_and_consecutive_write_size_consistency(self) -> None:
        reg, _, coord, agents = self._setup_cluster(
            strategy=LazyStrategy(invalidation_token_cost=12),
            num_agents=2,
            size_tokens=1000,
        )
        a0, a1 = agents
        a0.read("spec_doc")
        a1.read("spec_doc")
        grant = a0.upgrade("spec_doc")
        a0.write("spec_doc", "draft_v1", size_tokens=2500)
        a0.write("spec_doc", "refined_v1")  # Omitted size_tokens preserves staged 2500

        # Rejected commit overrides must NOT advance artifactVersion or violate VersionLag.
        for bad_kwargs, expected_exc in (
            ({"size_tokens_override": -5}, ValueError),
            ({"size_tokens_override": True}, TypeError),
            ({"content_override": 42}, TypeError),
            ({"vector_clock": "bad_clock"}, TypeError),
        ):
            with self.assertRaises(expected_exc):
                coord.commit(
                    agent_id="agent_0",
                    artifact_id="spec_doc",
                    fencing_token=grant.fencing_token,
                    **bad_kwargs,  # type: ignore[arg-type]
                )

        self.assertEqual(reg.get_version("spec_doc"), 0)
        self.assertEqual(reg.get_metadata("spec_doc").version, 0)
        checker = InvariantChecker(k_ver=3, k_steps=3)
        self.assertEqual(
            checker.verify_coordinator(coord, runtimes=[a0, a1], artifact_id="spec_doc"),
            [],
        )

        # Valid commit persists size_tokens=2500 across runtime, directory, and registry.
        a0.commit("spec_doc")
        self.assertEqual(a0.get_cache_entry("spec_doc").size_tokens, 2500)
        self.assertEqual(coord.get_directory_entry("agent_0", "spec_doc").size_tokens, 2500)
        self.assertEqual(reg.get_metadata("spec_doc").size_tokens, 2500)
        peer_miss = a1.read("spec_doc")
        self.assertEqual(peer_miss.sync_tokens, 2500)

        # Explicit size_tokens=0 is also preserved across follow-up write(..., size_tokens=None).
        a0.upgrade("spec_doc")
        a0.write("spec_doc", "", size_tokens=0)
        a0.write("spec_doc", "")
        self.assertEqual(a0.get_cache_entry("spec_doc").size_tokens, 0)
        a0.commit("spec_doc")
        self.assertEqual(reg.get_metadata("spec_doc").size_tokens, 0)

    def test_duplicate_agent_registration_rejected_and_invalidate_replays_guarded(self) -> None:
        reg, bus, coord, agents = self._setup_cluster(
            strategy=LazyStrategy(invalidation_token_cost=12),
            num_agents=2,
        )
        a0, a1 = agents
        a0.read("spec_doc")
        a1.read("spec_doc")

        # Duplicate AgentRuntime registration on an existing agent_id raises ValueError.
        with self.assertRaises(ValueError):
            AgentRuntime("agent_0", coord, bus)

        # Active writer lease in M is immune to untokened and same-epoch INVALIDATE replays.
        g1 = a0.upgrade("spec_doc")
        a0.write("spec_doc", "v1_payload")
        for tok in (None, g1.fencing_token):
            bus.replay_message(
                ProtocolMessage(
                    type="INVALIDATE",
                    timestamp=5.0,
                    agent_id="agent_0",
                    artifact_id="spec_doc",
                    version=0,
                    fencing_token=tok,
                ),
                coordinator=coord,
            )
            self.assertEqual(coord.get_state("agent_0", "spec_doc"), MESIState.M)
            self.assertEqual(a0.get_state("spec_doc"), MESIState.M)
            self.assertIsNotNone(coord.get_active_lease("spec_doc"))

        a0.commit("spec_doc")  # v=1, token=1

        # Advance to v=2, have peer a1 sync v=2, then replay stale INVALIDATE(version=1, token=1).
        a0.upgrade("spec_doc")
        a0.write("spec_doc", "v2_payload")
        a0.commit("spec_doc")  # v=2, token=2
        a1.read("spec_doc")
        self.assertEqual(a1.get_state("spec_doc"), MESIState.S)
        self.assertEqual(a1.get_cache_entry("spec_doc").last_sync_version, 2)

        bus.replay_message(
            ProtocolMessage(
                type="INVALIDATE",
                timestamp=1.0,
                agent_id="agent_0",
                artifact_id="spec_doc",
                version=1,
                fencing_token=g1.fencing_token,
                payload={"target_agent_id": "agent_1"},
            ),
            coordinator=coord,
        )
        self.assertEqual(a1.get_state("spec_doc"), MESIState.S)
        self.assertEqual(coord.get_state("agent_1", "spec_doc"), MESIState.S)


if __name__ == "__main__":
    unittest.main()
