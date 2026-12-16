"""Unit tests for MESI state tables, vector clocks, counters, and protocol schemas."""

from __future__ import annotations

import unittest

from mesi_token_coherence.clock import (
    FencingTokenGenerator,
    MonotonicVersionCounter,
    VectorClock,
)
from mesi_token_coherence.states import (
    ArtifactCoherenceSystem,
    EAGER_TRANSITION_TABLE,
    LAZY_TRANSITION_TABLE,
    MESIState,
    TransitionEvent,
    ValidityPredicate,
    lookup_transition,
    validity_predicate,
)
from mesi_token_coherence.types import (
    ArtifactMetadata,
    CacheEntry,
    InvalidationSignal,
    ProtocolMessage,
    compute_sha256,
)


class TestMESIStatesAndTables(unittest.TestCase):
    def test_validity_predicate_values_and_type_checking(self) -> None:
        self.assertEqual(validity_predicate(MESIState.M), 1)
        self.assertEqual(validity_predicate(MESIState.E), 1)
        self.assertEqual(validity_predicate(MESIState.S), 1)
        self.assertEqual(validity_predicate(MESIState.I), 0)
        self.assertEqual(ValidityPredicate(MESIState.S), 1)
        with self.assertRaises(TypeError):
            validity_predicate("S")  # type: ignore[arg-type]

    def test_eager_vs_lazy_transition_semantics(self) -> None:
        eager_up = lookup_transition(
            EAGER_TRANSITION_TABLE, MESIState.S, TransitionEvent.UPGRADE
        )
        lazy_up = lookup_transition(
            LAZY_TRANSITION_TABLE, MESIState.S, TransitionEvent.UPGRADE
        )
        self.assertEqual(eager_up.to_state, MESIState.E)
        self.assertEqual(lazy_up.to_state, MESIState.E)
        self.assertTrue(eager_up.emits_invalidation)
        self.assertFalse(lazy_up.emits_invalidation)
        self.assertTrue(eager_up.acquires_authority_lock)
        self.assertTrue(lazy_up.acquires_authority_lock)

        eager_write = lookup_transition(
            EAGER_TRANSITION_TABLE, MESIState.E, TransitionEvent.WRITE
        )
        lazy_write = lookup_transition(
            LAZY_TRANSITION_TABLE, MESIState.E, TransitionEvent.WRITE
        )
        self.assertEqual(eager_write.to_state, MESIState.M)
        self.assertEqual(lazy_write.to_state, MESIState.M)
        self.assertTrue(eager_write.increments_version)
        self.assertFalse(lazy_write.increments_version)

        eager_commit = lookup_transition(
            EAGER_TRANSITION_TABLE, MESIState.M, TransitionEvent.COMMIT
        )
        lazy_commit = lookup_transition(
            LAZY_TRANSITION_TABLE, MESIState.M, TransitionEvent.COMMIT
        )
        self.assertEqual(eager_commit.to_state, MESIState.S)
        self.assertEqual(lazy_commit.to_state, MESIState.S)
        self.assertFalse(eager_commit.increments_version)
        self.assertTrue(lazy_commit.increments_version)
        self.assertTrue(lazy_commit.emits_invalidation)

    def test_transition_tables_are_immutable_and_reject_illegal_pairs(self) -> None:
        with self.assertRaises(TypeError):
            LAZY_TRANSITION_TABLE[(MESIState.I, TransitionEvent.COMMIT)] = None  # type: ignore[index]
        with self.assertRaises(KeyError):
            lookup_transition(LAZY_TRANSITION_TABLE, MESIState.I, TransitionEvent.COMMIT)

    def test_artifact_coherence_system_tuple_and_defensive_snapshot(self) -> None:
        acs = ArtifactCoherenceSystem(
            agents=["a0", "a1"],
            artifacts=["d0"],
            transition_table=LAZY_TRANSITION_TABLE,
        )
        self.assertEqual(acs.agents, ("a0", "a1"))
        self.assertEqual(acs.artifacts, ("d0",))
        self.assertEqual(acs.alpha("a0", "d0"), MESIState.I)
        self.assertEqual(acs.is_valid("a0", "d0"), 0)

        acs.set_alpha("a0", "d0", MESIState.S)
        self.assertEqual(acs.is_valid("a0", "d0"), 1)

        snap = acs.snapshot()
        snap[("a0", "d0")] = MESIState.I
        self.assertEqual(acs.alpha("a0", "d0"), MESIState.S)

        with self.assertRaises(ValueError):
            ArtifactCoherenceSystem(agents=[""], artifacts=["d0"])
        with self.assertRaises(ValueError):
            ArtifactCoherenceSystem(agents=["a0"], artifacts=["   "])


class TestVectorClockAndCounters(unittest.TestCase):
    def test_vector_clock_immutability_and_causal_ordering(self) -> None:
        source = {"a": 1, "b": 0}
        vc1 = VectorClock(source)
        source["a"] = 999
        self.assertEqual(vc1["a"], 1)
        self.assertEqual(vc1["b"], 0)
        self.assertEqual(vc1, VectorClock({"a": 1}))

        exported = vc1.to_dict()
        exported["a"] = 500
        self.assertEqual(vc1["a"], 1)

        vc2 = vc1.increment("b")
        self.assertEqual(vc1["b"], 0)
        self.assertEqual(vc2["b"], 1)
        self.assertTrue(vc1.happens_before(vc2))
        self.assertTrue(vc2.happens_after(vc1))
        self.assertFalse(vc1.concurrent_with(vc2))

        vc_left = VectorClock({"a": 2, "b": 1})
        vc_right = VectorClock({"a": 1, "b": 3})
        self.assertTrue(vc_left.concurrent_with(vc_right))
        self.assertFalse(vc_left.happens_before(vc_right))
        self.assertFalse(vc_right.happens_before(vc_left))

        merged = VectorClock.max_elementwise(vc_left, vc_right)
        self.assertEqual(merged.to_dict(), {"a": 2, "b": 3})
        self.assertTrue(vc_left.happens_before(merged))
        self.assertTrue(vc_right.happens_before(merged))

    def test_vector_clock_json_and_validation(self) -> None:
        vc = VectorClock({"agent_1": 3, "agent_2": 7})
        restored = VectorClock.from_json(vc.to_json())
        self.assertEqual(restored, vc)

        with self.assertRaises(ValueError):
            VectorClock({"": 1})
        with self.assertRaises(ValueError):
            VectorClock({"a": -1})
        with self.assertRaises(TypeError):
            VectorClock({"a": True})  # type: ignore[dict-item]
        with self.assertRaises(TypeError):
            VectorClock.from_dict(None)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            VectorClock.from_json("[1, 2, 3]")

    def test_monotonic_version_counter_rejects_decrease(self) -> None:
        counter = MonotonicVersionCounter(initial=2)
        self.assertEqual(counter.value, 2)
        self.assertEqual(counter.increment(), 3)
        self.assertEqual(counter.advance_to(3), 3)
        self.assertEqual(counter.advance_to(7), 7)
        with self.assertRaises(ValueError):
            counter.advance_to(6)
        with self.assertRaises(ValueError):
            MonotonicVersionCounter(initial=-1)
        with self.assertRaises(TypeError):
            MonotonicVersionCounter(initial=False)  # type: ignore[arg-type]

    def test_fencing_token_generator_strict_monotonicity(self) -> None:
        gen = FencingTokenGenerator()
        self.assertEqual(gen.current, 0)
        t1 = gen.next_token()
        t2 = gen.next_token()
        t3 = gen.next_token()
        self.assertEqual((t1, t2, t3), (1, 2, 3))
        self.assertTrue(FencingTokenGenerator.matches_active(2, 2))
        self.assertFalse(FencingTokenGenerator.matches_active(2, 1))
        self.assertFalse(FencingTokenGenerator.matches_active(None, 1))
        self.assertFalse(FencingTokenGenerator.matches_active(1, True))  # type: ignore[arg-type]


class TestProtocolTypesAndSchemas(unittest.TestCase):
    def test_artifact_metadata_and_message_serialization_isolation(self) -> None:
        meta = ArtifactMetadata.from_content(
            artifact_id="plan.md",
            content="step 1",
            version=4,
            size_tokens=4096,
            last_modified_by="planner",
        )
        self.assertEqual(meta.checksum, compute_sha256("step 1"))
        self.assertEqual(ArtifactMetadata.from_dict(meta.to_dict()), meta)

        nested_payload = {"tags": ["alpha", "beta"], "meta": {"lines": 12}}
        msg = ProtocolMessage(
            type="COMMIT",
            timestamp=12.5,
            agent_id="planner",
            artifact_id="plan.md",
            version=4,
            fencing_token=2,
            vector_clock=VectorClock({"planner": 4}),
            payload=nested_payload,
        )
        nested_payload["tags"].append("mutated")
        nested_payload["meta"]["lines"] = 999

        decoded = ProtocolMessage.from_json(msg.to_json())
        self.assertEqual(decoded.to_dict()["payload"]["tags"], ["alpha", "beta"])
        self.assertEqual(decoded.to_dict()["payload"]["meta"]["lines"], 12)
        self.assertEqual(decoded.fencing_token, 2)
        self.assertEqual(decoded.vector_clock["planner"], 4)

    def test_type_validation_rejects_malformed_inputs(self) -> None:
        with self.assertRaises(ValueError):
            ArtifactMetadata(
                artifact_id="doc",
                version=0,
                checksum="not-a-sha256",
                size_tokens=100,
                last_modified_by="sys",
            )
        with self.assertRaises(ValueError):
            InvalidationSignal(artifact_id="doc", version=1, token_cost=-5)
        with self.assertRaises(ValueError):
            CacheEntry(artifact_id="doc", cached_at_time=float("nan"))
        with self.assertRaises(ValueError):
            ProtocolMessage(
                type="COMMIT",
                timestamp=float("inf"),
                agent_id="a0",
                artifact_id="d0",
                version=0,
            )
        with self.assertRaises(ValueError):
            ProtocolMessage(
                type="UNKNOWN_EVENT",
                timestamp=1.0,
                agent_id="a0",
                artifact_id="d0",
                version=0,
            )
        with self.assertRaises(TypeError):
            ProtocolMessage.from_json(
                '{"type":"COMMIT","timestamp":1.0,"agent_id":"a0","artifact_id":"d0",'
                '"version":1,"fencing_token":1,"vector_clock":null,"payload":{}}'
            )
        with self.assertRaises(TypeError):
            ProtocolMessage(
                type="COMMIT",
                timestamp=1.0,
                agent_id="a0",
                artifact_id="d0",
                version=1,
                fencing_token=1,
                payload={"tags": {"unfrozen_set"}},
            )
        with self.assertRaises(ValueError):
            ProtocolMessage(
                type="COMMIT",
                timestamp=1.0,
                agent_id="a0",
                artifact_id="d0",
                version=1,
                fencing_token=1,
                payload={"metric": float("nan")},
            )


if __name__ == "__main__":
    unittest.main()
