"""Formal MESI state space, events, validity predicate, and transition tables.

Formalizes the Artifact Coherence System tuple ``<A, D, Sigma, delta, alpha, T>``:
- ``A``: finite set of reasoning agents
- ``D``: finite set of externalized shared artifacts
- ``Sigma = {M, E, S, I}``: per-agent, per-artifact cache coherence states
- ``E = {read, write, upgrade, fetch, invalidate, commit}``: protocol events
- ``delta``: strategy-parameterized state transition relation (Eager vs Lazy)
- ``alpha: A x D -> Sigma``: global cache state configuration
- ``T: Sigma -> {0, 1}``: cache validity predicate (``T(I) = 0``, ``T(s) = 1`` for ``s != I``)
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import Iterable, Mapping


class MESIState(str, Enum):
    """Four-state MESI artifact cache coherence states."""

    M = "M"  # Modified: dirty exclusive copy held by active writer
    E = "E"  # Exclusive: clean exclusive upgrade lock held by writer
    S = "S"  # Shared: valid read-only synchronized copy
    I = "I"  # Invalid: uninitialized, expired, or invalidated copy


class TransitionEvent(str, Enum):
    """Protocol events driving MESI cache state transitions."""

    READ = "read"
    WRITE = "write"
    UPGRADE = "upgrade"
    FETCH = "fetch"
    INVALIDATE = "invalidate"
    COMMIT = "commit"


VALID_STATES: frozenset[MESIState] = frozenset({MESIState.M, MESIState.E, MESIState.S})
WRITER_STATES: frozenset[MESIState] = frozenset({MESIState.M, MESIState.E})


def validity_predicate(state: MESIState) -> int:
    """Return ``1`` for valid cache states ``{M, E, S}`` and ``0`` for ``I``."""
    if not isinstance(state, MESIState):
        raise TypeError(f"Expected MESIState, got {type(state).__name__}")
    return 0 if state is MESIState.I else 1


ValidityPredicate = validity_predicate


@dataclass(frozen=True)
class TransitionRule:
    """Formal specification of a single ``(state, event) -> next_state`` rule."""

    from_state: MESIState
    event: TransitionEvent
    to_state: MESIState
    peer_effect: str
    requires_authority_lock: bool = False
    acquires_authority_lock: bool = False
    releases_authority_lock: bool = False
    emits_invalidation: bool = False
    increments_version: bool = False
    transfers_payload: bool = False
    description: str = ""


_EAGER_RULES: dict[tuple[MESIState, TransitionEvent], TransitionRule] = {
    (MESIState.M, TransitionEvent.READ): TransitionRule(
        from_state=MESIState.M,
        event=TransitionEvent.READ,
        to_state=MESIState.M,
        peer_effect="none",
        requires_authority_lock=True,
        description="Local read of modified exclusive artifact at 0 sync tokens.",
    ),
    (MESIState.E, TransitionEvent.READ): TransitionRule(
        from_state=MESIState.E,
        event=TransitionEvent.READ,
        to_state=MESIState.E,
        peer_effect="none",
        requires_authority_lock=True,
        description="Local read of clean exclusive artifact at 0 sync tokens.",
    ),
    (MESIState.S, TransitionEvent.READ): TransitionRule(
        from_state=MESIState.S,
        event=TransitionEvent.READ,
        to_state=MESIState.S,
        peer_effect="none",
        description="Local read of valid shared artifact at 0 sync tokens.",
    ),
    (MESIState.I, TransitionEvent.READ): TransitionRule(
        from_state=MESIState.I,
        event=TransitionEvent.READ,
        to_state=MESIState.S,
        peer_effect="none",
        transfers_payload=True,
        description="Cache miss on Read triggers authority Fetch of |d| tokens into S.",
    ),
    (MESIState.I, TransitionEvent.FETCH): TransitionRule(
        from_state=MESIState.I,
        event=TransitionEvent.FETCH,
        to_state=MESIState.S,
        peer_effect="none",
        transfers_payload=True,
        description="Fetch committed artifact |d| tokens from authority into S.",
    ),
    (MESIState.S, TransitionEvent.FETCH): TransitionRule(
        from_state=MESIState.S,
        event=TransitionEvent.FETCH,
        to_state=MESIState.S,
        peer_effect="none",
        transfers_payload=True,
        description="Explicit authority re-fetch refreshes shared entry in S.",
    ),
    (MESIState.S, TransitionEvent.UPGRADE): TransitionRule(
        from_state=MESIState.S,
        event=TransitionEvent.UPGRADE,
        to_state=MESIState.E,
        peer_effect="invalidate_all_peers",
        acquires_authority_lock=True,
        emits_invalidation=True,
        description="Acquire writer lock + fencing token and immediately invalidate all peers to I.",
    ),
    (MESIState.E, TransitionEvent.WRITE): TransitionRule(
        from_state=MESIState.E,
        event=TransitionEvent.WRITE,
        to_state=MESIState.M,
        peer_effect="ensure_peers_invalid",
        requires_authority_lock=True,
        increments_version=True,
        description="First write under Eager lock increments version and transitions E -> M.",
    ),
    (MESIState.M, TransitionEvent.WRITE): TransitionRule(
        from_state=MESIState.M,
        event=TransitionEvent.WRITE,
        to_state=MESIState.M,
        peer_effect="ensure_peers_invalid",
        requires_authority_lock=True,
        increments_version=True,
        description="Subsequent write under Eager lock increments version and remains M.",
    ),
    (MESIState.M, TransitionEvent.COMMIT): TransitionRule(
        from_state=MESIState.M,
        event=TransitionEvent.COMMIT,
        to_state=MESIState.S,
        peer_effect="version_update_non_invalid_peers",
        requires_authority_lock=True,
        releases_authority_lock=True,
        description="Persist canonical content + checksum + VectorClock, release lock, transition M -> S.",
    ),
    (MESIState.S, TransitionEvent.INVALIDATE): TransitionRule(
        from_state=MESIState.S,
        event=TransitionEvent.INVALIDATE,
        to_state=MESIState.I,
        peer_effect="none",
        description="Invalidate shared copy S -> I.",
    ),
    (MESIState.I, TransitionEvent.INVALIDATE): TransitionRule(
        from_state=MESIState.I,
        event=TransitionEvent.INVALIDATE,
        to_state=MESIState.I,
        peer_effect="none",
        description="Idempotent invalidation on already invalid entry I -> I.",
    ),
    (MESIState.E, TransitionEvent.INVALIDATE): TransitionRule(
        from_state=MESIState.E,
        event=TransitionEvent.INVALIDATE,
        to_state=MESIState.I,
        peer_effect="none",
        releases_authority_lock=True,
        description="Lease timeout recovery invalidates E -> I and releases writer lock.",
    ),
    (MESIState.M, TransitionEvent.INVALIDATE): TransitionRule(
        from_state=MESIState.M,
        event=TransitionEvent.INVALIDATE,
        to_state=MESIState.I,
        peer_effect="none",
        releases_authority_lock=True,
        description="Lease timeout recovery reverts uncommitted write and transitions M -> I.",
    ),
}

_LAZY_RULES: dict[tuple[MESIState, TransitionEvent], TransitionRule] = {
    **_EAGER_RULES,
    (MESIState.S, TransitionEvent.UPGRADE): TransitionRule(
        from_state=MESIState.S,
        event=TransitionEvent.UPGRADE,
        to_state=MESIState.E,
        peer_effect="defer_invalidation_until_commit",
        acquires_authority_lock=True,
        emits_invalidation=False,
        description="Acquire exclusive authority lock + fencing token while deferring peer invalidation.",
    ),
    (MESIState.E, TransitionEvent.WRITE): TransitionRule(
        from_state=MESIState.E,
        event=TransitionEvent.WRITE,
        to_state=MESIState.M,
        peer_effect="none",
        requires_authority_lock=True,
        increments_version=False,
        description="Stage local write E -> M without broadcasting invalidations.",
    ),
    (MESIState.M, TransitionEvent.WRITE): TransitionRule(
        from_state=MESIState.M,
        event=TransitionEvent.WRITE,
        to_state=MESIState.M,
        peer_effect="none",
        requires_authority_lock=True,
        increments_version=False,
        description="Collapse consecutive local writes in M before Commit.",
    ),
    (MESIState.M, TransitionEvent.COMMIT): TransitionRule(
        from_state=MESIState.M,
        event=TransitionEvent.COMMIT,
        to_state=MESIState.S,
        peer_effect="invalidate_active_shared_peers",
        requires_authority_lock=True,
        releases_authority_lock=True,
        emits_invalidation=True,
        increments_version=True,
        description="Increment canonical version, persist payload, transition M -> S, and invalidate active S peers.",
    ),
}

EAGER_TRANSITION_TABLE: Mapping[tuple[MESIState, TransitionEvent], TransitionRule] = (
    MappingProxyType(_EAGER_RULES)
)
LAZY_TRANSITION_TABLE: Mapping[tuple[MESIState, TransitionEvent], TransitionRule] = (
    MappingProxyType(_LAZY_RULES)
)


def lookup_transition(
    table: Mapping[tuple[MESIState, TransitionEvent], TransitionRule],
    state: MESIState,
    event: TransitionEvent,
) -> TransitionRule:
    """Resolve ``delta(state, event)`` from a strategy transition table."""
    if not isinstance(state, MESIState):
        raise TypeError(f"Expected MESIState, got {type(state).__name__}")
    if not isinstance(event, TransitionEvent):
        raise TypeError(f"Expected TransitionEvent, got {type(event).__name__}")
    key = (state, event)
    if key not in table:
        raise KeyError(f"Illegal MESI transition: state={state.value}, event={event.value}")
    return table[key]


class ArtifactCoherenceSystem:
    """Formal representation of the ACS tuple ``<A, D, Sigma, delta, alpha, T>``."""

    def __init__(
        self,
        agents: Iterable[str],
        artifacts: Iterable[str],
        transition_table: Mapping[
            tuple[MESIState, TransitionEvent], TransitionRule
        ] = LAZY_TRANSITION_TABLE,
        initial_state: MESIState = MESIState.I,
    ) -> None:
        agent_list = tuple(dict.fromkeys(agents))
        artifact_list = tuple(dict.fromkeys(artifacts))
        for agent_id in agent_list:
            if not isinstance(agent_id, str) or not agent_id.strip():
                raise ValueError("Agent identifiers in A must be non-empty strings")
        for artifact_id in artifact_list:
            if not isinstance(artifact_id, str) or not artifact_id.strip():
                raise ValueError("Artifact identifiers in D must be non-empty strings")
        if not isinstance(initial_state, MESIState):
            raise TypeError("initial_state must be a MESIState")

        self._agents: tuple[str, ...] = agent_list
        self._artifacts: tuple[str, ...] = artifact_list
        self._delta = transition_table
        self._alpha: dict[tuple[str, str], MESIState] = {
            (a, d): initial_state for a in self._agents for d in self._artifacts
        }

    @property
    def agents(self) -> tuple[str, ...]:
        return self._agents

    @property
    def artifacts(self) -> tuple[str, ...]:
        return self._artifacts

    @property
    def sigma(self) -> tuple[MESIState, ...]:
        return (MESIState.M, MESIState.E, MESIState.S, MESIState.I)

    @property
    def delta(self) -> Mapping[tuple[MESIState, TransitionEvent], TransitionRule]:
        return self._delta

    def alpha(self, agent_id: str, artifact_id: str) -> MESIState:
        """Evaluate ``alpha(a, d)``."""
        key = (agent_id, artifact_id)
        if key not in self._alpha:
            raise KeyError(f"Unknown (agent, artifact) pair: {key!r}")
        return self._alpha[key]

    def set_alpha(self, agent_id: str, artifact_id: str, state: MESIState) -> None:
        """Update ``alpha(a, d) = state``."""
        if not isinstance(state, MESIState):
            raise TypeError(f"Expected MESIState, got {type(state).__name__}")
        key = (agent_id, artifact_id)
        if key not in self._alpha:
            raise KeyError(f"Unknown (agent, artifact) pair: {key!r}")
        self._alpha[key] = state

    def is_valid(self, agent_id: str, artifact_id: str) -> int:
        """Evaluate ``T(alpha(a, d))``."""
        return validity_predicate(self.alpha(agent_id, artifact_id))

    def snapshot(self) -> dict[tuple[str, str], MESIState]:
        """Return a defensive copy of ``alpha``."""
        return dict(self._alpha)
