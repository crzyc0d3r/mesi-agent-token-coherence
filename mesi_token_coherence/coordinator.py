"""Authoritative artifact registry and MESI coherence coordinator service."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import Any, Callable, Protocol, Sequence

from .clock import FencingTokenGenerator, MonotonicVersionCounter, VectorClock
from .states import MESIState, TransitionEvent, WRITER_STATES, lookup_transition
from .strategies import LazyStrategy, SyncStrategy
from .types import (
    ArtifactMetadata,
    CacheEntry,
    ConflictError,
    InvalidationSignal,
    ProtocolMessage,
    ProtocolViolationError,
    StaleLeaseFencingError,
    compute_sha256,
)


class AgentCacheEndpoint(Protocol):
    """Protocol implemented by subscribed local agent caches/runtimes."""

    @property
    def agent_id(self) -> str: ...

    def apply_invalidation(self, signal: InvalidationSignal) -> None: ...

    def apply_broadcast_sync(
        self,
        *,
        artifact_id: str,
        content: str,
        metadata: ArtifactMetadata,
        vector_clock: VectorClock,
        step: int,
        timestamp: float,
    ) -> None: ...

    def apply_fetch_sync(
        self,
        *,
        artifact_id: str,
        content: str,
        metadata: ArtifactMetadata,
        resulting_state: MESIState,
        vector_clock: VectorClock,
        step: int,
        timestamp: float,
    ) -> None: ...

    def apply_upgrade_sync(
        self,
        *,
        artifact_id: str,
        fencing_token: int,
        step: int,
    ) -> None: ...

    def apply_write_sync(
        self,
        *,
        artifact_id: str,
        content: str,
        size_tokens: int,
        version: int,
        step: int,
        vector_clock: VectorClock | None,
    ) -> None: ...

    def apply_commit_sync(
        self,
        *,
        artifact_id: str,
        content: str,
        size_tokens: int,
        committed_version: int,
        checksum: str,
        vector_clock: VectorClock,
        step: int,
        timestamp: float,
    ) -> None: ...


class EventSink(Protocol):
    """Protocol implemented by an event bus observing messages and signals."""

    def publish_message(self, message: ProtocolMessage) -> None: ...

    def publish_signal(self, signal: InvalidationSignal) -> None: ...


@dataclass
class _StoredArtifact:
    """Internal mutable record inside ``ArtifactRegistry``."""

    metadata: ArtifactMetadata
    content: str
    vector_clock: VectorClock
    version_counter: MonotonicVersionCounter


@dataclass(frozen=True)
class ActiveLease:
    """Exclusive single-writer lease with fencing token and timeout bounds."""

    artifact_id: str
    holder_id: str
    fencing_token: int
    acquired_at_time: float
    expires_at_time: float
    acquired_at_step: int
    expires_at_step: int | None = None
    staged_content: str | None = None
    staged_size_tokens: int | None = None
    staged_vector_clock: VectorClock | None = None
    has_uncommitted_write: bool = False


@dataclass(frozen=True)
class CommitReceipt:
    """Idempotent receipt of a completed fenced Commit operation."""

    artifact_id: str
    agent_id: str
    fencing_token: int
    committed_version: int
    checksum: str
    vector_clock: VectorClock


@dataclass(frozen=True)
class FetchPayload:
    """Authoritative response returned on a cache-miss Fetch."""

    artifact_id: str
    content: str
    metadata: ArtifactMetadata
    artifact_version: int
    vector_clock: VectorClock
    transfer_tokens: int
    resulting_state: MESIState = MESIState.S


@dataclass(frozen=True)
class UpgradeGrant:
    """Exclusive write lease grant returned by a successful Upgrade."""

    artifact_id: str
    agent_id: str
    fencing_token: int
    expires_at_time: float
    expires_at_step: int | None
    invalidated_peers: tuple[str, ...]
    invalidation_tokens: int


class ArtifactRegistry:
    """Canonical authority store for committed artifact payloads, metadata, and versions."""

    def __init__(self) -> None:
        self._records: dict[str, _StoredArtifact] = {}

    def register(
        self,
        *,
        artifact_id: str,
        content: str,
        size_tokens: int,
        author_id: str = "system",
        initial_version: int = 0,
        vector_clock: VectorClock | None = None,
    ) -> ArtifactMetadata:
        """Register a new shared artifact in the canonical authority."""
        if not isinstance(artifact_id, str) or not artifact_id.strip():
            raise ValueError("artifact_id must be a non-empty string")
        if artifact_id in self._records:
            raise ValueError(f"Artifact {artifact_id!r} is already registered")
        metadata = ArtifactMetadata.from_content(
            artifact_id=artifact_id,
            content=content,
            version=initial_version,
            size_tokens=size_tokens,
            last_modified_by=author_id,
        )
        counter = MonotonicVersionCounter(initial=initial_version)
        vc = vector_clock if vector_clock is not None else VectorClock()
        if not isinstance(vc, VectorClock):
            raise TypeError("vector_clock must be a VectorClock")
        self._records[artifact_id] = _StoredArtifact(
            metadata=metadata,
            content=content,
            vector_clock=vc,
            version_counter=counter,
        )
        return metadata

    def artifact_ids(self) -> tuple[str, ...]:
        return tuple(self._records.keys())

    def contains(self, artifact_id: str) -> bool:
        return artifact_id in self._records

    def get_metadata(self, artifact_id: str) -> ArtifactMetadata:
        return self._require(artifact_id).metadata

    def get_content(self, artifact_id: str) -> str:
        return self._require(artifact_id).content

    def get_version(self, artifact_id: str) -> int:
        """Return current monotonic ``artifactVersion``."""
        return self._require(artifact_id).version_counter.value

    def get_vector_clock(self, artifact_id: str) -> VectorClock:
        return self._require(artifact_id).vector_clock

    def increment_version(self, artifact_id: str) -> int:
        """Increment monotonic version counter and return the new version."""
        rec = self._require(artifact_id)
        return rec.version_counter.increment()

    def sync_version_floor(self, artifact_id: str) -> ArtifactMetadata:
        """Ensure committed metadata version reflects monotonic version counter on lease rollback."""
        rec = self._require(artifact_id)
        current_v = rec.version_counter.value
        if rec.metadata.version < current_v:
            rec.metadata = ArtifactMetadata(
                artifact_id=rec.metadata.artifact_id,
                version=current_v,
                checksum=rec.metadata.checksum,
                size_tokens=rec.metadata.size_tokens,
                last_modified_by=rec.metadata.last_modified_by,
            )
        return rec.metadata

    def persist_commit(
        self,
        *,
        artifact_id: str,
        content: str,
        size_tokens: int,
        committed_version: int,
        modified_by: str,
        incoming_clock: VectorClock,
    ) -> tuple[ArtifactMetadata, VectorClock]:
        """Persist committed content, SHA-256 checksum, monotonic version, and merged VectorClock."""
        rec = self._require(artifact_id)
        if not isinstance(incoming_clock, VectorClock):
            raise TypeError("incoming_clock must be a VectorClock")
        metadata = ArtifactMetadata.from_content(
            artifact_id=artifact_id,
            content=content,
            version=committed_version,
            size_tokens=size_tokens,
            last_modified_by=modified_by,
        )
        merged_vc = rec.vector_clock.merge(incoming_clock)
        rec.version_counter.advance_to(committed_version)
        rec.content = content
        rec.metadata = metadata
        rec.vector_clock = merged_vc
        return metadata, merged_vc

    def _require(self, artifact_id: str) -> _StoredArtifact:
        if artifact_id not in self._records:
            raise KeyError(f"Unknown artifact_id: {artifact_id!r}")
        return self._records[artifact_id]


class CoordinatorService:
    """Directory authority enforcing SWMR locks, fencing tokens, lease TTLs, and FIFO order."""

    def __init__(
        self,
        registry: ArtifactRegistry | None = None,
        strategy: SyncStrategy | None = None,
        *,
        lease_timeout_seconds: float | None = None,
        lease_timeout_steps: int | None = None,
        clock_fn: Callable[[], float] | None = None,
        event_sink: EventSink | None = None,
    ) -> None:
        self._registry = registry if registry is not None else ArtifactRegistry()
        if not isinstance(self._registry, ArtifactRegistry):
            raise TypeError(
                f"registry must be an ArtifactRegistry, got {type(self._registry).__name__}"
            )
        self._strategy = strategy if strategy is not None else LazyStrategy()
        if not isinstance(self._strategy, SyncStrategy):
            raise TypeError(
                f"strategy must be a SyncStrategy, got {type(self._strategy).__name__}"
            )
        if lease_timeout_seconds is not None:
            if isinstance(lease_timeout_seconds, bool) or not isinstance(
                lease_timeout_seconds, (int, float)
            ):
                raise TypeError("lease_timeout_seconds must be a positive finite number")
            timeout_sec = float(lease_timeout_seconds)
        else:
            timeout_sec = self._strategy.lease_timeout_seconds
        if not math.isfinite(timeout_sec) or timeout_sec <= 0.0:
            raise ValueError("lease_timeout_seconds must be finite and > 0")
        if lease_timeout_steps is not None:
            if isinstance(lease_timeout_steps, bool) or not isinstance(lease_timeout_steps, int):
                raise TypeError("lease_timeout_steps must be an integer")
            if lease_timeout_steps <= 0:
                raise ValueError("lease_timeout_steps must be > 0")

        self._lease_timeout_seconds = timeout_sec
        self._lease_timeout_steps = lease_timeout_steps
        self._simulated_time: float = 0.0
        if clock_fn is not None and not callable(clock_fn):
            raise TypeError("clock_fn must be callable when provided")
        self._clock_fn = clock_fn
        self._current_step: int = 0
        self._fencing_generator = FencingTokenGenerator()
        if event_sink is not None:
            self._validate_event_sink(event_sink)
        self._event_sink = event_sink

        self._agents: dict[str, AgentCacheEndpoint | None] = {}
        self._directory: dict[tuple[str, str], CacheEntry] = {}
        self._leases: dict[str, ActiveLease] = {}
        self._commit_receipts: dict[tuple[str, int], CommitReceipt] = {}
        self._fifo_queue: deque[ProtocolMessage] = deque()

        self._fetch_tokens: int = 0
        self._invalidation_tokens: int = 0
        self._broadcast_tokens: int = 0
        self._fetch_count: int = 0
        self._invalidation_count: int = 0
        self._conflict_count: int = 0
        self._lease_expiry_count: int = 0
        self._stale_commit_rejections: int = 0
        self._version_history: dict[str, list[int]] = {}

        for artifact_id in self._registry.artifact_ids():
            self._version_history[artifact_id] = [self._registry.get_version(artifact_id)]

    @property
    def registry(self) -> ArtifactRegistry:
        return self._registry

    @property
    def strategy(self) -> SyncStrategy:
        return self._strategy

    @property
    def current_step(self) -> int:
        return self._current_step

    @property
    def fetch_tokens(self) -> int:
        return self._fetch_tokens

    @property
    def invalidation_tokens(self) -> int:
        return self._invalidation_tokens

    @property
    def broadcast_tokens(self) -> int:
        return self._broadcast_tokens

    @property
    def total_sync_tokens(self) -> int:
        return self._fetch_tokens + self._invalidation_tokens + self._broadcast_tokens

    @property
    def fetch_count(self) -> int:
        return self._fetch_count

    @property
    def invalidation_count(self) -> int:
        return self._invalidation_count

    @property
    def conflict_count(self) -> int:
        return self._conflict_count

    @property
    def lease_expiry_count(self) -> int:
        return self._lease_expiry_count

    @property
    def stale_commit_rejections(self) -> int:
        return self._stale_commit_rejections

    _REQUIRED_ENDPOINT_METHODS: tuple[str, ...] = (
        "apply_invalidation",
        "apply_broadcast_sync",
        "apply_fetch_sync",
        "apply_upgrade_sync",
        "apply_write_sync",
        "apply_commit_sync",
    )

    @classmethod
    def _validate_endpoint(cls, agent_id: str, endpoint: AgentCacheEndpoint) -> None:
        for method_name in cls._REQUIRED_ENDPOINT_METHODS:
            if not callable(getattr(endpoint, method_name, None)):
                raise TypeError(
                    f"endpoint must implement AgentCacheEndpoint protocol "
                    f"(missing callable {method_name!r})"
                )
        endpoint_agent_id = getattr(endpoint, "agent_id", None)
        if not isinstance(endpoint_agent_id, str) or not endpoint_agent_id.strip():
            raise TypeError(
                "endpoint must expose a non-empty string 'agent_id' attribute"
            )
        if endpoint_agent_id != agent_id:
            raise ValueError(
                f"endpoint.agent_id ({endpoint_agent_id!r}) does not match "
                f"agent_id ({agent_id!r})"
            )

    @staticmethod
    def _validate_event_sink(sink: EventSink) -> None:
        for method_name in ("publish_message", "publish_signal"):
            if not callable(getattr(sink, method_name, None)):
                raise TypeError(
                    f"event_sink must implement EventSink protocol "
                    f"(missing callable {method_name!r})"
                )

    def attach_event_sink(self, sink: EventSink) -> None:
        self._validate_event_sink(sink)
        self._event_sink = sink

    def now(self) -> float:
        if self._clock_fn is not None:
            ts = float(self._clock_fn())
            if not math.isfinite(ts) or ts < 0.0:
                raise ValueError("clock_fn returned invalid timestamp")
            return ts
        return self._simulated_time

    def advance_time(self, delta_seconds: float) -> list[str]:
        """Advance simulated monotonic clock and recover any expired writer leases."""
        if isinstance(delta_seconds, bool) or not isinstance(delta_seconds, (int, float)):
            raise TypeError("delta_seconds must be numeric")
        delta = float(delta_seconds)
        if not math.isfinite(delta) or delta < 0.0:
            raise ValueError("delta_seconds must be finite and >= 0")
        next_time = self._simulated_time + delta
        if not math.isfinite(next_time):
            raise ValueError(
                f"advance_time overflow: simulated time ({self._simulated_time}) + "
                f"delta ({delta}) is not finite"
            )
        self._simulated_time = next_time
        expired = self.check_expired_leases()
        self.expire_strategy_entries()
        return expired

    def advance_step(self, steps: int = 1) -> list[str]:
        """Advance reasoning step counter and check lease/strategy TTL expirations."""
        if isinstance(steps, bool) or not isinstance(steps, int):
            raise TypeError("steps must be an integer")
        if steps < 0:
            raise ValueError("steps must be >= 0")
        self._current_step += steps
        expired = self.check_expired_leases()
        self.expire_strategy_entries()
        return expired

    def register_artifact(
        self,
        *,
        artifact_id: str,
        content: str,
        size_tokens: int,
        author_id: str = "system",
        initial_version: int = 0,
    ) -> ArtifactMetadata:
        """Register an artifact and initialize directory entries to ``I`` for known agents."""
        meta = self._registry.register(
            artifact_id=artifact_id,
            content=content,
            size_tokens=size_tokens,
            author_id=author_id,
            initial_version=initial_version,
        )
        self._version_history[artifact_id] = [meta.version]
        for agent_id in self._agents:
            self._directory[(agent_id, artifact_id)] = CacheEntry(
                artifact_id=artifact_id,
                state=MESIState.I,
                size_tokens=meta.size_tokens,
            )
        return meta

    def register_agent(
        self,
        agent_id: str,
        endpoint: AgentCacheEndpoint | None = None,
    ) -> None:
        """Register a unique agent in ``A`` and initialize its directory slots to ``I``."""
        if not isinstance(agent_id, str) or not agent_id.strip():
            raise ValueError("agent_id must be a non-empty string")
        if endpoint is not None:
            self._validate_endpoint(agent_id, endpoint)
        if agent_id in self._agents:
            existing = self._agents[agent_id]
            if existing is endpoint and endpoint is not None:
                return
            raise ValueError(f"Agent {agent_id!r} is already registered")
        self._agents[agent_id] = endpoint
        for artifact_id in self._registry.artifact_ids():
            if (agent_id, artifact_id) not in self._directory:
                meta = self._registry.get_metadata(artifact_id)
                self._directory[(agent_id, artifact_id)] = CacheEntry(
                    artifact_id=artifact_id,
                    state=MESIState.I,
                    size_tokens=meta.size_tokens,
                )

    def agent_ids(self) -> tuple[str, ...]:
        return tuple(self._agents.keys())

    def get_state(self, agent_id: str, artifact_id: str) -> MESIState:
        """Return authoritative ``alpha(agent_id, artifact_id)`` after checking TTLs."""
        self.check_expired_leases()
        self.expire_strategy_entries()
        entry = self._require_slot(agent_id, artifact_id)
        return entry.state

    def get_directory_entry(self, agent_id: str, artifact_id: str) -> CacheEntry:
        """Return a defensive copy of the coordinator directory entry for ``(a, d)``."""
        self.check_expired_leases()
        self.expire_strategy_entries()
        return self._require_slot(agent_id, artifact_id).clone()

    def get_active_lease(self, artifact_id: str) -> ActiveLease | None:
        self.check_expired_leases()
        return self._leases.get(artifact_id)

    def get_artifact_version(self, artifact_id: str) -> int:
        return self._registry.get_version(artifact_id)

    def get_version_history(self, artifact_id: str) -> list[int]:
        if not self._registry.contains(artifact_id):
            raise KeyError(f"Unknown artifact_id: {artifact_id!r}")
        if artifact_id not in self._version_history:
            self._version_history[artifact_id] = [self._registry.get_version(artifact_id)]
        return list(self._version_history[artifact_id])

    def check_expired_leases(self) -> list[str]:
        """Recover any active writer leases whose time or step TTL ``tau`` has expired."""
        now = self.now()
        step = self._current_step
        expired_artifacts: list[str] = []
        for artifact_id, lease in list(self._leases.items()):
            time_expired = now >= lease.expires_at_time
            step_expired = (
                lease.expires_at_step is not None and step >= lease.expires_at_step
            )
            if time_expired or step_expired:
                expired_artifacts.append(artifact_id)
                self._recover_expired_lease(lease)
        return expired_artifacts

    def _recover_expired_lease(self, lease: ActiveLease) -> None:
        artifact_id = lease.artifact_id
        del self._leases[artifact_id]
        self._lease_expiry_count += 1

        # Preserve MonotonicVersion while reverting uncommitted payload to committed canonical state.
        meta = self._registry.sync_version_floor(artifact_id)
        self._record_version(artifact_id, meta.version)

        # Transition alpha(b, d) = I for all agents on lease timeout recovery.
        for agent_id, endpoint in self._agents.items():
            slot = self._require_slot(agent_id, artifact_id)
            rule = lookup_transition(
                self._strategy.transition_table, slot.state, TransitionEvent.INVALIDATE
            )
            slot.state = rule.to_state
            slot.active_fencing_token = None
            slot.dirty_write_count = 0
            sig = InvalidationSignal(
                artifact_id=artifact_id,
                version=meta.version,
                token_cost=0,
                reason="lease_expired",
                target_agent_id=agent_id,
                fencing_token=lease.fencing_token,
            )
            if endpoint is not None:
                endpoint.apply_invalidation(sig)
            if self._event_sink is not None:
                self._event_sink.publish_signal(sig)

        if self._event_sink is not None:
            self._event_sink.publish_message(
                ProtocolMessage(
                    type="LEASE_EXPIRED",
                    timestamp=self.now(),
                    agent_id=lease.holder_id,
                    artifact_id=artifact_id,
                    version=meta.version,
                    fencing_token=lease.fencing_token,
                    vector_clock=self._registry.get_vector_clock(artifact_id),
                    payload={"reason": "lease_ttl_expired"},
                )
            )

    def expire_strategy_entries(self) -> list[tuple[str, str]]:
        """Expire Shared entries whose LeaseStrategy or AccessCountStrategy policy fired."""
        now = self.now()
        step = self._current_step
        expired: list[tuple[str, str]] = []
        for (agent_id, artifact_id), slot in self._directory.items():
            if slot.state is MESIState.S and self._strategy.check_entry_expired(
                slot, step, now
            ):
                self.expire_agent_entry(agent_id, artifact_id, reason="strategy_policy_expired")
                expired.append((agent_id, artifact_id))
        return expired

    def expire_agent_entry(
        self,
        agent_id: str,
        artifact_id: str,
        *,
        reason: str = "strategy_policy_expired",
    ) -> None:
        """Transition a single agent's cached entry to ``I`` without bus invalidation cost."""
        slot = self._require_slot(agent_id, artifact_id)
        lease = self._leases.get(artifact_id)
        if lease is not None and lease.holder_id == agent_id:
            raise ProtocolViolationError(
                f"Cannot expire active writer lease held by {agent_id!r} on {artifact_id!r}"
            )
        rule = lookup_transition(
            self._strategy.transition_table, slot.state, TransitionEvent.INVALIDATE
        )
        slot.state = rule.to_state
        slot.active_fencing_token = None
        slot.dirty_write_count = 0
        endpoint = self._agents.get(agent_id)
        sig = InvalidationSignal(
            artifact_id=artifact_id,
            version=self._registry.get_version(artifact_id),
            token_cost=0,
            reason=reason,
            target_agent_id=agent_id,
        )
        if endpoint is not None:
            endpoint.apply_invalidation(sig)

    def record_local_read(
        self,
        agent_id: str,
        artifact_id: str,
        last_sync_step: int,
        local_read_count: int,
    ) -> None:
        """Synchronize local cache read bookkeeping with directory view."""
        slot = self._require_slot(agent_id, artifact_id)
        slot.last_sync_step = last_sync_step
        slot.local_read_count = local_read_count
        if slot.state is MESIState.S and self._strategy.check_entry_expired(
            slot, self._current_step, self.now()
        ):
            self.expire_agent_entry(agent_id, artifact_id, reason="access_count_expired")

    def broadcast_step(self) -> int:
        """Execute one BroadcastBaseline synchronization step over all agents and artifacts."""
        self.check_expired_leases()
        if self._leases:
            active_ids = sorted(self._leases.keys())
            raise ProtocolViolationError(
                f"Cannot execute broadcast_step while active writer leases exist: {active_ids}"
            )
        now = self.now()
        step = self._current_step
        step_tokens = 0
        agent_ids = list(self._agents.keys())
        if not agent_ids:
            return 0
        for artifact_id in self._registry.artifact_ids():
            meta = self._registry.get_metadata(artifact_id)
            content = self._registry.get_content(artifact_id)
            vc = self._registry.get_vector_clock(artifact_id)
            for agent_id in agent_ids:
                slot = self._require_slot(agent_id, artifact_id)
                slot.state = MESIState.S
                slot.content = content
                slot.checksum = meta.checksum
                slot.size_tokens = meta.size_tokens
                slot.last_sync_version = meta.version
                slot.last_sync_step = step
                slot.cached_at_step = step
                slot.cached_at_time = now
                slot.local_read_count = 0
                slot.active_fencing_token = None
                step_tokens += meta.size_tokens
                endpoint = self._agents[agent_id]
                if endpoint is not None:
                    endpoint.apply_broadcast_sync(
                        artifact_id=artifact_id,
                        content=content,
                        metadata=meta,
                        vector_clock=vc,
                        step=step,
                        timestamp=now,
                    )
                if self._event_sink is not None:
                    self._event_sink.publish_message(
                        ProtocolMessage(
                            type="BROADCAST_SYNC",
                            timestamp=now,
                            agent_id=agent_id,
                            artifact_id=artifact_id,
                            version=meta.version,
                            fencing_token=None,
                            vector_clock=vc,
                            payload={"size_tokens": meta.size_tokens},
                        )
                    )
        self._broadcast_tokens += step_tokens
        return step_tokens

    def fetch(self, agent_id: str, artifact_id: str) -> FetchPayload:
        """Serve committed canonical artifact payload ``|d|`` tokens.

        Under ``EagerStrategy``, if another agent currently holds an active exclusive
        writer lease (``E`` or ``M``), the committed snapshot is served as an uncached
        read-through so all peers strictly remain in ``MESIState.I`` until ``Commit``.
        """
        self.check_expired_leases()
        slot = self._require_slot(agent_id, artifact_id)
        lease = self._leases.get(artifact_id)
        if lease is not None and lease.holder_id == agent_id and slot.state in WRITER_STATES:
            raise ProtocolViolationError(
                f"Agent {agent_id!r} holds active writer lease ({slot.state.value}) on {artifact_id!r}"
            )
        try:
            rule = lookup_transition(
                self._strategy.transition_table, slot.state, TransitionEvent.FETCH
            )
        except KeyError as exc:
            raise ProtocolViolationError(str(exc)) from exc

        meta = self._registry.get_metadata(artifact_id)
        content = self._registry.get_content(artifact_id)
        vc = self._registry.get_vector_clock(artifact_id)
        current_version = self._registry.get_version(artifact_id)
        now = self.now()

        eager_locked_by_peer = (
            self._strategy.invalidate_peers_on_upgrade()
            and lease is not None
            and lease.holder_id != agent_id
        )
        if eager_locked_by_peer:
            # Enforce Eager SWMR exclusivity: peers remain in I while an Eager lease is active.
            resulting_state = MESIState.I
            slot.state = MESIState.I
            slot.active_fencing_token = None
            slot.dirty_write_count = 0
        else:
            resulting_state = rule.to_state
            slot.state = resulting_state
            slot.content = content
            slot.checksum = meta.checksum
            slot.size_tokens = meta.size_tokens
            slot.last_sync_version = meta.version
            slot.last_sync_step = self._current_step
            slot.cached_at_step = self._current_step
            slot.cached_at_time = now
            slot.local_read_count = 0
            slot.active_fencing_token = None
            slot.dirty_write_count = 0

        self._fetch_tokens += meta.size_tokens
        self._fetch_count += 1
        self._record_version(artifact_id, current_version)

        endpoint = self._agents.get(agent_id)
        if endpoint is not None:
            endpoint.apply_fetch_sync(
                artifact_id=artifact_id,
                content=content,
                metadata=meta,
                resulting_state=resulting_state,
                vector_clock=vc,
                step=self._current_step,
                timestamp=now,
            )

        if self._event_sink is not None:
            self._event_sink.publish_message(
                ProtocolMessage(
                    type="FETCH_RESPONSE",
                    timestamp=now,
                    agent_id=agent_id,
                    artifact_id=artifact_id,
                    version=meta.version,
                    fencing_token=None,
                    vector_clock=vc,
                    payload={
                        "size_tokens": meta.size_tokens,
                        "checksum": meta.checksum,
                        "cached": not eager_locked_by_peer,
                    },
                )
            )

        return FetchPayload(
            artifact_id=artifact_id,
            content=content,
            metadata=meta,
            artifact_version=current_version,
            vector_clock=vc,
            transfer_tokens=meta.size_tokens,
            resulting_state=resulting_state,
        )

    def upgrade(self, agent_id: str, artifact_id: str) -> UpgradeGrant:
        """Grant exclusive writer lock ``E`` with fencing token or raise ``ConflictError``."""
        self.check_expired_leases()
        self.expire_strategy_entries()
        slot = self._require_slot(agent_id, artifact_id)
        existing_lease = self._leases.get(artifact_id)
        now = self.now()

        # Contention resolution: another agent holds exclusive writer lock (E or M).
        if existing_lease is not None and existing_lease.holder_id != agent_id:
            self._conflict_count += 1
            inv_rule = lookup_transition(
                self._strategy.transition_table, slot.state, TransitionEvent.INVALIDATE
            )
            slot.state = inv_rule.to_state
            slot.active_fencing_token = None
            slot.dirty_write_count = 0
            sig = InvalidationSignal(
                artifact_id=artifact_id,
                version=self._registry.get_version(artifact_id),
                token_cost=0,
                reason="upgrade_conflict",
                target_agent_id=agent_id,
                fencing_token=existing_lease.fencing_token,
            )
            endpoint = self._agents.get(agent_id)
            if endpoint is not None:
                endpoint.apply_invalidation(sig)
            if self._event_sink is not None:
                self._event_sink.publish_message(
                    ProtocolMessage(
                        type="UPGRADE_CONFLICT",
                        timestamp=now,
                        agent_id=agent_id,
                        artifact_id=artifact_id,
                        version=self._registry.get_version(artifact_id),
                        fencing_token=existing_lease.fencing_token,
                        vector_clock=self._registry.get_vector_clock(artifact_id),
                        payload={"holder_id": existing_lease.holder_id},
                    )
                )
            raise ConflictError(
                f"UPGRADE_CONFLICT on {artifact_id!r}: held by {existing_lease.holder_id!r}; "
                f"{agent_id!r} transitioned to I and must Fetch before retrying Upgrade",
                artifact_id=artifact_id,
                requester_id=agent_id,
                holder_id=existing_lease.holder_id,
            )

        try:
            rule = lookup_transition(
                self._strategy.transition_table, slot.state, TransitionEvent.UPGRADE
            )
        except KeyError as exc:
            raise ProtocolViolationError(
                f"Upgrade requires state S, but alpha({agent_id!r}, {artifact_id!r}) == {slot.state.value}"
            ) from exc

        committed_meta = self._registry.get_metadata(artifact_id)
        if slot.last_sync_version < committed_meta.version:
            slot.state = MESIState.I
            endpoint = self._agents.get(agent_id)
            if endpoint is not None:
                endpoint.apply_invalidation(
                    InvalidationSignal(
                        artifact_id=artifact_id,
                        version=committed_meta.version,
                        token_cost=0,
                        reason="stale_version_before_upgrade",
                        target_agent_id=agent_id,
                    )
                )
            raise ConflictError(
                f"UPGRADE_CONFLICT on {artifact_id!r}: stale version {slot.last_sync_version} < {committed_meta.version}",
                artifact_id=artifact_id,
                requester_id=agent_id,
                holder_id=None,
            )

        expires_time = now + self._lease_timeout_seconds
        if not math.isfinite(expires_time):
            raise ValueError(
                f"Lease expiration timestamp overflowed finite float range "
                f"(now={now}, lease_timeout_seconds={self._lease_timeout_seconds})"
            )
        if expires_time <= now:
            raise ValueError(
                f"lease_timeout_seconds ({self._lease_timeout_seconds}) is below float precision "
                f"relative to current time ({now})"
            )
        token = self._fencing_generator.next_token()
        expires_step = (
            self._current_step + self._lease_timeout_steps
            if self._lease_timeout_steps is not None
            else None
        )
        self._leases[artifact_id] = ActiveLease(
            artifact_id=artifact_id,
            holder_id=agent_id,
            fencing_token=token,
            acquired_at_time=now,
            expires_at_time=expires_time,
            acquired_at_step=self._current_step,
            expires_at_step=expires_step,
        )

        slot.state = rule.to_state
        slot.active_fencing_token = token
        slot.last_sync_step = self._current_step

        endpoint = self._agents.get(agent_id)
        if endpoint is not None:
            endpoint.apply_upgrade_sync(
                artifact_id=artifact_id,
                fencing_token=token,
                step=self._current_step,
            )

        invalidated_peers: list[str] = []
        inv_tokens = 0
        if self._strategy.invalidate_peers_on_upgrade():
            inv_peers, inv_tokens = self._invalidate_non_invalid_peers(
                writer_id=agent_id,
                artifact_id=artifact_id,
                fencing_token=token,
                reason="eager_upgrade",
            )
            invalidated_peers.extend(inv_peers)

        if self._event_sink is not None:
            self._event_sink.publish_message(
                ProtocolMessage(
                    type="UPGRADE_GRANT",
                    timestamp=now,
                    agent_id=agent_id,
                    artifact_id=artifact_id,
                    version=self._registry.get_version(artifact_id),
                    fencing_token=token,
                    vector_clock=self._registry.get_vector_clock(artifact_id),
                    payload={"invalidated_peers": list(invalidated_peers)},
                )
            )

        return UpgradeGrant(
            artifact_id=artifact_id,
            agent_id=agent_id,
            fencing_token=token,
            expires_at_time=expires_time,
            expires_at_step=expires_step,
            invalidated_peers=tuple(invalidated_peers),
            invalidation_tokens=inv_tokens,
        )

    def stage_write(
        self,
        *,
        agent_id: str,
        artifact_id: str,
        fencing_token: int | None,
        content: str,
        size_tokens: int | None = None,
        vector_clock: VectorClock | None = None,
    ) -> int:
        """Stage a write under an active writer lease (``E -> M`` or ``M -> M``)."""
        if not isinstance(content, str):
            raise TypeError("content must be a string")
        if vector_clock is not None and not isinstance(vector_clock, VectorClock):
            raise TypeError("vector_clock must be a VectorClock instance")

        self.check_expired_leases()
        slot = self._require_slot(agent_id, artifact_id)
        lease = self._leases.get(artifact_id)
        if (
            lease is None
            or lease.holder_id != agent_id
            or not FencingTokenGenerator.matches_active(lease.fencing_token, fencing_token)
        ):
            raise StaleLeaseFencingError(
                f"STALE_LEASE_FENCING on Write for {artifact_id!r} by {agent_id!r}",
                artifact_id=artifact_id,
                agent_id=agent_id,
                provided_token=fencing_token,
                active_token=lease.fencing_token if lease is not None else None,
            )

        try:
            rule = lookup_transition(
                self._strategy.transition_table, slot.state, TransitionEvent.WRITE
            )
        except KeyError as exc:
            raise ProtocolViolationError(
                f"Write requires state in {{E, M}}, got {slot.state.value}"
            ) from exc

        if size_tokens is not None:
            if isinstance(size_tokens, bool) or not isinstance(size_tokens, int):
                raise TypeError("size_tokens must be an integer")
            if size_tokens < 0:
                raise ValueError("size_tokens must be a non-negative integer")
            resolved_size = size_tokens
        elif lease.staged_size_tokens is not None:
            resolved_size = lease.staged_size_tokens
        else:
            resolved_size = self._registry.get_metadata(artifact_id).size_tokens

        prev_staged_vc = (
            lease.staged_vector_clock
            if lease.staged_vector_clock is not None
            else VectorClock()
        )
        merged_staged_vc = (
            prev_staged_vc.merge(vector_clock)
            if vector_clock is not None
            else prev_staged_vc
        )

        if self._strategy.increment_version_on_write():
            current_version = self._registry.increment_version(artifact_id)
            slot.last_sync_version = current_version
            self._record_version(artifact_id, current_version)
            # Eager Write ensures all peers remain I.
            self._invalidate_non_invalid_peers(
                writer_id=agent_id,
                artifact_id=artifact_id,
                fencing_token=lease.fencing_token,
                reason="eager_write",
            )
        else:
            current_version = self._registry.get_version(artifact_id)

        slot.state = rule.to_state
        slot.content = content
        slot.checksum = compute_sha256(content)
        slot.size_tokens = resolved_size
        slot.last_sync_step = self._current_step
        slot.dirty_write_count += 1

        self._leases[artifact_id] = ActiveLease(
            artifact_id=lease.artifact_id,
            holder_id=lease.holder_id,
            fencing_token=lease.fencing_token,
            acquired_at_time=lease.acquired_at_time,
            expires_at_time=lease.expires_at_time,
            acquired_at_step=lease.acquired_at_step,
            expires_at_step=lease.expires_at_step,
            staged_content=content,
            staged_size_tokens=resolved_size,
            staged_vector_clock=merged_staged_vc,
            has_uncommitted_write=True,
        )

        endpoint = self._agents.get(agent_id)
        if endpoint is not None:
            endpoint.apply_write_sync(
                artifact_id=artifact_id,
                content=content,
                size_tokens=resolved_size,
                version=current_version,
                step=self._current_step,
                vector_clock=merged_staged_vc,
            )

        return current_version

    def commit(
        self,
        *,
        agent_id: str,
        artifact_id: str,
        fencing_token: int | None,
        vector_clock: VectorClock | None = None,
        content_override: str | None = None,
        size_tokens_override: int | None = None,
    ) -> CommitReceipt:
        """Atomically validate fencing & overrides, persist artifact, release lock, and sync peers."""
        # Idempotent replay check before lease lookup.
        if (
            fencing_token is not None
            and not isinstance(fencing_token, bool)
            and isinstance(fencing_token, int)
        ):
            prior = self._commit_receipts.get((artifact_id, fencing_token))
            if prior is not None and prior.agent_id == agent_id:
                return prior

        self.check_expired_leases()
        lease = self._leases.get(artifact_id)
        if (
            lease is None
            or lease.holder_id != agent_id
            or not FencingTokenGenerator.matches_active(lease.fencing_token, fencing_token)
        ):
            self._stale_commit_rejections += 1
            raise StaleLeaseFencingError(
                f"STALE_LEASE_FENCING on Commit for {artifact_id!r} by {agent_id!r}: "
                f"provided token={fencing_token}, active token="
                f"{lease.fencing_token if lease is not None else None}",
                artifact_id=artifact_id,
                agent_id=agent_id,
                provided_token=fencing_token,
                active_token=lease.fencing_token if lease is not None else None,
            )

        slot = self._require_slot(agent_id, artifact_id)
        try:
            rule = lookup_transition(
                self._strategy.transition_table, slot.state, TransitionEvent.COMMIT
            )
        except KeyError as exc:
            raise ProtocolViolationError(
                f"Commit requires state M with staged write, got state={slot.state.value}"
            ) from exc
        if not lease.has_uncommitted_write:
            raise ProtocolViolationError(
                f"Commit requires staged write on {artifact_id!r}"
            )

        # Validate ALL payload, size, and clock inputs BEFORE mutating version counter or state.
        if content_override is not None:
            if not isinstance(content_override, str):
                raise TypeError("content_override must be a string")
            final_content = content_override
        else:
            if lease.staged_content is None:
                raise ProtocolViolationError("No staged content available to commit")
            final_content = lease.staged_content

        if size_tokens_override is not None:
            if isinstance(size_tokens_override, bool) or not isinstance(
                size_tokens_override, int
            ):
                raise TypeError("size_tokens_override must be an integer")
            if size_tokens_override < 0:
                raise ValueError("size_tokens_override must be >= 0")
            final_size = size_tokens_override
        elif lease.staged_size_tokens is not None:
            final_size = lease.staged_size_tokens
        else:
            final_size = self._registry.get_metadata(artifact_id).size_tokens

        if vector_clock is not None and not isinstance(vector_clock, VectorClock):
            raise TypeError("vector_clock must be a VectorClock instance")
        staged_vc = (
            lease.staged_vector_clock
            if lease.staged_vector_clock is not None
            else VectorClock()
        )
        incoming_vc = (
            staged_vc.merge(vector_clock) if vector_clock is not None else staged_vc
        )

        if self._strategy.increment_version_on_write():
            committed_version = self._registry.get_version(artifact_id)
        else:
            committed_version = self._registry.get_version(artifact_id) + 1

        # Pre-validate metadata construction prior to any version or state mutation.
        ArtifactMetadata.from_content(
            artifact_id=artifact_id,
            content=final_content,
            version=committed_version,
            size_tokens=final_size,
            last_modified_by=agent_id,
        )

        meta, merged_vc = self._registry.persist_commit(
            artifact_id=artifact_id,
            content=final_content,
            size_tokens=final_size,
            committed_version=committed_version,
            modified_by=agent_id,
            incoming_clock=incoming_vc,
        )
        self._record_version(artifact_id, committed_version)
        now = self.now()

        slot.state = rule.to_state
        slot.content = final_content
        slot.checksum = meta.checksum
        slot.size_tokens = meta.size_tokens
        slot.last_sync_version = committed_version
        slot.last_sync_step = self._current_step
        slot.cached_at_step = self._current_step
        slot.cached_at_time = now
        slot.local_read_count = 0
        slot.active_fencing_token = None
        slot.dirty_write_count = 0

        del self._leases[artifact_id]

        writer_endpoint = self._agents.get(agent_id)
        if writer_endpoint is not None:
            writer_endpoint.apply_commit_sync(
                artifact_id=artifact_id,
                content=final_content,
                size_tokens=meta.size_tokens,
                committed_version=committed_version,
                checksum=meta.checksum,
                vector_clock=merged_vc,
                step=self._current_step,
                timestamp=now,
            )

        if self._strategy.invalidate_peers_on_commit():
            self._invalidate_non_invalid_peers(
                writer_id=agent_id,
                artifact_id=artifact_id,
                fencing_token=lease.fencing_token,
                reason="lazy_commit_invalidate",
            )
        elif not self._strategy.is_broadcast_baseline():
            # Eager Commit: emit VERSION_UPDATE to any non-I peers (transitioning outdated S peers to I).
            for peer_id, endpoint in self._agents.items():
                if peer_id == agent_id:
                    continue
                peer_slot = self._require_slot(peer_id, artifact_id)
                if peer_slot.state is not MESIState.I:
                    if self._event_sink is not None:
                        self._event_sink.publish_message(
                            ProtocolMessage(
                                type="VERSION_UPDATE",
                                timestamp=now,
                                agent_id=peer_id,
                                artifact_id=artifact_id,
                                version=committed_version,
                                fencing_token=lease.fencing_token,
                                vector_clock=merged_vc,
                                payload={"checksum": meta.checksum},
                            )
                        )
                    if peer_slot.last_sync_version < committed_version:
                        inv_rule = lookup_transition(
                            self._strategy.transition_table,
                            peer_slot.state,
                            TransitionEvent.INVALIDATE,
                        )
                        peer_slot.state = inv_rule.to_state
                        peer_slot.active_fencing_token = None
                        sig = InvalidationSignal(
                            artifact_id=artifact_id,
                            version=committed_version,
                            token_cost=self._strategy.invalidation_token_cost,
                            reason="eager_commit_version_update",
                            target_agent_id=peer_id,
                            fencing_token=lease.fencing_token,
                        )
                        self._invalidation_tokens += sig.token_cost
                        self._invalidation_count += 1
                        if endpoint is not None:
                            endpoint.apply_invalidation(sig)
                        if self._event_sink is not None:
                            self._event_sink.publish_signal(sig)

        receipt = CommitReceipt(
            artifact_id=artifact_id,
            agent_id=agent_id,
            fencing_token=lease.fencing_token,
            committed_version=committed_version,
            checksum=meta.checksum,
            vector_clock=merged_vc,
        )
        self._commit_receipts[(artifact_id, lease.fencing_token)] = receipt

        if self._event_sink is not None:
            self._event_sink.publish_message(
                ProtocolMessage(
                    type="COMMIT_ACK",
                    timestamp=now,
                    agent_id=agent_id,
                    artifact_id=artifact_id,
                    version=committed_version,
                    fencing_token=lease.fencing_token,
                    vector_clock=merged_vc,
                    payload={"checksum": meta.checksum, "size_tokens": meta.size_tokens},
                )
            )
        return receipt

    def handle_invalidation_replay(self, message: ProtocolMessage) -> None:
        """Idempotently process an INVALIDATE envelope delivered or replayed over the bus."""
        if message.type != "INVALIDATE":
            raise ValueError(f"Expected INVALIDATE message, got {message.type!r}")
        target_id = message.payload.get("target_agent_id", message.agent_id)
        if target_id not in self._agents or not self._registry.contains(message.artifact_id):
            return
        slot = self._require_slot(target_id, message.artifact_id)
        lease = self._leases.get(message.artifact_id)

        # Protect active writer leases from untokened or same/older fencing-epoch replays.
        if (lease is not None and lease.holder_id == target_id) or (
            slot.state in WRITER_STATES and slot.active_fencing_token is not None
        ):
            active_token = (
                lease.fencing_token
                if (lease is not None and lease.holder_id == target_id)
                else slot.active_fencing_token
            )
            if (
                message.fencing_token is None
                or (active_token is not None and message.fencing_token <= active_token)
            ):
                return
            # Strictly newer fencing epoch supersedes and atomically releases the old lease.
            if lease is not None and lease.holder_id == target_id:
                self._leases.pop(message.artifact_id, None)
                meta = self._registry.sync_version_floor(message.artifact_id)
                self._record_version(message.artifact_id, meta.version)

        if slot.state is MESIState.I:
            return  # Idempotent no-op on already-invalid cache entry

        # Ignore stale version replays against a Shared entry already synced at >= message.version.
        if slot.state is MESIState.S:
            if message.version > 0 and slot.last_sync_version >= message.version:
                return
            if message.version == 0 and slot.last_sync_version > 0:
                return

        inv_rule = lookup_transition(
            self._strategy.transition_table, slot.state, TransitionEvent.INVALIDATE
        )
        slot.state = inv_rule.to_state
        slot.active_fencing_token = None
        slot.dirty_write_count = 0
        endpoint = self._agents.get(target_id)
        if endpoint is not None:
            endpoint.apply_invalidation(
                InvalidationSignal(
                    artifact_id=message.artifact_id,
                    version=message.version,
                    token_cost=0,
                    reason="bus_replay_invalidate",
                    target_agent_id=target_id,
                    fencing_token=message.fencing_token,
                )
            )

    def enqueue_request(self, request: ProtocolMessage) -> None:
        """Append a protocol request to the deterministic FIFO authority queue."""
        if not isinstance(request, ProtocolMessage):
            raise TypeError("request must be a ProtocolMessage")
        self._fifo_queue.append(request)

    def process_fifo_requests(
        self,
        requests: Sequence[ProtocolMessage] | None = None,
    ) -> list[dict[str, Any]]:
        """Serialize and execute simultaneous requests in strict FIFO arrival order."""
        if requests is not None:
            for req in requests:
                self.enqueue_request(req)

        results: list[dict[str, Any]] = []
        while self._fifo_queue:
            req = self._fifo_queue.popleft()
            results.append(self._dispatch_message(req))
        return results

    def _dispatch_message(self, req: ProtocolMessage) -> dict[str, Any]:
        try:
            if req.type == "READ_REQUEST":
                fetched = self.fetch(req.agent_id, req.artifact_id)
                return {
                    "status": "ok",
                    "type": "FETCH_RESPONSE",
                    "agent_id": req.agent_id,
                    "artifact_id": req.artifact_id,
                    "version": fetched.metadata.version,
                    "transfer_tokens": fetched.transfer_tokens,
                    "resulting_state": fetched.resulting_state.value,
                }
            if req.type == "UPGRADE_REQUEST":
                grant = self.upgrade(req.agent_id, req.artifact_id)
                return {
                    "status": "ok",
                    "type": "UPGRADE_GRANT",
                    "agent_id": req.agent_id,
                    "artifact_id": req.artifact_id,
                    "fencing_token": grant.fencing_token,
                }
            if req.type == "WRITE_STAGE":
                if "content" not in req.payload or not isinstance(
                    req.payload["content"], str
                ):
                    raise TypeError(
                        "WRITE_STAGE payload must contain a string 'content' field"
                    )
                content = req.payload["content"]
                size_tokens = req.payload.get("size_tokens")
                ver = self.stage_write(
                    agent_id=req.agent_id,
                    artifact_id=req.artifact_id,
                    fencing_token=req.fencing_token,
                    content=content,
                    size_tokens=size_tokens,
                    vector_clock=req.vector_clock,
                )
                return {
                    "status": "ok",
                    "type": "WRITE_STAGE",
                    "agent_id": req.agent_id,
                    "artifact_id": req.artifact_id,
                    "version": ver,
                }
            if req.type == "COMMIT":
                if "content" in req.payload and not isinstance(
                    req.payload["content"], str
                ):
                    raise TypeError(
                        "COMMIT payload 'content' override must be a string when provided"
                    )
                receipt = self.commit(
                    agent_id=req.agent_id,
                    artifact_id=req.artifact_id,
                    fencing_token=req.fencing_token,
                    vector_clock=req.vector_clock,
                    content_override=req.payload.get("content"),
                    size_tokens_override=req.payload.get("size_tokens"),
                )
                return {
                    "status": "ok",
                    "type": "COMMIT_ACK",
                    "agent_id": req.agent_id,
                    "artifact_id": req.artifact_id,
                    "fencing_token": receipt.fencing_token,
                    "version": receipt.committed_version,
                }
            if req.type == "INVALIDATE":
                self.handle_invalidation_replay(req)
                return {
                    "status": "ok",
                    "type": "INVALIDATE",
                    "agent_id": req.agent_id,
                    "artifact_id": req.artifact_id,
                }
            raise ProtocolViolationError(f"Unsupported request type for dispatch: {req.type!r}")
        except ConflictError as exc:
            return {
                "status": "error",
                "code": exc.code,
                "agent_id": req.agent_id,
                "artifact_id": req.artifact_id,
                "holder_id": exc.holder_id,
                "message": str(exc),
            }
        except StaleLeaseFencingError as exc:
            return {
                "status": "error",
                "code": exc.code,
                "agent_id": req.agent_id,
                "artifact_id": req.artifact_id,
                "provided_token": exc.provided_token,
                "active_token": exc.active_token,
                "message": str(exc),
            }

    def _invalidate_non_invalid_peers(
        self,
        *,
        writer_id: str,
        artifact_id: str,
        fencing_token: int,
        reason: str,
    ) -> tuple[list[str], int]:
        invalidated: list[str] = []
        cost_total = 0
        version = self._registry.get_version(artifact_id)
        vc = self._registry.get_vector_clock(artifact_id)
        now = self.now()
        for peer_id, endpoint in self._agents.items():
            if peer_id == writer_id:
                continue
            peer_slot = self._require_slot(peer_id, artifact_id)
            if peer_slot.state is not MESIState.I:
                inv_rule = lookup_transition(
                    self._strategy.transition_table,
                    peer_slot.state,
                    TransitionEvent.INVALIDATE,
                )
                peer_slot.state = inv_rule.to_state
                peer_slot.active_fencing_token = None
                peer_slot.dirty_write_count = 0
                cost = self._strategy.invalidation_token_cost
                sig = InvalidationSignal(
                    artifact_id=artifact_id,
                    version=version,
                    token_cost=cost,
                    reason=reason,
                    target_agent_id=peer_id,
                    fencing_token=fencing_token,
                )
                self._invalidation_tokens += cost
                self._invalidation_count += 1
                cost_total += cost
                invalidated.append(peer_id)
                if endpoint is not None:
                    endpoint.apply_invalidation(sig)
                if self._event_sink is not None:
                    self._event_sink.publish_signal(sig)
                    self._event_sink.publish_message(
                        ProtocolMessage(
                            type="INVALIDATE",
                            timestamp=now,
                            agent_id=writer_id,
                            artifact_id=artifact_id,
                            version=version,
                            fencing_token=fencing_token,
                            vector_clock=vc,
                            payload={"target_agent_id": peer_id, "reason": reason},
                        )
                    )
        return invalidated, cost_total

    def _record_version(self, artifact_id: str, version: int) -> None:
        hist = self._version_history.setdefault(artifact_id, [])
        if not hist or hist[-1] != version:
            hist.append(version)

    def _require_slot(self, agent_id: str, artifact_id: str) -> CacheEntry:
        if agent_id not in self._agents:
            raise KeyError(f"Unregistered agent_id: {agent_id!r}")
        if not self._registry.contains(artifact_id):
            raise KeyError(f"Unregistered artifact_id: {artifact_id!r}")
        key = (agent_id, artifact_id)
        if key not in self._directory:
            meta = self._registry.get_metadata(artifact_id)
            self._directory[key] = CacheEntry(
                artifact_id=artifact_id,
                state=MESIState.I,
                size_tokens=meta.size_tokens,
            )
        return self._directory[key]
