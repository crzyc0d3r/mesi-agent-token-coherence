"""Per-agent MESI artifact cache, runtime wrapper, and deterministic event bus."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from .clock import VectorClock
from .coordinator import CommitReceipt, CoordinatorService, FetchPayload, UpgradeGrant
from .states import MESIState, WRITER_STATES, validity_predicate
from .types import (
    ArtifactMetadata,
    CacheEntry,
    InvalidationSignal,
    ProtocolMessage,
    compute_sha256,
)


@dataclass(frozen=True)
class ReadResult:
    """Outcome of an ``AgentRuntime.read`` operation."""

    agent_id: str
    artifact_id: str
    content: str
    version: int
    state: MESIState
    cache_hit: bool
    sync_tokens: int
    last_sync_step: int
    vector_clock: VectorClock


class InMemoryEventBus:
    """Deterministic in-memory message & signal bus with replay support."""

    def __init__(self) -> None:
        self._messages: list[ProtocolMessage] = []
        self._signals: list[InvalidationSignal] = []
        self._subscribers: dict[str, Callable[[ProtocolMessage], None]] = {}
        self._signal_subscribers: dict[str, Callable[[InvalidationSignal], None]] = {}

    def subscribe(
        self,
        agent_id: str,
        *,
        on_message: Callable[[ProtocolMessage], None] | None = None,
        on_signal: Callable[[InvalidationSignal], None] | None = None,
    ) -> None:
        if not isinstance(agent_id, str) or not agent_id.strip():
            raise ValueError("agent_id must be a non-empty string")
        if on_message is not None:
            self._subscribers[agent_id] = on_message
        if on_signal is not None:
            self._signal_subscribers[agent_id] = on_signal

    def publish_message(self, message: ProtocolMessage) -> None:
        if not isinstance(message, ProtocolMessage):
            raise TypeError("message must be a ProtocolMessage")
        self._messages.append(message)
        for handler in list(self._subscribers.values()):
            handler(message)

    def publish_signal(self, signal: InvalidationSignal) -> None:
        if not isinstance(signal, InvalidationSignal):
            raise TypeError("signal must be an InvalidationSignal")
        self._signals.append(signal)
        if signal.target_agent_id is not None:
            target = self._signal_subscribers.get(signal.target_agent_id)
            if target is not None:
                target(signal)
        else:
            for handler in list(self._signal_subscribers.values()):
                handler(signal)

    def replay_message(
        self,
        message: ProtocolMessage,
        coordinator: CoordinatorService | None = None,
    ) -> dict[str, Any] | None:
        """Deliver a duplicate/replayed message to subscribers and optional coordinator."""
        self.publish_message(message)
        if coordinator is not None:
            if message.type == "INVALIDATE":
                coordinator.handle_invalidation_replay(message)
                return {"replayed": "INVALIDATE", "artifact_id": message.artifact_id}
            if message.type == "COMMIT":
                content_override = (
                    message.payload["content"]
                    if "content" in message.payload
                    else None
                )
                if content_override is not None and not isinstance(
                    content_override, str
                ):
                    raise TypeError("COMMIT payload 'content' must be a string")
                receipt = coordinator.commit(
                    agent_id=message.agent_id,
                    artifact_id=message.artifact_id,
                    fencing_token=message.fencing_token,
                    vector_clock=message.vector_clock,
                    content_override=content_override,
                    size_tokens_override=message.payload.get("size_tokens"),
                )
                return {
                    "replayed": "COMMIT",
                    "artifact_id": receipt.artifact_id,
                    "committed_version": receipt.committed_version,
                    "fencing_token": receipt.fencing_token,
                }
        return None

    def messages(self) -> list[ProtocolMessage]:
        """Return a defensive list copy of published protocol messages."""
        return list(self._messages)

    def signals(self) -> list[InvalidationSignal]:
        """Return a defensive list copy of published invalidation signals."""
        return list(self._signals)


class ArtifactCache:
    """Per-agent local cache mapping ``artifact_id -> CacheEntry``."""

    def __init__(self, agent_id: str) -> None:
        if not isinstance(agent_id, str) or not agent_id.strip():
            raise ValueError("agent_id must be a non-empty string")
        self._agent_id = agent_id
        self._entries: dict[str, CacheEntry] = {}

    @property
    def agent_id(self) -> str:
        return self._agent_id

    def get_entry(self, artifact_id: str) -> CacheEntry:
        """Return a defensive copy of the cache entry (defaults to ``I`` if unseen)."""
        entry = self._entries.get(artifact_id)
        if entry is None:
            return CacheEntry(artifact_id=artifact_id, state=MESIState.I)
        return entry.clone()

    def get_state(self, artifact_id: str) -> MESIState:
        entry = self._entries.get(artifact_id)
        return MESIState.I if entry is None else entry.state

    def is_valid(self, artifact_id: str) -> bool:
        return validity_predicate(self.get_state(artifact_id)) == 1

    def put_fetched(
        self,
        *,
        artifact_id: str,
        content: str,
        metadata: ArtifactMetadata,
        step: int,
        timestamp: float,
    ) -> CacheEntry:
        entry = CacheEntry(
            artifact_id=artifact_id,
            state=MESIState.S,
            content=content,
            checksum=metadata.checksum,
            size_tokens=metadata.size_tokens,
            last_sync_version=metadata.version,
            last_sync_step=step,
            local_read_count=0,
            cached_at_step=step,
            cached_at_time=timestamp,
            active_fencing_token=None,
            dirty_write_count=0,
        )
        self._entries[artifact_id] = entry
        return entry.clone()

    def mark_upgraded(self, artifact_id: str, fencing_token: int, step: int) -> CacheEntry:
        entry = self._require(artifact_id)
        entry.state = MESIState.E
        entry.active_fencing_token = fencing_token
        entry.last_sync_step = step
        return entry.clone()

    def stage_local_write(
        self,
        *,
        artifact_id: str,
        content: str,
        size_tokens: int,
        version: int,
        step: int,
    ) -> CacheEntry:
        entry = self._require(artifact_id)
        entry.state = MESIState.M
        entry.content = content
        entry.checksum = compute_sha256(content)
        entry.size_tokens = size_tokens
        entry.last_sync_version = version
        entry.last_sync_step = step
        entry.dirty_write_count += 1
        return entry.clone()

    def mark_committed(
        self,
        *,
        artifact_id: str,
        committed_version: int,
        checksum: str,
        step: int,
        timestamp: float,
        content: str | None = None,
        size_tokens: int | None = None,
    ) -> CacheEntry:
        entry = self._require(artifact_id)
        entry.state = MESIState.S
        if content is not None:
            entry.content = content
        if size_tokens is not None:
            entry.size_tokens = size_tokens
        entry.checksum = checksum
        entry.last_sync_version = committed_version
        entry.last_sync_step = step
        entry.cached_at_step = step
        entry.cached_at_time = timestamp
        entry.local_read_count = 0
        entry.active_fencing_token = None
        entry.dirty_write_count = 0
        return entry.clone()

    def invalidate(self, artifact_id: str) -> CacheEntry:
        """Idempotently transition local entry ``-> I``."""
        entry = self._entries.get(artifact_id)
        if entry is None:
            entry = CacheEntry(artifact_id=artifact_id, state=MESIState.I)
            self._entries[artifact_id] = entry
            return entry.clone()
        entry.state = MESIState.I
        entry.active_fencing_token = None
        entry.dirty_write_count = 0
        return entry.clone()

    def record_hit(
        self,
        artifact_id: str,
        *,
        current_step: int,
        refresh_sync_step: bool,
    ) -> CacheEntry:
        entry = self._require(artifact_id)
        entry.local_read_count += 1
        if refresh_sync_step:
            entry.last_sync_step = current_step
        return entry.clone()

    def snapshot(self) -> dict[str, CacheEntry]:
        return {aid: entry.clone() for aid, entry in self._entries.items()}

    def _require(self, artifact_id: str) -> CacheEntry:
        if artifact_id not in self._entries:
            self._entries[artifact_id] = CacheEntry(
                artifact_id=artifact_id,
                state=MESIState.I,
            )
        return self._entries[artifact_id]


class AgentRuntime:
    """Agent runtime binding local ``ArtifactCache``, ``VectorClock``, and authority."""

    def __init__(
        self,
        agent_id: str,
        coordinator: CoordinatorService,
        bus: InMemoryEventBus | None = None,
        *,
        step_hook: Callable[[str, str, dict[str, Any]], None] | None = None,
    ) -> None:
        if not isinstance(agent_id, str) or not agent_id.strip():
            raise ValueError("agent_id must be a non-empty string")
        if not isinstance(coordinator, CoordinatorService):
            raise TypeError("coordinator must be a CoordinatorService instance")
        self._agent_id = agent_id
        self._coordinator = coordinator
        self._bus = bus
        self._cache = ArtifactCache(agent_id)
        self._vector_clock = VectorClock()
        self._step_hook = step_hook
        self._cache_hits: int = 0
        self._cache_misses: int = 0

        # Register on coordinator BEFORE subscribing to bus so duplicate registration fails cleanly.
        coordinator.register_agent(agent_id, endpoint=self)
        if bus is not None:
            coordinator.attach_event_sink(bus)
            bus.subscribe(
                agent_id,
                on_message=self._on_bus_message,
                on_signal=self.apply_invalidation,
            )

    @property
    def agent_id(self) -> str:
        return self._agent_id

    @property
    def cache(self) -> ArtifactCache:
        return self._cache

    @property
    def vector_clock(self) -> VectorClock:
        return self._vector_clock

    @property
    def cache_hits(self) -> int:
        return self._cache_hits

    @property
    def cache_misses(self) -> int:
        return self._cache_misses

    def get_state(self, artifact_id: str) -> MESIState:
        self._coordinator.check_expired_leases()
        self._coordinator.expire_strategy_entries()
        return self._cache.get_state(artifact_id)

    def get_cache_entry(self, artifact_id: str) -> CacheEntry:
        self._coordinator.check_expired_leases()
        self._coordinator.expire_strategy_entries()
        return self._cache.get_entry(artifact_id)

    def apply_invalidation(self, signal: InvalidationSignal) -> None:
        if signal.target_agent_id is not None and signal.target_agent_id != self._agent_id:
            return
        self._cache.invalidate(signal.artifact_id)

    def apply_broadcast_sync(
        self,
        *,
        artifact_id: str,
        content: str,
        metadata: ArtifactMetadata,
        vector_clock: VectorClock,
        step: int,
        timestamp: float,
    ) -> None:
        self._cache.put_fetched(
            artifact_id=artifact_id,
            content=content,
            metadata=metadata,
            step=step,
            timestamp=timestamp,
        )
        self._vector_clock = self._vector_clock.merge(vector_clock)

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
    ) -> None:
        self._vector_clock = self._vector_clock.merge(vector_clock)
        if resulting_state is MESIState.S:
            self._cache.put_fetched(
                artifact_id=artifact_id,
                content=content,
                metadata=metadata,
                step=step,
                timestamp=timestamp,
            )
        else:
            self._cache.invalidate(artifact_id)

    def apply_upgrade_sync(
        self,
        *,
        artifact_id: str,
        fencing_token: int,
        step: int,
    ) -> None:
        self._cache.mark_upgraded(artifact_id, fencing_token, step)

    def apply_write_sync(
        self,
        *,
        artifact_id: str,
        content: str,
        size_tokens: int,
        version: int,
        step: int,
        vector_clock: VectorClock | None,
    ) -> None:
        if vector_clock is not None:
            self._vector_clock = self._vector_clock.merge(vector_clock)
        self._cache.stage_local_write(
            artifact_id=artifact_id,
            content=content,
            size_tokens=size_tokens,
            version=version,
            step=step,
        )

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
    ) -> None:
        self._vector_clock = self._vector_clock.merge(vector_clock)
        self._cache.mark_committed(
            artifact_id=artifact_id,
            committed_version=committed_version,
            checksum=checksum,
            step=step,
            timestamp=timestamp,
            content=content,
            size_tokens=size_tokens,
        )

    def _on_bus_message(self, message: ProtocolMessage) -> None:
        if message.type != "INVALIDATE":
            return
        target = message.payload.get("target_agent_id", message.agent_id)
        if target != self._agent_id:
            return

        entry = self._cache.get_entry(message.artifact_id)
        if entry.state in WRITER_STATES and entry.active_fencing_token is not None:
            if (
                message.fencing_token is None
                or message.fencing_token <= entry.active_fencing_token
            ):
                return
        if entry.state is MESIState.I:
            return
        if entry.state is MESIState.S:
            if message.version > 0 and entry.last_sync_version >= message.version:
                return
            if message.version == 0 and entry.last_sync_version > 0:
                return
        self._cache.invalidate(message.artifact_id)

    def fetch(self, artifact_id: str) -> FetchPayload:
        """Pull canonical committed artifact from authority."""
        payload = self._coordinator.fetch(self._agent_id, artifact_id)
        if self._step_hook is not None:
            self._step_hook(
                self._agent_id,
                "fetch",
                {
                    "artifact_id": artifact_id,
                    "version": payload.metadata.version,
                    "transfer_tokens": payload.transfer_tokens,
                },
            )
        return payload

    def read(self, artifact_id: str) -> ReadResult:
        """Read artifact at 0 sync tokens if valid ``{M, E, S}``, or Fetch ``|d|`` if ``I``."""
        self._coordinator.check_expired_leases()
        self._coordinator.expire_strategy_entries()

        state = self._cache.get_state(artifact_id)
        current_step = self._coordinator.current_step

        if validity_predicate(state) == 1:
            self._cache_hits += 1
            self._vector_clock = self._vector_clock.increment(self._agent_id)
            entry_before = self._cache.get_entry(artifact_id)
            canonical_version = self._coordinator.get_artifact_version(artifact_id)
            refresh_step = entry_before.last_sync_version == canonical_version
            updated = self._cache.record_hit(
                artifact_id,
                current_step=current_step,
                refresh_sync_step=refresh_step,
            )
            self._coordinator.record_local_read(
                self._agent_id,
                artifact_id,
                updated.last_sync_step,
                updated.local_read_count,
            )
            result = ReadResult(
                agent_id=self._agent_id,
                artifact_id=artifact_id,
                content=updated.content or "",
                version=updated.last_sync_version,
                state=state,
                cache_hit=True,
                sync_tokens=0,
                last_sync_step=updated.last_sync_step,
                vector_clock=self._vector_clock,
            )
            if self._step_hook is not None:
                self._step_hook(
                    self._agent_id,
                    "read_hit",
                    {
                        "artifact_id": artifact_id,
                        "version": result.version,
                        "sync_tokens": 0,
                    },
                )
            return result

        # State I -> execute Fetch miss fill, then increment local causal clock.
        fetched = self.fetch(artifact_id)
        self._cache_misses += 1
        self._vector_clock = self._vector_clock.increment(self._agent_id)
        entry_after = self._cache.get_entry(artifact_id)
        last_step = (
            entry_after.last_sync_step
            if fetched.resulting_state is MESIState.S
            else current_step
        )
        result = ReadResult(
            agent_id=self._agent_id,
            artifact_id=artifact_id,
            content=fetched.content,
            version=fetched.metadata.version,
            state=entry_after.state,
            cache_hit=False,
            sync_tokens=fetched.transfer_tokens,
            last_sync_step=last_step,
            vector_clock=self._vector_clock,
        )
        if self._step_hook is not None:
            self._step_hook(
                self._agent_id,
                "read_miss",
                {
                    "artifact_id": artifact_id,
                    "version": result.version,
                    "sync_tokens": result.sync_tokens,
                },
            )
        return result

    def upgrade(self, artifact_id: str) -> UpgradeGrant:
        """Request exclusive write authority ``S -> E``; transitions ``-> I`` on conflict."""
        grant = self._coordinator.upgrade(self._agent_id, artifact_id)
        if self._step_hook is not None:
            self._step_hook(
                self._agent_id,
                "upgrade",
                {
                    "artifact_id": artifact_id,
                    "fencing_token": grant.fencing_token,
                },
            )
        return grant

    def write(
        self,
        artifact_id: str,
        content: str,
        *,
        size_tokens: int | None = None,
        fencing_token: int | None = None,
    ) -> int:
        """Write modified artifact content under active exclusive lease (``E/M -> M``)."""
        entry = self._cache.get_entry(artifact_id)
        token = fencing_token if fencing_token is not None else entry.active_fencing_token
        next_vc = self._vector_clock.increment(self._agent_id)
        version = self._coordinator.stage_write(
            agent_id=self._agent_id,
            artifact_id=artifact_id,
            fencing_token=token,
            content=content,
            size_tokens=size_tokens,
            vector_clock=next_vc,
        )
        if self._step_hook is not None:
            self._step_hook(
                self._agent_id,
                "write",
                {
                    "artifact_id": artifact_id,
                    "version": version,
                    "fencing_token": token,
                },
            )
        return version

    def commit(
        self,
        artifact_id: str,
        *,
        fencing_token: int | None = None,
    ) -> CommitReceipt:
        """Commit staged write ``M -> S``, persist to authority, and release writer lock."""
        entry = self._cache.get_entry(artifact_id)
        token = fencing_token if fencing_token is not None else entry.active_fencing_token
        receipt = self._coordinator.commit(
            agent_id=self._agent_id,
            artifact_id=artifact_id,
            fencing_token=token,
            vector_clock=self._vector_clock,
        )
        if self._step_hook is not None:
            self._step_hook(
                self._agent_id,
                "commit",
                {
                    "artifact_id": artifact_id,
                    "committed_version": receipt.committed_version,
                    "fencing_token": receipt.fencing_token,
                },
            )
        return receipt
