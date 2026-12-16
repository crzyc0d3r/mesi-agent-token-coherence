"""Protocol metadata, cache entries, message envelopes, signals, and exceptions."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
import hashlib
import json
import math
from types import MappingProxyType
from typing import Any, Mapping

from .clock import VectorClock
from .states import MESIState


class CoherenceError(Exception):
    """Base error for MESI artifact cache coherence protocol exceptions."""

    code: str = "COHERENCE_ERROR"


class ProtocolViolationError(CoherenceError):
    """Raised when an operation violates MESI state preconditions or monotonic invariants."""

    code: str = "PROTOCOL_VIOLATION"


class ConflictError(CoherenceError):
    """Raised on Upgrade contention when another agent holds an active writer lock."""

    code: str = "UPGRADE_CONFLICT"

    def __init__(
        self,
        message: str,
        *,
        artifact_id: str,
        requester_id: str,
        holder_id: str | None = None,
    ) -> None:
        super().__init__(message)
        self.artifact_id = artifact_id
        self.requester_id = requester_id
        self.holder_id = holder_id


class StaleLeaseFencingError(CoherenceError):
    """Raised when a Commit carries an expired, unknown, or mismatched fencing token."""

    code: str = "STALE_LEASE_FENCING"

    def __init__(
        self,
        message: str,
        *,
        artifact_id: str,
        agent_id: str,
        provided_token: int | None,
        active_token: int | None,
    ) -> None:
        super().__init__(message)
        self.artifact_id = artifact_id
        self.agent_id = agent_id
        self.provided_token = provided_token
        self.active_token = active_token


def compute_sha256(content: str) -> str:
    """Return lowercase hexadecimal SHA-256 digest of UTF-8 ``content``."""
    if not isinstance(content, str):
        raise TypeError(f"content must be a string, got {type(content).__name__}")
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def _validate_non_empty_str(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")
    return value


def _validate_non_negative_int(value: object, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field_name} must be an integer, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{field_name} must be >= 0, got {value}")
    return value


def _is_sha256_hex(digest: str) -> bool:
    return (
        isinstance(digest, str)
        and len(digest) == 64
        and all(ch in "0123456789abcdef" for ch in digest)
    )


@dataclass(frozen=True)
class ArtifactMetadata:
    """Immutable metadata record for an externalized shared artifact."""

    artifact_id: str
    version: int
    checksum: str
    size_tokens: int
    last_modified_by: str

    def __post_init__(self) -> None:
        _validate_non_empty_str(self.artifact_id, "artifact_id")
        _validate_non_negative_int(self.version, "version")
        _validate_non_negative_int(self.size_tokens, "size_tokens")
        _validate_non_empty_str(self.last_modified_by, "last_modified_by")
        if not _is_sha256_hex(self.checksum):
            raise ValueError("checksum must be a 64-character lowercase hex SHA-256 digest")

    @classmethod
    def from_content(
        cls,
        *,
        artifact_id: str,
        content: str,
        version: int,
        size_tokens: int,
        last_modified_by: str,
    ) -> ArtifactMetadata:
        """Create validated metadata with SHA-256 checksum derived from ``content``."""
        return cls(
            artifact_id=artifact_id,
            version=version,
            checksum=compute_sha256(content),
            size_tokens=size_tokens,
            last_modified_by=last_modified_by,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "artifact_id": self.artifact_id,
            "version": self.version,
            "checksum": self.checksum,
            "size_tokens": self.size_tokens,
            "last_modified_by": self.last_modified_by,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ArtifactMetadata:
        if not isinstance(data, Mapping):
            raise TypeError("ArtifactMetadata.from_dict expects a mapping")
        required = {"artifact_id", "version", "checksum", "size_tokens", "last_modified_by"}
        missing = required - set(data.keys())
        if missing:
            raise ValueError(f"Missing ArtifactMetadata fields: {sorted(missing)}")
        return cls(
            artifact_id=data["artifact_id"],
            version=data["version"],
            checksum=data["checksum"],
            size_tokens=data["size_tokens"],
            last_modified_by=data["last_modified_by"],
        )


@dataclass
class CacheEntry:
    """Per-agent local MESI cache slot for a single artifact."""

    artifact_id: str
    state: MESIState = MESIState.I
    content: str | None = None
    checksum: str | None = None
    size_tokens: int = 0
    last_sync_version: int = 0
    last_sync_step: int = 0
    local_read_count: int = 0
    cached_at_step: int = 0
    cached_at_time: float = 0.0
    active_fencing_token: int | None = None
    dirty_write_count: int = 0

    def __post_init__(self) -> None:
        _validate_non_empty_str(self.artifact_id, "artifact_id")
        if not isinstance(self.state, MESIState):
            raise TypeError(f"state must be MESIState, got {type(self.state).__name__}")
        _validate_non_negative_int(self.size_tokens, "size_tokens")
        _validate_non_negative_int(self.last_sync_version, "last_sync_version")
        _validate_non_negative_int(self.last_sync_step, "last_sync_step")
        _validate_non_negative_int(self.local_read_count, "local_read_count")
        _validate_non_negative_int(self.cached_at_step, "cached_at_step")
        _validate_non_negative_int(self.dirty_write_count, "dirty_write_count")
        if isinstance(self.cached_at_time, bool) or not isinstance(
            self.cached_at_time, (int, float)
        ):
            raise TypeError("cached_at_time must be numeric")
        if not math.isfinite(float(self.cached_at_time)):
            raise ValueError("cached_at_time must be finite")

    def clone(self) -> CacheEntry:
        """Return an independent defensive copy of this cache entry."""
        return CacheEntry(
            artifact_id=self.artifact_id,
            state=self.state,
            content=self.content,
            checksum=self.checksum,
            size_tokens=self.size_tokens,
            last_sync_version=self.last_sync_version,
            last_sync_step=self.last_sync_step,
            local_read_count=self.local_read_count,
            cached_at_step=self.cached_at_step,
            cached_at_time=self.cached_at_time,
            active_fencing_token=self.active_fencing_token,
            dirty_write_count=self.dirty_write_count,
        )


@dataclass(frozen=True)
class InvalidationSignal:
    """Lightweight bus invalidation or version-update signal (default 12 tokens)."""

    artifact_id: str
    version: int
    token_cost: int = 12
    reason: str = "invalidate"
    target_agent_id: str | None = None
    fencing_token: int | None = None

    def __post_init__(self) -> None:
        _validate_non_empty_str(self.artifact_id, "artifact_id")
        _validate_non_negative_int(self.version, "version")
        _validate_non_negative_int(self.token_cost, "token_cost")
        _validate_non_empty_str(self.reason, "reason")
        if self.target_agent_id is not None:
            _validate_non_empty_str(self.target_agent_id, "target_agent_id")
        if self.fencing_token is not None:
            token = _validate_non_negative_int(self.fencing_token, "fencing_token")
            if token <= 0:
                raise ValueError("fencing_token must be positive when provided")


def _freeze_payload(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("ProtocolMessage payload cannot contain NaN or Inf floats")
        return value
    if isinstance(value, Mapping):
        frozen_dict: dict[str, Any] = {}
        for k, v in value.items():
            if not isinstance(k, str):
                raise TypeError(
                    f"ProtocolMessage payload keys must be strings, got {type(k).__name__}"
                )
            frozen_dict[k] = _freeze_payload(v)
        return MappingProxyType(frozen_dict)
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_payload(item) for item in value)
    raise TypeError(
        f"Unsupported non-JSON value in ProtocolMessage payload: {type(value).__name__}"
    )


def _thaw_payload(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {k: _thaw_payload(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return [_thaw_payload(item) for item in value]
    return copy.deepcopy(value)


ALLOWED_MESSAGE_TYPES: frozenset[str] = frozenset(
    {
        "READ_REQUEST",
        "FETCH_RESPONSE",
        "UPGRADE_REQUEST",
        "UPGRADE_GRANT",
        "UPGRADE_CONFLICT",
        "WRITE_STAGE",
        "COMMIT",
        "COMMIT_ACK",
        "INVALIDATE",
        "VERSION_UPDATE",
        "LEASE_EXPIRED",
        "BROADCAST_SYNC",
    }
)


@dataclass(frozen=True)
class ProtocolMessage:
    """Canonical coherence protocol JSON message envelope."""

    type: str
    timestamp: float
    agent_id: str
    artifact_id: str
    version: int
    fencing_token: int | None = None
    vector_clock: VectorClock = field(default_factory=VectorClock)
    payload: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _validate_non_empty_str(self.type, "type")
        if self.type not in ALLOWED_MESSAGE_TYPES:
            raise ValueError(f"Unsupported ProtocolMessage type: {self.type!r}")
        if isinstance(self.timestamp, bool) or not isinstance(self.timestamp, (int, float)):
            raise TypeError("timestamp must be a finite number")
        if not math.isfinite(float(self.timestamp)) or float(self.timestamp) < 0.0:
            raise ValueError("timestamp must be a non-negative finite number")
        _validate_non_empty_str(self.agent_id, "agent_id")
        _validate_non_empty_str(self.artifact_id, "artifact_id")
        _validate_non_negative_int(self.version, "version")
        if self.fencing_token is not None:
            token = _validate_non_negative_int(self.fencing_token, "fencing_token")
            if token <= 0:
                raise ValueError("fencing_token must be positive when present")
        if not isinstance(self.vector_clock, VectorClock):
            raise TypeError("vector_clock must be a VectorClock instance")
        if not isinstance(self.payload, Mapping):
            raise TypeError("payload must be a mapping")
        object.__setattr__(self, "timestamp", float(self.timestamp))
        object.__setattr__(self, "payload", _freeze_payload(dict(self.payload)))

    def to_dict(self) -> dict[str, Any]:
        """Convert envelope to JSON-serializable dict with defensive copies."""
        return {
            "type": self.type,
            "timestamp": self.timestamp,
            "agent_id": self.agent_id,
            "artifact_id": self.artifact_id,
            "version": self.version,
            "fencing_token": self.fencing_token,
            "vector_clock": self.vector_clock.to_dict(),
            "payload": _thaw_payload(self.payload),
        }

    def to_json(self) -> str:
        """Serialize message envelope to strict RFC-8259 JSON string."""
        return json.dumps(self.to_dict(), sort_keys=True, allow_nan=False)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ProtocolMessage:
        """Validate and construct ``ProtocolMessage`` from dictionary."""
        if not isinstance(data, Mapping):
            raise TypeError("ProtocolMessage.from_dict expects a mapping")
        required = {
            "type",
            "timestamp",
            "agent_id",
            "artifact_id",
            "version",
            "fencing_token",
            "vector_clock",
            "payload",
        }
        missing = required - set(data.keys())
        if missing:
            raise ValueError(f"Missing ProtocolMessage fields: {sorted(missing)}")
        raw_vc = data["vector_clock"]
        vc = raw_vc if isinstance(raw_vc, VectorClock) else VectorClock.from_dict(raw_vc)
        return cls(
            type=data["type"],
            timestamp=data["timestamp"],
            agent_id=data["agent_id"],
            artifact_id=data["artifact_id"],
            version=data["version"],
            fencing_token=data["fencing_token"],
            vector_clock=vc,
            payload=data["payload"],
        )

    @classmethod
    def from_json(cls, raw: str) -> ProtocolMessage:
        """Deserialize and validate ``ProtocolMessage`` from JSON string."""
        if not isinstance(raw, str):
            raise TypeError("ProtocolMessage JSON input must be a string")
        parsed = json.loads(raw)
        if not isinstance(parsed, dict):
            raise ValueError("ProtocolMessage JSON must decode to an object")
        return cls.from_dict(parsed)
