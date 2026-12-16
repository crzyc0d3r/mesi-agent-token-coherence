"""Pluggable MESI invalidation and synchronization strategies."""

from __future__ import annotations

from abc import ABC, abstractmethod
import math
from typing import Mapping

from .states import (
    EAGER_TRANSITION_TABLE,
    LAZY_TRANSITION_TABLE,
    MESIState,
    TransitionEvent,
    TransitionRule,
)
from .types import CacheEntry


def _validate_invalidation_cost(cost: int) -> int:
    if isinstance(cost, bool) or not isinstance(cost, int):
        raise TypeError("invalidation_token_cost must be an integer")
    if cost < 0:
        raise ValueError("invalidation_token_cost must be >= 0")
    return cost


def _validate_positive_timeout(timeout: float, field_name: str) -> float:
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
        raise TypeError(f"{field_name} must be a positive number")
    val = float(timeout)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"{field_name} must be finite and > 0, got {timeout}")
    return val


class SyncStrategy(ABC):
    """Abstract interface for artifact cache coherence synchronization strategies."""

    def __init__(
        self,
        *,
        name: str,
        invalidation_token_cost: int = 12,
        lease_timeout_seconds: float = 30.0,
    ) -> None:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Strategy name must be a non-empty string")
        self._name = name
        self._invalidation_token_cost = _validate_invalidation_cost(invalidation_token_cost)
        self._lease_timeout_seconds = _validate_positive_timeout(
            lease_timeout_seconds, "lease_timeout_seconds"
        )

    @property
    def name(self) -> str:
        return self._name

    @property
    def invalidation_token_cost(self) -> int:
        return self._invalidation_token_cost

    @property
    def lease_timeout_seconds(self) -> float:
        return self._lease_timeout_seconds

    @property
    @abstractmethod
    def transition_table(
        self,
    ) -> Mapping[tuple[MESIState, TransitionEvent], TransitionRule]:
        """Return the formal MESI transition table governing this strategy."""

    @abstractmethod
    def invalidate_peers_on_upgrade(self) -> bool:
        """Whether Upgrade immediately broadcasts INVALIDATE to peers."""

    @abstractmethod
    def increment_version_on_write(self) -> bool:
        """Whether each Write immediately increments canonical artifactVersion."""

    @abstractmethod
    def invalidate_peers_on_commit(self) -> bool:
        """Whether Commit broadcasts INVALIDATE to active S peers."""

    @abstractmethod
    def check_entry_expired(
        self,
        entry: CacheEntry,
        current_step: int,
        current_time: float,
    ) -> bool:
        """Return True if a cached S entry has expired under strategy policy."""

    def is_broadcast_baseline(self) -> bool:
        """Return True iff this strategy rebroadcasts full artifacts every step."""
        return False


class LazyStrategy(SyncStrategy):
    """Default lazy coherence strategy: lock on Upgrade, deferred invalidation on Commit."""

    def __init__(
        self,
        *,
        name: str = "lazy",
        invalidation_token_cost: int = 12,
        lease_timeout_seconds: float = 30.0,
    ) -> None:
        super().__init__(
            name=name,
            invalidation_token_cost=invalidation_token_cost,
            lease_timeout_seconds=lease_timeout_seconds,
        )

    @property
    def transition_table(
        self,
    ) -> Mapping[tuple[MESIState, TransitionEvent], TransitionRule]:
        return LAZY_TRANSITION_TABLE

    def invalidate_peers_on_upgrade(self) -> bool:
        return False

    def increment_version_on_write(self) -> bool:
        return False

    def invalidate_peers_on_commit(self) -> bool:
        return True

    def check_entry_expired(
        self,
        entry: CacheEntry,
        current_step: int,
        current_time: float,
    ) -> bool:
        return False


class EagerStrategy(SyncStrategy):
    """Eager coherence strategy: immediate peer invalidation on Upgrade and Write."""

    def __init__(
        self,
        *,
        name: str = "eager",
        invalidation_token_cost: int = 12,
        lease_timeout_seconds: float = 30.0,
    ) -> None:
        super().__init__(
            name=name,
            invalidation_token_cost=invalidation_token_cost,
            lease_timeout_seconds=lease_timeout_seconds,
        )

    @property
    def transition_table(
        self,
    ) -> Mapping[tuple[MESIState, TransitionEvent], TransitionRule]:
        return EAGER_TRANSITION_TABLE

    def invalidate_peers_on_upgrade(self) -> bool:
        return True

    def increment_version_on_write(self) -> bool:
        return True

    def invalidate_peers_on_commit(self) -> bool:
        return False

    def check_entry_expired(
        self,
        entry: CacheEntry,
        current_step: int,
        current_time: float,
    ) -> bool:
        return False


class LeaseStrategy(LazyStrategy):
    """Coherence strategy expiring cached Shared entries to Invalid after a TTL."""

    def __init__(
        self,
        *,
        ttl_steps: int | None = 10,
        ttl_seconds: float | None = None,
        invalidation_token_cost: int = 12,
        lease_timeout_seconds: float = 30.0,
    ) -> None:
        if ttl_steps is None and ttl_seconds is None:
            raise ValueError("LeaseStrategy requires ttl_steps and/or ttl_seconds")
        if ttl_steps is not None:
            if isinstance(ttl_steps, bool) or not isinstance(ttl_steps, int):
                raise TypeError("ttl_steps must be a positive integer")
            if ttl_steps <= 0:
                raise ValueError(f"ttl_steps must be > 0, got {ttl_steps}")
        validated_seconds: float | None = None
        if ttl_seconds is not None:
            validated_seconds = _validate_positive_timeout(ttl_seconds, "ttl_seconds")

        label = f"lease_{ttl_steps}s" if ttl_steps is not None else f"lease_{validated_seconds}sec"
        super().__init__(
            name=label,
            invalidation_token_cost=invalidation_token_cost,
            lease_timeout_seconds=lease_timeout_seconds,
        )
        self._ttl_steps = ttl_steps
        self._ttl_seconds = validated_seconds

    @property
    def ttl_steps(self) -> int | None:
        return self._ttl_steps

    @property
    def ttl_seconds(self) -> float | None:
        return self._ttl_seconds

    def check_entry_expired(
        self,
        entry: CacheEntry,
        current_step: int,
        current_time: float,
    ) -> bool:
        if entry.state is not MESIState.S:
            return False
        if self._ttl_steps is not None and (current_step - entry.cached_at_step) >= self._ttl_steps:
            return True
        if (
            self._ttl_seconds is not None
            and (current_time - entry.cached_at_time) >= self._ttl_seconds
        ):
            return True
        return False


class AccessCountStrategy(LazyStrategy):
    """Coherence strategy expiring cached Shared entries after ``k`` local reads."""

    def __init__(
        self,
        *,
        max_reads: int = 8,
        invalidation_token_cost: int = 12,
        lease_timeout_seconds: float = 30.0,
    ) -> None:
        if isinstance(max_reads, bool) or not isinstance(max_reads, int):
            raise TypeError("max_reads must be a positive integer")
        if max_reads < 1:
            raise ValueError(f"max_reads must be >= 1, got {max_reads}")
        super().__init__(
            name=f"access_count_k{max_reads}",
            invalidation_token_cost=invalidation_token_cost,
            lease_timeout_seconds=lease_timeout_seconds,
        )
        self._max_reads = max_reads

    @property
    def max_reads(self) -> int:
        return self._max_reads

    def check_entry_expired(
        self,
        entry: CacheEntry,
        current_step: int,
        current_time: float,
    ) -> bool:
        if entry.state is not MESIState.S:
            return False
        return entry.local_read_count >= self._max_reads


class BroadcastBaseline(SyncStrategy):
    """Baseline strategy rebroadcasting all shared artifacts to every agent each step."""

    def __init__(
        self,
        *,
        invalidation_token_cost: int = 0,
        lease_timeout_seconds: float = 30.0,
    ) -> None:
        super().__init__(
            name="broadcast",
            invalidation_token_cost=invalidation_token_cost,
            lease_timeout_seconds=lease_timeout_seconds,
        )

    @property
    def transition_table(
        self,
    ) -> Mapping[tuple[MESIState, TransitionEvent], TransitionRule]:
        return LAZY_TRANSITION_TABLE

    def invalidate_peers_on_upgrade(self) -> bool:
        return False

    def increment_version_on_write(self) -> bool:
        return False

    def invalidate_peers_on_commit(self) -> bool:
        return False

    def check_entry_expired(
        self,
        entry: CacheEntry,
        current_step: int,
        current_time: float,
    ) -> bool:
        return False

    def is_broadcast_baseline(self) -> bool:
        return True
