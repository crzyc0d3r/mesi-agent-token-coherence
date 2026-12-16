"""Vector clocks, monotonic version counters, and fencing token generators."""

from __future__ import annotations

import json
from types import MappingProxyType
from typing import Mapping


def _validate_non_negative_int(value: object, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field_name} must be an integer, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{field_name} must be non-negative, got {value}")
    return value


class VectorClock:
    """Immutable logical vector clock supporting causal ordering and elementwise merge."""

    __slots__ = ("_clock",)

    def __init__(self, counts: Mapping[str, int] | None = None) -> None:
        normalized: dict[str, int] = {}
        if counts is not None:
            if not isinstance(counts, Mapping):
                raise TypeError("VectorClock counts must be a mapping of agent_id -> int")
            for agent_id, raw_count in counts.items():
                if not isinstance(agent_id, str) or not agent_id.strip():
                    raise ValueError("VectorClock agent_id keys must be non-empty strings")
                count = _validate_non_negative_int(raw_count, f"count[{agent_id!r}]")
                if count > 0:
                    normalized[agent_id] = count
        self._clock: Mapping[str, int] = MappingProxyType(dict(sorted(normalized.items())))

    def get(self, agent_id: str) -> int:
        """Return logical timestamp for ``agent_id`` (defaults to ``0``)."""
        if not isinstance(agent_id, str) or not agent_id.strip():
            raise ValueError("agent_id must be a non-empty string")
        return self._clock.get(agent_id, 0)

    def __getitem__(self, agent_id: str) -> int:
        return self.get(agent_id)

    def increment(self, agent_id: str) -> VectorClock:
        """Return a new ``VectorClock`` with ``vc[agent_id] + 1``."""
        if not isinstance(agent_id, str) or not agent_id.strip():
            raise ValueError("agent_id must be a non-empty string")
        updated = dict(self._clock)
        updated[agent_id] = updated.get(agent_id, 0) + 1
        return VectorClock(updated)

    def merge(self, other: VectorClock) -> VectorClock:
        """Return ``max_elementwise(self, other)`` as a new ``VectorClock``."""
        if not isinstance(other, VectorClock):
            raise TypeError(f"Expected VectorClock, got {type(other).__name__}")
        merged: dict[str, int] = dict(self._clock)
        for agent_id, other_val in other._clock.items():
            if other_val > merged.get(agent_id, 0):
                merged[agent_id] = other_val
        return VectorClock(merged)

    @classmethod
    def max_elementwise(cls, left: VectorClock, right: VectorClock) -> VectorClock:
        """Elementwise maximum merge ``max_elementwise(left, right)``."""
        return left.merge(right)

    def happens_before(self, other: VectorClock) -> bool:
        """Return True iff ``self < other`` in causal partial order."""
        if not isinstance(other, VectorClock):
            raise TypeError(f"Expected VectorClock, got {type(other).__name__}")
        keys = set(self._clock.keys()) | set(other._clock.keys())
        strictly_less = False
        for key in keys:
            lhs = self._clock.get(key, 0)
            rhs = other._clock.get(key, 0)
            if lhs > rhs:
                return False
            if lhs < rhs:
                strictly_less = True
        return strictly_less

    def happens_after(self, other: VectorClock) -> bool:
        """Return True iff ``other < self`` in causal partial order."""
        if not isinstance(other, VectorClock):
            raise TypeError(f"Expected VectorClock, got {type(other).__name__}")
        return other.happens_before(self)

    def concurrent_with(self, other: VectorClock) -> bool:
        """Return True iff ``self`` and ``other`` are causally incomparable."""
        if not isinstance(other, VectorClock):
            raise TypeError(f"Expected VectorClock, got {type(other).__name__}")
        return (
            self != other
            and not self.happens_before(other)
            and not other.happens_before(self)
        )

    def to_dict(self) -> dict[str, int]:
        """Return a fresh mutable dictionary copy of non-zero clock entries."""
        return dict(self._clock)

    def to_json(self) -> str:
        """Serialize vector clock to deterministic JSON."""
        return json.dumps(self.to_dict(), sort_keys=True)

    @classmethod
    def from_dict(cls, data: Mapping[str, int]) -> VectorClock:
        """Construct and validate a ``VectorClock`` from a mapping."""
        if not isinstance(data, Mapping):
            raise TypeError(
                f"VectorClock.from_dict expects a mapping, got {type(data).__name__}"
            )
        return cls(data)

    @classmethod
    def from_json(cls, raw: str) -> VectorClock:
        """Deserialize and validate a ``VectorClock`` from JSON text."""
        if not isinstance(raw, str):
            raise TypeError("raw JSON input must be a string")
        parsed = json.loads(raw)
        if not isinstance(parsed, dict):
            raise ValueError("VectorClock JSON must decode to an object")
        return cls(parsed)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, VectorClock):
            return NotImplemented
        return dict(self._clock) == dict(other._clock)

    def __hash__(self) -> int:
        return hash(tuple(self._clock.items()))

    def __repr__(self) -> str:
        return f"VectorClock({dict(self._clock)!r})"


class MonotonicVersionCounter:
    """Strictly non-decreasing integer artifact version counter."""

    def __init__(self, initial: int = 0) -> None:
        self._value = _validate_non_negative_int(initial, "initial version")

    @property
    def value(self) -> int:
        return self._value

    def increment(self) -> int:
        """Increment version by 1 and return the new version."""
        self._value += 1
        return self._value

    def advance_to(self, target: int) -> int:
        """Advance counter monotonically to ``target``; reject any decrease."""
        validated = _validate_non_negative_int(target, "target version")
        if validated < self._value:
            raise ValueError(
                f"MonotonicVersion violation: cannot decrease version from {self._value} to {validated}"
            )
        self._value = validated
        return self._value


class FencingTokenGenerator:
    """Strictly monotonically increasing positive integer fencing token issuer."""

    def __init__(self, start_after: int = 0) -> None:
        self._current = _validate_non_negative_int(start_after, "start_after")

    @property
    def current(self) -> int:
        return self._current

    def next_token(self) -> int:
        """Issue next unique positive fencing token."""
        self._current += 1
        return self._current

    @staticmethod
    def matches_active(active_token: int | None, candidate_token: int | None) -> bool:
        """Return True iff ``candidate_token`` matches a currently active positive fencing token."""
        if active_token is None or candidate_token is None:
            return False
        if isinstance(active_token, bool) or isinstance(candidate_token, bool):
            return False
        if not isinstance(active_token, int) or not isinstance(candidate_token, int):
            return False
        return active_token > 0 and active_token == candidate_token
