"""Formal invariant checker and bounded BFS state-space model checker.

Verifies the core safety invariants of the MESI Artifact Coherence System:
1. ``SWMR`` (SingleWriter): at most one agent holds writer states ``{E, M}`` (and never two ``M``).
2. ``MonotonicVersion``: ``artifactVersion`` never decreases across transitions or lease rollbacks.
3. ``BoundedStaleness`` (matching-unit separation):
   - ``VersionLag``: ``artifactVersion - lastSyncVersion[a] <= K_ver`` for valid cached views.
   - ``StepSinceSync``: ``currentStep - lastSyncStep[a] <= K_steps`` on cache reads and divergent views.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Mapping, Sequence

from .coordinator import CoordinatorService
from .runtime import AgentRuntime
from .states import MESIState, WRITER_STATES, validity_predicate


@dataclass(frozen=True)
class InvariantViolation:
    """Structured record of a protocol safety invariant violation."""

    invariant: str
    artifact_id: str
    message: str
    agent_id: str | None = None
    details: Mapping[str, object] | None = None


@dataclass(frozen=True)
class AgentCacheView:
    """Immutable per-agent snapshot for invariant verification."""

    agent_id: str
    state: MESIState
    last_sync_version: int
    last_sync_step: int

    def __post_init__(self) -> None:
        if not isinstance(self.agent_id, str) or not self.agent_id.strip():
            raise ValueError("agent_id must be a non-empty string")
        if not isinstance(self.state, MESIState):
            raise TypeError(f"state must be MESIState, got {type(self.state).__name__}")
        if isinstance(self.last_sync_version, bool) or not isinstance(
            self.last_sync_version, int
        ):
            raise TypeError("last_sync_version must be an integer")
        if self.last_sync_version < 0:
            raise ValueError("last_sync_version must be >= 0")
        if isinstance(self.last_sync_step, bool) or not isinstance(self.last_sync_step, int):
            raise TypeError("last_sync_step must be an integer")
        if self.last_sync_step < 0:
            raise ValueError("last_sync_step must be >= 0")


@dataclass(frozen=True)
class ArtifactStateSnapshot:
    """Global coherence snapshot for a single artifact at ``current_step``."""

    artifact_id: str
    artifact_version: int
    current_step: int
    agent_views: tuple[AgentCacheView, ...]
    active_lock_holder: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.artifact_id, str) or not self.artifact_id.strip():
            raise ValueError("artifact_id must be a non-empty string")
        if isinstance(self.artifact_version, bool) or not isinstance(
            self.artifact_version, int
        ):
            raise TypeError("artifact_version must be an integer")
        if self.artifact_version < 0:
            raise ValueError("artifact_version must be >= 0")
        if isinstance(self.current_step, bool) or not isinstance(self.current_step, int):
            raise TypeError("current_step must be an integer")
        if self.current_step < 0:
            raise ValueError("current_step must be >= 0")
        if isinstance(self.agent_views, tuple):
            views_tuple = self.agent_views
        elif isinstance(self.agent_views, list):
            views_tuple = tuple(self.agent_views)
            object.__setattr__(self, "agent_views", views_tuple)
        else:
            raise TypeError(
                f"agent_views must be a tuple of AgentCacheView, got {type(self.agent_views).__name__}"
            )
        seen_agents: set[str] = set()
        for view in views_tuple:
            if not isinstance(view, AgentCacheView):
                raise TypeError(
                    f"agent_views elements must be AgentCacheView, got {type(view).__name__}"
                )
            if view.agent_id in seen_agents:
                raise ValueError(
                    f"Duplicate agent_id {view.agent_id!r} in ArtifactStateSnapshot.agent_views"
                )
            seen_agents.add(view.agent_id)
        if self.active_lock_holder is not None:
            if (
                not isinstance(self.active_lock_holder, str)
                or not self.active_lock_holder.strip()
            ):
                raise ValueError("active_lock_holder must be a non-empty string or None")


class InvariantChecker:
    """Verifier for SWMR, MonotonicVersion, VersionLag, and StepSinceSync invariants."""

    def __init__(self, *, k_ver: int = 3, k_steps: int = 3) -> None:
        if isinstance(k_ver, bool) or not isinstance(k_ver, int) or k_ver < 0:
            raise ValueError("k_ver must be a non-negative integer")
        if isinstance(k_steps, bool) or not isinstance(k_steps, int) or k_steps < 0:
            raise ValueError("k_steps must be a non-negative integer")
        self._k_ver = k_ver
        self._k_steps = k_steps

    @property
    def k_ver(self) -> int:
        return self._k_ver

    @property
    def k_steps(self) -> int:
        return self._k_steps

    def check_swmr(self, snapshot: ArtifactStateSnapshot) -> list[InvariantViolation]:
        """Verify Single-Writer safety: never two writers in ``M`` or concurrent ``{E, M}``."""
        violations: list[InvariantViolation] = []
        modified_holders = [
            v.agent_id for v in snapshot.agent_views if v.state is MESIState.M
        ]
        writer_holders = [
            v.agent_id for v in snapshot.agent_views if v.state in WRITER_STATES
        ]

        if len(modified_holders) > 1:
            violations.append(
                InvariantViolation(
                    invariant="SWMR",
                    artifact_id=snapshot.artifact_id,
                    message=(
                        f"Multiple agents simultaneously in M on {snapshot.artifact_id!r}: "
                        f"{modified_holders}"
                    ),
                    details={"modified_holders": tuple(modified_holders)},
                )
            )
        elif len(writer_holders) > 1:
            violations.append(
                InvariantViolation(
                    invariant="SWMR",
                    artifact_id=snapshot.artifact_id,
                    message=(
                        f"Concurrent active writer states in {{E, M}} on {snapshot.artifact_id!r}: "
                        f"{writer_holders}"
                    ),
                    details={"writer_holders": tuple(writer_holders)},
                )
            )

        if (
            snapshot.active_lock_holder is not None
            and len(writer_holders) == 1
            and writer_holders[0] != snapshot.active_lock_holder
        ):
            violations.append(
                InvariantViolation(
                    invariant="SWMR",
                    artifact_id=snapshot.artifact_id,
                    agent_id=writer_holders[0],
                    message=(
                        f"Agent {writer_holders[0]!r} in writer state while authority lock "
                        f"is held by {snapshot.active_lock_holder!r}"
                    ),
                )
            )
        return violations

    def check_monotonic_version(
        self,
        previous_version: int,
        current_version: int,
        *,
        artifact_id: str = "artifact",
    ) -> list[InvariantViolation]:
        """Verify ``current_version >= previous_version``."""
        if current_version < previous_version:
            return [
                InvariantViolation(
                    invariant="MonotonicVersion",
                    artifact_id=artifact_id,
                    message=(
                        f"artifactVersion decreased from {previous_version} to {current_version}"
                    ),
                    details={
                        "previous_version": previous_version,
                        "current_version": current_version,
                    },
                )
            ]
        return []

    def check_version_history(
        self,
        versions: Sequence[int],
        *,
        artifact_id: str = "artifact",
    ) -> list[InvariantViolation]:
        """Verify monotonic non-decreasing order across a sequence of versions."""
        violations: list[InvariantViolation] = []
        for idx in range(1, len(versions)):
            violations.extend(
                self.check_monotonic_version(
                    versions[idx - 1],
                    versions[idx],
                    artifact_id=artifact_id,
                )
            )
        return violations

    def check_version_lag(
        self,
        snapshot: ArtifactStateSnapshot,
        *,
        k_ver: int | None = None,
    ) -> list[InvariantViolation]:
        """Verify ``artifactVersion - lastSyncVersion[a] <= K_ver`` for valid cache states."""
        bound = self._k_ver if k_ver is None else k_ver
        violations: list[InvariantViolation] = []
        for view in snapshot.agent_views:
            if validity_predicate(view.state) == 0:
                continue
            lag = snapshot.artifact_version - view.last_sync_version
            if lag > bound or lag < 0:
                violations.append(
                    InvariantViolation(
                        invariant="VersionLag",
                        artifact_id=snapshot.artifact_id,
                        agent_id=view.agent_id,
                        message=(
                            f"VersionLag={lag} exceeds K_ver={bound} for agent {view.agent_id!r} "
                            f"(artifactVersion={snapshot.artifact_version}, "
                            f"lastSyncVersion={view.last_sync_version})"
                        ),
                        details={
                            "version_lag": lag,
                            "k_ver": bound,
                            "artifact_version": snapshot.artifact_version,
                            "last_sync_version": view.last_sync_version,
                        },
                    )
                )
        return violations

    def check_step_since_sync(
        self,
        snapshot: ArtifactStateSnapshot,
        *,
        k_steps: int | None = None,
        read_agent_id: str | None = None,
        enforce_all_valid: bool = False,
    ) -> list[InvariantViolation]:
        """Verify ``currentStep - lastSyncStep[a] <= K_steps`` in matching step units.

        Checked unconditionally whenever ``a == read_agent_id`` consumes a cached read,
        whenever a valid cached copy diverges in version (``lastSyncVersion < artifactVersion``),
        or for all valid cache holders when ``enforce_all_valid=True``.
        """
        bound = self._k_steps if k_steps is None else k_steps
        violations: list[InvariantViolation] = []
        for view in snapshot.agent_views:
            if validity_predicate(view.state) == 0:
                continue
            should_check = (
                enforce_all_valid
                or (read_agent_id is not None and view.agent_id == read_agent_id)
                or (view.last_sync_version < snapshot.artifact_version)
            )
            if not should_check:
                continue
            step_gap = snapshot.current_step - view.last_sync_step
            if step_gap > bound or step_gap < 0:
                violations.append(
                    InvariantViolation(
                        invariant="StepSinceSync",
                        artifact_id=snapshot.artifact_id,
                        agent_id=view.agent_id,
                        message=(
                            f"StepSinceSync={step_gap} exceeds K_steps={bound} for agent "
                            f"{view.agent_id!r} (currentStep={snapshot.current_step}, "
                            f"lastSyncStep={view.last_sync_step})"
                        ),
                        details={
                            "step_since_sync": step_gap,
                            "k_steps": bound,
                            "current_step": snapshot.current_step,
                            "last_sync_step": view.last_sync_step,
                        },
                    )
                )
        return violations

    def check_snapshot(
        self,
        snapshot: ArtifactStateSnapshot,
        *,
        previous_version: int | None = None,
        read_agent_id: str | None = None,
        enforce_all_valid_steps: bool = False,
    ) -> list[InvariantViolation]:
        """Evaluate SWMR, MonotonicVersion, VersionLag, and StepSinceSync on ``snapshot``."""
        violations: list[InvariantViolation] = []
        violations.extend(self.check_swmr(snapshot))
        if previous_version is not None:
            violations.extend(
                self.check_monotonic_version(
                    previous_version,
                    snapshot.artifact_version,
                    artifact_id=snapshot.artifact_id,
                )
            )
        violations.extend(self.check_version_lag(snapshot))
        violations.extend(
            self.check_step_since_sync(
                snapshot,
                read_agent_id=read_agent_id,
                enforce_all_valid=enforce_all_valid_steps,
            )
        )
        return violations

    def snapshot_from_coordinator(
        self,
        coordinator: CoordinatorService,
        artifact_id: str,
        runtimes: Sequence[AgentRuntime] | None = None,
    ) -> ArtifactStateSnapshot:
        """Build an ``ArtifactStateSnapshot`` from live coordinator/runtime state."""
        views: list[AgentCacheView] = []
        if runtimes is not None:
            for rt in runtimes:
                entry = rt.get_cache_entry(artifact_id)
                views.append(
                    AgentCacheView(
                        agent_id=rt.agent_id,
                        state=entry.state,
                        last_sync_version=entry.last_sync_version,
                        last_sync_step=entry.last_sync_step,
                    )
                )
        else:
            for agent_id in coordinator.agent_ids():
                entry = coordinator.get_directory_entry(agent_id, artifact_id)
                views.append(
                    AgentCacheView(
                        agent_id=agent_id,
                        state=entry.state,
                        last_sync_version=entry.last_sync_version,
                        last_sync_step=entry.last_sync_step,
                    )
                )
        lease = coordinator.get_active_lease(artifact_id)
        return ArtifactStateSnapshot(
            artifact_id=artifact_id,
            artifact_version=coordinator.get_artifact_version(artifact_id),
            current_step=coordinator.current_step,
            agent_views=tuple(views),
            active_lock_holder=lease.holder_id if lease is not None else None,
        )

    def verify_coordinator(
        self,
        coordinator: CoordinatorService,
        *,
        runtimes: Sequence[AgentRuntime] | None = None,
        read_agent_id: str | None = None,
        artifact_id: str | None = None,
    ) -> list[InvariantViolation]:
        """Verify all invariants across one or all artifacts managed by ``coordinator``."""
        target_ids = (
            (artifact_id,)
            if artifact_id is not None
            else coordinator.registry.artifact_ids()
        )
        violations: list[InvariantViolation] = []
        for aid in target_ids:
            snap = self.snapshot_from_coordinator(coordinator, aid, runtimes=runtimes)
            violations.extend(self.check_snapshot(snap, read_agent_id=read_agent_id))
            violations.extend(
                self.check_version_history(
                    coordinator.get_version_history(aid),
                    artifact_id=aid,
                )
            )
        return violations


@dataclass(frozen=True)
class ModelState:
    """Hashable symbolic state for bounded BFS protocol exploration."""

    alpha: tuple[MESIState, ...]
    artifact_version: int
    committed_version: int
    current_step: int
    lock_holder: int | None
    has_dirty_write: bool
    last_sync_version: tuple[int, ...]
    last_sync_step: tuple[int, ...]


@dataclass(frozen=True)
class TransitionStep:
    """Single transition edge along a BFS exploration trace."""

    action: str
    agent_index: int | None
    from_state: ModelState
    to_state: ModelState


@dataclass(frozen=True)
class ModelCheckResult:
    """Summary and optional shortest counterexample trace from bounded BFS exploration."""

    mode: str
    num_agents: int
    k_ver: int
    k_steps: int
    explored_states: int
    explored_transitions: int
    passed: bool
    violations: tuple[InvariantViolation, ...]
    counterexample_trace: tuple[TransitionStep, ...]


def _validate_positive_bound(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer >= 1, got {type(value).__name__}")
    if value < 1:
        raise ValueError(f"{name} must be >= 1, got {value}")
    return value


class BFSStateSpaceExplorer:
    """Bounded BFS state-space model checker for Lazy, Eager, and BrokenUpgrade MESI."""

    SUPPORTED_MODES: frozenset[str] = frozenset({"lazy", "eager", "broken_upgrade"})

    def __init__(
        self,
        *,
        num_agents: int = 3,
        k_ver: int = 3,
        k_steps: int = 3,
        max_version: int | None = None,
        max_steps: int | None = None,
    ) -> None:
        self._num_agents = _validate_positive_bound(num_agents, "num_agents")
        self._k_ver = _validate_positive_bound(k_ver, "k_ver")
        self._k_steps = _validate_positive_bound(k_steps, "k_steps")
        # Default horizons strictly exceed k_ver and k_steps so both VersionLag and StepSinceSync are exercised.
        self._max_version = (
            (self._k_ver + 2)
            if max_version is None
            else _validate_positive_bound(max_version, "max_version")
        )
        self._max_steps = (
            max(self._k_steps + 4, self._k_ver + 3)
            if max_steps is None
            else _validate_positive_bound(max_steps, "max_steps")
        )
        self._checker = InvariantChecker(k_ver=self._k_ver, k_steps=self._k_steps)

    def explore(
        self,
        mode: str = "lazy",
        *,
        initial_states: Sequence[MESIState] | None = None,
        stop_on_first_violation: bool = True,
    ) -> ModelCheckResult:
        """Exhaustively explore reachable states via BFS and verify all protocol invariants."""
        if mode not in self.SUPPORTED_MODES:
            raise ValueError(
                f"Unsupported mode {mode!r}; expected one of {sorted(self.SUPPORTED_MODES)}"
            )

        if initial_states is not None:
            if len(initial_states) != self._num_agents:
                raise ValueError(
                    f"initial_states length ({len(initial_states)}) != num_agents ({self._num_agents})"
                )
            for st in initial_states:
                if not isinstance(st, MESIState):
                    raise TypeError(
                        f"initial_states elements must be MESIState, got {type(st).__name__}"
                    )
            init_alpha = tuple(initial_states)
        else:
            # Agent 0 holds initial shared artifact S at v=0; remaining peers start cold in I.
            init_alpha = (MESIState.S,) + (MESIState.I,) * (self._num_agents - 1)

        root = ModelState(
            alpha=init_alpha,
            artifact_version=0,
            committed_version=0,
            current_step=0,
            lock_holder=None,
            has_dirty_write=False,
            last_sync_version=tuple(0 for _ in range(self._num_agents)),
            last_sync_step=tuple(0 for _ in range(self._num_agents)),
        )

        queue: deque[ModelState] = deque([root])
        visited: set[ModelState] = {root}
        parent_edge: dict[ModelState, TransitionStep] = {}
        all_violations: list[InvariantViolation] = []
        explored_transitions = 0

        root_violations = self._verify_model_state(root, prev_version=0, read_agent_idx=None)
        if root_violations:
            return ModelCheckResult(
                mode=mode,
                num_agents=self._num_agents,
                k_ver=self._k_ver,
                k_steps=self._k_steps,
                explored_states=1,
                explored_transitions=0,
                passed=False,
                violations=tuple(root_violations),
                counterexample_trace=(),
            )

        while queue:
            state = queue.popleft()
            for action, agent_idx, next_state, read_idx in self._successors(state, mode):
                explored_transitions += 1
                step_edge = TransitionStep(
                    action=action,
                    agent_index=agent_idx,
                    from_state=state,
                    to_state=next_state,
                )
                violations = self._verify_model_state(
                    next_state,
                    prev_version=state.artifact_version,
                    read_agent_idx=read_idx,
                )
                if violations:
                    all_violations.extend(violations)
                    if next_state not in parent_edge and next_state != root:
                        parent_edge[next_state] = step_edge
                    if stop_on_first_violation:
                        trace = self._reconstruct_trace(root, next_state, parent_edge, step_edge)
                        return ModelCheckResult(
                            mode=mode,
                            num_agents=self._num_agents,
                            k_ver=self._k_ver,
                            k_steps=self._k_steps,
                            explored_states=len(visited) + (0 if next_state in visited else 1),
                            explored_transitions=explored_transitions,
                            passed=False,
                            violations=tuple(violations),
                            counterexample_trace=tuple(trace),
                        )

                if next_state not in visited:
                    visited.add(next_state)
                    parent_edge[next_state] = step_edge
                    queue.append(next_state)

        return ModelCheckResult(
            mode=mode,
            num_agents=self._num_agents,
            k_ver=self._k_ver,
            k_steps=self._k_steps,
            explored_states=len(visited),
            explored_transitions=explored_transitions,
            passed=len(all_violations) == 0,
            violations=tuple(all_violations),
            counterexample_trace=(),
        )

    def _reconstruct_trace(
        self,
        root: ModelState,
        target: ModelState,
        parent_edge: Mapping[ModelState, TransitionStep],
        final_edge: TransitionStep,
    ) -> list[TransitionStep]:
        trace: list[TransitionStep] = [final_edge]
        cursor = final_edge.from_state
        while cursor != root and cursor in parent_edge:
            edge = parent_edge[cursor]
            trace.append(edge)
            cursor = edge.from_state
        trace.reverse()
        return trace

    def _verify_model_state(
        self,
        state: ModelState,
        *,
        prev_version: int,
        read_agent_idx: int | None,
    ) -> list[InvariantViolation]:
        views = tuple(
            AgentCacheView(
                agent_id=f"agent_{idx}",
                state=state.alpha[idx],
                last_sync_version=state.last_sync_version[idx],
                last_sync_step=state.last_sync_step[idx],
            )
            for idx in range(self._num_agents)
        )
        lock_id = f"agent_{state.lock_holder}" if state.lock_holder is not None else None
        read_id = f"agent_{read_agent_idx}" if read_agent_idx is not None else None
        snapshot = ArtifactStateSnapshot(
            artifact_id="d0",
            artifact_version=state.artifact_version,
            current_step=state.current_step,
            agent_views=views,
            active_lock_holder=lock_id,
        )
        return self._checker.check_snapshot(
            snapshot,
            previous_version=prev_version,
            read_agent_id=read_id,
        )

    def _successors(
        self,
        state: ModelState,
        mode: str,
    ) -> list[tuple[str, int | None, ModelState, int | None]]:
        if state.current_step >= self._max_steps:
            return []

        next_step = state.current_step + 1
        out: list[tuple[str, int | None, ModelState, int | None]] = []

        for a in range(self._num_agents):
            a_state = state.alpha[a]

            # 1. Valid local cache READ
            if validity_predicate(a_state) == 1:
                sync_steps = list(state.last_sync_step)
                if state.last_sync_version[a] == state.artifact_version:
                    sync_steps[a] = next_step
                out.append(
                    (
                        f"READ(agent_{a})",
                        a,
                        ModelState(
                            alpha=state.alpha,
                            artifact_version=state.artifact_version,
                            committed_version=state.committed_version,
                            current_step=next_step,
                            lock_holder=state.lock_holder,
                            has_dirty_write=state.has_dirty_write,
                            last_sync_version=state.last_sync_version,
                            last_sync_step=tuple(sync_steps),
                        ),
                        a,
                    )
                )

            # 2. Cache miss FETCH (I -> S; under Eager, peers remain I while a writer lock is active)
            if a_state is MESIState.I and not (
                mode == "eager" and state.lock_holder is not None
            ):
                alpha_list = list(state.alpha)
                sync_vers = list(state.last_sync_version)
                sync_steps = list(state.last_sync_step)
                alpha_list[a] = MESIState.S
                sync_vers[a] = state.committed_version
                sync_steps[a] = next_step
                out.append(
                    (
                        f"FETCH(agent_{a})",
                        a,
                        ModelState(
                            alpha=tuple(alpha_list),
                            artifact_version=state.artifact_version,
                            committed_version=state.committed_version,
                            current_step=next_step,
                            lock_holder=state.lock_holder,
                            has_dirty_write=state.has_dirty_write,
                            last_sync_version=tuple(sync_vers),
                            last_sync_step=tuple(sync_steps),
                        ),
                        None,
                    )
                )

            # 3. UPGRADE (S -> E, or UPGRADE_CONFLICT S -> I)
            if a_state is MESIState.S:
                if mode == "broken_upgrade":
                    # Buggy protocol omitting peer invalidation and authority lock check.
                    alpha_list = list(state.alpha)
                    sync_steps = list(state.last_sync_step)
                    alpha_list[a] = MESIState.E
                    sync_steps[a] = next_step
                    out.append(
                        (
                            f"BROKEN_UPGRADE(agent_{a})",
                            a,
                            ModelState(
                                alpha=tuple(alpha_list),
                                artifact_version=state.artifact_version,
                                committed_version=state.committed_version,
                                current_step=next_step,
                                lock_holder=a,
                                has_dirty_write=state.has_dirty_write,
                                last_sync_version=state.last_sync_version,
                                last_sync_step=tuple(sync_steps),
                            ),
                            None,
                        )
                    )
                elif state.lock_holder is not None and state.lock_holder != a:
                    # Contention: requester transitions S -> I on UPGRADE_CONFLICT.
                    alpha_list = list(state.alpha)
                    alpha_list[a] = MESIState.I
                    out.append(
                        (
                            f"UPGRADE_CONFLICT(agent_{a})",
                            a,
                            ModelState(
                                alpha=tuple(alpha_list),
                                artifact_version=state.artifact_version,
                                committed_version=state.committed_version,
                                current_step=next_step,
                                lock_holder=state.lock_holder,
                                has_dirty_write=state.has_dirty_write,
                                last_sync_version=state.last_sync_version,
                                last_sync_step=state.last_sync_step,
                            ),
                            None,
                        )
                    )
                elif (
                    state.lock_holder is None
                    and state.last_sync_version[a] == state.committed_version
                ):
                    alpha_list = list(state.alpha)
                    sync_steps = list(state.last_sync_step)
                    alpha_list[a] = MESIState.E
                    sync_steps[a] = next_step
                    if mode == "eager":
                        for b in range(self._num_agents):
                            if b != a:
                                alpha_list[b] = MESIState.I
                    out.append(
                        (
                            f"UPGRADE(agent_{a})",
                            a,
                            ModelState(
                                alpha=tuple(alpha_list),
                                artifact_version=state.artifact_version,
                                committed_version=state.committed_version,
                                current_step=next_step,
                                lock_holder=a,
                                has_dirty_write=False,
                                last_sync_version=state.last_sync_version,
                                last_sync_step=tuple(sync_steps),
                            ),
                            None,
                        )
                    )

            # 4. WRITE (E/M -> M)
            if a_state in WRITER_STATES:
                if mode == "broken_upgrade":
                    if state.artifact_version < self._max_version:
                        alpha_list = list(state.alpha)
                        sync_vers = list(state.last_sync_version)
                        sync_steps = list(state.last_sync_step)
                        new_ver = state.artifact_version + 1
                        alpha_list[a] = MESIState.M
                        sync_vers[a] = new_ver
                        sync_steps[a] = next_step
                        out.append(
                            (
                                f"BROKEN_WRITE(agent_{a})",
                                a,
                                ModelState(
                                    alpha=tuple(alpha_list),
                                    artifact_version=new_ver,
                                    committed_version=state.committed_version,
                                    current_step=next_step,
                                    lock_holder=state.lock_holder,
                                    has_dirty_write=True,
                                    last_sync_version=tuple(sync_vers),
                                    last_sync_step=tuple(sync_steps),
                                ),
                                None,
                            )
                        )
                elif state.lock_holder == a:
                    if mode == "eager":
                        if state.artifact_version < self._max_version:
                            alpha_list = list(state.alpha)
                            sync_vers = list(state.last_sync_version)
                            sync_steps = list(state.last_sync_step)
                            new_ver = state.artifact_version + 1
                            alpha_list[a] = MESIState.M
                            for b in range(self._num_agents):
                                if b != a:
                                    alpha_list[b] = MESIState.I
                            sync_vers[a] = new_ver
                            sync_steps[a] = next_step
                            out.append(
                                (
                                    f"WRITE(agent_{a})",
                                    a,
                                    ModelState(
                                        alpha=tuple(alpha_list),
                                        artifact_version=new_ver,
                                        committed_version=state.committed_version,
                                        current_step=next_step,
                                        lock_holder=a,
                                        has_dirty_write=True,
                                        last_sync_version=tuple(sync_vers),
                                        last_sync_step=tuple(sync_steps),
                                    ),
                                    None,
                                )
                            )
                    else:  # lazy
                        if state.artifact_version < self._max_version:
                            alpha_list = list(state.alpha)
                            sync_steps = list(state.last_sync_step)
                            alpha_list[a] = MESIState.M
                            sync_steps[a] = next_step
                            out.append(
                                (
                                    f"WRITE(agent_{a})",
                                    a,
                                    ModelState(
                                        alpha=tuple(alpha_list),
                                        artifact_version=state.artifact_version,
                                        committed_version=state.committed_version,
                                        current_step=next_step,
                                        lock_holder=a,
                                        has_dirty_write=True,
                                        last_sync_version=state.last_sync_version,
                                        last_sync_step=tuple(sync_steps),
                                    ),
                                    None,
                                )
                            )

            # 5. COMMIT (M -> S)
            if (
                mode != "broken_upgrade"
                and a_state is MESIState.M
                and state.lock_holder == a
                and state.has_dirty_write
            ):
                if mode == "lazy":
                    if state.artifact_version < self._max_version:
                        new_ver = state.artifact_version + 1
                        alpha_list = list(state.alpha)
                        sync_vers = list(state.last_sync_version)
                        sync_steps = list(state.last_sync_step)
                        alpha_list[a] = MESIState.S
                        for b in range(self._num_agents):
                            if b != a and alpha_list[b] is not MESIState.I:
                                alpha_list[b] = MESIState.I
                        sync_vers[a] = new_ver
                        sync_steps[a] = next_step
                        out.append(
                            (
                                f"COMMIT(agent_{a})",
                                a,
                                ModelState(
                                    alpha=tuple(alpha_list),
                                    artifact_version=new_ver,
                                    committed_version=new_ver,
                                    current_step=next_step,
                                    lock_holder=None,
                                    has_dirty_write=False,
                                    last_sync_version=tuple(sync_vers),
                                    last_sync_step=tuple(sync_steps),
                                ),
                                None,
                            )
                        )
                else:  # eager
                    committed_ver = state.artifact_version
                    alpha_list = list(state.alpha)
                    sync_vers = list(state.last_sync_version)
                    sync_steps = list(state.last_sync_step)
                    alpha_list[a] = MESIState.S
                    for b in range(self._num_agents):
                        if b != a and alpha_list[b] is not MESIState.I:
                            if sync_vers[b] < committed_ver:
                                alpha_list[b] = MESIState.I
                    sync_vers[a] = committed_ver
                    sync_steps[a] = next_step
                    out.append(
                        (
                            f"COMMIT(agent_{a})",
                            a,
                            ModelState(
                                alpha=tuple(alpha_list),
                                artifact_version=committed_ver,
                                committed_version=committed_ver,
                                current_step=next_step,
                                lock_holder=None,
                                has_dirty_write=False,
                                last_sync_version=tuple(sync_vers),
                                last_sync_step=tuple(sync_steps),
                            ),
                            None,
                        )
                    )

        # 6. Lease TTL expiration recovery (lock_holder -> None, all agents -> I, version never decreases)
        if mode != "broken_upgrade" and state.lock_holder is not None:
            out.append(
                (
                    f"LEASE_EXPIRE(agent_{state.lock_holder})",
                    state.lock_holder,
                    ModelState(
                        alpha=tuple(MESIState.I for _ in range(self._num_agents)),
                        artifact_version=state.artifact_version,
                        committed_version=state.artifact_version,
                        current_step=next_step,
                        lock_holder=None,
                        has_dirty_write=False,
                        last_sync_version=state.last_sync_version,
                        last_sync_step=state.last_sync_step,
                    ),
                    None,
                )
            )

        return out
