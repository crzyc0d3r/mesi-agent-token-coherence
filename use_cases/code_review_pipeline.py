"""Use Case 1: Collaborative Multi-Agent Patch & Spec Review Pipeline.

Exercises live ``CoordinatorService``, ``ArtifactRegistry``, ``AgentRuntime``,
``InMemoryEventBus``, ``InvariantChecker``, ``LazyStrategy``, ``EagerStrategy``,
and ``BroadcastBaseline`` across a 5-agent software engineering workflow:
- Multi-draft write-burst collapsing under Lazy vs per-write versioning under Eager
- Mid-lease peer reads verifying Eager SWMR uncached read-through (peers stay in ``I``)
  versus Lazy cached read hits on the last committed snapshot (peers stay in ``S``)
- Cold-peer invalidation isolation (unsubscribed agents in ``I`` incur zero invalidation cost)
- Simultaneous FIFO ``UPGRADE_REQUEST`` contention, ``UPGRADE_CONFLICT`` rollback to ``I``,
  mandatory ``Fetch`` before retry, and monotonic ``VectorClock`` / fencing progression.
"""

from __future__ import annotations

import copy
from types import MappingProxyType
from typing import Any, Mapping, Sequence

from mesi_token_coherence.clock import VectorClock
from mesi_token_coherence.coordinator import ArtifactRegistry, CoordinatorService
from mesi_token_coherence.runtime import AgentRuntime, InMemoryEventBus
from mesi_token_coherence.states import MESIState
from mesi_token_coherence.strategies import (
    BroadcastBaseline,
    EagerStrategy,
    LazyStrategy,
    SyncStrategy,
)
from mesi_token_coherence.types import (
    ProtocolMessage,
    ProtocolViolationError,
    compute_sha256,
)
from mesi_token_coherence.verifier import InvariantChecker

DEFAULT_CODE_REVIEW_ARTIFACTS: tuple[Mapping[str, Any], ...] = (
    MappingProxyType(
        {
            "artifact_id": "architecture_spec.md",
            "size_tokens": 8192,
            "initial_content": "# Service Architecture Spec v0\n- Boundary: API gateway -> worker pool\n",
        }
    ),
    MappingProxyType(
        {
            "artifact_id": "patch_diff.py",
            "size_tokens": 6144,
            "initial_content": "def handle_request(payload: dict) -> dict:\n    return {'ok': True}\n",
        }
    ),
    MappingProxyType(
        {
            "artifact_id": "test_matrix.json",
            "size_tokens": 4096,
            "initial_content": '{"suite": "regression", "cases": 24, "status": "baseline"}',
        }
    ),
)

_PIPELINE_AGENTS: tuple[str, ...] = (
    "architect",
    "coder",
    "reviewer",
    "security_auditor",
    "qa_runner",
)


def _validate_positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    if value < 1:
        raise ValueError(f"{name} must be >= 1, got {value}")
    return value


def _validate_non_negative_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must be >= 0, got {value}")
    return value


def _normalize_artifacts(
    artifacts: Sequence[Mapping[str, Any]] | None,
) -> tuple[dict[str, Any], ...]:
    source = DEFAULT_CODE_REVIEW_ARTIFACTS if artifacts is None else artifacts
    if not isinstance(source, Sequence) or isinstance(source, (str, bytes)):
        raise TypeError("artifacts must be a sequence of artifact specification mappings")
    if len(source) < 3:
        raise ValueError(
            "artifacts must provide at least 3 artifacts (spec, patch, test_matrix)"
        )
    normalized: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for idx, raw in enumerate(source):
        if not isinstance(raw, Mapping):
            raise TypeError(f"artifacts[{idx}] must be a mapping")
        aid = raw.get("artifact_id")
        if not isinstance(aid, str) or not aid.strip():
            raise ValueError(f"artifacts[{idx}].artifact_id must be a non-empty string")
        if aid in seen_ids:
            raise ValueError(f"Duplicate artifact_id in code review pipeline: {aid!r}")
        seen_ids.add(aid)
        size_tokens = _validate_positive_int(
            raw.get("size_tokens"), f"artifacts[{idx}].size_tokens"
        )
        content = raw.get("initial_content")
        if not isinstance(content, str):
            raise TypeError(f"artifacts[{idx}].initial_content must be a string")
        normalized.append(
            {
                "artifact_id": aid,
                "size_tokens": size_tokens,
                "initial_content": content,
            }
        )
    return tuple(normalized)


def _execute_regime(
    *,
    regime_name: str,
    strategy: SyncStrategy,
    artifacts: tuple[dict[str, Any], ...],
    sprint_count: int,
    draft_iterations: int,
) -> dict[str, Any]:
    spec_id = artifacts[0]["artifact_id"]
    patch_id = artifacts[1]["artifact_id"]
    matrix_id = artifacts[2]["artifact_id"]

    registry = ArtifactRegistry()
    bus = InMemoryEventBus()
    coordinator = CoordinatorService(
        registry=registry,
        strategy=strategy,
        event_sink=bus,
    )
    for spec in artifacts:
        coordinator.register_artifact(
            artifact_id=spec["artifact_id"],
            content=spec["initial_content"],
            size_tokens=spec["size_tokens"],
            author_id="repo_init",
            initial_version=0,
        )

    runtimes = {
        agent_id: AgentRuntime(agent_id, coordinator, bus)
        for agent_id in _PIPELINE_AGENTS
    }
    ordered_runtimes = [runtimes[aid] for aid in _PIPELINE_AGENTS]
    checker = InvariantChecker(k_ver=3, k_steps=3)

    invariant_violations = 0
    mid_lease_peer_states: list[dict[str, str]] = []
    mid_lease_cache_hits = 0
    mid_lease_cache_misses = 0
    mid_lease_fetch_tokens = 0
    mid_lease_second_read_misses = 0
    mid_lease_uncommitted_leaks = 0
    post_commit_refetch_states: list[str] = []
    post_commit_second_read_hits = 0
    cold_peer_invalidation_signals = 0
    fifo_conflicts_observed = 0
    rejected_invalid_retries = 0
    fencing_tokens_issued: list[int] = []
    draft_versions_before_commit: list[int] = []
    committed_versions_patch: list[int] = []
    committed_versions_spec: list[int] = []
    broadcast_steps_executed = 0

    last_committed_patch_content = str(artifacts[1]["initial_content"])
    prior_commit_vcs: dict[str, VectorClock] = {
        spec["artifact_id"]: registry.get_vector_clock(spec["artifact_id"])
        for spec in artifacts
    }
    vector_clocks_causally_monotonic = True

    def _record_commit_vc(artifact_id: str, committed_vc: VectorClock) -> None:
        nonlocal vector_clocks_causally_monotonic
        prev_vc = prior_commit_vcs[artifact_id]
        if not prev_vc.happens_before(committed_vc):
            vector_clocks_causally_monotonic = False
        prior_commit_vcs[artifact_id] = committed_vc

    def _audit(read_agent_id: str | None = None, artifact_id: str | None = None) -> None:
        nonlocal invariant_violations
        if strategy.is_broadcast_baseline():
            return
        violations = checker.verify_coordinator(
            coordinator,
            runtimes=ordered_runtimes,
            read_agent_id=read_agent_id,
            artifact_id=artifact_id,
        )
        invariant_violations += len(violations)

    def _tick() -> None:
        nonlocal broadcast_steps_executed
        coordinator.advance_step(1)
        if strategy.is_broadcast_baseline():
            coordinator.broadcast_step()
            broadcast_steps_executed += 1

    # Step 1: Initial selective warm reads. Notice qa_runner stays cold (I) on spec_id
    # throughout sprint 1 until explicitly needed, proving cold peers are never invalidated.
    _tick()
    for reader_id in ("architect", "coder", "reviewer", "security_auditor"):
        runtimes[reader_id].read(spec_id)
        _audit(read_agent_id=reader_id, artifact_id=spec_id)
    for reader_id in ("coder", "reviewer", "qa_runner"):
        runtimes[reader_id].read(patch_id)
        _audit(read_agent_id=reader_id, artifact_id=patch_id)
    for reader_id in ("coder", "qa_runner"):
        runtimes[reader_id].read(matrix_id)
        _audit(read_agent_id=reader_id, artifact_id=matrix_id)

    for sprint in range(1, sprint_count + 1):
        # Step A: Multi-draft patch authoring burst by coder with interleaved mid-lease reads.
        _tick()
        coder = runtimes["coder"]
        reviewer = runtimes["reviewer"]
        qa_runner = runtimes["qa_runner"]
        architect = runtimes["architect"]
        sec_auditor = runtimes["security_auditor"]

        if coder.get_state(patch_id) is not MESIState.S:
            coder.read(patch_id)
            _audit(read_agent_id="coder", artifact_id=patch_id)
        if reviewer.get_state(patch_id) is not MESIState.S:
            reviewer.read(patch_id)
            _audit(read_agent_id="reviewer", artifact_id=patch_id)
        if qa_runner.get_state(patch_id) is not MESIState.S:
            qa_runner.read(patch_id)
            _audit(read_agent_id="qa_runner", artifact_id=patch_id)

        patch_grant = coder.upgrade(patch_id)
        fencing_tokens_issued.append(patch_grant.fencing_token)
        _audit(artifact_id=patch_id)

        mid_point = max(1, draft_iterations // 2)
        for draft_idx in range(1, draft_iterations + 1):
            draft_content = (
                f"# sprint={sprint} draft={draft_idx}\n"
                f"def handle_request(payload: dict) -> dict:\n"
                f"    return {{'sprint': {sprint}, 'draft': {draft_idx}, 'validated': True}}\n"
            )
            coder.write(patch_id, draft_content)
            _audit(artifact_id=patch_id)

            if draft_idx == mid_point:
                # Interleaved mid-lease reads by reviewer and qa_runner while coder is in M.
                rev_mid_1 = reviewer.read(patch_id)
                _audit(read_agent_id="reviewer", artifact_id=patch_id)
                qa_mid_1 = qa_runner.read(patch_id)
                _audit(read_agent_id="qa_runner", artifact_id=patch_id)

                # Second consecutive mid-lease read by reviewer directly tests Eager SWMR
                # uncached read-through (remains I -> misses again) vs Lazy S hit.
                rev_mid_2 = reviewer.read(patch_id)
                _audit(read_agent_id="reviewer", artifact_id=patch_id)

                for res in (rev_mid_1, qa_mid_1, rev_mid_2):
                    if res.cache_hit:
                        mid_lease_cache_hits += 1
                    else:
                        mid_lease_cache_misses += 1
                        mid_lease_fetch_tokens += res.sync_tokens
                    if (
                        res.content != last_committed_patch_content
                        or f"sprint={sprint} draft=" in res.content
                    ):
                        mid_lease_uncommitted_leaks += 1
                if not rev_mid_2.cache_hit:
                    mid_lease_second_read_misses += 1

                mid_lease_peer_states.append(
                    {
                        "sprint": str(sprint),
                        "reviewer": reviewer.get_state(patch_id).value,
                        "reviewer_dir": coordinator.get_state("reviewer", patch_id).value,
                        "qa_runner": qa_runner.get_state(patch_id).value,
                        "qa_runner_dir": coordinator.get_state("qa_runner", patch_id).value,
                        "coder": coder.get_state(patch_id).value,
                    }
                )

        draft_versions_before_commit.append(registry.get_version(patch_id))
        patch_receipt = coder.commit(patch_id)
        committed_versions_patch.append(patch_receipt.committed_version)
        _record_commit_vc(patch_id, patch_receipt.vector_clock)
        last_committed_patch_content = registry.get_content(patch_id)
        _audit(artifact_id=patch_id)

        # Step B: Post-commit peer convergence reads (and read-heavy review passes).
        _tick()
        rev_post_1 = reviewer.read(patch_id)
        _audit(read_agent_id="reviewer", artifact_id=patch_id)
        post_commit_refetch_states.append(rev_post_1.state.value)
        rev_post_2 = reviewer.read(patch_id)
        _audit(read_agent_id="reviewer", artifact_id=patch_id)
        if rev_post_2.cache_hit:
            post_commit_second_read_hits += 1

        qa_runner.read(patch_id)
        _audit(read_agent_id="qa_runner", artifact_id=patch_id)

        # Multiple read-only review/verification steps where artifacts stay clean in S.
        for _ in range(2):
            _tick()
            for reader_id in ("architect", "coder", "reviewer", "security_auditor"):
                runtimes[reader_id].read(spec_id)
                _audit(read_agent_id=reader_id, artifact_id=spec_id)
            for reader_id in ("coder", "reviewer", "qa_runner"):
                runtimes[reader_id].read(patch_id)
                _audit(read_agent_id=reader_id, artifact_id=patch_id)
            for reader_id in ("coder", "qa_runner"):
                runtimes[reader_id].read(matrix_id)
                _audit(read_agent_id=reader_id, artifact_id=matrix_id)

        # Step C: Simultaneous FIFO Upgrade contention on architecture_spec.md between
        # coder and security_auditor while qa_runner remains cold (I) on architecture_spec.md.
        _tick()
        sig_count_before = len(bus.signals())
        if coder.get_state(spec_id) is not MESIState.S:
            coder.read(spec_id)
        if sec_auditor.get_state(spec_id) is not MESIState.S:
            sec_auditor.read(spec_id)

        fifo_out = coordinator.process_fifo_requests(
            [
                ProtocolMessage(
                    type="UPGRADE_REQUEST",
                    timestamp=coordinator.now(),
                    agent_id="coder",
                    artifact_id=spec_id,
                    version=registry.get_version(spec_id),
                ),
                ProtocolMessage(
                    type="UPGRADE_REQUEST",
                    timestamp=coordinator.now(),
                    agent_id="security_auditor",
                    artifact_id=spec_id,
                    version=registry.get_version(spec_id),
                ),
            ]
        )
        _audit(artifact_id=spec_id)
        if fifo_out[0]["status"] == "ok":
            fencing_tokens_issued.append(int(fifo_out[0]["fencing_token"]))
        if fifo_out[1]["status"] == "error" and fifo_out[1]["code"] == "UPGRADE_CONFLICT":
            fifo_conflicts_observed += 1

        coder.write(
            spec_id,
            f"# Service Architecture Spec sprint={sprint} (coder update)\n"
            f"- Auth: strict token fencing\n",
        )
        spec_receipt_1 = coder.commit(spec_id)
        committed_versions_spec.append(spec_receipt_1.committed_version)
        _record_commit_vc(spec_id, spec_receipt_1.vector_clock)
        _audit(artifact_id=spec_id)

        # Verify security_auditor (demoted to I on UPGRADE_CONFLICT) cannot Upgrade before Fetch.
        if not strategy.is_broadcast_baseline():
            try:
                sec_auditor.upgrade(spec_id)
            except ProtocolViolationError:
                rejected_invalid_retries += 1

        # security_auditor fetches committed spec, retries Upgrade, and commits security addendum.
        sec_auditor.fetch(spec_id)
        _audit(read_agent_id="security_auditor", artifact_id=spec_id)
        retry_grant = sec_auditor.upgrade(spec_id)
        fencing_tokens_issued.append(retry_grant.fencing_token)
        sec_auditor.write(
            spec_id,
            f"# Service Architecture Spec sprint={sprint} (coder + security_auditor)\n"
            f"- Auth: strict token fencing + checksum audit\n",
        )
        spec_receipt_2 = sec_auditor.commit(spec_id)
        committed_versions_spec.append(spec_receipt_2.committed_version)
        _record_commit_vc(spec_id, spec_receipt_2.vector_clock)
        _audit(artifact_id=spec_id)

        # Count any invalidation signals sent to cold qa_runner on spec_id (must be 0).
        for sig in bus.signals()[sig_count_before:]:
            if sig.artifact_id == spec_id and sig.target_agent_id == "qa_runner":
                cold_peer_invalidation_signals += 1

        # Architect verifies updated spec and QA updates test_matrix.json.
        _tick()
        architect.read(spec_id)
        _audit(read_agent_id="architect", artifact_id=spec_id)
        if qa_runner.get_state(matrix_id) is not MESIState.S:
            qa_runner.read(matrix_id)
        qa_grant = qa_runner.upgrade(matrix_id)
        fencing_tokens_issued.append(qa_grant.fencing_token)
        qa_runner.write(
            matrix_id,
            f'{{"suite": "regression", "sprint": {sprint}, "cases": {24 + sprint * 6}, "status": "passed"}}',
        )
        matrix_receipt = qa_runner.commit(matrix_id)
        _record_commit_vc(matrix_id, matrix_receipt.vector_clock)
        _audit(artifact_id=matrix_id)

    total_hits = sum(rt.cache_hits for rt in ordered_runtimes)
    total_misses = sum(rt.cache_misses for rt in ordered_runtimes)
    total_reads = total_hits + total_misses
    hit_rate = total_hits / total_reads if total_reads > 0 else 0.0

    if strategy.is_broadcast_baseline():
        sync_tokens = coordinator.broadcast_tokens
        fetch_tokens = 0
        invalidation_tokens = 0
    else:
        sync_tokens = coordinator.total_sync_tokens
        fetch_tokens = coordinator.fetch_tokens
        invalidation_tokens = coordinator.invalidation_tokens

    final_checksums = {
        spec["artifact_id"]: {
            "version": registry.get_version(spec["artifact_id"]),
            "checksum": registry.get_metadata(spec["artifact_id"]).checksum,
            "matches_content": (
                registry.get_metadata(spec["artifact_id"]).checksum
                == compute_sha256(registry.get_content(spec["artifact_id"]))
            ),
            "vector_clock": registry.get_vector_clock(spec["artifact_id"]).to_dict(),
        }
        for spec in artifacts
    }

    return {
        "regime": regime_name,
        "strategy": strategy.name,
        "sync_tokens": sync_tokens,
        "fetch_tokens": fetch_tokens,
        "invalidation_tokens": invalidation_tokens,
        "broadcast_tokens": coordinator.broadcast_tokens,
        "fetch_count": coordinator.fetch_count,
        "invalidation_count": coordinator.invalidation_count,
        "conflict_count": coordinator.conflict_count,
        "cache_hits": total_hits,
        "cache_misses": total_misses,
        "cache_hit_rate": round(hit_rate, 6),
        "invariant_violations": invariant_violations,
        "mid_lease_peer_states": mid_lease_peer_states,
        "mid_lease_cache_hits": mid_lease_cache_hits,
        "mid_lease_cache_misses": mid_lease_cache_misses,
        "mid_lease_fetch_tokens": mid_lease_fetch_tokens,
        "mid_lease_second_read_misses": mid_lease_second_read_misses,
        "mid_lease_uncommitted_leaks": mid_lease_uncommitted_leaks,
        "mid_lease_content_isolated": mid_lease_uncommitted_leaks == 0,
        "post_commit_refetch_states": post_commit_refetch_states,
        "post_commit_second_read_hits": post_commit_second_read_hits,
        "cold_peer_invalidation_signals": cold_peer_invalidation_signals,
        "fifo_conflicts_observed": fifo_conflicts_observed,
        "rejected_invalid_retries": rejected_invalid_retries,
        "fencing_tokens_strictly_monotonic": all(
            fencing_tokens_issued[i] < fencing_tokens_issued[i + 1]
            for i in range(len(fencing_tokens_issued) - 1)
        ),
        "vector_clocks_causally_monotonic": vector_clocks_causally_monotonic,
        "fencing_token_count": len(fencing_tokens_issued),
        "draft_versions_before_commit": draft_versions_before_commit,
        "committed_versions_patch": committed_versions_patch,
        "committed_versions_spec": committed_versions_spec,
        "final_artifacts": final_checksums,
        "total_steps": coordinator.current_step,
        "broadcast_steps_executed": broadcast_steps_executed,
    }


def run_code_review_pipeline(
    *,
    sprint_count: int = 3,
    draft_iterations: int = 4,
    invalidation_token_cost: int = 12,
    artifacts: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run the 5-agent patch & spec review pipeline under Lazy, Eager, and Broadcast.

    Returns a fresh, deterministic JSON-serializable summary comparing token overhead,
    write-burst collapsing, Eager mid-lease SWMR read-through behavior, FIFO contention
    recovery, cold-peer invalidation isolation, and invariant audit results.
    """
    validated_sprints = _validate_positive_int(sprint_count, "sprint_count")
    validated_drafts = _validate_positive_int(draft_iterations, "draft_iterations")
    validated_inv_cost = _validate_non_negative_int(
        invalidation_token_cost, "invalidation_token_cost"
    )
    normalized_artifacts = _normalize_artifacts(artifacts)

    lazy_res = _execute_regime(
        regime_name="lazy",
        strategy=LazyStrategy(invalidation_token_cost=validated_inv_cost),
        artifacts=normalized_artifacts,
        sprint_count=validated_sprints,
        draft_iterations=validated_drafts,
    )
    eager_res = _execute_regime(
        regime_name="eager",
        strategy=EagerStrategy(invalidation_token_cost=validated_inv_cost),
        artifacts=normalized_artifacts,
        sprint_count=validated_sprints,
        draft_iterations=validated_drafts,
    )
    broadcast_res = _execute_regime(
        regime_name="broadcast",
        strategy=BroadcastBaseline(),
        artifacts=normalized_artifacts,
        sprint_count=validated_sprints,
        draft_iterations=validated_drafts,
    )

    b_tokens = broadcast_res["sync_tokens"]
    lazy_savings = (
        (b_tokens - lazy_res["sync_tokens"]) / b_tokens if b_tokens > 0 else 0.0
    )
    eager_savings = (
        (b_tokens - eager_res["sync_tokens"]) / b_tokens if b_tokens > 0 else 0.0
    )
    eager_mid_lease_all_invalid = all(
        entry["reviewer"] == "I"
        and entry["reviewer_dir"] == "I"
        and entry["qa_runner"] == "I"
        and entry["qa_runner_dir"] == "I"
        for entry in eager_res["mid_lease_peer_states"]
    )
    lazy_mid_lease_all_shared = all(
        entry["reviewer"] == "S"
        and entry["reviewer_dir"] == "S"
        and entry["qa_runner"] == "S"
        and entry["qa_runner_dir"] == "S"
        for entry in lazy_res["mid_lease_peer_states"]
    )

    result = {
        "use_case": "code_review_pipeline",
        "config": {
            "agents": list(_PIPELINE_AGENTS),
            "sprint_count": validated_sprints,
            "draft_iterations": validated_drafts,
            "invalidation_token_cost": validated_inv_cost,
            "artifact_ids": [a["artifact_id"] for a in normalized_artifacts],
            "total_artifact_tokens": sum(a["size_tokens"] for a in normalized_artifacts),
        },
        "regimes": {
            "lazy": lazy_res,
            "eager": eager_res,
            "broadcast": broadcast_res,
        },
        "comparison": {
            "lazy_savings_vs_broadcast": round(lazy_savings, 6),
            "eager_savings_vs_broadcast": round(eager_savings, 6),
            "lazy_vs_eager_token_savings": eager_res["sync_tokens"] - lazy_res["sync_tokens"],
            "lazy_vs_eager_invalidation_delta": (
                eager_res["invalidation_count"] - lazy_res["invalidation_count"]
            ),
            "eager_mid_lease_swmr_enforced": (
                eager_mid_lease_all_invalid
                and eager_res["mid_lease_cache_hits"] == 0
                and eager_res["mid_lease_second_read_misses"] == validated_sprints
            ),
            "lazy_mid_lease_reads_served_from_shared": (
                lazy_mid_lease_all_shared and lazy_res["mid_lease_cache_hits"] > 0
            ),
            "mid_lease_content_isolated": (
                lazy_res["mid_lease_content_isolated"]
                and eager_res["mid_lease_content_isolated"]
            ),
            "vector_clocks_causally_monotonic": (
                lazy_res["vector_clocks_causally_monotonic"]
                and eager_res["vector_clocks_causally_monotonic"]
            ),
            "zero_cold_peer_invalidations": (
                lazy_res["cold_peer_invalidation_signals"] == 0
                and eager_res["cold_peer_invalidation_signals"] == 0
            ),
            "zero_invariant_violations": (
                lazy_res["invariant_violations"] == 0
                and eager_res["invariant_violations"] == 0
            ),
        },
    }
    return copy.deepcopy(result)
