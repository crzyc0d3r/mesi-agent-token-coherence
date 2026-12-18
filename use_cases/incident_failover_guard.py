"""Use Case 2: Crash-Resilient Incident Runbook Coordination & Replay Guard.

Exercises live fault tolerance and bounded-staleness policies on
``CoordinatorService``, ``ArtifactRegistry``, ``AgentRuntime``,
``InMemoryEventBus``, and ``InvariantChecker``:
- Phase A: Orphaned ``M``-state writer crash and lease TTL rollback under ``EagerStrategy``,
  preserving ``MonotonicVersion`` while reverting uncommitted content and rejecting late
  zombie ``COMMIT`` attempts (both post-expiry and during a successor's active lease) with
  ``StaleLeaseFencingError``.
- Phase B: Idempotent bus replay of duplicate ``INVALIDATE`` and ``COMMIT`` envelopes,
  including stale committed-token replay arriving AFTER a newer commit ``v2 > v1`` (verifying
  canonical ``v2`` content/version/peers are never reverted or re-invalidated) and rejection
  of cross-agent spoofed committed-token replays.
- Phase C: Bounded-staleness enforcement via ``LeaseStrategy`` (step and time TTLs) and
  ``AccessCountStrategy`` (read-count cap) with zero invariant violations.
"""

from __future__ import annotations

import copy
import math
from types import MappingProxyType
from typing import Any, Mapping

from mesi_token_coherence.coordinator import ArtifactRegistry, CoordinatorService
from mesi_token_coherence.runtime import AgentRuntime, InMemoryEventBus
from mesi_token_coherence.states import MESIState
from mesi_token_coherence.strategies import (
    AccessCountStrategy,
    EagerStrategy,
    LeaseStrategy,
)
from mesi_token_coherence.types import (
    ProtocolMessage,
    StaleLeaseFencingError,
    compute_sha256,
)
from mesi_token_coherence.verifier import InvariantChecker

DEFAULT_INCIDENT_ARTIFACTS: Mapping[str, Mapping[str, Any]] = MappingProxyType(
    {
        "runbook_state.yaml": MappingProxyType(
            {
                "size_tokens": 5120,
                "initial_content": "incident: INC-4091\nstatus: investigating\nowner: triage_lead\n",
            }
        ),
        "mitigation_plan.md": MappingProxyType(
            {
                "size_tokens": 4096,
                "initial_content": "# Mitigation Plan\n1. Isolate degraded primary shard.\n",
            }
        ),
    }
)

_INCIDENT_AGENTS: tuple[str, ...] = (
    "triage_lead",
    "db_responder",
    "rollback_bot",
    "status_comms",
)


def _validate_positive_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a positive number, got {type(value).__name__}")
    val = float(value)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {value}")
    return val


def _validate_positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be a positive integer, got {type(value).__name__}")
    if value < 1:
        raise ValueError(f"{name} must be >= 1, got {value}")
    return value


def _validate_non_negative_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must be >= 0, got {value}")
    return value


def run_incident_failover_guard(
    *,
    lease_timeout_seconds: float = 30.0,
    lease_ttl_steps: int = 3,
    lease_ttl_seconds: float = 15.0,
    access_max_reads: int = 3,
    invalidation_token_cost: int = 12,
    runbook_size_tokens: int | None = None,
    mitigation_size_tokens: int | None = None,
) -> dict[str, Any]:
    """Execute crash failover, stale replay defense, and bounded-staleness verification."""
    lease_timeout = _validate_positive_float(lease_timeout_seconds, "lease_timeout_seconds")
    ttl_steps = _validate_positive_int(lease_ttl_steps, "lease_ttl_steps")
    ttl_seconds = _validate_positive_float(lease_ttl_seconds, "lease_ttl_seconds")
    max_reads = _validate_positive_int(access_max_reads, "access_max_reads")
    inv_cost = _validate_non_negative_int(invalidation_token_cost, "invalidation_token_cost")

    runbook_id = "runbook_state.yaml"
    mitigation_id = "mitigation_plan.md"
    default_runbook_tokens = int(DEFAULT_INCIDENT_ARTIFACTS[runbook_id]["size_tokens"])
    default_mitigation_tokens = int(DEFAULT_INCIDENT_ARTIFACTS[mitigation_id]["size_tokens"])
    runbook_tokens = _validate_positive_int(
        default_runbook_tokens if runbook_size_tokens is None else runbook_size_tokens,
        "runbook_size_tokens",
    )
    mitigation_tokens = _validate_positive_int(
        default_mitigation_tokens if mitigation_size_tokens is None else mitigation_size_tokens,
        "mitigation_size_tokens",
    )
    initial_runbook = str(DEFAULT_INCIDENT_ARTIFACTS[runbook_id]["initial_content"])
    initial_mitigation = str(DEFAULT_INCIDENT_ARTIFACTS[mitigation_id]["initial_content"])

    # ------------------------------------------------------------------
    # Phase A & B: Orphaned M-state crash recovery, fencing, and bus replay
    # ------------------------------------------------------------------
    reg = ArtifactRegistry()
    bus = InMemoryEventBus()
    coord = CoordinatorService(
        registry=reg,
        strategy=EagerStrategy(
            invalidation_token_cost=inv_cost,
            lease_timeout_seconds=lease_timeout,
        ),
        lease_timeout_seconds=lease_timeout,
        event_sink=bus,
    )
    coord.register_artifact(
        artifact_id=runbook_id,
        content=initial_runbook,
        size_tokens=runbook_tokens,
        author_id="incident_bot",
        initial_version=0,
    )
    runtimes = {aid: AgentRuntime(aid, coord, bus) for aid in _INCIDENT_AGENTS}
    ordered_runtimes = [runtimes[aid] for aid in _INCIDENT_AGENTS]
    checker = InvariantChecker(k_ver=3, k_steps=3)
    violations_total = 0

    def _audit(read_agent_id: str | None = None) -> None:
        nonlocal violations_total
        violations_total += len(
            checker.verify_coordinator(
                coord,
                runtimes=ordered_runtimes,
                read_agent_id=read_agent_id,
                artifact_id=runbook_id,
            )
        )

    triage = runtimes["triage_lead"]
    db_resp = runtimes["db_responder"]
    rollback = runtimes["rollback_bot"]
    comms = runtimes["status_comms"]

    # Step 1: Warm caches for triage_lead and db_responder.
    coord.advance_step(1)
    triage.read(runbook_id)
    _audit("triage_lead")
    db_resp.read(runbook_id)
    _audit("db_responder")

    # Step 2: triage_lead upgrades and writes two uncommitted drafts (Eager increments v: 0 -> 1 -> 2),
    # then crashes before committing.
    coord.advance_step(1)
    zombie_grant = triage.upgrade(runbook_id)
    triage.write(
        runbook_id,
        "incident: INC-4091\nstatus: uncommitted_draft_1\naction: drain_replica\n",
    )
    triage.write(
        runbook_id,
        "incident: INC-4091\nstatus: uncommitted_crash_payload\naction: force_drop\n",
    )
    version_before_crash_expiry = reg.get_version(runbook_id)
    _audit()

    # Advance simulated time past lease_timeout_seconds -> orphaned lock recovery.
    # Scale proportionally so tiny valid timeouts do not lose float64 precision.
    advance_delta = lease_timeout * 1.05
    if not math.isfinite(advance_delta):
        advance_delta = lease_timeout
    expired_artifacts = coord.advance_time(advance_delta)
    version_after_crash_expiry = reg.get_version(runbook_id)
    content_after_crash_expiry = reg.get_content(runbook_id)
    states_after_crash_expiry = {
        aid: runtimes[aid].get_state(runbook_id).value for aid in _INCIDENT_AGENTS
    }
    _audit()

    # Zombie COMMIT #1 (after lease expired, no active lease) must fail with StaleLeaseFencingError.
    zombie_post_expiry_rejected = False
    zombie_post_expiry_code: str | None = None
    try:
        coord.commit(
            agent_id="triage_lead",
            artifact_id=runbook_id,
            fencing_token=zombie_grant.fencing_token,
            content_override="zombie_overwrite_post_expiry",
        )
    except StaleLeaseFencingError as exc:
        zombie_post_expiry_rejected = True
        zombie_post_expiry_code = exc.code

    # Step 3: Surviving responder db_responder takes over cleanly, acquires a strictly newer token,
    # stages mitigation v1, and rejects a second zombie COMMIT arriving mid-lease.
    coord.advance_step(1)
    db_resp.fetch(runbook_id)
    _audit("db_responder")
    failover_grant = db_resp.upgrade(runbook_id)
    v1_payload = (
        "incident: INC-4091\nstatus: mitigated_stage_1\n"
        "owner: db_responder\naction: promoted_standby\n"
    )
    db_resp.write(runbook_id, v1_payload)

    zombie_mid_lease_rejected = False
    try:
        coord.commit(
            agent_id="triage_lead",
            artifact_id=runbook_id,
            fencing_token=zombie_grant.fencing_token,
            content_override="zombie_overwrite_mid_lease",
        )
    except StaleLeaseFencingError:
        zombie_mid_lease_rejected = True

    receipt_v1 = db_resp.commit(runbook_id)
    _audit()

    # status_comms syncs v1 into S.
    coord.advance_step(1)
    comms_read_v1 = comms.read(runbook_id)
    _audit("status_comms")

    # Phase B.1: Replay duplicate INVALIDATE (version <= v1) and duplicate COMMIT (token_v1) at v1.
    inv_tokens_before_replays = coord.invalidation_tokens
    inv_count_before_replays = coord.invalidation_count
    stale_rejects_before_replays = coord.stale_commit_rejections

    dup_invalidate_v1 = ProtocolMessage(
        type="INVALIDATE",
        timestamp=coord.now(),
        agent_id="db_responder",
        artifact_id=runbook_id,
        version=receipt_v1.committed_version,
        fencing_token=failover_grant.fencing_token,
        vector_clock=db_resp.vector_clock,
        payload={"target_agent_id": "status_comms", "reason": "network_duplicate"},
    )
    bus.replay_message(dup_invalidate_v1, coordinator=coord)
    comms_state_after_stale_inv_v1 = comms.get_state(runbook_id).value

    dup_commit_same_v1 = ProtocolMessage(
        type="COMMIT",
        timestamp=coord.now(),
        agent_id="db_responder",
        artifact_id=runbook_id,
        version=receipt_v1.committed_version,
        fencing_token=failover_grant.fencing_token,
        vector_clock=db_resp.vector_clock,
        payload={"content": v1_payload},
    )
    replay_ack_same_v1 = bus.replay_message(dup_commit_same_v1, coordinator=coord)
    inv_tokens_after_same_epoch_replay = coord.invalidation_tokens
    inv_count_after_same_epoch_replay = coord.invalidation_count
    stale_rejects_after_same_epoch_replay = coord.stale_commit_rejections
    _audit()

    # Phase B.2: rollback_bot commits a strictly newer version v2 > v1, and status_comms syncs v2.
    coord.advance_step(1)
    rollback.read(runbook_id)
    _audit("rollback_bot")
    v2_grant = rollback.upgrade(runbook_id)
    v2_payload = (
        "incident: INC-4091\nstatus: resolved_stage_2\n"
        "owner: rollback_bot\naction: verified_checksums_and_closed\n"
    )
    rollback.write(runbook_id, v2_payload)
    receipt_v2 = rollback.commit(runbook_id)
    _audit()

    coord.advance_step(1)
    comms_read_v2 = comms.read(runbook_id)
    _audit("status_comms")

    inv_tokens_before_v1_after_v2 = coord.invalidation_tokens
    inv_count_before_v1_after_v2 = coord.invalidation_count
    stale_rejects_before_v1_after_v2 = coord.stale_commit_rejections

    # CRITICAL: Delayed network duplicate of db_responder's OLD committed COMMIT(token_v1)
    # arrives AFTER v2 > v1 has been committed! Must return idempotent receipt_v1 WITHOUT
    # reverting canonical v2 content/version or invalidating status_comms.
    stale_committed_replay_msg = ProtocolMessage(
        type="COMMIT",
        timestamp=coord.now(),
        agent_id="db_responder",
        artifact_id=runbook_id,
        version=receipt_v1.committed_version,
        fencing_token=failover_grant.fencing_token,
        vector_clock=db_resp.vector_clock,
        payload={"content": v1_payload},
    )
    stale_v1_replay_ack = bus.replay_message(stale_committed_replay_msg, coordinator=coord)

    # Also replay a stale INVALIDATE(v1) against status_comms (already synced at v2 > v1).
    stale_inv_v1_against_v2 = ProtocolMessage(
        type="INVALIDATE",
        timestamp=coord.now(),
        agent_id="db_responder",
        artifact_id=runbook_id,
        version=receipt_v1.committed_version,
        fencing_token=failover_grant.fencing_token,
        vector_clock=db_resp.vector_clock,
        payload={"target_agent_id": "status_comms", "reason": "delayed_v1_invalidate"},
    )
    bus.replay_message(stale_inv_v1_against_v2, coordinator=coord)

    canonical_version_after_stale_replay = reg.get_version(runbook_id)
    canonical_content_after_stale_replay = reg.get_content(runbook_id)
    canonical_checksum_after_stale_replay = reg.get_metadata(runbook_id).checksum
    comms_state_after_stale_replay = comms.get_state(runbook_id).value
    comms_version_after_stale_replay = comms.get_cache_entry(runbook_id).last_sync_version
    inv_tokens_after_v1_replay = coord.invalidation_tokens
    inv_count_after_v1_replay = coord.invalidation_count
    stale_rejects_after_v1_replay = coord.stale_commit_rejections
    _audit()

    # Phase B.3: Cross-agent spoofing of an already-committed token (triage_lead replaying
    # db_responder's token_v1) must be rejected with StaleLeaseFencingError.
    cross_agent_spoof_rejected = False
    try:
        coord.commit(
            agent_id="triage_lead",
            artifact_id=runbook_id,
            fencing_token=failover_grant.fencing_token,
            content_override="spoofed_agent_commit",
        )
    except StaleLeaseFencingError:
        cross_agent_spoof_rejected = True

    version_history = coord.get_version_history(runbook_id)
    history_violations = checker.check_version_history(version_history, artifact_id=runbook_id)
    violations_total += len(history_violations)

    # ------------------------------------------------------------------
    # Phase C: Bounded-staleness policy enforcement (LeaseStrategy + AccessCountStrategy)
    # ------------------------------------------------------------------
    lease_reg = ArtifactRegistry()
    lease_coord = CoordinatorService(
        registry=lease_reg,
        strategy=LeaseStrategy(
            ttl_steps=ttl_steps,
            ttl_seconds=ttl_seconds,
            invalidation_token_cost=inv_cost,
        ),
    )
    lease_coord.register_artifact(
        artifact_id=mitigation_id,
        content=initial_mitigation,
        size_tokens=mitigation_tokens,
        author_id="incident_bot",
    )
    lease_agent = AgentRuntime("status_comms", lease_coord)
    lease_checker = InvariantChecker(k_ver=3, k_steps=max(3, ttl_steps))

    lease_miss_1 = lease_agent.read(mitigation_id)
    lease_coord.advance_step(ttl_steps - 1)
    lease_hit_before_ttl = lease_agent.read(mitigation_id)
    lease_coord.advance_step(1)  # Hits exact ttl_steps boundary
    state_after_step_ttl = lease_agent.get_state(mitigation_id).value
    lease_refetch_after_step_ttl = lease_agent.read(mitigation_id)

    lease_coord.advance_time(ttl_seconds)  # Hits exact ttl_seconds boundary
    state_after_time_ttl = lease_agent.get_state(mitigation_id).value
    lease_refetch_after_time_ttl = lease_agent.read(mitigation_id)
    lease_violations = len(
        lease_checker.verify_coordinator(
            lease_coord, runtimes=[lease_agent], read_agent_id="status_comms"
        )
    )

    acc_reg = ArtifactRegistry()
    acc_coord = CoordinatorService(
        registry=acc_reg,
        strategy=AccessCountStrategy(
            max_reads=max_reads,
            invalidation_token_cost=inv_cost,
        ),
    )
    acc_coord.register_artifact(
        artifact_id=mitigation_id,
        content=initial_mitigation,
        size_tokens=mitigation_tokens,
        author_id="incident_bot",
    )
    acc_agent = AgentRuntime("status_comms", acc_coord)
    acc_checker = InvariantChecker(k_ver=3, k_steps=max(3, max_reads))

    acc_initial_miss = acc_agent.read(mitigation_id)
    acc_hits_observed = 0
    for _ in range(max_reads):
        acc_coord.advance_step(1)
        read_res = acc_agent.read(mitigation_id)
        if read_res.cache_hit:
            acc_hits_observed += 1
    state_after_access_cap = acc_agent.get_state(mitigation_id).value
    acc_refetch_after_cap = acc_agent.read(mitigation_id)
    acc_violations = len(
        acc_checker.verify_coordinator(
            acc_coord, runtimes=[acc_agent], read_agent_id="status_comms"
        )
    )

    result = {
        "use_case": "incident_failover_guard",
        "config": {
            "agents": list(_INCIDENT_AGENTS),
            "lease_timeout_seconds": lease_timeout,
            "lease_ttl_steps": ttl_steps,
            "lease_ttl_seconds": ttl_seconds,
            "access_max_reads": max_reads,
            "invalidation_token_cost": inv_cost,
        },
        "crash_failover": {
            "zombie_fencing_token": zombie_grant.fencing_token,
            "failover_fencing_token": failover_grant.fencing_token,
            "v2_fencing_token": v2_grant.fencing_token,
            "expired_artifacts": expired_artifacts,
            "lease_expiry_count": coord.lease_expiry_count,
            "version_before_crash_expiry": version_before_crash_expiry,
            "version_after_crash_expiry": version_after_crash_expiry,
            "monotonic_version_preserved": (
                version_after_crash_expiry >= version_before_crash_expiry
            ),
            "uncommitted_payload_reverted": (content_after_crash_expiry == initial_runbook),
            "all_agents_invalidated_on_expiry": all(
                st == "I" for st in states_after_crash_expiry.values()
            ),
            "states_after_crash_expiry": states_after_crash_expiry,
            "zombie_post_expiry_rejected": zombie_post_expiry_rejected,
            "zombie_post_expiry_code": zombie_post_expiry_code,
            "zombie_mid_lease_rejected": zombie_mid_lease_rejected,
            "total_stale_commit_rejections": coord.stale_commit_rejections,
        },
        "replay_defense": {
            "v1_committed_version": receipt_v1.committed_version,
            "v2_committed_version": receipt_v2.committed_version,
            "v2_strictly_greater_than_v1": (
                receipt_v2.committed_version > receipt_v1.committed_version
            ),
            "same_epoch_replay_version": (
                replay_ack_same_v1["committed_version"]
                if replay_ack_same_v1 is not None
                else None
            ),
            "comms_state_after_stale_inv_v1": comms_state_after_stale_inv_v1,
            "stale_v1_after_v2_replay_version": (
                stale_v1_replay_ack["committed_version"]
                if stale_v1_replay_ack is not None
                else None
            ),
            "stale_v1_after_v2_replay_token": (
                stale_v1_replay_ack["fencing_token"]
                if stale_v1_replay_ack is not None
                else None
            ),
            "canonical_version_preserved_at_v2": (
                canonical_version_after_stale_replay == receipt_v2.committed_version
            ),
            "canonical_content_preserved_at_v2": (
                canonical_content_after_stale_replay == v2_payload
                and canonical_checksum_after_stale_replay == compute_sha256(v2_payload)
            ),
            "comms_preserved_in_shared_at_v2": (
                comms_state_after_stale_replay == "S"
                and comms_version_after_stale_replay == receipt_v2.committed_version
                and comms_read_v1.version == receipt_v1.committed_version
                and comms_read_v2.version == receipt_v2.committed_version
            ),
            "zero_extra_invalidations_on_stale_replay": (
                inv_tokens_after_same_epoch_replay == inv_tokens_before_replays
                and inv_count_after_same_epoch_replay == inv_count_before_replays
                and stale_rejects_after_same_epoch_replay == stale_rejects_before_replays
                and inv_tokens_after_v1_replay == inv_tokens_before_v1_after_v2
                and inv_count_after_v1_replay == inv_count_before_v1_after_v2
                and stale_rejects_after_v1_replay == stale_rejects_before_v1_after_v2
                and stale_rejects_before_replays == 2
            ),
            "cross_agent_spoof_rejected": cross_agent_spoof_rejected,
            "version_history": version_history,
        },
        "bounded_staleness": {
            "lease_policy": {
                "initial_miss_tokens": lease_miss_1.sync_tokens,
                "hit_before_step_ttl": lease_hit_before_ttl.cache_hit,
                "state_after_step_ttl": state_after_step_ttl,
                "refetch_after_step_ttl_miss": not lease_refetch_after_step_ttl.cache_hit,
                "state_after_time_ttl": state_after_time_ttl,
                "refetch_after_time_ttl_miss": not lease_refetch_after_time_ttl.cache_hit,
                "total_fetch_count": lease_coord.fetch_count,
                "invariant_violations": lease_violations,
            },
            "access_count_policy": {
                "initial_miss_tokens": acc_initial_miss.sync_tokens,
                "local_hits_before_expiry": acc_hits_observed,
                "state_after_access_cap": state_after_access_cap,
                "refetch_after_cap_miss": not acc_refetch_after_cap.cache_hit,
                "total_fetch_count": acc_coord.fetch_count,
                "invariant_violations": acc_violations,
            },
        },
        "audit": {
            "total_invariant_violations": violations_total + lease_violations + acc_violations,
            "all_safety_checks_passed": (
                violations_total == 0
                and lease_violations == 0
                and acc_violations == 0
                and zombie_post_expiry_rejected
                and zombie_mid_lease_rejected
                and cross_agent_spoof_rejected
                and canonical_version_after_stale_replay == receipt_v2.committed_version
                and canonical_content_after_stale_replay == v2_payload
            ),
        },
    }
    return copy.deepcopy(result)
