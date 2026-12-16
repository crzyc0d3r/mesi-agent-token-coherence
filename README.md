# MESI Artifact Cache Coherence Engine for Multi-Agent Synchronization

A pure-Python 3.10+ implementation of the four-state **MESI (`M`, `E`, `S`, `I`) artifact cache coherence protocol** for multi-agent reasoning pipelines, eliminating triply-multiplicative $O(n \cdot S \cdot |D|)$ full-artifact broadcast overhead while enforcing single-writer safety (`SWMR`), monotonic versioning, fencing-token lease recovery, and matching-unit bounded staleness.

## Problem & Formal Foundations

Multi-agent orchestration systems that rebroadcast full shared artifacts to every subscribing agent at every reasoning step incur synchronization cost:

$$T_{\text{broadcast}} = n \cdot S \cdot \sum_{i=1}^{m} |d_i|$$

Under conditional artifact access $R(a, s) \subseteq D$, externalizing shared artifacts behind an **Artifact Coherence System (ACS)** $\langle A, D, \Sigma, \delta, \alpha, T \rangle$ reduces synchronization traffic to cold-fill and write-driven invalidations:

- **$A$**: finite set of reasoning agents
- **$D = \{d_1, \dots, d_m\}$**: externalized shared artifacts with token sizes $|d_i|$
- **$\Sigma = \{M, E, S, I\}$**: per-agent, per-artifact cache states (**Modified**, **Exclusive**, **Shared**, **Invalid**)
- **$\delta$**: strategy-parameterized transition table (`LazyStrategy` default vs `EagerStrategy`) over events `{read, write, upgrade, fetch, invalidate, commit}`
- **$\alpha: A \times D \to \Sigma$**: global directory state configuration
- **$T: \Sigma \to \{0, 1\}$**: validity predicate where $T(I) = 0$ and $T(s) = 1$ for $s \in \{M, E, S\}$

### Theorem 1: Coherent Synchronization Bounds

Under full-artifact cache-miss fills (A1) and authority-serialized writes (A2) with $W(d_i)$ writes over $S$ steps and volatility $V(d_i) = W(d_i) / S \in [0, 1]$:

$$T_{\text{coherent}} \le \sum_{i=1}^{m} n \cdot \bigl(n + W(d_i)\bigr) \cdot |d_i|$$

$$\text{Savings} \ge 1 - \frac{\sum_{i=1}^{m} n \cdot (n + W(d_i)) \cdot |d_i|}{n \cdot S \cdot \sum_{i=1}^{m} |d_i|} = 1 - \frac{n}{S} - V \quad (\text{uniform } |d_i|)$$

Synchronization savings are strictly positive analytically whenever $S > n + W(d_i)$, yielding the analytical volatility cliff $V^* = 1 - n / S$ ($0.90$ for $n=4, S=40$). Under `LazyStrategy`, deferred invalidation until `Commit` collapses consecutive writes and skipped intermediate peer reads into single on-demand re-fetches, preserving positive empirical token savings even at and beyond $V^*$.

## Architecture & State Machine

```mermaid
flowchart TD
    AgentA["AgentRuntime a (ArtifactCache + VectorClock)"]
    AgentB["AgentRuntime b (ArtifactCache + VectorClock)"]
    Bus["InMemoryEventBus (ProtocolMessage + 12-token InvalidationSignal)"]
    Coord["CoordinatorService (Directory + Exclusive Lock + Fencing + Lease TTL)"]
    Reg["ArtifactRegistry (Committed Payload + SHA-256 + MonotonicVersionCounter)"]

    AgentA -->|"Read / Fetch / Upgrade / Write / Commit"| Coord
    AgentB -->|"Read / Fetch / Upgrade / Write / Commit"| Coord
    Coord -->|"Persist & Fetch"| Reg
    Coord -->|"INVALIDATE / VERSION_UPDATE / LEASE_EXPIRED"| Bus
    Bus -->|"Idempotent Signal Delivery"| AgentA
    Bus -->|"Idempotent Signal Delivery"| AgentB
```

```mermaid
stateDiagram-v2
    [*] --> I
    I --> S: Fetch (transfer |d| tokens)
    S --> S: Read (0 sync tokens, refresh lastSyncStep)
    S --> E: Upgrade (acquire lock + fencing_token + lease tau)
    S --> I: Invalidate / UpgradeConflict / TTL or AccessCount expiry
    E --> E: Read (0 sync tokens)
    E --> M: Write (Lazy stages locally, Eager increments version)
    M --> M: Write / Read (collapse consecutive edits)
    M --> S: Commit (persist SHA-256 + VectorClock, release lock)
    E --> I: Lease TTL tau expired
    M --> I: Lease TTL tau expired (revert uncommitted write)
```

## Safety Invariants & Recovery Mechanisms

1. **`SWMR` (`SingleWriter`)**: Never two agents simultaneously in `M` or holding concurrent writer locks in `{E, M}` on the same artifact. Simultaneous `UPGRADE_REQUEST` envelopes are serialized in deterministic FIFO arrival order; contending requesters transition `S -> I` with `UPGRADE_CONFLICT` and must `Fetch` before retrying.
2. **`MonotonicVersion`**: `artifactVersion` never decreases across any transition, late commit rejection, or lease rollback.
3. **Matching-Unit `BoundedStaleness`**:
   - **`VersionLag`**: `artifactVersion - lastSyncVersion[a] <= K_ver` catches missed-write bursts (e.g., 100 writes within a single step) immediately.
   - **`StepSinceSync`**: `currentStep - lastSyncStep[a] <= K_steps` compares step counters in matching step units. Valid reads where `lastSyncVersion[a] == artifactVersion` refresh `lastSyncStep[a] = currentStep`, preventing false alarms on repeated reads of unmodified artifacts.
4. **Orphaned `M`-State Lease TTL & Fencing Tokens**: Each `Upgrade` issues a strictly increasing `fencing_token` bounded by lease timer $\tau$ (default `30.0s`). If `Commit` fails to arrive before $\tau$ expires, `CoordinatorService` invalidates the fencing token, reverts uncommitted staged writes without decreasing `artifactVersion`, transitions all agents to `I`, and rejects any late zombie `Commit` with `STALE_LEASE_FENCING`.
5. **Idempotent Bus Replay**: Duplicate `INVALIDATE` signals and replayed already-committed `COMMIT` envelopes (tracked by `(artifact_id, fencing_token)` receipts) execute idempotently without double-charging tokens or mutating canonical state.

## Pluggable Synchronization Strategies

- **`LazyStrategy` (default)**: Acquires exclusive authority lock on `Upgrade` while deferring peer `INVALIDATE` broadcasts until `Commit`, collapsing consecutive writes and unaccessed versions.
- **`EagerStrategy`**: Broadcasts `INVALIDATE` (`12` tokens/peer) immediately on `Upgrade` and increments `artifactVersion` on each `Write`.
- **`LeaseStrategy`**: Wraps coherence with configurable step (`ttl_steps`) and/or wall-clock (`ttl_seconds`) TTL expiration of `S` entries to `I`.
- **`AccessCountStrategy`**: Expires cached `S` entries to `I` after `k` local cache-hit reads (`max_reads=k`).
- **`BroadcastBaseline`**: Rebroadcasts full artifacts to all $n$ agents every step ($n \cdot S \cdot \sum |d_i|$ tokens).

## Code Map

| File | Description |
| :--- | :--- |
| `.gitignore` | Standard Python bytecode, test cache, and build artifact exclusions. |
| `README.md` | Protocol specification, Theorem 1 bounds, Mermaid diagrams, code map, and CLI usage guide. |
| `requirements.txt` | Dependency manifest documenting zero external runtime dependencies (Python 3.10+ stdlib). |
| `main.py` | Top-level CLI entrypoint invoking `mesi_token_coherence.cli.main`. |
| `mesi_token_coherence/__init__.py` | Public package exports across states, clocks, types, strategies, coordinator, runtime, verifier, and simulator. |
| `mesi_token_coherence/__main__.py` | Module execution entrypoint supporting `python -m mesi_token_coherence`. |
| `mesi_token_coherence/states.py` | `MESIState`, `TransitionEvent`, `validity_predicate`, `EAGER_TRANSITION_TABLE`, `LAZY_TRANSITION_TABLE`, and `ArtifactCoherenceSystem`. |
| `mesi_token_coherence/clock.py` | Immutable `VectorClock` with causal ordering and elementwise merge, `MonotonicVersionCounter`, and `FencingTokenGenerator`. |
| `mesi_token_coherence/types.py` | `ArtifactMetadata` (SHA-256), `CacheEntry`, `ProtocolMessage` JSON envelope, `InvalidationSignal`, and typed protocol exceptions. |
| `mesi_token_coherence/strategies.py` | `SyncStrategy`, `LazyStrategy`, `EagerStrategy`, `LeaseStrategy`, `AccessCountStrategy`, and `BroadcastBaseline`. |
| `mesi_token_coherence/coordinator.py` | `ArtifactRegistry` and `CoordinatorService` implementing directory state, FIFO serialization, fencing validation, and lease TTL recovery. |
| `mesi_token_coherence/runtime.py` | `ArtifactCache`, `AgentRuntime` (with optional deterministic `step_hook`), `ReadResult`, and `InMemoryEventBus`. |
| `mesi_token_coherence/verifier.py` | `InvariantChecker` and `BFSStateSpaceExplorer` bounded model checker (`Lazy`, `Eager`, and `BrokenUpgrade` counterexample finder). |
| `mesi_token_coherence/simulator.py` | Theorem 1 analytical helpers and deterministic discrete-event `SimulationEngine` (Scenarios A-D, volatility cliff, strategies, pointer cold-miss, scaling). |
| `mesi_token_coherence/cli.py` | Command-line parser and tabular/JSON reporters for `all`, `verify`, `scenarios`, `cliff`, `strategies`, and `scaling`. |
| `tests/__init__.py` | Unit test package marker for `unittest` discovery. |
| `tests/test_states_and_clock.py` | Tests for MESI state tables, `ArtifactCoherenceSystem`, `VectorClock` causal ordering/immutability, counters, and message schemas. |
| `tests/test_protocol_and_edge_cases.py` | Tests for Lazy/Eager lifecycles, orphaned `M`-state lease recovery, `STALE_LEASE_FENCING`, `UPGRADE_CONFLICT`, FIFO order, and idempotent replay. |
| `tests/test_verifier.py` | Tests for bounded BFS model checking (`n=3, K_ver=3, K_steps=3`), `BrokenUpgrade` 3-step SWMR counterexample, unmodified read refresh, and 100-write lag detection. |
| `tests/test_simulator_and_cli.py` | Tests for Theorem 1 bounds, Canonical Scenarios A-D, volatility cliff, pointer-semantics workload, scaling sweeps, and `PYTHONHASHSEED` CLI determinism. |

## Run & Test Instructions

Requires **Python 3.10+** (standard library only; no `pip install` needed):

```bash
# Run the complete unit test suite
python -m unittest discover -s tests -v

# Run end-to-end verification, Canonical Scenarios A-D, and strategy comparison
python main.py all

# Run individual benchmark & verification suites
python main.py verify
python main.py scenarios
python main.py cliff
python main.py strategies
python main.py scaling

# Emit deterministic JSON output or invoke via module entrypoint
python -m mesi_token_coherence scenarios --json
python -m mesi_token_coherence verify --json
```

## References

- **Multi-Agent Artifact Cache Coherence Paper**: [https://arxiv.org/abs/2603.15183](https://arxiv.org/abs/2603.15183)
- **Reference Upstream Repository**: [https://github.com/hipvlady/agent-coherence](https://github.com/hipvlady/agent-coherence)
- **Related Multi-Agent Context & Synchronization Work**: [https://arxiv.org/abs/2603.09875](https://arxiv.org/abs/2603.09875)
