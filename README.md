# MESI cache coherence for multi-agent systems

This Python simulator compares two ways to share artifacts across agents.
A broadcast sends every artifact at every step. A coherent cache fetches
artifacts on demand and invalidates stale copies after writes. Run
`python -m mesi_token_coherence scenarios` to compare token costs, or see
[Run and test](#run-and-test) for the full set of experiments.

The protocol allows a single writer per artifact, keeps versions monotonic
and uses fencing tokens to reject late commits after a lease expires. It
tracks version lag separately from time since the last synchronization.

## Synchronization cost

Suppose $`n`$ agents take $`S`$ steps and $`D = \{d_1, \ldots, d_m\}`$ contains
the shared artifacts. Artifact $`d_i`$ has $`|d_i|`$ tokens. A full broadcast costs

```math
T_{\mathrm{broadcast}} = n S \sum_{i=1}^{m} |d_i|.
```

With caching, agent $`a`$ reads a subset $`R(a,s) \subseteq D`$ at step $`s`$.
The artifact coherence system $`\langle A, D, \Sigma, \delta, \alpha, T \rangle`$
uses the following definitions.

- $`A`$ is the set of agents and $`D`$ is the set of artifacts.
- $`\Sigma = \{M, E, S, I\}`$ represents **Modified**, **Exclusive**, **Shared** and **Invalid**. Here the state label `S` means Shared.
- $`\delta`$ selects transitions for read, write, upgrade, fetch, invalidate and commit events. The default strategy is `LazyStrategy`.
- $`\alpha: A \times D \to \Sigma`$ maps each agent and artifact to its cache state.
- $`T: \Sigma \to \{0,1\}`$ indicates validity. Only the Invalid state has $`T(I)=0`$.

### Theorem 1 and the savings bound

The model assumes a full artifact transfer on a cache miss and serialized
writes at the coordinator. Let $`W(d_i)`$ count writes to artifact $`d_i`$ over
the run. The simulator uses this upper bound on synchronization traffic.

```math
T_{\mathrm{coherent}} \le \sum_{i=1}^{m} n\bigl(n + W(d_i)\bigr)|d_i|.
```

For a positive broadcast cost, define $`V`$ as the **token-weighted mean**
of the per-artifact write rates $`W(d_i)/S`$. If all artifacts have the same
size, this is the ordinary mean. The relative savings satisfy

```math
V = \frac{\sum_{i=1}^{m} W(d_i)|d_i|}{S \sum_{i=1}^{m}|d_i|}, \qquad 1 - \frac{T_{\mathrm{coherent}}}{T_{\mathrm{broadcast}}} \ge 1 - \frac{n}{S} - V.
```

The lower bound reaches zero at $`V^* = 1 - n/S`$. For $`n=4`$ and $`S=40`$ the
threshold is $`0.90`$. Actual savings can remain positive above this point.
For example, `LazyStrategy` defers invalidation until commit, so a reader
may skip several intermediate writes and fetch only the latest version.

## Architecture and state transitions

![Agents exchange invalidations through the event bus while the coordinator manages exclusive access.](docs/architecture.svg)

![MESI cache states, fetches, writes, commits and lease expiry.](docs/mesi-states.svg)

<details>
<summary>Editable diagram sources</summary>

````markdown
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
````

</details>

## Safety and recovery

1. **`SWMR` (`SingleWriter`)**: Never two agents simultaneously in `M` or holding concurrent writer locks in `{E, M}` on the same artifact. Simultaneous `UPGRADE_REQUEST` envelopes are serialized in deterministic FIFO arrival order; contending requesters transition `S -> I` with `UPGRADE_CONFLICT` and must `Fetch` before retrying.
2. **`MonotonicVersion`**: `artifactVersion` never decreases across any transition, late commit rejection, or lease rollback.
3. **Matching-Unit `BoundedStaleness`**:
   - **`VersionLag`**: `artifactVersion - lastSyncVersion[a] <= K_ver` catches missed-write bursts (e.g., 100 writes within a single step) immediately.
   - **`StepSinceSync`**: `currentStep - lastSyncStep[a] <= K_steps` compares step counters in matching step units. Valid reads where `lastSyncVersion[a] == artifactVersion` refresh `lastSyncStep[a] = currentStep`, preventing false alarms on repeated reads of unmodified artifacts.
4. **Orphaned `M`-State Lease TTL & Fencing Tokens**: Each `Upgrade` issues a strictly increasing `fencing_token` bounded by lease timer $`\tau`$ (default `30.0s`). If `Commit` fails to arrive before $`\tau`$ expires, `CoordinatorService` invalidates the fencing token, reverts uncommitted staged writes without decreasing `artifactVersion`, transitions all agents to `I`, and rejects any late zombie `Commit` with `STALE_LEASE_FENCING`.
5. **Idempotent Bus Replay**: Duplicate `INVALIDATE` signals and replayed already-committed `COMMIT` envelopes (tracked by `(artifact_id, fencing_token)` receipts) execute idempotently without double-charging tokens or mutating canonical state.

## Synchronization strategies

- **`LazyStrategy` (default)**: Acquires exclusive authority lock on `Upgrade` while deferring peer `INVALIDATE` broadcasts until `Commit`, collapsing consecutive writes and unaccessed versions.
- **`EagerStrategy`**: Broadcasts `INVALIDATE` (`12` tokens/peer) immediately on `Upgrade` and increments `artifactVersion` on each `Write`.
- **`LeaseStrategy`**: Wraps coherence with configurable step (`ttl_steps`) and/or wall-clock (`ttl_seconds`) TTL expiration of `S` entries to `I`.
- **`AccessCountStrategy`**: Expires cached `S` entries to `I` after `k` local cache-hit reads (`max_reads=k`).
- **`BroadcastBaseline`**: Rebroadcasts full artifacts to all $`n`$ agents every step ($`n \cdot S \cdot \sum |d_i|`$ tokens).

## Practical Use Cases

Three standalone offline workflows under `use_cases/` demonstrate how to apply `CoordinatorService`, `ArtifactRegistry`, `AgentRuntime`, `InMemoryEventBus`, `InvariantChecker`, `BFSStateSpaceExplorer`, and `SimulationEngine` to concrete multi-agent engineering tasks:

1. **Collaborative Multi-Agent Patch & Spec Review Pipeline (`use_cases/code_review_pipeline.py`)**: Coordinates 5 specialized agents (`architect`, `coder`, `reviewer`, `security_auditor`, `qa_runner`) over `architecture_spec.md`, `patch_diff.py`, and `test_matrix.json` across 3 sprints. Compares `LazyStrategy` (`186,584` sync tokens, `89.34%` savings vs `1,751,040` broadcast tokens) against `EagerStrategy` (`241,916` sync tokens, `86.18%` savings), verifies multi-draft write collapsing under Lazy, strict mid-lease SWMR read-through under Eager (peers remain in `I` until commit), zero invalidations sent to cold peers, and FIFO `UPGRADE_CONFLICT` recovery.
2. **Crash-Resilient Incident Runbook Coordination & Replay Guard (`use_cases/incident_failover_guard.py`)**: Exercises a 4-agent incident response cluster (`triage_lead`, `db_responder`, `rollback_bot`, `status_comms`) through an orphaned `M`-state writer crash, lease TTL rollback preserving `MonotonicVersion`, late zombie `STALE_LEASE_FENCING` rejection (post-expiry and mid-lease), idempotent duplicate bus replay including stale committed-token replay after a newer commit (`v2 > v1`) without reverting canonical `v2` state, cross-agent token-spoofing rejection, and `LeaseStrategy` / `AccessCountStrategy` bounded-staleness expiry.
3. **Context-Window Pointer-Eviction & Strategy Capacity Planner (`use_cases/capacity_and_eviction_planner.py`)**: Evaluates exact rational Theorem 1 bounds and volatility-cliff regimes (`V* = 1 - n/S`, including the exact `n=7, S=10, V=0.30` cliff boundary), ranks all 5 synchronization strategies, runs live `S -> I` `pointer_context_eviction` audits and pinned (`0.0`) vs full-eviction (`1.0`) calibrations to choose between Eager pre-populated caches and Lazy pointer dereferencing, and gates deployment with a bounded `BFSStateSpaceExplorer` check (`n=3, K_ver=3, K_steps=3`; `Lazy` and `Eager` pass while `BrokenUpgrade` fails in 3 transitions).

Run all practical use cases (or a single case) offline with pure stdlib Python:

```bash
python -m use_cases
python -m use_cases --case code-review --json
python -m use_cases --case incident-failover --json
python -m use_cases --case capacity-planner --seed 20260305 --json
```

## Benchmarks

Reproducible offline benchmarks live in `benchmarks/bench_use_cases.py`, using `time.perf_counter()` after warmup with rotated interleaved execution for multi-regime comparisons, linear-interpolated percentiles, and a separate post-GC `tracemalloc` pass for isolated peak heap reporting. Coherent wall-clock timings include inline per-operation `InvariantChecker` verification overhead; top-level `mesi_agent_scaling_sweep` throughput aggregates all 80 simulation steps across `n=2..16` while per-scale timings and throughputs are emitted in JSON `scales`.

Sample local run (`python benchmarks/bench_use_cases.py --runs 5 --warmup 1 --seed 20260305`; wall-clock latency varies by CPU while token counts and invariants are deterministic):

| Benchmark | Mean (ms) | P50 (ms) | P95 (ms) | Throughput (ops/s) | Unit | Peak Heap (KiB) |
| :--- | ---: | ---: | ---: | ---: | :--- | ---: |
| `code_review_pipeline` (Lazy) | 4.913 | 4.845 | 5.166 | 3867.3 | `protocol_steps` | 71.4 |
| `incident_failover_guard` | 0.820 | 0.793 | 0.913 | 1219.0 | `failover_scenarios` | 47.1 |
| `mesi_agent_scaling_sweep` (`n=2..16`) | 73.092 | 73.280 | 73.691 | 1094.5 | `simulation_steps` | 158.5 |
| `capacity_and_eviction_planner` (planner) | 57.157 | 56.798 | 58.781 | 17.5 | `capacity_plans` | 285.9 |
| `capacity_and_eviction_planner` (BFS gate, `n=3`) | 192.290 | 192.081 | 195.273 | 5.2 | `bfs_gate_suites` | 3768.8 |

Multi-scale agent sweep (`m=3`, `|d|=4096`, `S=20`, `V=0.10`, `seed=20260305`, interleaved Lazy vs Broadcast):

| Agents (`n`) | Lazy Mean (ms) | Broadcast Mean (ms) | Lazy Sync Tokens | Broadcast Tokens | Token Savings |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 2.004 | 2.635 | 49,224 | 491,520 | 89.99% |
| 4 | 4.037 | 5.123 | 114,880 | 983,040 | 88.31% |
| 8 | 13.142 | 15.043 | 233,880 | 1,966,080 | 88.10% |
| 16 | 53.910 | 55.649 | 508,840 | 3,932,160 | 87.06% |

## Code map

| File | Description |
| :--- | :--- |
| `.gitignore` | Standard Python bytecode, test cache, and build artifact exclusions. |
| `README.md` | Protocol specification, Theorem 1 bounds, protocol diagrams, code map, and CLI usage guide. |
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
| `tests/test_use_cases.py` | End-to-end unit, edge-case, core boundary regression, CLI determinism, and benchmark harness validation tests for the practical use cases. |
| `use_cases/__init__.py` | Public exports for the three offline multi-agent coherence use cases. |
| `use_cases/__main__.py` | CLI entrypoint (`python -m use_cases`) supporting `--case`, `--seed`, and `--json`. |
| `use_cases/code_review_pipeline.py` | 5-agent patch and spec review pipeline comparing Lazy, Eager (with mid-lease SWMR read-through), and Broadcast regimes. |
| `use_cases/incident_failover_guard.py` | 4-agent incident runbook failover guard verifying crash TTL rollback, zombie fencing, stale `v1 < v2` replay defense, and Lease/AccessCount staleness policies. |
| `use_cases/capacity_and_eviction_planner.py` | Exact volatility-cliff capacity planner, live `pointer_context_eviction` audit and calibration, 5-strategy ranking, and bounded BFS safety gate. |
| `benchmarks/__init__.py` | Offline benchmark package marker. |
| `benchmarks/bench_use_cases.py` | Reproducible latency, throughput, scaling, and isolated peak-heap benchmark suite with `--runs`, `--warmup`, `--seed`, and `--json`. |
| `docs/architecture.svg` | Vector architecture diagram illustrating agents, event bus, coordinator service, and artifact registry. |
| `docs/mesi-states.svg` | Vector MESI state transition diagram covering fetches, upgrades, writes, commits, invalidations, and lease expiry. |

## Run and test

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

# Run practical offline use cases and reproducible benchmarks
python -m use_cases
python -m use_cases --json
python benchmarks/bench_use_cases.py --runs 5 --warmup 1
```

## References

- **Multi-Agent Artifact Cache Coherence Paper**: [https://arxiv.org/abs/2603.15183](https://arxiv.org/abs/2603.15183)
- **Reference Upstream Repository**: [https://github.com/hipvlady/agent-coherence](https://github.com/hipvlady/agent-coherence)
- **Related Multi-Agent Context & Synchronization Work**: [https://arxiv.org/abs/2603.09875](https://arxiv.org/abs/2603.09875)
