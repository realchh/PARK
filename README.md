# PARK

**Presence-Aware Retention and Prefetching of KV Cache for Coding Agents.**

PARK investigates whether user activity and agent lifecycle signals can improve
KV-cache placement across GPU, host DRAM, and SSD. The policy estimates when a
conversation is likely to resume, weighs recovery cost against memory occupancy,
and decides whether to retain, demote, prefetch, or release its reusable prefix.

## Current status

Last reviewed: **2026-12-07**.

| Workstream | State | Evidence / next gap |
|---|---|---|
| Hardware characterization | Complete for the recorded setup | Actual GPU inference, restoration, demotion, and asynchronous-prefetch measurements |
| Long-context extension | Complete through 130,816 prefix tokens | Separate native and factor-4 YaRN configurations; 256-token suffix |
| Large-cache transfers | Complete through 512K token-equivalent KV | Synthetic transfers only; 1M FP16 KV needs 56 GiB and was skipped |
| Dataset integration | Updated export merged and audited | Includes prefill/provider-cache counters; round-order and provider-specific semantics still need reconciliation |
| Policy comparison | Bounded logical pilot implemented | Still uses the original 1K–16K calibration; extended profiles and capacity sweeps are next |
| Event emitter and request generator | Available on upstream main | Aima's implementation inspected; branch integration awaits approval |
| Shared policy/controller | CPU-tested prototype implemented | Shared replay heuristic, explicit action/result protocol, emitter translation, and loopback receiver |
| Real vLLM cache execution | Planned | Arsh's adapter must supply engine snapshots, request lifecycle, and action completion |

**What the results establish:** measured cache-operation costs and successful
cache/recompute consistency checks on the characterized system. The existing
policy results are simulations. End-to-end serving gains under concurrent load
have not yet been demonstrated.

## Start here

| Resource | Purpose |
|---|---|
| [Characterization notebook](notebooks/PARK_characterization_plan.ipynb) | Protocols, experiment history, measured results, limitations, and reproducible analysis |
| [Cost and policy playground](notebooks/PARK_cost_policy_playground.ipynb) | Cost model, synthetic workload, signal ablation, and memory-pressure experiments; example costs are illustrative |
| [Dataset walkthrough](notebooks/view_dataset.ipynb) | Aima's pause/signal pipeline and a session example |
| [Raw-data walkthrough](notebooks/view_raw_data.ipynb) | TraceLab tables and source fields |
| [Benchmark and dataset guide](docs/benchmarking.md) | Detailed setup, individual harness commands, generation pipeline, monitoring, and resume instructions |
| [Controller contract](docs/controller.md) | Emitter/adapter API, acknowledgement and reservation rules, CPU demo, and prototype limitations |
| [Extended comparison figure](results/extended-full-01/characterization-summary.png) | Presentation-ready plot of measured first-token times |

## Completed characterization

Recorded setup: **NVIDIA RTX A6000**, `Qwen/Qwen2.5-Coder-7B`, FP16,
PyTorch 2.6.0, Transformers 4.51.3, SDPA. The pinned model revision is
`0396a76181e127dfc13e5c5ec48a8cee09938b02`. GPU UUID, environment, effective model
configuration, and experiment settings are stored with each run.

The harness uses explicit KV tensors in Transformers. It measures synchronized
in-process latency and includes allocation/copy/serialization costs where
applicable. Results are specific to this implementation and must be remeasured
for a serving engine's block layout and transfer path.

The repeated extension, [extended-full-01](results/extended-full-01), completed
in **7 h 40 min 6 s**, with status `complete_with_skips`:

- **960/960 measured inference samples** validated, with zero token mismatches.
- **2,160/2,160 measured prefetch samples** validated, with zero late arrivals.
- **1,680/1,680 demotion raw rows** and **280/280 synthetic-transfer raw rows**
  validated, including first/warmup observations.
- The only skip was the **1M-token synthetic cache requiring 56 GiB of VRAM**.

YaRN median first-token times, seconds, with a fixed 256-token suffix:

| Prefix tokens | Recompute | GPU reuse | CPU restoration | SSD restoration (`fadvise`) |
|---|---:|---:|---:|---:|
| 65,536 | 19.728 | 0.362 | 0.803 | 4.997 |
| 98,304 | 37.720 | 0.530 | 1.175 | 7.411 |
| 130,816 | 60.591 | 0.720 | 1.558 | 9.793 |

See the [inference summary](results/extended-full-01/inference_summary.csv),
[prefetch summary](results/extended-full-01/prefetch_summary.csv), and
[figure](results/extended-full-01/characterization-summary.png) for the complete
native/YaRN comparison. The notebook's analysis cell regenerates these summaries.

### Interpreting prefetch

First-token latency starts at **request arrival**. If prefetch finishes earlier,
restoration time is hidden before that boundary; it is not eliminated.

Near 128K, asynchronous CPU and disk restoration took roughly **0.93 s** and
**9.11 s**. With 2× calibrated restore-p95 warning, both yielded about **0.67 s**
request latency, but they received different warning windows: approximately
**1.76 s** for CPU and **18.35 s** for disk. Median ready-cache GPU holding was
**0.827 s** and **9.234 s**, respectively.

These experiments characterize readiness versus warning time and occupancy.
A same-absolute-warning comparison and dataset-driven signal replay remain useful
next evaluations. Identical prefetched request latency does not imply identical
CPU/SSD transfer speed, and isolated readiness does not establish behavior under load.

### Calibration boundaries

- Native configuration: measured prefixes through **32,512** tokens.
- Factor-4 YaRN: measured prefixes through **130,816**, giving 131,072 total input
  tokens with the suffix. Its full-attention configuration clears an unused
  `sliding_window` value to avoid a dense-mask allocation in Transformers 4.51.3.
- Synthetic transfer points through 512K cover byte movement, not inference or
  recomputation at those lengths.
- Keep native and YaRN cost curves separate. Numeric cache consistency does not
  establish long-context task quality.
- Thirty measured samples per inference mode/size support a useful median;
  preserve batch variation and avoid strong tail-latency claims.
- `fadvise` is advisory. OS read-byte counters support storage-read interpretation
  but do not prove cold physical media or raw-device bandwidth.

## Dataset and assumptions

The original [event archive](data/events/events_q0.5_best_shrink1.csv.zip) contains
**8,058 sessions, 665,453 requests, and 1,386,496 events**. A
[200-session sample](data/events/events_q0.5_best_shrink1_n200.csv),
[provenance record](data/events/provenance.json), and
[signal settings](data/signal_settings.json) are included. Source: TraceLab v0.0.2;
its raw database contains no prompt text.

The local event export currently has:

```text
time, kind, sid, append_tokens, prefill_tokens, provider_cached_tokens,
input_tokens, output_tokens, cache_tokens, shrinks_to, signal_truth
```

Request timing and token counts originate from the source trace. Tool/awaiting
states are derived from recorded events. Typing, away, and close hints include
model-derived assumptions; they are not observed editor activity. `signal_truth`
is for offline analysis and must not be exposed to the policy.

`append_tokens` includes output growth. `cache_tokens` is source input + output
accounting, not proof of reusable Qwen token identity. Shrinks and compaction need
explicit handling. The old audit's 97.3% above-16K figure refers to the original
calibration limit; near-128K now covers about **50.26% of inferred request-prefix
sizes**, not necessarily that fraction of complete sessions.

Aima's update from `origin/aima` commit
`df0579fd5d5a103a6983499591c27da87f29ea54` is now included. Both new fields are
populated and within input-token bounds for all 665,453 requests.
`provider_cached_tokens` copies the source `prefix_tokens` counter.
`prefill_tokens` is a clipped growth-based estimate, with a provider-counter
fallback when post-round cache size shrinks; it is not a count of user typing
alone or generally the complement of `provider_cached_tokens`.

See the [dataset schema and merge audit](docs/dataset.md) for formulas and
remaining interpretation gaps. The export still omits `round_index`, and the
existing 74 chronological growth discrepancies remain. Historical provider
cache hits must not determine PARK's simulated or actual cache hits. The current
replay keeps its explicit size-based reuse assumption and ignores the new counters.

Audit the existing archive without extracting it or loading a model:

```bash
python3 benchmarks/audit_events.py --output results/dataset-audit-new/report.json
```

Dataset regeneration uses a separate environment because the root and benchmark
requirements pin different versions. See the [dataset pipeline instructions](docs/benchmarking.md#dataset-pipeline-setup).

## Existing logical policy replay

[replay_events.py](benchmarks/replay_events.py) compares LRU, TTL tuned on training
sessions, a PARK-inspired heuristic, and its signal-free ablation. It currently
loads the original **1K–16K** costs; the extended measurements have not been
integrated into its cost loader.

The default bounded workload has **150 complete sessions and 885 requests**.
The seeded split has 45 training / 105 evaluation sessions, with 597 evaluation
requests. This is a small selected subset of the full trace. See the
[pilot summary](results/replay-pilot-next/summary.csv).

```bash
python3 benchmarks/replay_events.py --dry-run
python3 benchmarks/replay_events.py \
  --reuse-assumption size-upper-bound --output results/replay-pilot-new
```

The explicit size-based reuse assumption is required. Shrink markers, shorter
inputs, or inconsistent chronological growth invalidate reuse. The script reports
**additional prefix-recovery delay, not full TTFT**. Variable-input prefill,
decode, compute queues, link contention, and shared physical blocks are omitted;
demotion/write costs are tallied without blocking the trace clock. Above-range
cost lookups fail rather than extrapolate. Full modelling details are in the
[replay protocol](docs/benchmarking.md#dataset-aware-logical-replay-pilot).

## Next implementation work

No further broad characterization rerun is required before these steps.

| Priority | Deliverable | Completion check |
|---|---|---|
| 1 | Native and YaRN calibration-profile builder; profile selection in replay | Validate source metadata/hashes, keep contexts separate, expose interpolation limits, reject unsupported sizes |
| Parallel | Reconcile source token semantics and round ordering | Updated columns/provenance are merged; preserve round_index and resolve the remaining chronological discrepancies |
| 2 | Bounded replay and GPU-capacity sweep | Same sessions/split across policies and capacities; freeze tuning on training data; report delay, occupancy, migration, useful/wasted prefetch |
| 3 | Integrate the controller with emitter and engine feedback | Shared heuristic and receiver are implemented; agree on context versions and connect real snapshots/results |
| 4 | Integrate Aima's upstream generator and emitter | Implementation is on main; verify the shared run clock, context/reset metadata, and target/actual lengths |
| 5 | Minimal vLLM GPU↔CPU prototype, then SSD | Pin engine version, validate block identity/refcounts and transfer completion, remeasure engine costs, compare policies under load |

The existing pilot's **1 GiB GPU-cache budget cannot hold a near-128K cache of
about 7 GiB**. Larger replay budgets must account for the largest selected cache;
physical engine experiments must additionally reserve weights and workspace memory.

For policy comparisons, keep the request/signal timeline identical across storage
tiers and policies. Use the event's actual warning time, rather than giving SSD
its own longer 2×-restore warning. Evaluate signal delays, misses, and false alarms
as explicit sensitivity scenarios on the same workload.

For the workload generator, independent random prompts of matching lengths would
remove the shared-prefix structure. Use deterministic per-session histories,
append new input, track actual generated output, and handle compaction/reset
explicitly. Dataset events stand in for editor/runtime signals during replay;
a deployed prototype needs real activity and lifecycle instrumentation.

The [controller](park/controller.py) now accepts activity/lifecycle events and
authoritative engine snapshots. It proposes retain, demote, prefetch, cancel,
and release actions. Destination reservations persist until confirmed feedback;
requests, shared references, stale results, and context resets are tested. The
legacy replay uses its [shared heuristic](park/policy.py), preserving existing
metrics and action logs; it does not yet execute through the full asynchronous
controller state machine.

```bash
python3 -m park.demo
python3 -m unittest discover -s benchmarks -p 'test_controller*.py'
python3 -m park.receiver --run-id park-smoke-01 --calibration-root results
```

The receiver accepts Aima's current envelope at `127.0.0.1:8765/events`. It
creates no cache and executes no tensor transfers: Arsh's adapter must report
actual cache state, claim/refcount safety, and request/action completion. The
receiver currently uses legacy native 1K–16K calibration; extended native/YaRN
profile selection is still next work. See the [contract and integration notes](docs/controller.md).

Ownership: Naufal/controller, Aima/emitter and request generator, Arsh/vLLM
adapter. Aima's code was checked read-only at upstream main commit `debd230`;
it has not been merged into this policy branch pending explicit approval.

## Running and reproducing experiments

Use the [detailed guide](docs/benchmarking.md) for installation and individual
harness protocols. From the repository root, dependency-free previews are:

```bash
python3 benchmarks/characterize.py --dry-run
python3 benchmarks/run_extended.py --dry-run \
  --disk-dir results/disk-cache --output results/extended-smoke-new
```

Inspect the completed repeated suite:

```bash
.venv/bin/python benchmarks/run_extended.py \
  --status --output results/extended-full-01
```

### Extending calibration beyond 16K

This extension is complete. The [native-context protocol](docs/benchmarking.md#extending-calibration-beyond-16k)
records the earlier smoke and collection steps; the completed extended results
are the inputs for the next replay-calibration work.

### Extended benchmark suite

[run_extended.py](benchmarks/run_extended.py) runs inference, demotion, prefetch,
and synthetic transfers sequentially. For a deliberate new collection, follow
the [suite instructions](docs/benchmarking.md#extended-benchmark-suite) using fresh
output paths. The full ten-repeat matrix took about eight hours on the recorded
host. Existing results do not need to be recollected for the next implementation step.

### Monitoring, resuming, and repeated collection

The status command reports saved job states and whether the driver holds its
same-host lock. A saved `running` flag alone can be stale. Use a persistent host
terminal such as tmux for long collections. Resume an interrupted suite with its
exact original command plus `--resume`; complete jobs are retained and partial
attempts archived. See [monitoring and resume](docs/benchmarking.md#monitoring-resuming-and-repeated-collection).

A finished suite can be `complete_with_skips`; inspect each skip. The only skip
in the completed extension is the 1M-token synthetic buffer exceeding GPU VRAM.
