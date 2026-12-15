# PARK

**Presence-Aware Retention and Prefetching of KV Cache for Coding Agents.**

PARK investigates whether user activity and agent lifecycle signals can improve
KV-cache placement across GPU, host DRAM, and SSD. The policy estimates when a
conversation is likely to resume, weighs recovery cost against memory occupancy,
and decides whether to retain, demote, prefetch, or release its reusable prefix.

## Current status

Last reviewed: **2026-12-13**.

| Workstream | State | Evidence / next gap |
|---|---|---|
| Hardware characterization | Complete for the recorded setup | Actual GPU inference, restoration, demotion, and asynchronous-prefetch measurements |
| Long-context extension | Complete through 130,816 prefix tokens | Separate native and factor-4 YaRN configurations; 256-token suffix |
| Large-cache transfers | Complete through 512K token-equivalent KV | Synthetic transfers only; 1M FP16 KV needs 56 GiB and was skipped |
| Dataset integration | Updated export merged and audited | Includes `round_index` and documented Claude/Codex cache counters. Real draft activity is needed to calibrate typing confidence. |
| Policy comparison | Bounded logical replay through 130,816 tokens | Native and YaRN profiles plus typing-hint stress runs at multiple GPU budgets |
| Event emitter and request generator | Validated with stock vLLM and the PARK receiver | The [real-time replay](#real-time-stock-vllm-replay) delivered 14 requests and 17 signals, with streamed TTFT and complete token IDs. |
| Shared policy/controller | CPU-tested prototype implemented | Shared replay heuristic, explicit action/result protocol, emitter translation, and loopback receiver |
| Stock vLLM serving baseline | Complete through 16,368 shared prefix tokens | 4,644 cold/warm request pairs on the RTX A6000 |
| Live PARK cache execution | Awaiting adapter integration | Arsh's adapter must supply engine snapshots, request lifecycle, and action completion |

The hardware benchmarks establish cache-operation costs and cache/recompute
consistency on the characterized system. Stock vLLM establishes the cost of a
cold prefix and the latency of a GPU prefix hit in serial serving. The PARK
policy comparisons use logical replay. Live comparisons under concurrent load
remain a separate experiment.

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
| [Stock vLLM latency figures](results/vllm-stock-prefix-2h-01/figures) | First-token latency by prefix length and across the two-hour run |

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

These experiments characterize readiness versus warning time and occupancy. The
live results below add absolute lead times and include the serving stack's
controller, adapter, and scheduler overhead.

### Live prefetch results for the report

The RTX A6000 sweeps validated 660 CPU and SSD trials. At 36K, all tested CPU
prefixes were ready with 600 ms of lead and median TTFT fell from 470 to 163 ms.
All tested SSD prefixes were ready with 2.5 s of lead and median TTFT fell from
2,019 to 179 ms. In a matched trace window, confirmed CPU and SSD prefetches
reduced the follow-up request's TTFT from 280 to 139 ms and 883 to 157 ms,
respectively. Those two requests provide end-to-end examples from a selected
window. [Overnight benchmark report](results/overnight-2026-12-15/report.md)

The follow-up withdrawal pilot matched 31 requests across three live arms
with the same lifecycle signals. In the quiet window the SSD-backed
follow-up took 896 ms with typing off, 156 ms with original hints, and
159 ms with withdrawals. In the saturated window p95 TTFT was 75.9, 81.7,
and 95.5 seconds across those same arms. Use this as a contention case study
with the cache budget and sample count in the caption. [Live withdrawal replay report](results/live-withdrawals-01/report.md)

For the report, use the [lead-time and readiness figure](figures/live-prefetch-lead.png)
to explain when each tier can hide restoration. Use the
[withdrawal transfer figure](figures/live-prefetch-withdrawal.png) to explain
why cancellation can still consume bandwidth. Keep simulator recovery delay,
live TTFT, and synthetic withdrawal rates separately labeled. The trace's
exported typing hints all have a later request. [Report figure guide](docs/benchmarking.md#figures-and-insights-for-the-report)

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
time, kind, sid, round_index, append_tokens, prefill_tokens, provider_cached_tokens,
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
remaining interpretation gaps. The export now includes `round_index`; the 74
chronological growth discrepancies come from 35 parallel tool-result rounds that
are correct in round order (see the schema notes). Historical provider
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
sessions, a PARK-inspired heuristic, and its signal-free ablation. Choose
`--profile legacy` (default, through 16,384 tokens), `--profile native` (through
32,512), or `--profile yarn-128k` (through 130,816). Native combines the original
measurements with the extended native points. YaRN uses its own measured points
and a modeled zero-cost anchor below its first measurement at 16,384 tokens.

The default bounded workload has **150 complete sessions and 885 requests**.
The seeded split has 45 training / 105 evaluation sessions, with 597 evaluation
requests. This is a small selected subset of the full trace. See the
[pilot summary](results/replay-pilot-next/summary.csv).

```bash
python3 benchmarks/replay_events.py --dry-run
python3 benchmarks/replay_events.py \
  --reuse-assumption size-upper-bound --output results/replay-pilot-new
python3 benchmarks/replay_events.py --profile yarn-128k \
  --gpu-mib 8192 --cpu-mib 16384 --ssd-mib 65536 \
  --reuse-assumption size-upper-bound --output results/replay-yarn-new
```

The explicit size-based reuse assumption is required. Shrink markers, shorter
inputs, or inconsistent chronological growth invalidate reuse. The script reports
**additional prefix-recovery delay, not full TTFT**. Variable-input prefill,
decode, compute queues, link contention, and shared physical blocks are omitted;
demotion/write costs are tallied without blocking the trace clock. Above-range
cost lookups fail rather than extrapolate. Full modelling details are in the
[replay protocol](docs/benchmarking.md#dataset-aware-logical-replay-pilot).

### Typing-hint stress test

The [stress harness](benchmarks/stress_typing.py) varies typing hints on the same
597 held-out requests. It drops half the true hints, adds delivery delays, and
injects synthetic starts with no request for at least 60 seconds. The explicit
discard scenario reports those injected starts as discarded after two seconds.
Every comparison uses the same request timeline and cache budgets. TTL was tuned
on the training split. PARK's cost function and probability inputs are unchanged.
Only the simulator applies the optional hint expiry and discard behavior.

Selected PARK results, with randomized scenarios averaged over five seeds:

| Scenario | Expiry | Mean extra recovery (ms/request) | Wasted prefetches | Speculative GPU holding (GiB·s) |
|---|---:|---:|---:|---:|
| Original hints | Off | 1.16 | 13.0 | 574 |
| Half the hints dropped | Off | 1.53 | 6.8 | 283 |
| Hints delayed 30 s | Off | 1.44 | 10.0 | 347 |
| Abandoned starts | Off | 1.11 | 20.6 | 1,697 |
| Abandoned starts, discard reported | Off | 1.49 | 23.0 | 491 |
| Abandoned starts | 30 s | 1.98 | 25.6 | 410 |

An injected start can incidentally warm the cache for an unrelated later request.
Discard and expiry reduce holding but can also force another restore later.
The results are sensitive to that tradeoff and do not estimate real abandonment
rates. Holding includes GPU reservations during prefetch and ready-but-unused
residency. `wasted_ready_prefetch_mib` counts complete unused restores in the
model. `cancelled_prefetch_payload_mib` records their in-flight counterparts'
original payload sizes, since the simulator does not measure bytes sent on cancel.
See the [full results](results/typing-stress-01/summary.csv) and
[run metadata](results/typing-stress-01/metadata.json).

```bash
python3 benchmarks/stress_typing.py --output results/typing-stress-new
```

The follow-up runs use [extended Native at 2 GiB GPU](results/typing-stress-native-01/summary.csv)
and YaRN at [8 GiB](results/typing-stress-yarn-8g-01/summary.csv) and
[16 GiB](results/typing-stress-yarn-16g-01/summary.csv). Both YaRN runs hold the
same 2,641 evaluation requests, 16 GiB CPU budget, and 64 GiB SSD budget. The
native cohort has 816 evaluation requests, so comparisons across context
profiles also change the workload.

At 8 GiB GPU, PARK's unreported abandoned starts raised speculative GPU holding
from 6,326 to 16,490 GiB·s. Explicit discard after 2 s brought it to 5,915 GiB·s,
while modeled migration rose from 1,087 to 1,302 GiB. With original signals,
PARK had 9.73 ms mean extra recovery and 7.11 MiB time-weighted average GPU cache;
LRU had 0.57 ms recovery and 3,174 MiB average held on the same trace. Around 7.3%
of YaRN cost lookups across the complete suites used the modeled zero-anchor
segment. These runs used CPU restores and recorded SSD writes. The lower-tier
sweep below isolates what changes when more demand falls through to SSD or
recomputation.

```bash
python3 benchmarks/stress_typing.py --profile yarn-128k \
  --gpu-mib 8192 --cpu-mib 16384 --ssd-mib 65536 \
  --output results/typing-stress-yarn-new
```

### Lower-tier capacity sweep

The same 2,641 held-out YaRN requests were replayed with an 8 GiB GPU cache
budget. The sweep reduced the CPU budget from 16 GiB to 4 GiB, then varied SSD
capacity. Every configuration runs all 99 policy and typing-hint comparisons.
The original-signal PARK rows below use no typing expiry. Restore and recompute
counts are demand paths. A completed prefetch counts as a GPU hit at request
arrival, even if its data came from SSD earlier.

| CPU / SSD budget | Demand CPU restores | Demand SSD restores | Lost-prefix recomputes | Mean extra recovery (ms/request) | Modeled KV migration (GiB) |
|---|---:|---:|---:|---:|---:|
| [16 / 64 GiB](results/tier-pressure-yarn-reference-01/summary.csv) | 75 | 0 | 0 | 9.73 | 1,087.3 |
| [4 / 64 GiB](results/tier-pressure-yarn-cpu4-ssd64-01/summary.csv) | 60 | 15 | 0 | 38.70 | 995.9 |
| [4 / 8 GiB](results/tier-pressure-yarn-cpu4-ssd8-01/summary.csv) | 60 | 15 | 0 | 38.70 | 995.9 |
| [4 / 4 GiB](results/tier-pressure-yarn-cpu4-ssd4-01/summary.csv) | 60 | 4 | 13 | 174.97 | 692.0 |
| [4 / 0 GiB](results/tier-pressure-yarn-cpu4-ssd0-01/summary.csv) | 60 | 0 | 18 | 195.51 | 579.5 |

The 8 and 64 GiB SSD runs differ only in SSD occupancy metrics across the 99
comparisons. At 4 GiB CPU and 8 GiB SSD, 15 SSD restores account for 83% of
PARK's total extra recovery delay. With SSD disabled, 18 lost prefixes account
for 97% of that delay. The 4 GiB SSD case exercises both paths. The whole-cache
model cannot retain a demoted object larger than both lower-tier budgets.

At 4 GiB CPU and 8 GiB SSD, unreported abandoned hints increased speculative
GPU holding from 6,326 to 16,501 GiB·s. Adding a two-second discard brought it to
5,915 GiB·s, with 1,193 GiB migrated versus 996 GiB with original signals. The
abandoned and discard values each average the same five perturbation seeds.

These are logical recovery costs. The replay tallies
demotion and SSD write costs separately, without adding queueing or transfer
contention to the request timeline.

```bash
python3 benchmarks/stress_typing.py --profile yarn-128k \
  --gpu-mib 8192 --cpu-mib 4096 --ssd-mib 8192 \
  --output results/tier-pressure-yarn-new
```

## Event emitter and request generator

A live experiment needs two inputs, and the dataset supplies both:

| Program | Sends | To | Stands in for |
|---|---|---|---|
| [emit_events.py](benchmarks/emit_events.py) | Signal rows: `typing`, `away` (activity); `awaiting`, `agent_tool`, `closed` (lifecycle) | PARK controller | Editor and agent-runtime instrumentation |
| [generate_requests.py](benchmarks/generate_requests.py) | `request` rows as token-ID prompts | vLLM (`/v1/completions`) | The coding agent calling the model |

The controller decides what to retain, demote or prefetch from the signals; vLLM
does the real prefill/decode and holds the caches. Without the generator there is
no cache to manage; without the emitter PARK has no hints and behaves like a
plain cache.

**Event emitter.** Each signal is one JSON POST
(`seq`, `session_id`, `kind`, `category`, `trace_time`, `sent_at`), sent at
`(trace_time - t0) / speed` plus an optional fixed `--delay-ms` (the hook for the
network-latency model). `signal_truth` is never sent. `seq` lets the receiver
detect loss, duplication and reordering; `sent_at` measures delivery delay.

**Request generator.** TraceLab has token counts but no text, so each session
keeps a deterministic synthetic token history (seeded by run seed and session ID;
IDs 1,000-150,000, below Qwen2.5's special tokens). Per request, in `round_index`
order: reuse the history (on a shrink, cut it to `provider_cached_tokens` first),
append fresh tokens up to `input_tokens`, and request exactly `output_tokens`
(`min_tokens = max_tokens`, `ignore_eos`). Generated token IDs
(`return_token_ids`) are appended to the history, so the next round shares the
full prefix. One thread per session; a request waits for its session's previous
reply. Each request is logged with trace size, sent size, `capped`, vLLM's
`cached_tokens` and latency.

**Long sessions are dropped.** Qwen2.5-Coder-7B on the A6000 holds at most
130,816 tokens (YaRN), but TraceLab requests reach 1,000,255. By default the
generator drops every session in which any request needs more than `--cap`
(default 130,816) prompt-plus-output tokens, matching the logical replay, which
keeps only complete sessions that fit and never clips, cuts or rescales histories.
Every request sent therefore has its true trace size and cost. The emitter selects
sessions through the same function (same `--sessions`, `--seed`, `--cap`,
`--keep-long`), so the controller never receives signals for a dropped session.

| Dataset | Sessions kept | Requests kept |
|---|---|---|
| n200 sample | 152 of 200 (76%) | 2,793 of 15,718 (18%) |
| Full export | 6,109 of 8,058 (76%) | 110,335 of 665,453 (17%) |

The kept sessions average about 18 requests and the dropped ones about 285, so the
result is biased toward short, small sessions; report it as such. Signal timing is
unaffected for kept sessions.

`--keep-long` keeps those sessions and caps them instead: prompt plus output never
exceed `--cap`, and a capped session stops growing and keeps reusing its first
tokens. This preserves the full timing and load but underestimates recompute
costs above 130K (60.6 s at 130K), may change eviction order among very large
sessions, and lowers memory pressure. Use it only as an explicitly labelled
sensitivity run; each request is logged with `trace_input_tokens`,
`prompt_tokens` and `capped`.

The policy must use cache sizes reported by vLLM, not the dataset's token columns.

**Speed.** `--speed` divides trace gaps but not GPU compute or transfer time, so
high speeds shrink warnings relative to restores and understate PARK. Use
`--speed 1` on a short, busy window (`--start`, `--hours`) for results, with the
same speed and window on both programs. High speeds are for correctness tests only.

**Real-time runs.** [busy_windows.py](benchmarks/busy_windows.py) lists the
busiest non-overlapping trace windows (most sessions sending requests), to choose
`--start`. Use the full export: the n200 sample peaks at 7 sessions per hour,
while the full export reaches 147 (406 requests in the busiest hour).
[run_replay.py](benchmarks/run_replay.py) then replays one window with both
programs on a shared clock (same sessions, trace origin and wall-clock start), so
each signal keeps its lead over the request it precedes. It writes
`requests.jsonl`, `signals.jsonl` and `summary.json` (settings and results) to a
new `--out` directory.

```bash
.venv/bin/python benchmarks/busy_windows.py --events data/events/events_q0.5_best_shrink1.csv.zip
.venv/bin/python benchmarks/run_replay.py --events data/events/events_q0.5_best_shrink1.csv.zip \
  --start 21359400 --hours 1 --speed 1 --out results/replay-run-01   # add --dry-run to preview
```

**Testing.** [mock_receiver.py](benchmarks/mock_receiver.py) checks signal fields,
rejects truth labels, and reports loss, reordering and delivery delay.
[mock_vllm.py](benchmarks/mock_vllm.py) answers `/v1/completions`, checks pinned
output lengths and the context limit, and imitates prefix caching on 16-token
blocks without eviction (an upper bound on hits). Results: 2,000 signals from 26
sessions at 20,000x with no loss or reordering (median delivery 0.98 ms); 32
requests from 5 sessions with 0 errors, 0 wrong output lengths and 84.6% of
prompt tokens reused. Unit tests: [test_emitter.py](benchmarks/test_emitter.py),
[test_generator.py](benchmarks/test_generator.py).

```bash
# terminals 1 and 2: mock servers (each keeps running; Ctrl+C prints its summary)
.venv/bin/python benchmarks/mock_receiver.py          # :8765
.venv/bin/python benchmarks/mock_vllm.py              # :8000
# terminal 3: replay (add --dry-run to preview)
.venv/bin/python benchmarks/emit_events.py --sessions 5 --speed 1000000
.venv/bin/python benchmarks/generate_requests.py --sessions 5 --speed 1000000
# tests
cd benchmarks && ../.venv/bin/python -m unittest test_emitter test_generator
```

Start serving smoke tests with `--cap 16384` and a vLLM server configured for
prefix caching and prompt-token details. Verify it returns `token_ids` so the
generator can append the actual completion to each session's history. The
extended YaRN configuration is for later long-context comparisons.

## Stock vLLM prefix-reuse benchmark

We ran stock **vLLM 0.15.1** with **Qwen2.5-Coder-7B FP16** on the **RTX A6000**.
The two-hour run used serial request pairs with a fresh synthetic prefix per
pair, one differing suffix token, and eight generated tokens per request. The
warm request reused the full shared prefix in all **4,644 measured pairs**
(1,161 per length).

| Shared prefix tokens | Cold TTFT p50 / p95 (ms) | Warm TTFT p50 / p95 (ms) |
|---:|---:|---:|
| 1,024 | 151.2 / 152.3 | 50.0 / 51.5 |
| 4,096 | 595.1 / 599.3 | 50.3 / 59.9 |
| 8,192 | 1,200.3 / 1,208.6 | 62.2 / 71.4 |
| 16,368 | 2,681.2 / 2,691.8 | 77.4 / 90.2 |

At 16,368 tokens, avoiding recomputation saved **2.60 s of median paired
TTFT**. Cold five-minute medians stayed within 0.4% of their respective
full-run medians. The synthetic pairs deliberately share a prefix.
For a prefix backed by host DRAM, measure the incremental benefit of prefetch
against restore-on-demand using the same prefix, request, and GPU budget.

[Summary CSV](results/vllm-stock-prefix-2h-01/summary.csv) ·
[TTFT by prefix length](results/vllm-stock-prefix-2h-01/figures/ttft-by-prefix-length.png) ·
[TTFT over time](results/vllm-stock-prefix-2h-01/figures/ttft-over-time.png) ·
[Reproduction guide](docs/benchmarking.md#stock-vllm-prefix-reuse-baseline)

### Real-time stock vLLM replay

We replayed a 10-minute trace window at 1× speed with a 16,384-token context
cap on the same A6000. Stock vLLM served the requests and the PARK receiver
accepted the signals on the shared replay clock.

| Metric | Result |
|---|---:|
| Requests / sessions | 14 / 8 |
| Signals delivered | 17 |
| Request errors / signal errors / output-length mismatches | 0 / 0 / 0 |
| Requests reporting GPU prefix reuse | 6 of 14 |
| Cached prompt tokens | 28,032 of 111,202 (25.2%) |
| Client-observed TTFT p50 / p95 | 599 ms / 5,082 ms |

All 14 requests returned the expected number of completion token IDs. TTFT
includes queueing from clustered arrivals. These measurements characterize
one small stock vLLM smoke window.

[Replay summary](results/vllm-stock-trace-01/summary.json) ·
[Per-request timings](results/vllm-stock-trace-01/requests.jsonl) ·
[Reproduction guide](docs/benchmarking.md#real-time-stock-vllm-replay)

## Next implementation work

| Order | Deliverable | Completion check |
|---|---|---|
| 1 | Integrate Arsh's adapter with one session | Agree on the engine version and context-version mapping. Verify GPU→CPU demotion, safe block references, and authoritative transfer completion. Compare restore-on-demand with completed prefetch on identical prompts. |
| 2 | Compare policies under concurrent demand | Replay identical request schedules with stock vLLM and PARK with and without signals. Report TTFT p50/p95, actual cache hits, GPU cache held, and bytes moved. Add SSD and reproduce both recovery paths from the 4 GiB CPU / 4 GiB SSD replay using the engine's block accounting. |
| Parallel | Collect real activity transitions | Use the [draft event fields](docs/dataset.md#activity-data-for-the-prefetch-confidence-model) to estimate submission probability over time and validate on held-out sessions. |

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
receiver currently uses legacy native 1K–16K calibration. The extended profiles
are available in logical replay and stress tests. See the [contract and integration notes](docs/controller.md).

Naufal owns the controller, Aima owns the emitter and request generator, and
Arsh owns the vLLM adapter. The emitter and generator from main are included here.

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
feed the Native and YaRN replay profiles.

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
