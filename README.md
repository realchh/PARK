# PARK

Presence-Aware Retention and Prefetching of KV Cache for Coding Agents.

- [Policy playground](notebook/PARK_cost_policy_playground.ipynb): synthetic trace replay.
- [Characterization plan and results notebook](notebook/PARK_characterization_plan.ipynb):
  benchmark protocol, commands, limitations, and analysis.
- [Reproducible characterization harness](benchmarks/characterize.py): actual Qwen2-family
  prefix reuse, recomputation, pinned-CPU restoration, and optional disk restoration.

## Characterization quick start

The first stage uses **PyTorch/Transformers with explicit KV tensors**, not vLLM.
It measures isolated, synchronized in-process first-token latency; HTTP, scheduling,
batching, prefix sharing, and production cache blocks are outside its scope. Validate
these results in vLLM before claiming serving performance. No simulated fallback is used.

Inspect the selected GPU without loading a model:

```bash
python3 benchmarks/characterize.py --check-env
python3 benchmarks/characterize.py --dry-run
```

Auto-selection requires exactly one `NVIDIA RTX A6000`. Otherwise pass its UUID using
`--gpu GPU-...`. An existing conflicting `CUDA_VISIBLE_DEVICES` is rejected to preserve
scheduler allocations. PCI enumeration does not prove the driver exposes the GPU.

On Debian/Ubuntu with Python 3.12, install virtual-environment support first if
`python3 -m venv` reports that `ensurepip` is unavailable:

```bash
sudo apt-get update && sudo apt-get install python3.12-venv
```

This system-package installation requires administrator privileges. If you do not
have sudo access, ask the host administrator to install `python3.12-venv`.

Create a dedicated environment and install a driver-compatible CUDA PyTorch build.
For a driver supporting CUDA 12.4, this is one installation option (otherwise select
the appropriate wheel using [PyTorch's version instructions](https://pytorch.org/get-started/previous-versions/#v260)):

```bash
python3 -m venv .venv && \
.venv/bin/python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124 && \
.venv/bin/python -m pip install -r benchmarks/requirements.txt && \
.venv/bin/python benchmarks/characterize.py --check-env
```

The commands stop on failure and explicitly use the environment's interpreter;
activation is optional. After installing the missing venv package, rerun this
block even if an earlier failed attempt left a partial `.venv` directory. A missing
`activate` script followed by `No module named pip` means environment creation
failed; it does not mean the GPU is unavailable. `No module named torch` is expected
until dependency installation succeeds. Do not run the benchmark until setup passes.

Smoke test, then the initial full CPU/GPU run:

```bash
.venv/bin/python benchmarks/characterize.py --prefix-lengths 1024 --batches 1 --repeats 2 --warmup 1 --output results/smoke
# Run separately after the smoke test succeeds:
.venv/bin/python benchmarks/characterize.py --output results/cpu-gpu-01
```

The default model is `Qwen/Qwen2.5-Coder-7B` in FP16. The first run downloads it unless
`--local-files-only` is set. Use `--revision <model-commit>` to pin model weights;
the resolved model commit and installed package versions are saved with every run.
Only Qwen2 full-attention models are supported by the pinned cache API.

Optional disk run (replace the example mount with an actual local SSD path):

```bash
.venv/bin/python benchmarks/characterize.py --modes recompute gpu cpu disk --disk-dir /mnt/local-ssd/park --disk-cache fadvise --output results/disk-01
```

`fadvise` requests eviction of this run's own cache file; it does not guarantee cold
physical SSD reads. Buffered runs are explicitly filesystem-cache-inclusive.
The script records `/proc/self/io` read-byte deltas as supporting evidence. It never
flushes the machine's page cache. Confirm filesystem/device mapping with `findmnt -T`
on the chosen path. Only uniquely named temporary files are removed on exit.

Each run writes metadata, the installed environment, incremental raw JSONL samples,
preparation/offload timings, and summary JSON/CSV. Existing output directories are
rejected. Logit validation failures return a nonzero exit code and are excluded from
latency summaries; token agreement is reported separately. A failed/interrupted run
may retain partial samples and metadata marked `running`; only `complete` runs are final.

Open the characterization notebook to inspect results and decide how to update the
policy model. Operation costs here include per-layer allocation/copy and, for disk,
PyTorch serialization; they are not raw PCIe/SSD bandwidth or vLLM/LMCache load costs.

## GPU→CPU demotion: allocation versus transfer

[Demotion harness](benchmarks/characterize_demotion.py) measures real model KV tensors
with inference outside timing. It uses the same pinned dependencies and defaults to
the model commit used in `cpu-gpu-01`.

Three conditions run independently:

- `allocate`: allocate pinned CPU tensors matching the KV shape/dtype; no copy or page-touch pass.
- `copy_reused`: copy into preallocated pinned buffers and synchronize CUDA. Initial
  buffer allocation is outside copy timing and recorded in the worker metadata.
- `allocate_copy`: allocate new pinned tensors and copy, recording allocation, copy,
  and combined wall time separately.

Preview without GPU access or model downloads, then run a small smoke test:

```bash
.venv/bin/python benchmarks/characterize_demotion.py --dry-run
.venv/bin/python benchmarks/characterize_demotion.py --prefix-lengths 1024 --processes 1 --repeats 2 --warmup 1 --output results/demotion-smoke
```

After smoke-test metadata reports `complete`, collect the full sweep:

```bash
.venv/bin/python benchmarks/characterize_demotion.py --output results/demotion-01
```

Defaults are 4 prefix sizes × 3 conditions × 5 process replicates: **60 sequential
fresh workers**, with model load/prefill once per worker. Each records its first
operation, 3 warmups, and 50 steady trials. This gives 60 first observations and
3,000 steady observations; 180 warmups remain in the raw data but are excluded from
summaries. Jobs are shuffled reproducibly; only one GPU worker runs at a time.

“First” means the first benchmark operation after model initialization/prefill;
it is not an untouched OS or CUDA runtime. Repeated allocations may use PyTorch's
pinned allocator pool. Fresh tensor objects do not establish fresh OS allocations.
`copy_reused` includes the first write into its destination buffers on its first
copy. Later copies reuse those buffers. No global cache flushes are performed.

Each copy is checked bit-for-bit outside timing. A CPU reference is created only
after the first timed demotion, so validation cannot warm that first copy. Allocations
are checked for shape/dtype/pinned status, not uninitialized contents. Validation
and reference construction can warm steady measurements; inspect first and steady
phases separately. Buffer freeing is outside the timed interval in every condition.

Outputs include `samples.jsonl`, `summary.csv` (separate `first` and `steady` rows),
`per_process_summary.csv`, process order, environment, and per-worker metadata/raw
samples. Missing metrics are blank rather than zero. Metadata includes CPU affinity,
GPU NUMA node, exact model commit, token hash, and tensor layouts. CPU/NUMA placement
is inherited, not changed automatically; use the same launch placement for comparisons.
Preserve worker-level variation: five first observations per condition do not provide
a stable cold-start p95. Only top-level metadata status `complete` denotes success.
Partial worker data survives errors. Existing output directories are rejected.

This measures the complete per-layer copy path including host dispatch and completion
synchronization, not raw DMA bandwidth. With a pool, model demotion using `copy_reused`;
when allocation is required, use `allocate_copy`. Do not assume their independent
medians add exactly. SSD characterization remains a separate follow-up.

## Dataset preparation and provenance

Aima's dataset pipeline and committed artifacts are included from the `aima` branch.
The dataset environment below is separate from the benchmark environment because
the two requirement files pin different package versions. Keep `.venv` for the
benchmarks and `.venv-data` for dataset generation. No dependency installation is
required just to read the existing CSV ZIP using the standard-library audit script.

## Dataset pipeline setup

```bash
python3 -m venv .venv-data && \
.venv-data/bin/python -m pip install -r requirements.txt
```

Download the raw trace into `data/raw/`:

```bash
mkdir -p data/raw
curl -L -o data/raw/syfi_coding_trace.duckdb \
  https://github.com/uw-syfi/TraceLab/releases/download/v0.0.2/syfi_coding_trace.duckdb
```

Source: [TraceLab v0.0.2](https://github.com/uw-syfi/TraceLab/releases/tag/v0.0.2) (CC BY 4.0).
Tables: `rounds`, `timing_events`, `tool_calls`. It has no prompt text.

## Dataset Collection

Run in order from the repo root. Each step reads the previous step's output, so you only need to
rerun from the step you change. Every random draw uses seed 0, so reruns give identical output.

| Step | Script | What it does | Output |
|---|---|---|---|
| 1 | `scripts/extract_pauses.py` | Extracts every wait on a human: user messages, question prompts, session ends, with KV-cache size | `data/pauses.parquet` |
| 2 | `scripts/flag_non_human.py` | Flags pauses that are not human think time: negative, too fast to type (keystroke-level model), automated loops | `data/pauses_flagged.parquet` |
| 3 | `scripts/user_away.py` | Log-normal mixture on pause length, giving each pause P(user away) and a seeded away label | `data/pauses_away.parquet`, `data/away_model.json` |
| 4 | `scripts/user_typing.py` | Typed vs pasted messages, per-user typing speed, giving when typing starts (upper and lower bound) | `data/pauses_typing.parquet`, `data/typing_model.json` |
| 5 | `scripts/session_close.py` | Session-close evidence (same user restarts in the same project within 10 min) and close delay | `data/pauses_close.parquet` |
| 6 | `scripts/make_signals.py` | Turns the ground truth into the signals a real system sees: awaiting user, away, back, typing, closed (with detection delay, misses, false alarms) | `data/signals.parquet`, `data/signal_settings.json` |
| 7 | `scripts/export_events.py` | Exports requests (every TraceLab round) + signals as an event trace for the policy simulator | `data/events/events_*.csv` |
| 8 | *to do* | Datasheet | |

```bash
.venv-data/bin/python scripts/extract_pauses.py
.venv-data/bin/python scripts/flag_non_human.py
.venv-data/bin/python scripts/user_away.py
.venv-data/bin/python scripts/user_typing.py
.venv-data/bin/python scripts/session_close.py
.venv-data/bin/python scripts/make_signals.py
.venv-data/bin/python scripts/export_events.py --sessions 200   # sample; drop --sessions for the full trace
```

Figures with the evidence for each step go to `figures/`.
`notebooks/view_raw_data.ipynb` is a guided tour of the raw TraceLab tables.

## Signals

| Signal | Where it comes from | When it fires |
|---|---|---|
| `awaiting_user` | Recorded in TraceLab | The agent finishes its turn and waits on the human |
| `away` | `user_away.py` + 3-min idle timeout | 3 min after the agent finishes, if the user has not started typing or answering |
| `back` | `user_typing.py` | The user starts typing or answers, after an `away` |
| `typing` | `user_typing.py` | The user starts typing a message (best and worst-case warning kept) |
| `closed` | `session_close.py` | After a session ends; non-evidence closes fire when `close_ticket <= q`, swept over q = 0, 0.5, 1 |

## Simulator input

`scripts/export_events.py` writes the trace in the policy simulator's `Event(time, kind, sid, append_tokens)`
format, one CSV row per event, `time` in seconds from the start of the trace:

| kind | From | Meaning |
|---|---|---|
| `request` | TraceLab rounds | A request arrives; `append_tokens` = how much the session's KV cache grows |
| `agent_tool` | TraceLab rounds | The agent is running tools; another request follows |
| `awaiting`, `typing`, `away`, `closed` | `data/signals.parquet` | Presence signals (Step 6) |

Extra columns: `cache_tokens` (true cache size after the request), `shrinks_to` (set when the history got
shorter; trim the cache to `cache_tokens - append_tokens` before the request), `signal_truth`.

Options: `--q` (closed-signal rate, default 0.5), `--typing best|worst`, `--shrink` (scale typing
warnings), `--sessions N` (seeded sample). The full trace (8,058 sessions, 1.39M events, 117 MB CSV) is committed as
`data/events/events_q0.5_best_shrink1.csv.zip`; the 200-session sample is committed
as `data/events/events_q0.5_best_shrink1_n200.csv`. The ZIP is available without
regenerating the pipeline. Its presence hints are model-derived scenario signals.

The CSV uses the playground's core event names, but the existing loader needs an adapter
for column names, cache shrinking, and input-versus-output accounting. The following
constructs only basic events and **does not implement shrink handling**:

```python
ev = pd.read_csv("data/events/events_q0.5_best_shrink1_n200.csv")
trace = [Event(r.time, r.kind, r.sid, int(r.append_tokens)) for r in ev.itertuples()]
```

## Asynchronous prefetch lead times

[Prefetch harness](benchmarks/characterize_prefetch.py) schedules KV restoration in
a background thread on a CUDA transfer stream. A separate main-thread deadline
represents request arrival. It compares GPU-resident reuse against advance notice
of 0, 0.5, 1, and 2 times the **measured restore p95**. Zero lead is demand restoration
using the same thread/stream machinery. No model inference occurs during the lead
interval; concurrent-load interference is a later experiment.

The default calibration comes from `results/cpu-gpu-01`; disk uses
`results/disk-fadvise-01` or `results/disk-buffered-01`. The harness checks model,
immutable revision, GPU UUID, dtype, suffix length, and complete/valid calibration
status. It saves calibration file hashes. Run from the repository root:

```bash
.venv/bin/python benchmarks/characterize_prefetch.py --dry-run
.venv/bin/python benchmarks/characterize_prefetch.py --prefix-lengths 1024 --batches 1 --repeats 2 --warmup 1 --output results/prefetch-cpu-smoke
# After smoke validation, collect the CPU matrix (3,000 measured samples):
.venv/bin/python benchmarks/characterize_prefetch.py --output results/prefetch-cpu-01
```

Disk smoke, then a separate disk matrix, using the same SSD path as characterization:

```bash
.venv/bin/python benchmarks/characterize_prefetch.py --tiers disk --prefix-lengths 1024 --batches 1 --repeats 2 --warmup 1 --disk-dir /home/nwibawa/CS854/PARK/results/disk-cache --output results/prefetch-disk-smoke
.venv/bin/python benchmarks/characterize_prefetch.py --tiers disk --disk-dir /home/nwibawa/CS854/PARK/results/disk-cache --output results/prefetch-disk-01
```

Run GPU experiments sequentially. `--disk-cache buffered` selects the corresponding
calibration; use a distinct output directory. `--local-files-only` prevents downloads
if all model/tokenizer files for the pinned commit already exist locally.

Raw JSONL records nominal and actual lead, arrival lateness, worker dispatch delay,
restore completion, residual blocking, TTFT, and ready-prefix GPU holding time in
MiB-seconds. Holding excludes partial residency/allocation during the copy and is
not total GPU resource use. Disk reads retain OS byte counters and the original
pageable-host staging path. Disk trials release any application CPU-cache seed.
Copied/restored requests are checked against full-recompute logits outside timing.

CPU scheduling/GIL delays can make a request arrive late and falsely suggest better
overlap. Samples exceeding the default **2 ms arrival-lateness tolerance** remain in
raw data but are excluded from latency summaries. Always inspect `late_arrivals`
and `usable_samples` in `summary.csv`; metadata `complete` means numerical checks
passed, not that every scheduling deadline was met. GPU baseline has no arrival
deadline. Warmups are logged and excluded from summaries. A ready prefix may still
incur Python dispatch/cache-wrapper overhead relative to the GPU baseline.

This isolates prefetch readiness. It does not model false hints, cancellations,
eviction, competing compute, request queues, or a production serving scheduler.
vLLM validation follows collection of these measurements.

## Aima's event dataset

The dataset pipeline and committed artifacts were merged from
`origin/aima` commit `fbc031fa719d8b9b623b956d6d7dd055dabbfff0` into this branch.
[Provenance](data/events/provenance.json) records the initial selective import,
including source details and SHA256 hashes. The [signal settings](data/signal_settings.json) describe the generated
presence hints. Source activity is TraceLab v0.0.2; typing/away/close signals are
model-derived experimental inputs, not observed user-presence telemetry.

Audit the compressed dataset directly, without extracting its 117 MB CSV:

```bash
python3 benchmarks/audit_events.py
```

The default report is `results/dataset-audit-01/report.json`; choose a new `--output`
to rerun. The audit ignores the archive's macOS metadata entry. It reports event
counts, ordering, token accounting, shrink markers, logical cache sizes, and typing
lead times; it does not run GPU inference or feed trace fields into the policy.

The full dataset has 8,058 sessions and 1,386,496 events. About 97.3% of requests have
logical retained-prefix counts above our measured 16K range. Token counts come from
the source models, not the Qwen tokenizer. The CSV's `append_tokens` includes output
growth, and shrink fields require explicit reconciliation. The exporter queries
TraceLab `prefix_tokens` but does not export it. Do not silently treat cache growth
as input prefill, ignore shrinks, clamp long contexts, or present a scaled trace as
the original workload. The current playground loader needs an adapter and explicit
workload/calibration choices before full replay.

## Dataset-aware logical replay pilot

[Replay script](benchmarks/replay_events.py) compares LRU, TTL tuned on training
sessions, a PARK-inspired signal heuristic, and its no-presence-signal ablation.
It runs with standard Python; no GPU or dataset-generation environment is required.
Preview selection, then explicitly acknowledge the reuse assumption to run:

```bash
python3 benchmarks/replay_events.py --dry-run
python3 benchmarks/replay_events.py --reuse-assumption size-upper-bound --output results/replay-pilot-next
```

Output directories must be new. The implementation was exercised locally in
`results/replay-pilot-03`; the command above creates a separate reproducible run.
Default selection retains **complete sessions** with at least two requests and all
input/post-round cache sizes at most 16,384 tokens. It does not clip tokens, cut
sessions mid-history, rescale contexts, or compress the shared clock. The current
full dataset yields **150 eligible sessions, 885 requests, and 2,003 events**—only
about 0.13% of all requests, so this is a biased bounded pilot, not a full-trace result.

The adapter uses `input_tokens` and `output_tokens` separately. It assumes retained
history is reusable only under the explicit size-based scenario. A shrink marker,
input shorter than previous post-round cache, or chronological growth discrepancy
invalidates all reuse for that request. Subsequent cache size is input + output.
Output tokens affect residency, not input-prefill charging. The pilot has 41 such
invalidated requests. Source tokens are treated as Qwen-equivalent units for this
logical experiment; real prompt/token identity is unavailable. A future export
containing reusable-prefix counts would permit a stronger adapter.

**Reported latency is additional prefix-recovery delay, not full TTFT.** Common
variable-input prefill and decode are omitted. A lost-prefix recomputation curve
is approximated by measured full-recompute minus GPU-hit latency at the benchmark's
fixed 256-token suffix. CPU/disk restore uses the measured asynchronous zero-lead
signal-to-ready median. Costs interpolate between measured prefix sizes; below 1K
they interpolate to an explicit zero-cost anchor, and above 16K they fail rather
than extrapolate. Below-1K lookup counts and all calibration hashes are recorded.
Percentiles summarize deterministic replay outputs, not hardware runtime uncertainty.

The default seeded split holds out entire sessions: 45 training / 105 evaluation
sessions (288 / 597 requests). TTL is selected from 8/16/32/64 seconds by minimizing
training total recovery milliseconds plus `--holding-price` × GPU MiB-seconds;
the chosen TTL is frozen for evaluation. This objective is an exposed modelling
choice, not a dollar estimate or a latency guarantee. All evaluation policies see
the same events and GPU/CPU/SSD budgets, starting cold. Shared close hints apply
to every policy; `--ignore-closed` disables them for all policies. The ablation
removes typing/away/lifecycle signals while retaining the shared close treatment.

PARK uses only current/past signal state with decaying hand-set reuse probabilities.
It prefetches on typing if expected restoration benefit exceeds an exposed holding
penalty and transfer-overhead heuristic. It does not read `signal_truth` or future
request times. GPU reservations and simultaneous source-tier residency are charged
during prefetch; stale completions are cancelled. CPU/SSD overflow uses LRU spill or
deletion. Demand requests can cancel other pending prefetches to make GPU room.

This is a logical counterfactual model: request processing and output residency are
instantaneous on the trace clock. Demotion/write costs are tallied but do not delay
other events, and there is no link contention, compute queue, production KV-block
allocator, or prefix sharing. Pooled pinned buffers are assumed. These limitations
prevent interpreting its output as validated serving performance.

Files include selection/split provenance (`workload.json`), normalized events, TTL
training scores, policy summaries, per-request and per-session outcomes, and action
logs. Summary columns include mean/p95/p99 recovery proxy, resumed-request delay,
tier residency integrals and peaks, migration bytes, prefetch use/waste, and worst
per-session mean regression against LRU. Missing close hints can leave LRU caches
resident for long sparse trace intervals; inspect both residency integrals and peaks.

Useful controls: `--max-sessions`, `--max-tokens`, `--gpu-mib`, `--cpu-mib`,
`--ssd-mib`, `--ttl-grid`, `--holding-price`, `--train-fraction`, and `--seed`.
The largest selected cache must fit the GPU budget because partial residency is
not modelled. Threshold and exclusion counts are always recorded; exclusion reasons
can overlap. The original dataset and the policy-playground notebook are unchanged.
