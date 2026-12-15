# Benchmark and dataset reproduction guide

Detailed protocols, environment setup, and commands for PARK's existing harnesses.
For current status and next work, start with the [project README](../README.md).
For the chronological experiment record, use the
[characterization notebook](../notebooks/PARK_characterization_plan.ipynb).

**Recorded state, 2026-12-11.** Extended repeated characterization is complete,
and logical replay supports legacy, extended native, and YaRN profiles. Commands
below reproduce experiments; they are not a list of unfinished collection tasks.
Existing result directories are preserved and rejected by new runs. Replace
example output paths with fresh paths, or resume an identical suite explicitly.
Run commands from the repository root. Host-specific SSD paths shown below refer
to the measured machine and must be adjusted on other hosts.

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

## Extending calibration beyond 16K

The pinned model configuration used in `cpu-gpu-01` has
`max_position_embeddings=32768` and no RoPE scaling. With the existing 256-token
suffix, the largest supported prefix is **32,512 tokens**, not 32,768.
Native 24,576 and 32,512 prefix runs have completed, including repeated
characterization. The following commands retain the original smoke protocol;
use new output paths when reproducing completed runs:

```bash
.venv/bin/python benchmarks/characterize.py \
  --revision 0396a76181e127dfc13e5c5ec48a8cee09938b02 \
  --prefix-lengths 24576 --modes recompute gpu cpu disk \
  --batches 1 --repeats 2 --warmup 1 \
  --disk-dir /home/nwibawa/CS854/PARK/results/disk-cache \
  --disk-cache fadvise --output results/native-24k-smoke

.venv/bin/python benchmarks/characterize.py \
  --revision 0396a76181e127dfc13e5c5ec48a8cee09938b02 \
  --prefix-lengths 32512 --modes recompute gpu cpu disk \
  --batches 1 --repeats 2 --warmup 1 \
  --disk-dir /home/nwibawa/CS854/PARK/results/disk-cache \
  --disk-cache fadvise --output results/native-32k-smoke
```

After both runs report `complete`, inspect logit validation, token agreement,
peak GPU allocation, storage-read evidence, and elapsed time before collecting
the full extension (3 batches × 50 samples per mode and size):

```bash
.venv/bin/python benchmarks/characterize.py \
  --revision 0396a76181e127dfc13e5c5ec48a8cee09938b02 \
  --prefix-lengths 24576 32512 --modes recompute gpu cpu disk \
  --disk-dir /home/nwibawa/CS854/PARK/results/disk-cache \
  --disk-cache fadvise --output results/native-long-01
```

This does not cover the full dataset: its inferred logical prefix median is
130,141 tokens and p95 is about 518,944. These are source-trace counts, not
verified Qwen reusable token sequences. Do not extrapolate the latency curve or
silently truncate histories. The native smoke runs completed on 2026-12-02:
16/16 measured samples passed logit validation with zero token mismatches.
Peak allocated GPU memory was 18.87 GiB at 24,576 and 20.35 GiB at 32,512.
These two-sample runs established feasibility. Repeated calibration subsequently
completed in `results/extended-full-01`; see the results section below.

Beyond 32K, separate two experiments:

- **Transfer-only characterization:** shape-matched synthetic KV tensors can
  measure allocation, GPU↔CPU transfer, and SSD I/O at larger byte sizes without
  running attention. Label these as transfer costs; they cannot establish
  recomputation cost, first-token latency, or output correctness.
- **Long-context inference:** choose and pin an explicitly supported model/context
  configuration, then check memory fit and correctness before measuring full
  prefill and reuse. Treat that configuration as a separate calibration series.
  Merely increasing the context-limit field does not establish valid inference.

For the current FP16 KV layout, 131,072 / 524,288 / 1,048,576 tokens occupy
7 / 28 / 56 GiB of KV alone. The last cannot fit the 48 GiB A6000; weights,
activations, attention workspaces, and temporary cache copies require additional
memory at every size. Longer-context support and GPU fit are separate constraints.
Restoration, demotion, and asynchronous-prefetch sweeps have now completed at
the supported extended sizes. The policy replay can use both extended configurations.

### Extended benchmark suite

[run_extended.py](../benchmarks/run_extended.py) runs inference/restoration,
allocation/demotion, and asynchronous prefetch in separate subprocesses for each
context and length, then runs synthetic transfers. Use a new output directory
for every run. The default matrix includes native 24K/32K, YaRN 16K/32K anchors
and 48K/64K/96K/near-128K prefixes. The unchanged suffix has 256 tokens, so the
largest YaRN prefix is **130,816**, giving 131,072 total tokens.

The explicit `--context yarn-128k` option in the three inference-based harnesses
uses the same pinned weights with factor-4 YaRN and an effective 131,072-token
limit. This follows the [Qwen model card's long-context recipe](https://huggingface.co/Qwen/Qwen2.5-Coder-7B#processing-long-texts).
The installed Transformers 4.51.3 implementation was checked on CPU: the effective
YaRN attention scale is `1 + 0.1 * log(4)`, with original context 32,768. Configuration
and numeric cache/recompute agreement do not establish long-context task quality.
Keep native and YaRN cost curves separate, even at overlapping lengths.

Preview all jobs without GPU access, downloads, or output creation:

```bash
.venv/bin/python benchmarks/run_extended.py --dry-run \
  --disk-dir /home/nwibawa/CS854/PARK/results/disk-cache \
  --output results/extended-smoke-new
```

Run the complete smoke matrix, then repeated collection after inspecting its
per-job validation and resource failures:

```bash
.venv/bin/python benchmarks/run_extended.py --phase smoke \
  --disk-dir /home/nwibawa/CS854/PARK/results/disk-cache \
  --output results/extended-smoke-new

.venv/bin/python benchmarks/run_extended.py --phase full --repeats 10 \
  --disk-dir /home/nwibawa/CS854/PARK/results/disk-cache \
  --output results/extended-full-new
```

Full mode uses three batches for inference/prefetch, five fresh workers per
demotion condition/size, and three warmups. Its ten-repeat default limits long
prefill runtime; use `--repeats 50` for the original repetition count. Ten or thirty
samples do not establish a stable tail estimate. Smoke uses one batch, one fresh
worker per demotion condition, one warmup, and two repeats. Synthetic transfers
use one process, so their first observations are not fresh-process cold starts.

The suite writes a top-level `metadata.json` with per-job commands/status and
one diagnostic log per job. Failed sizes remain failed; dependent prefetch is
skipped unless its inference calibration completed. Other jobs continue.
`complete_with_skips` indicates resource-limited transfer sizes, not full coverage.
Long runs can take tens of minutes or longer. No simulator cost bounds are changed.

Use `--sections inference`, `--sections demotion`, or `--sections transfers` to
run subsets. For prefetch alone, pass `--sections prefetch --inference-root` pointing
to an earlier suite's output, using the same lengths/context/storage policy.
The prefetch harness also accepts `--cpu-calibration` and `--disk-calibration`
directly, rejects native/YaRN mismatches, and records source hashes.

[characterize_transfers.py](../benchmarks/characterize_transfers.py) separately measures
synthetic contiguous per-layer FP16 KV at 32K through 1M token-equivalent sizes.
It records pinned allocation plus D2H, pooled D2H/H2D, write+fsync,
read/deserialization, pageable disk-to-GPU transfer, full-pattern validation, and
OS read-byte evidence. Pooled H2D reuses its GPU destination; inference restoration
allocates destinations, so these costs are not interchangeable. `fadvise` remains
advisory. Full validation and destination resetting occur outside timing and can
warm buffers. No model weights are resident. Conservative resource checks record
skips rather than shrinking tensors; 1M FP16 tokens require 56 GiB of KV alone.

The first extended smoke collection is `results/extended-smoke-01`: YaRN prefixes
65,536 / 98,304 / 130,816 plus the synthetic transfer sweep. Check its metadata
for live/final status; its launch does not imply all jobs passed.

On 2026-12-03, the resumed suite completed the 96K inference/demotion/prefetch
jobs and synthetic transfers through 512K tokens (28 GiB KV). Both 64K and 96K
inference had 8/8 numerically valid samples and zero token mismatches; each
prefetch run had 18/18 measured samples and zero late measured arrivals. The
1M-token synthetic buffer was skipped for insufficient VRAM as expected.

The first near-128K inference attempt failed allocating a 32 GiB dense mask,
although its prefix-only demotion run succeeded. In Transformers 4.51.3,
`Qwen2Model._update_causal_mask` passes the numeric `sliding_window` into SDPA's
mask-omission check even with `use_sliding_window=False`. At exactly 131,072
total tokens, the leftover numeric value 131,072 disables the fast path and
creates a `(131072, 131073)` FP16 causal mask (32.00024 GiB).

The YaRN recipe now explicitly clears `sliding_window=None` for this full-attention
model, preserving `use_sliding_window=False`. This is recorded in each new model
configuration. No installed library is patched. A shape-only boundary reproduction
and tiny-model CPU comparison verify mask omission and equivalent full/reused
attention outputs. Earlier 64K/96K runs were below this threshold; their original
configurations remain recorded. The failed near-128K inference and dependent
prefetch were retried successfully. Partial outputs/logs remain in the archived
attempt. The completed repeated collection uses the corrected configuration.

The near-128K retry subsequently passed. Final `extended-smoke-01` status is
`complete_with_skips`, with no active driver: all 24 measured inference samples
validated with zero token mismatches, all 54 measured prefetch samples validated
with zero late arrivals, all 36 demotion rows (including warmups) validated, and
all 80 synthetic-transfer rows (including first/warmup observations) validated.
The only skip is the 1M-token synthetic cache requiring 56 GiB of GPU storage.
Repeated characterization subsequently completed; see the repeated results below.

### Monitoring, resuming, and repeated collection

The initial extended launch was interrupted during the 96K inference job. All
three 64K smoke jobs completed: 8/8 inference samples and 18/18 measured prefetch
samples validated, with no late measured arrivals in the latter. The initial
process is no longer running; its stale metadata was marked `interrupted` after
checking the process list and GPU. The cause of interruption is unknown.

For long runs, launch from a persistent host terminal (for example, start
`tmux new -s park-bench`, then run the command inside it). Check live status:

```bash
.venv/bin/python benchmarks/run_extended.py --status --output results/extended-smoke-01
```

This shows the saved state, per-job progress, and whether a driver holds the
suite lock. A saved `running` flag by itself is insufficient evidence of a live
process. New runs save their PID and hostname. The lock check is intended for
the same host. Legacy runs without a lock require a process/GPU check.

Resume this exact smoke matrix, retaining successful jobs and archiving partial
output/logs as `.attempt-N` before retrying:

```bash
.venv/bin/python benchmarks/run_extended.py --resume --phase smoke \
  --contexts yarn-128k --yarn-lengths 65536 98304 130816 \
  --transfer-lengths 32768 65536 131072 262144 524288 1048576 \
  --disk-dir /home/nwibawa/CS854/PARK/results/disk-cache \
  --local-files-only --output results/extended-smoke-01
```

Resume requires the original phase, matrix, and options; it does not combine
smoke samples with repeated characterization. Once the smoke passes, use the
`--phase full --repeats 10` command above in a new output directory for repeated
collection. To resume that run later, repeat its exact command with `--resume`.
Run one suite at a time so benchmarks do not compete for the GPU or disk.

Completion means the driver has exited and top-level status is `complete`, or
`complete_with_skips` with understood resource skips. `partial_failure`,
`failed`, or `interrupted` require inspection. The 1M-token synthetic cache
cannot fit this GPU and is expected to be skipped. Inspect sample validation
and prefetch late-arrival counts before using results, even when status is
complete. Per-job console output is retained in the suite's `.log` files.

The full default eight-size/context matrix at ten repeats took **7 h 40 min 6 s**
on the recorded host. Runtime varies with GPU/disk load and environment.
Using fifty repeats can extend the full matrix to a day or more; setup costs
do not scale with repeat count, but measured trials dominate long-context runs.

### Repeated extended results (2026-12-03)

`extended-full-01` finished in **7 h 40 min 6 s**, with status
`complete_with_skips`. All 960 measured inference samples validated with zero
argmax mismatches. All 2,160 measured prefetch samples were numerically valid
and timing-usable, with zero late arrivals. All 1,680 demotion raw rows and
280 synthetic-transfer raw rows (including first/warmup observations) validated.
The only skip remains the 56 GiB, 1M-token synthetic cache. All 240 measured
fadvise disk-restoration samples had OS read-byte evidence at least as large
as their serialized cache file; this is supporting evidence, not proof of
cold physical media or raw-device bandwidth.

YaRN median synchronized first-token times (seconds, fixed 256-token suffix):

| Prefix | Recompute | GPU reuse | CPU restore | fadvise disk restore |
|---|---:|---:|---:|---:|
| 65,536 | 19.728 | 0.362 | 0.803 | 4.997 |
| 98,304 | 37.720 | 0.530 | 1.175 | 7.411 |
| 130,816 | 60.591 | 0.720 | 1.558 | 9.793 |

All tier/size cohorts were ready before every measured arrival at 2× calibrated
restore p95. At near-128K, that meant median GPU-ready holding of 0.827 seconds
for CPU prefetch and 9.234 seconds for disk prefetch. Advance warning hides
restoration latency but consumes GPU capacity; these isolated tests do not
establish behavior under concurrent load.

The [results notebook](../notebooks/PARK_characterization_plan.ipynb) contains the
full native/YaRN comparison, validation counts, interpretation, and a reproducible
analysis cell generating [inference summaries](../results/extended-full-01/inference_summary.csv),
[prefetch summaries](../results/extended-full-01/prefetch_summary.csv), and a
[comparison figure](../results/extended-full-01/characterization-summary.png).
No replay cost inputs or coverage limits were changed by this analysis.
Next derive separate context-specific cost inputs and rerun bounded policy and
capacity sweeps; synthetic transfers cannot extend inference costs beyond the
measured model context.

## GPU→CPU demotion: allocation versus transfer

[Demotion harness](../benchmarks/characterize_demotion.py) measures real model KV tensors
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
medians add exactly. SSD characterization was collected separately.

## Dataset preparation and provenance

Aima's dataset pipeline and committed artifacts are included from the `aima` branch.
The current export includes `prefill_tokens` and `provider_cached_tokens`; see
the [schema notes](dataset.md) for the exact exporter formulas and merge audit.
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

Extra columns include `input_tokens`, `output_tokens`, `cache_tokens` (source
input + output counts after the round), `shrinks_to`, and `signal_truth`.
The shrink marker and `cache_tokens - append_tokens` are not interchangeable;
the current logical replay conservatively invalidates reuse on a shrink.
These counts do not establish actual reusable token-prefix identity.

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

[Prefetch harness](../benchmarks/characterize_prefetch.py) schedules KV restoration in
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

The dataset pipeline and artifacts were originally merged from
`origin/aima` commit `fbc031fa719d8b9b623b956d6d7dd055dabbfff0`, then updated
through `df0579fd5d5a103a6983499591c27da87f29ea54` with the new token columns.
[Provenance](../data/events/provenance.json) records current SHA256 hashes and
preserves the initial import record in its history. The [signal settings](../data/signal_settings.json) describe the generated
presence hints. Source activity is TraceLab v0.0.2; typing/away/close signals are
model-derived experimental inputs, not observed user-presence telemetry.

Audit the compressed dataset directly, without extracting its 117 MB CSV:

```bash
python3 benchmarks/audit_events.py --output results/dataset-audit-new/report.json
```

The default report is `results/dataset-audit-01/report.json`; choose a new `--output`
to rerun. The audit ignores the archive's macOS metadata entry. It reports event
counts, ordering, token accounting, shrink markers, logical cache sizes, and typing
lead times; it does not run GPU inference or feed trace fields into the policy.

The full dataset has 8,058 sessions and 1,386,496 events. About 97.3% of requests have
logical retained-prefix counts above the original 16K calibration range. The
extended YaRN measurements now reach 130,816 prefix tokens, covering about
50.26% of inferred request-prefix sizes; this is not whole-session coverage. Token counts come from
the source models, not the Qwen tokenizer. The CSV's `append_tokens` includes output
growth, and shrink fields require explicit reconciliation. The exporter queries
TraceLab `prefix_tokens` and now exports it as `provider_cached_tokens`; the
derived `prefill_tokens` uses growth/shrink rules documented in the
[schema notes](dataset.md). `round_index` is now exported.
Do not silently treat cache growth
as input prefill, ignore shrinks, clamp long contexts, or present a scaled trace as
the original workload. The current playground loader needs an adapter and explicit
workload/calibration choices before full replay.

## Stock vLLM prefix-reuse baseline

The [two-hour stock run](../results/vllm-stock-prefix-2h-01/metadata.json) used
vLLM 0.15.1 and PyTorch 2.9.1+cu129 in a separate environment. The runner uses
the cached Qwen2.5-Coder-7B snapshot at revision
`0396a76181e127dfc13e5c5ec48a8cee09938b02` by default. Use `--snapshot` if it is
stored elsewhere. Serve the same snapshot and vLLM version when comparing the
stock result with PARK.

With the stock vLLM environment installed, run from the repository root:

```bash
.venv/bin/python benchmarks/run_vllm_prefix.py \
  --vllm-python /path/to/vllm-env/bin/python \
  --gpu-index 0 --gpu-uuid GPU-eba7f2b5-213d-9274-b5e1-62642459c7dc \
  --duration-hours 2 --output results/vllm-stock-prefix-2h-new
```

Use the target machine's GPU index and UUID. On the benchmark host, the run
also passed `--nvml-dir` pointing to a temporary library matching the loaded
NVIDIA driver. The [run metadata](../results/vllm-stock-prefix-2h-01/metadata.json)
records that path and the complete server command. The runner starts and stops
a loopback vLLM server. Start it in a `tmux` session for an unattended run.

`progress.json` updates every 30 seconds while measuring. `pairs.jsonl` saves
each completed pair with client-observed first-token time, full-response time,
and cached-token counts. `summary.csv` counts measured pairs, validated pairs,
and full prefix hits. It reports p50/p95 TTFT using validated pairs. Percentile
cells are blank for a prefix length with zero valid pairs. Warm-up pairs are
stored separately. The [two-request client](../benchmarks/bench_vllm_prefix.py)
can also check one shared prefix against an existing local `/v1/completions`
endpoint.

### Real-time stock vLLM replay

The multi-session serving smoke uses a 10-minute window with repeated requests
within the 16K cap. Start the stock vLLM server with the settings in the run
metadata above, then start the [PARK receiver](controller.md#quick-checks) for
signal logging on port 8765. Run from the repository root:

```bash
.venv/bin/python benchmarks/run_replay.py \
  --events data/events/events_q0.5_best_shrink1.csv.zip \
  --cap 16384 --start 9463666.984 --hours 0.1666666667 --speed 1 --stream \
  --vllm-url http://127.0.0.1:18080/v1/completions \
  --out results/vllm-trace-smoke-new
```

Add `--dry-run` to preview the 14 requests, 8 sessions, and 17 signals. In
streaming mode, `ttft_ms` runs from the request send to the first generated
token ID. `latency_ms` covers the whole stream and `returned_token_ids` reports
how many completion IDs were available to extend the session history. The
generator records truncated streams and missing token IDs or usage as request
errors. Histories start empty at the window boundary and grow within the window.

The [recorded smoke](../results/vllm-stock-trace-01/summary.json) finished in
592.6 seconds at 1×. All 14 requests recorded TTFT and returned the expected
completion token IDs. All 17 signals were delivered. Six requests reported a
positive GPU prefix hit, totaling 28,032 cached prompt tokens out of 111,202.
Median TTFT was **599 ms** and p95 was **5,082 ms**. The 14-sample percentiles
describe this specific window, including queueing during clustered arrivals.

The [request log](../results/vllm-stock-trace-01/requests.jsonl) contains the
per-request cache and latency measurements. The [receiver status](../results/vllm-stock-trace-01/receiver-status.json)
records zero pending cache actions. The [run metadata](../results/vllm-stock-trace-01/metadata.json)
captures the server configuration and source fingerprints.

## Isolated live PARK prefetch verification

Use the vLLM 0.35 environment that provides the adapter's KV event schema and
tier-specific counters. The launcher starts a dedicated engine, primes one
session, and uses a disjoint request to evict its GPU copy while keeping its CPU
copy. A typing signal then triggers a PARK prefetch with no foreground requests
in the measurement window. The engine's GPU cache is constrained for this
check, while PARK uses its normal budget to let vLLM evict the fill prompt.

```bash
PREFETCH_CHECK=1 CAP=2048 MAX_MODEL_LEN=2048 \
  CPU_BYTES=1073741824 OUT=results/prefetch-verification-native-01 \
  VLLM_PYTHON=/path/to/vllm-venv/bin/python bash run_live.sh
```

For an isolated YaRN check beyond the native 32K context, run

```bash
MODE=yarn PREFETCH_CHECK=1 PREFETCH_PREFIX=36864 CAP=40960 MAX_MODEL_LEN=40960 \
  CPU_BYTES=6442450944 OUT=results/prefetch-verification-yarn-new \
  VLLM_PYTHON=/path/to/vllm-venv/bin/python bash run_live.sh
```

The launcher selects the measured `yarn-128k` profile from
`results/extended-full-01` when YaRN is enabled and checks the replay cap
before launching vLLM.

`prefetch-verification.json` records the session's cache state before and
after, PARK's result counters, and vLLM's counter deltas. Success requires
one completed prefetch and the original cache key back on GPU. Host and
device cache hits must account for the full prefix, and load bytes must
cover the host hits. A few blocks can remain on the device after the fill
request, so the report records those separately. The prompt-token delta
must also match the one verification warmup.

### Paired live CPU restore benchmark

Set `PREFETCH_PAIRS` to run alternating on-demand and typing-prefetched trials
on the same engine. Each arm starts with a fresh synthetic prefix and a CPU
replica. The foreground request has a 256-token suffix, generates 16 tokens,
and is scheduled 1.5 seconds after the trial starts. Both arms stream directly
from the same vLLM endpoint. PARK drives the prefetch through the adapter, and
the timing measures foreground serving without the adapter's HTTP overhead.

```bash
MODE=yarn PREFETCH_PAIRS=8 PREFETCH_PREFIX=8192 CAP=10240 MAX_MODEL_LEN=10240 \
  CPU_BYTES=2147483648 OUT=results/live-prefetch-ab-yarn-8k-new \
  VLLM_PYTHON=/path/to/vllm-venv/bin/python bash run_live.sh
```

For the longer case, use `PREFETCH_PREFIX=36864 CAP=40960 MAX_MODEL_LEN=40960`
and `CPU_BYTES=6442450944`. The first pair warms both paths. The runner
validates each remaining pair with cache-source and transfer counters.
`benchmark/trials.jsonl` includes each attempt, and `benchmark/summary.json`
reports streamed TTFT, response latency, and KV transfer bytes for complete
valid pairs. The check isolates CPU restore and completed prefetch without
foreground admission pressure or trace replay.

### Live SSD restore benchmark

`PREFETCH_SOURCE=ssd` enables the vLLM filesystem tier in the same paired
benchmark. Use a bounded CPU tier so the fill request removes the complete
primed prefix from both GPU and CPU while its SSD replica remains available.
The runner waits for the filesystem jobs to drain before measuring. It
checks disk-sourced cache hits and filesystem read bytes independently from
CPU-to-GPU transfer bytes. Both arms use the same five-second lead by default.

```bash
MODE=yarn PREFETCH_SOURCE=ssd PREFETCH_PAIRS=8 PREFETCH_PREFIX=8192 \
  CAP=10240 MAX_MODEL_LEN=10240 CPU_BYTES=536870912 \
  OUT=results/live-prefetch-ab-ssd-yarn-8k-new \
  VLLM_PYTHON=/path/to/vllm-venv/bin/python bash run_live.sh
```

For 36K, use `PREFETCH_PREFIX=36864 CAP=40960 MAX_MODEL_LEN=40960` and
`CPU_BYTES=2281701376`. For a single isolated verification, replace
`PREFETCH_PAIRS=8` with `PREFETCH_CHECK=1`. The launcher records the mounted
filesystem and removes its temporary SSD files at teardown. During
restoration, vLLM promotes KV from SSD into its host tier and uploads it to
GPU. The two byte counters describe those two legs of the transfer.

### Lead-time and abandonment sweep

Set `LEAD_BENCH=1` on the isolated launcher. It tests demand at 0, 500,
1,500, and 3,000 ms after typing, a no-signal control, and withdrawal at
100 or 3,000 ms. Foreground submissions follow the deadline even while
prefetch is running. The report records cache readiness at that deadline,
foreground TTFT, cancellations, and total bytes transferred during the trial.
Set `LEAD_REPEATS`, `LEAD_OFFSETS_MS`, and `LEAD_ABANDON_MS` to run a larger
sweep with custom offsets in milliseconds. Quote offset lists as in
`LEAD_OFFSETS_MS="0 250 500 1000"`. KV bytes moved before cancellation remain
in the report. The `cancellations` count records completed cancel actions,
which can race with a finished prefetch. The controller's feedback reason
shows whether an in-flight warmup was actually aborted.
For large SSD sweeps, use several fresh-engine batches with distinct `LEAD_SEED`
values. The filesystem tier keeps unique KV files until teardown. Set
`LEAD_MIN_DISK_FREE_MIB` to stop before the next trial when the filesystem
reaches your free-space reserve. Raw and summary logs preserve completed trials.
When rerunning an interrupted repetition, use `LEAD_FIRST_REPETITION` with the
corresponding `LEAD_SEED` to keep its case order and synthetic prompts.

```bash
MODE=yarn PREFETCH_SOURCE=ssd LEAD_BENCH=1 PREFETCH_PREFIX=36864 \
  CAP=40960 MAX_MODEL_LEN=40960 CPU_BYTES=2281701376 \
  VLLM_PYTHON=/path/to/vllm-venv/bin/python OUT=results/prefetch-lead-new bash run_live.sh
```

### Matched streamed trace replay

Run the same capped window twice with `TRACE_SIGNALS=0` and
`TRACE_SIGNALS=1`, in fresh engines with matching settings. Both arms
stream through the adapter. The output includes per-request prompt hashes,
TTFT, requests sent over 50 ms behind the trace schedule, time-weighted
GPU prefix-cache occupancy from KV events, and engine transfer counters.
The controller log records timestamped cache actions and adapter outcomes.
Match action IDs and compare the outcome timestamp with the follow-up
request's `sent_at` to check whether prefetch completed before submission.
Set `ENABLE_SSD=1` with `MODE=yarn` to include the filesystem tier in both arms.
The launcher configures the controller for the active adapter's operations.
The HTTP adapter can prefetch and cancel. The scheduler hook also supports
GPU demotion with a complete backing replica and GPU-only eviction.

```bash
for signals in 0 1; do
  MODE=yarn TRACE_STREAM=1 TRACE_SIGNALS="$signals" HOURS=0.05 SPEED=2 \
    KEEP_LONG=1 CAP=16384 MAX_MODEL_LEN=16384 CPU_BYTES=6442450944 \
    TRACE_GPU_KV_BYTES=1610612736 VLLM_PYTHON=/path/to/vllm-venv/bin/python \
    OUT="results/live-trace-$signals-new" bash run_live.sh
done
python3 benchmarks/compare_live_trace.py \
  --control results/live-trace-0-new/replay --signals results/live-trace-1-new/replay \
  --out results/live-trace-comparison-new.json
```

The comparison reports TTFT on successful requests whose prompt hashes
agree across the two arms. Engine telemetry covers the entire run.

#### Typing and withdrawal comparison

Use `TRACE_TYPING=0` to omit only typing. Use `TRACE_TYPING=1` for the original
signal stream. For the third arm, add `TRACE_WITHDRAWALS=/path/to/withdrawals.json`
to inject synthetic typing followed by away for the same session. The manifest
is a JSON list with `session_id`, `typing_at`, and `away_at` in absolute trace
seconds. Put each pair in a gap after a same-session request without an
intervening request or signal. Original requests and lifecycle signals are
replayed in every arm. Only the JSONL output labels the injected signals.

Keep the replay speed, trace windows, prompt seed, and GPU/CPU/SSD settings
fixed across arms. Run on fresh engines and compare all three with the same
matched prompt set.

```bash
python3 benchmarks/compare_live_trace.py \
  --control results/live-withdrawals-01/busy-control/replay \
  --signals results/live-withdrawals-01/busy-original/replay \
  --interrupted results/live-withdrawals-01/busy-interrupted/replay \
  --out results/live-withdrawals-01/busy-comparison.json
```

The comparison reports whether a typing hint saw an active request, a GPU
hit, an evictable off-GPU replica, or no evictable replica. It links prefetch
feedback to the next request or withdrawal deadline by action ID. Scheduled
time to first token includes any delay in submitting the request. Transfer
and GPU holding measurements cover the whole arm. The isolated withdrawal
sweep provides per-trial byte counts for abandoned hints.

The recorded pilot has 31 matched prompts across quiet and busy windows.
The quiet follow-up shows the SSD prefetch benefit with and without an
earlier synthetic withdrawal. The busy window shows the cost of running
with one narrow host tier and a nearly full GPU cache. [Live withdrawal replay report](../results/live-withdrawals-01/report.md)

### Figures and insights for the report

| Figure or table | What to show | How to interpret it |
|---|---|---|
| [Live lead time and readiness](../figures/live-prefetch-lead.png) | Median TTFT and fraction fully on GPU at each lead, with an on-demand reference line per prefix length | CPU needs less warning. At 36K the first fully ready tested points were 600 ms for CPU and 2.5 s for SSD. Use the readiness panel to show that some TTFT benefit begins while restoration is still running. |
| [Live withdrawal bytes](../figures/live-prefetch-withdrawal.png) | Mean SSD reads and GPU uploads per synthetic withdrawal, shown as separate transfer legs | A 36K SSD withdrawal at 500 ms incurred 1.97 GiB of SSD reads per trial with zero reported GPU upload. Cancellation completion alone cannot measure saved I/O. |
| [Matched live trace table](../results/overnight-2026-12-15/report.md) | Follow-up TTFT, measured lead, and completed prefetch, including the windows with zero prefetch | The selected 16K window verified both restore paths. The observed benefit depends on having an eligible cache when typing arrives. Preserve the sample count and cap. |
| [Simulator Pareto chart](../results/typing-stress-01/recovery-cache-pareto.pdf) and [migration-bytes chart](../results/typing-stress-01/kv-migration-by-policy.pdf) | Recovery delay versus GPU cache held, with a separate chart for data movement | The simulator measures extra prefix-recovery delay. Use the live plots for measured TTFT and label synthetic interruption scenarios explicitly. |

Regenerate the two live figures with the corrected sweep aggregate. The tests
model explicit withdrawal timing. The trace's exported typing hints all have a
later request, so use the synthetic experiments to illustrate possible costs.

```bash
.venv/bin/python benchmarks/plot_live_prefetch.py
```

### Opt-in engine admission and eviction smoke

`ENGINE_HOOKS=1` loads the PARK scheduler extension for vLLM 0.35 with one
KV cache group. The adapter places a foreground capacity hold before forwarding
the completion, using an upper bound from the prompt and generation limit.
The scheduler reads requests from a private mailbox before admission or
a scheduling step. It checks for other references before evicting the
specific GPU blocks. Demotion requires an existing complete CPU or SSD
replica. The adapter waits for the KV removal events before reporting success.
If the scheduler is idle, commands are processed at the next request.

```bash
ENGINE_HOOK_CHECK=1 CAP=2048 MAX_MODEL_LEN=2048 CPU_BYTES=536870912 \
  ADAPTER_GPU_BYTES=100663296 TRACE_GPU_KV_BYTES=268435456 \
  VLLM_PYTHON=/path/to/vllm-venv/bin/python OUT=results/live-hooks-new bash run_live.sh
```

The smoke gives PARK a smaller budget than the engine to isolate targeted
eviction from vLLM's natural eviction. It verifies a backed GPU-to-CPU demotion.
The scheduler still owns admission, so requests can proceed while a PARK
capacity hold is active.

## Dataset-aware logical replay pilot

[Replay script](../benchmarks/replay_events.py) compares LRU, TTL tuned on training
sessions, a PARK-inspired signal heuristic, and its no-presence-signal ablation.
It runs with standard Python; no GPU or dataset-generation environment is required.
Preview selection, then explicitly acknowledge the reuse assumption to run:

```bash
python3 benchmarks/replay_events.py --dry-run
python3 benchmarks/replay_events.py --reuse-assumption size-upper-bound --output results/replay-pilot-new
```

Output directories must be new. The implementation was exercised locally in
`results/replay-pilot-03` and `results/replay-pilot-next`; the command above
creates a separate reproducible run.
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
with reconciled round ordering and verified reusable-prefix semantics would
permit a stronger adapter. The added provider counter alone does not establish
token identity or PARK cache hits, and is not used by the current replay.

**Reported latency is additional prefix-recovery delay, not full TTFT.** Common
variable-input prefill and decode are omitted. A lost-prefix recomputation curve
is approximated by measured full-recompute minus GPU-hit latency at the benchmark's
fixed 256-token suffix. CPU/disk restore uses the measured asynchronous zero-lead
signal-to-ready median. Use `--profile legacy` (default) through 16,384 tokens,
`--profile native` through 32,512, or `--profile yarn-128k` through 130,816. Both
native profiles use 1,024 tokens as their lowest measured point.
YaRN starts at 16,384 and uses only YaRN measurements. The replay interpolates
between measured points and uses a modeled zero-cost anchor for shorter sizes.
It rejects lookups past the calibration maximum. Metadata records how often the
zero-anchor segment was used and records input hashes for all calibration files.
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
