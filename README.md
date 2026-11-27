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
