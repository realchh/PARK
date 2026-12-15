#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
root=results/live-withdrawals-01

export LD_LIBRARY_PATH=/tmp/park-nvml-595.91.07.B0nffJ:/usr/local/cuda-13.2/lib64
export CPATH=/tmp/park-python-headers.kqur6j/usr/include/python3.12:/tmp/park-python-headers.kqur6j/usr/include
export HF_HUB_OFFLINE=1 VLLM_PYTHON=/tmp/park-vllm-035.rYW1q5/bin/python
export MODEL=/home/nwibawa/.cache/huggingface/hub/models--Qwen--Qwen2.5-Coder-7B/snapshots/0396a76181e127dfc13e5c5ec48a8cee09938b02
export VLLM_PORT=18300 CONTROLLER_PORT=18765 ADAPTER_PORT=18310 MODE=yarn ENABLE_SSD=1
export CAP=16384 MAX_MODEL_LEN=16384 CPU_BYTES=1073741824 TRACE_GPU_KV_BYTES=1006632960 ADAPTER_GPU_BYTES=8589934592
export SPEED=1 KEEP_LONG=1 TRACE_STREAM=1 TRACE_SIGNALS=1 ENGINE_HOOKS=0

for name in quiet busy; do
  case "$name" in
    quiet) export START=25232363.596 HOURS=0.00725694; arms=(control original interrupted) ;;
    busy) export START=25491280 HOURS=0.0319444444; arms=(interrupted original control) ;;
  esac
  for arm in "${arms[@]}"; do
    if [[ -s "$root/$name-$arm/replay/summary.json" && -f "$root/$name-$arm/complete" ]]; then
      continue
    fi
    printf '%s %s started\n' "$name" "$arm"
    unset TRACE_WITHDRAWALS
    export TRACE_TYPING=1
    if [[ "$arm" == control ]]; then export TRACE_TYPING=0; fi
    if [[ "$arm" == interrupted ]]; then export TRACE_WITHDRAWALS="$root/$name-withdrawals.json"; fi
    if [[ -e "$root/$name-$arm" ]]; then
      printf 'Partial output at %s. Preserve it and use a fresh directory before retrying.\n' "$root/$name-$arm" >&2
      exit 1
    fi
    timeout --kill-after=1m 25m env OUT="$root/$name-$arm" bash run_live.sh > "$root/$name-$arm.console.log" 2>&1
    touch "$root/$name-$arm/complete"
    printf '%s %s finished\n' "$name" "$arm"
  done
done
