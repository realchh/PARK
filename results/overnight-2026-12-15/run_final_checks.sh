#!/usr/bin/env bash
set -u

out=results/overnight-2026-12-15
export LD_LIBRARY_PATH=/tmp/park-nvml-595.91.07.B0nffJ:/usr/local/cuda-13.2/lib64
export CPATH=/tmp/park-python-headers.kqur6j/usr/include/python3.12:/tmp/park-python-headers.kqur6j/usr/include
export HF_HUB_OFFLINE=1 VLLM_PYTHON=/tmp/park-vllm-035.rYW1q5/bin/python
export MODEL=/home/nwibawa/.cache/huggingface/hub/models--Qwen--Qwen2.5-Coder-7B/snapshots/0396a76181e127dfc13e5c5ec48a8cee09938b02
export VLLM_PORT=18300 CONTROLLER_PORT=18765 ADAPTER_PORT=18310

record() {
  printf '%s\t%s\t%s\n' "$(date -u +%FT%TZ)" "$1" "$2" | tee -a "$out/status.tsv"
}

run() {
  local job=$1 result
  shift
  if [[ -e "$out/$job" ]]; then
    echo "Output path already exists: $out/$job" >&2
    return 1
  fi
  record "$job" running
  timeout --kill-after=1m 12m env OUT="$out/$job" "$@" bash run_live.sh > "$out/$job.console.log" 2>&1
  result=$?
  if ((result == 0)); then
    record "$job" complete
  else
    record "$job" "failed:$result"
  fi
  return "$result"
}

if [[ -n "${1:-}" ]]; then
  record final_checks waiting
  while ps -p "$1" -o args= | grep -Fq 'run_bounded_sweeps.sh'; do
    sleep 10
  done
fi
if ! awk -F '\t' '$2 == "bounded_sweeps" && $3 == "finished" { found=1 } END { exit !found }' "$out/status.tsv"; then
  record final_checks blocked_previous_queue_interrupted
  exit 1
fi

# Repeat the entire interrupted final block, including its reversed case order.
run lead-cpu-36k-final-repeat MODE=yarn LEAD_BENCH=1 PREFETCH_SOURCE=cpu PREFETCH_PREFIX=36864 \
  CAP=40960 MAX_MODEL_LEN=40960 CPU_BYTES=6442450944 LEAD_REPEATS=1 LEAD_FIRST_REPETITION=11 LEAD_SEED=132 \
  LEAD_OFFSETS_MS='0 100 250 400 600 1000' LEAD_ABANDON_MS='100 250 400 600 1000'
run scheduler-hook-smoke MODE=smoke ENGINE_HOOK_CHECK=1 CAP=2048 MAX_MODEL_LEN=2048 \
  CPU_BYTES=536870912 ADAPTER_GPU_BYTES=100663296 TRACE_GPU_KV_BYTES=268435456
python3 "$out/summarize_sweeps.py"
record final_checks finished
