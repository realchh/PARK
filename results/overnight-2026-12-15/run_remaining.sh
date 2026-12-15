#!/usr/bin/env bash
set -u

out=results/overnight-2026-12-15
if [[ -e "$out/status.tsv" ]]; then
  echo "The overnight queue has already started. Use fresh output paths for any retries." >&2
  exit 1
fi

export LD_LIBRARY_PATH=/tmp/park-nvml-595.91.07.B0nffJ:/usr/local/cuda-13.2/lib64
export CPATH=/tmp/park-python-headers.kqur6j/usr/include/python3.12:/tmp/park-python-headers.kqur6j/usr/include
export HF_HUB_OFFLINE=1 VLLM_PYTHON=/tmp/park-vllm-035.rYW1q5/bin/python
export MODEL=/home/nwibawa/.cache/huggingface/hub/models--Qwen--Qwen2.5-Coder-7B/snapshots/0396a76181e127dfc13e5c5ec48a8cee09938b02
export VLLM_PORT=18300 CONTROLLER_PORT=18765 ADAPTER_PORT=18310 MODE=yarn

printf 'timestamp_utc\tjob\tstatus\n' > "$out/status.tsv"
record() {
  printf '%s\t%s\t%s\n' "$(date -u +%FT%TZ)" "$1" "$2" | tee -a "$out/status.tsv"
}

run() {
  local job=$1 limit=$2 result
  shift 2
  record "$job" running
  timeout --kill-after=30s "$limit" env OUT="$out/$job" "$@" bash run_live.sh > "$out/$job.console.log" 2>&1
  result=$?
  if ((result == 0)); then
    record "$job" complete
  else
    record "$job" "failed:$result"
  fi
  return "$result"
}

trace_pair() {
  local name=$1 start=$2 hours=$3 cap=$4 gpu_bytes=$5 cpu_bytes=$6 ssd=$7 order=$8 flags
  shift 8
  for flags in $order; do
    run "$name-$flags" 12m START="$start" HOURS="$hours" SPEED=1 TRACE_STREAM=1 TRACE_SIGNALS="$flags" \
      KEEP_LONG=1 CAP="$cap" MAX_MODEL_LEN="$cap" TRACE_GPU_KV_BYTES="$gpu_bytes" \
      CPU_BYTES="$cpu_bytes" ENABLE_SSD="$ssd" "$@" || return
  done
  if python3 benchmarks/compare_live_trace.py --control "$out/$name-0/replay" \
      --signals "$out/$name-1/replay" --out "$out/$name-comparison.json" > "$out/$name-comparison.log" 2>&1; then
    record "$name-comparison" complete
  else
    record "$name-comparison" failed
  fi
}

if [[ -n "${1:-}" ]]; then
  record lead-cpu-8k waiting
  while ps -p "$1" -o comm= | grep -qx bash; do
    sleep 5
  done
  if python3 -c 'import json,sys; s = json.load(open(sys.argv[1])); sys.exit(s["invalid_trials"] != 0 or sum(g["trials"] for g in s["groups"]) != 192)' \
      "$out/lead-cpu-8k/lead-benchmark/summary.json"; then
    record lead-cpu-8k complete
  else
    record lead-cpu-8k incomplete_or_invalid
  fi
fi

# The first three trace windows were selected before any live outcomes were seen.
# In each, at least one other session runs between the target's prior request and typing.
trace_pair trace-cpu-a 25232363.596 0.00725694 16384 1006632960 6442450944 0 '0 1'
trace_pair trace-cpu-b 19626802.578 0.01741417 16384 1006632960 6442450944 0 '1 0'
trace_pair trace-cpu-c 25961520.148 0.01568444 40960 2516582400 6442450944 0 '0 1'
# Reuse window A with a one-prefix CPU budget to exercise NVMe demand restore.
trace_pair trace-ssd-a 25232363.596 0.00725694 16384 1006632960 1073741824 1 '1 0'
record trace_suite finished
