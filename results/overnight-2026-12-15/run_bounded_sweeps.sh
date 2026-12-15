#!/usr/bin/env bash
set -u

out=results/overnight-2026-12-15
export LD_LIBRARY_PATH=/tmp/park-nvml-595.91.07.B0nffJ:/usr/local/cuda-13.2/lib64
export CPATH=/tmp/park-python-headers.kqur6j/usr/include/python3.12:/tmp/park-python-headers.kqur6j/usr/include
export HF_HUB_OFFLINE=1 VLLM_PYTHON=/tmp/park-vllm-035.rYW1q5/bin/python
export MODEL=/home/nwibawa/.cache/huggingface/hub/models--Qwen--Qwen2.5-Coder-7B/snapshots/0396a76181e127dfc13e5c5ec48a8cee09938b02
export VLLM_PORT=18300 CONTROLLER_PORT=18765 ADAPTER_PORT=18310 MODE=yarn

record() {
  printf '%s\t%s\t%s\n' "$(date -u +%FT%TZ)" "$1" "$2" | tee -a "$out/status.tsv"
}

run() {
  local job=$1 source=$2 prefix=$3 cap=$4 cpu_bytes=$5 repeats=$6 seed=$7 leads=$8 abandoned=$9 result
  if [[ -e "$out/$job" ]]; then
    echo "Output path already exists: $out/$job" >&2
    return 1
  fi
  record "$job" running
  timeout --kill-after=2m 45m env OUT="$out/$job" LEAD_BENCH=1 PREFETCH_SOURCE="$source" \
    PREFETCH_PREFIX="$prefix" CAP="$cap" MAX_MODEL_LEN="$cap" CPU_BYTES="$cpu_bytes" \
    LEAD_REPEATS="$repeats" LEAD_SEED="$seed" LEAD_OFFSETS_MS="$leads" LEAD_ABANDON_MS="$abandoned" \
    LEAD_MIN_DISK_FREE_MIB=65536 bash run_live.sh > "$out/$job.console.log" 2>&1
  result=$?
  if ((result == 0)); then
    record "$job" complete
  else
    record "$job" "failed:$result"
  fi
  return "$result"
}

record lead-ssd-36k superseded_by_bounded_batches
record lead-cpu-36k discarded_after_port_reuse
record lead-ssd-36k-batch-0 pre_fix_comparison
record lead-ssd-36k-batch-1 interrupted_for_controller_fix

run lead-ssd-36k-fixed-0 ssd 36864 40960 2281701376 4 0 \
  '0 500 1000 1500 2000 2500 3000 4000' '100 500 1000 2000 3000'
run lead-cpu-36k-retry cpu 36864 40960 6442450944 12 0 '0 100 250 400 600 1000' '100 250 400 600 1000'
run lead-ssd-8k ssd 8192 10240 536870912 12 0 '0 100 250 500 750 1000 1500' '100 250 500 750 1500'
run lead-cpu-8k-fixed cpu 8192 10240 2147483648 16 0 '0 50 100 200 400 800' '50 100 200 400 800'
for batch in 1 2; do
  run "lead-ssd-36k-fixed-$batch" ssd 36864 40960 2281701376 4 "$((batch * 56))" \
    '0 500 1000 1500 2000 2500 3000 4000' '100 500 1000 2000 3000'
done
record bounded_sweeps finished
