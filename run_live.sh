#!/usr/bin/env bash
# Start vLLM + PARK controller + adapter + trace replay. Ctrl+C tears everything down.
# Edit the variables below; do not pass CLI flags.
set -euo pipefail
cd "$(dirname "$0")"

# ── editable config ──────────────────────────────────────────────────────────
MODE=smoke                          # smoke | ssd | yarn  (presets below; overrides win)

PYTHON=python3                      # park / adapter / replay
VLLM_ROOT=../vllm                   # local vLLM tree
VLLM_PYTHON=                        # empty → $VLLM_ROOT/.venv/bin/python if present, else $PYTHON

MODEL=Qwen/Qwen2.5-Coder-7B         # HF id or local snapshot path
GPU_INDEX=0
GPU_MEM_UTIL=0.5
MAX_NUM_SEQS=2
DTYPE=float16
ENFORCE_EAGER=1                     # 1/0

VLLM_PORT=8000
CONTROLLER_PORT=8765
ADAPTER_PORT=8010
KV_EVENTS_PORT=5557

CPU_BYTES=$((16 * 1024 ** 3))       # OffloadingConnector + adapter CPU capacity
ADAPTER_GPU_BYTES=$((8 * 1024 ** 3)) # adapter-reported GPU KV budget (edit to match machine)
SSD_BYTES=$((50 * 1024 ** 3))       # adapter-reported SSD budget when ENABLE_SSD=1
SSD_ROOT=                           # empty → mktemp under ./results; else use this path

EVENTS=data/events/events_q0.5_best_shrink1.csv.zip
START=9463666.984                   # stock-trace window; pick others via busy_windows.py
HOURS=0.1666666667                  # 10 trace minutes
SPEED=1
SESSIONS=                           # empty → all sessions in the window
SEED=0
CAP=                                # empty → set by MODE
KEEP_LONG=0                         # 1/0
DELAY_MS=0
CALIBRATION_ROOT=results
OUT=                                # empty → results/live-YYYYmmdd-HHMMSS

ENABLE_SSD=                         # empty → set by MODE (0/1)
ENABLE_YARN=                        # empty → set by MODE (0/1)
MAX_MODEL_LEN=                      # empty → set by MODE
# ── end config ───────────────────────────────────────────────────────────────

case "$MODE" in
  smoke) : "${ENABLE_SSD:=0}"; : "${ENABLE_YARN:=0}"; : "${CAP:=16384}"; : "${MAX_MODEL_LEN:=16384}" ;;
  ssd)   : "${ENABLE_SSD:=1}"; : "${ENABLE_YARN:=0}"; : "${CAP:=16384}"; : "${MAX_MODEL_LEN:=16384}" ;;
  yarn)  : "${ENABLE_SSD:=0}"; : "${ENABLE_YARN:=1}"; : "${CAP:=130816}"; : "${MAX_MODEL_LEN:=130816}" ;;
  *) echo "MODE must be smoke|ssd|yarn (got $MODE)" >&2; exit 2 ;;
esac

[[ -n "$VLLM_PYTHON" ]] || {
  if [[ -x "$VLLM_ROOT/.venv/bin/python" ]]; then VLLM_PYTHON=$VLLM_ROOT/.venv/bin/python
  else VLLM_PYTHON=$PYTHON; fi
}
[[ -n "$OUT" ]] || OUT=results/live-$(date +%Y%m%d-%H%M%S)
RUN_ID=$(basename "$OUT")

need() { command -v "$1" >/dev/null || { echo "missing: $1" >&2; exit 1; }; }
need curl; need "$PYTHON"
[[ -d park ]] || { echo "park/ missing (controller); merge policy onto main first" >&2; exit 1; }
[[ -d adapter ]] || { echo "adapter/ missing" >&2; exit 1; }
[[ -f benchmarks/run_replay.py ]] || { echo "benchmarks/run_replay.py missing" >&2; exit 1; }

SSD_CREATED=
if [[ "$ENABLE_SSD" == 1 ]]; then
  if [[ -z "$SSD_ROOT" ]]; then
    mkdir -p results
    SSD_ROOT=$(mktemp -d "$PWD/results/park-ssd-XXXXXX")
    SSD_CREATED=1
  else
    mkdir -p "$SSD_ROOT"
  fi
fi

mkdir -p "$OUT"
exec > >(tee -a "$OUT/run.log") 2>&1

PIDS=()
cleanup() {
  local pid
  trap - EXIT INT TERM
  echo "tearing down…"
  for pid in "${PIDS[@]:-}"; do
    kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
  done
  sleep 1
  for pid in "${PIDS[@]:-}"; do
    kill -KILL -- "-$pid" 2>/dev/null || kill -KILL "$pid" 2>/dev/null || true
  done
  [[ -n "$SSD_CREATED" && -d "${SSD_ROOT:-}" ]] && rm -rf "$SSD_ROOT"
}
trap cleanup EXIT INT TERM

start_bg() { # usage: start_bg log cmd…
  local log=$1; shift
  setsid "$@" >"$log" 2>&1 &
  local pid=$!
  PIDS+=("$pid")
  echo "started pid=$pid log=$log: $*"
}

wait_http() {
  local url=$1 name=$2 timeout=${3:-300} t=0
  until curl -sf "$url" >/dev/null 2>&1; do
    t=$((t + 1))
    if (( t >= timeout )); then echo "timeout waiting for $name ($url)" >&2; exit 1; fi
    sleep 1
  done
  echo "$name ready"
}

# KV transfer / events JSON for new vLLM OffloadingConnector
EXTRA=$(printf '"cpu_bytes_to_use": %s, "self_describing_kv_events": true' "$CPU_BYTES")
if [[ "$ENABLE_SSD" == 1 ]]; then
  EXTRA=$(printf '%s, "spec_name": "TieringOffloadingSpec", "secondary_tiers": [{"type":"fs","root_dir":"%s","enable_kv_events":true,"locality":"LOCAL"}]' \
    "$EXTRA" "$SSD_ROOT")
fi
KV_TRANSFER=$(printf '{"kv_connector":"OffloadingConnector","kv_role":"kv_both","kv_connector_extra_config":{%s}}' "$EXTRA")
KV_EVENTS=$(printf '{"enable_kv_cache_events":true,"publisher":"zmq","endpoint":"tcp://*:%s","topic":"kv-events"}' "$KV_EVENTS_PORT")

VLLM_CMD=(env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU_INDEX"
  HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-0}" VLLM_NO_USAGE_STATS=1
  VLLM_DISABLE_REQUEST_ID_RANDOMIZATION=1
  "$VLLM_PYTHON" -m vllm.entrypoints.cli.main serve "$MODEL"
  --host 127.0.0.1 --port "$VLLM_PORT"
  --served-model-name "$MODEL"
  --enable-prefix-caching --enable-prompt-tokens-details
  --max-model-len "$MAX_MODEL_LEN" --max-num-seqs "$MAX_NUM_SEQS"
  --dtype "$DTYPE" --gpu-memory-utilization "$GPU_MEM_UTIL"
  --kv-transfer-config "$KV_TRANSFER"
  --kv-events-config "$KV_EVENTS")
[[ "$ENFORCE_EAGER" == 1 ]] && VLLM_CMD+=(--enforce-eager)
if [[ "$ENABLE_YARN" == 1 ]]; then
  VLLM_CMD+=(--hf-overrides '{"rope_parameters":{"factor":4.0,"original_max_position_embeddings":32768,"rope_theta":1000000,"rope_type":"yarn"}}')
fi

start_bg "$OUT/vllm.log" "${VLLM_CMD[@]}"
wait_http "http://127.0.0.1:$VLLM_PORT/v1/models" vllm 600

start_bg "$OUT/controller.log" \
  "$PYTHON" -m park.receiver --run-id "$RUN_ID" --port "$CONTROLLER_PORT" --calibration-root "$CALIBRATION_ROOT"
wait_http "http://127.0.0.1:$CONTROLLER_PORT/status" controller 60
CALIBRATION_ID=$(curl -sf "http://127.0.0.1:$CONTROLLER_PORT/status" | "$PYTHON" -c 'import sys,json; print(json.load(sys.stdin)["calibration_id"])')
echo "calibration_id=$CALIBRATION_ID"

ADAPTER_CMD=("$PYTHON" -m adapter
  --controller "http://127.0.0.1:$CONTROLLER_PORT"
  --vllm "http://127.0.0.1:$VLLM_PORT/v1/completions"
  --kv-events "tcp://127.0.0.1:$KV_EVENTS_PORT"
  --listen "127.0.0.1:$ADAPTER_PORT"
  --gpu-bytes "$ADAPTER_GPU_BYTES" --cpu-bytes "$CPU_BYTES"
  --calibration-id "$CALIBRATION_ID" --model "$MODEL" --stream-id "engine:$RUN_ID")
[[ "$ENABLE_SSD" == 1 ]] && ADAPTER_CMD+=(--ssd-bytes "$SSD_BYTES")
start_bg "$OUT/adapter.log" "${ADAPTER_CMD[@]}"
# Adapter only accepts POST /v1/completions; readiness is the startup JSON line.
for _ in $(seq 1 120); do
  if grep -q '"adapter": "park-vllm"' "$OUT/adapter.log" 2>/dev/null; then
    echo "adapter ready"
    break
  fi
  # Bail early if the process died.
  kill -0 "${PIDS[${#PIDS[@]}-1]}" 2>/dev/null || { echo "adapter exited; see $OUT/adapter.log" >&2; exit 1; }
  sleep 0.5
done
grep -q '"adapter": "park-vllm"' "$OUT/adapter.log" || { echo "adapter failed to start; see $OUT/adapter.log" >&2; exit 1; }

REPLAY=("$PYTHON" benchmarks/run_replay.py
  --events "$EVENTS"
  --signals-url "http://127.0.0.1:$CONTROLLER_PORT/events"
  --vllm-url "http://127.0.0.1:$ADAPTER_PORT/v1/completions"
  --model "$MODEL" --start "$START" --hours "$HOURS" --speed "$SPEED"
  --cap "$CAP" --seed "$SEED" --delay-ms "$DELAY_MS" --out "$OUT/replay")
[[ -n "$SESSIONS" ]] && REPLAY+=(--sessions "$SESSIONS")
[[ "$KEEP_LONG" == 1 ]] && REPLAY+=(--keep-long)

printf 'config MODE=%s SSD=%s YARN=%s CAP=%s MAX_MODEL_LEN=%s OUT=%s SSD_ROOT=%s\n' \
  "$MODE" "$ENABLE_SSD" "$ENABLE_YARN" "$CAP" "$MAX_MODEL_LEN" "$OUT" "${SSD_ROOT:-}"
"${REPLAY[@]}"
echo "replay finished → $OUT/replay"
