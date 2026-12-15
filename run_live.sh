#!/usr/bin/env bash
# Start vLLM + PARK controller + adapter + trace replay. Ctrl+C tears everything down.
# Edit the variables below; do not pass CLI flags.
set -euo pipefail
cd "$(dirname "$0")"

# ── editable config ──────────────────────────────────────────────────────────
MODE=${MODE:-smoke}                  # smoke | ssd | yarn

PYTHON=python3                      # park / adapter / replay
VLLM_ROOT=../vllm                   # local vLLM tree
VLLM_PYTHON=${VLLM_PYTHON:-}        # empty → $VLLM_ROOT/.venv/bin/python if present, else $PYTHON

MODEL=${MODEL:-Qwen/Qwen2.5-Coder-7B} # HF ID or local snapshot path
GPU_INDEX=${GPU_INDEX:-0}
GPU_MEM_UTIL=0.5
MAX_NUM_SEQS=2
DTYPE=float16
ENFORCE_EAGER=1                     # 1/0

VLLM_PORT=${VLLM_PORT:-8000}
CONTROLLER_PORT=${CONTROLLER_PORT:-8765}
ADAPTER_PORT=${ADAPTER_PORT:-8010}

CPU_BYTES=${CPU_BYTES:-$((16 * 1024 ** 3))} # OffloadingConnector + adapter CPU capacity
ADAPTER_GPU_BYTES=${ADAPTER_GPU_BYTES:-$((8 * 1024 ** 3))} # controller GPU KV budget
SSD_BYTES=$((50 * 1024 ** 3))       # adapter-reported SSD budget when ENABLE_SSD=1
SSD_ROOT=                           # empty → mktemp under ./results; else use this path

EVENTS=data/events/events_q0.5_best_shrink1.csv.zip
START=${START:-9463666.984}         # stock-trace window
HOURS=${HOURS:-0.1666666667}        # 10 trace minutes
SPEED=${SPEED:-1}
SESSIONS=                           # empty → all sessions in the window
SEED=0
CAP=${CAP:-}                        # empty → set by MODE
KEEP_LONG=${KEEP_LONG:-0}            # 1/0
DELAY_MS=0
CALIBRATION_ROOT=results
OUT=${OUT:-}                        # empty → results/live-YYYYmmdd-HHMMSS
PREFETCH_CHECK=${PREFETCH_CHECK:-0}  # 1 → isolated prefetch verification instead of trace replay
PREFETCH_PREFIX=${PREFETCH_PREFIX:-1024}
PREFETCH_PAIRS=${PREFETCH_PAIRS:-0}  # positive → matched on-demand vs prefetched pairs
LEAD_BENCH=${LEAD_BENCH:-0}            # 1 → short-lead and abandoned-signal trials
LEAD_ABANDON_ONLY=${LEAD_ABANDON_ONLY:-0}
LEAD_REPEATS=${LEAD_REPEATS:-2}
LEAD_FIRST_REPETITION=${LEAD_FIRST_REPETITION:-0}
LEAD_OFFSETS_MS=${LEAD_OFFSETS_MS:-0 500 1500 3000}
LEAD_ABANDON_MS=${LEAD_ABANDON_MS:-100 3000}
LEAD_SEED=${LEAD_SEED:-0}
LEAD_MIN_DISK_FREE_MIB=${LEAD_MIN_DISK_FREE_MIB:-}
PREFETCH_SOURCE=${PREFETCH_SOURCE:-}   # cpu or ssd, defaults to ssd in SSD mode
PREFETCH_LEAD_MS=${PREFETCH_LEAD_MS:-}
TRACE_STREAM=${TRACE_STREAM:-0}
TRACE_SIGNALS=${TRACE_SIGNALS:-1}
TRACE_TYPING=${TRACE_TYPING:-1}
TRACE_WITHDRAWALS=${TRACE_WITHDRAWALS:-}
TRACE_GPU_KV_BYTES=${TRACE_GPU_KV_BYTES:-}
ENGINE_HOOKS=${ENGINE_HOOKS:-0}     # opt-in scheduler-side GPU eviction
ENGINE_HOOK_CHECK=${ENGINE_HOOK_CHECK:-0}
if [[ "$ENGINE_HOOK_CHECK" == 1 ]]; then ENGINE_HOOKS=1; fi

ENABLE_SSD=${ENABLE_SSD:-}          # empty → set by MODE (0/1)
ENABLE_YARN=                        # empty → set by MODE (0/1)
MAX_MODEL_LEN=${MAX_MODEL_LEN:-}    # empty → set by MODE
# ── end config ───────────────────────────────────────────────────────────────

case "$MODE" in
  smoke) : "${ENABLE_SSD:=0}"; : "${ENABLE_YARN:=0}"; : "${CAP:=16384}"; : "${MAX_MODEL_LEN:=16384}" ;;
  ssd)   : "${ENABLE_SSD:=1}"; : "${ENABLE_YARN:=0}"; : "${CAP:=16384}"; : "${MAX_MODEL_LEN:=16384}" ;;
  yarn)  : "${ENABLE_SSD:=0}"; : "${ENABLE_YARN:=1}"; : "${CAP:=130816}"; : "${MAX_MODEL_LEN:=131072}" ;;
  *) echo "MODE must be smoke|ssd|yarn (got $MODE)" >&2; exit 2 ;;
esac
if [[ "$ENABLE_SSD" != 0 && "$ENABLE_SSD" != 1 ]]; then
  echo "ENABLE_SSD must be 0 or 1." >&2
  exit 2
fi

PROFILE=legacy
if [[ "$ENABLE_YARN" == 1 ]]; then PROFILE=yarn-128k; fi
if (( CAP < 2 || CAP > MAX_MODEL_LEN )); then echo "Invalid replay cap for the model context." >&2; exit 2; fi
if [[ "$PREFETCH_CHECK" == 1 || "$LEAD_BENCH" == 1 ]] || (( PREFETCH_PAIRS > 0 )); then
  if [[ -z "$PREFETCH_SOURCE" ]]; then
    if [[ "$ENABLE_SSD" == 1 ]]; then PREFETCH_SOURCE=ssd; else PREFETCH_SOURCE=cpu; fi
  fi
  case "$PREFETCH_SOURCE" in
    cpu) : "${PREFETCH_LEAD_MS:=1500}" ;;
    ssd) ENABLE_SSD=1; : "${PREFETCH_LEAD_MS:=5000}" ;;
    *) echo "PREFETCH_SOURCE must be cpu or ssd." >&2; exit 2 ;;
  esac
  if (( PREFETCH_PREFIX < 1 || PREFETCH_PREFIX + 2 > CAP )); then
    echo "The prefetch check needs a positive prefix and room for two more tokens." >&2; exit 2
  fi
  # Limit the engine's cache to roughly one request so the fill prompt evicts
  # the test prefix. Keep the normal PARK budget so this check exercises
  # restoration, with vLLM handling natural eviction of the fill prompt.
  CHECK_GPU_KV_BYTES=$(((MAX_MODEL_LEN + 128) * 56 * 1024))
fi
if (( PREFETCH_PAIRS < 0 )); then
  echo "PREFETCH_PAIRS must be nonnegative." >&2
  exit 2
fi
if [[ "$LEAD_BENCH" == 1 ]] || (( PREFETCH_PAIRS > 0 )); then
  if (( PREFETCH_PREFIX + 272 > CAP )); then
    echo "The timed foreground request needs room for a 256-token suffix and 16 output tokens." >&2
    exit 2
  fi
fi

[[ -n "$VLLM_PYTHON" ]] || {
  if [[ -x "$VLLM_ROOT/.venv/bin/python" ]]; then VLLM_PYTHON=$VLLM_ROOT/.venv/bin/python
  else VLLM_PYTHON=$PYTHON; fi
}
[[ -n "$OUT" ]] || OUT=results/live-$(date +%Y%m%d-%H%M%S)
RUN_ID=$(basename "$OUT")

need() { command -v "$1" >/dev/null || { echo "missing: $1" >&2; exit 1; }; }
need curl; need "$PYTHON"; need "$VLLM_PYTHON"
[[ -d park ]] || { echo "park/ missing (controller); merge policy onto main first" >&2; exit 1; }
[[ -d adapter ]] || { echo "adapter/ missing" >&2; exit 1; }
[[ -f benchmarks/run_replay.py ]] || { echo "benchmarks/run_replay.py missing" >&2; exit 1; }

"$PYTHON" - "$CONTROLLER_PORT" "$VLLM_PORT" "$ADAPTER_PORT" <<'PY'
from contextlib import ExitStack
import socket
import sys

with ExitStack() as stack:
    for port in map(int, sys.argv[1:]):
        listener = stack.enter_context(socket.socket())
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            listener.bind(('127.0.0.1', port))
        except OSError as exc:
            raise SystemExit(f'Cannot use benchmark port {port}: {exc}') from None
        listener.listen(1)
PY

SSD_CREATED=
PIDS=()
KV_SOCKET_DIR=
cleanup() {
  local pid
  trap - EXIT
  trap '' INT TERM PIPE
  echo "tearing down…" || true
  for pid in "${PIDS[@]:-}"; do
    kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
  done
  sleep 1
  for pid in "${PIDS[@]:-}"; do
    kill -KILL -- "-$pid" 2>/dev/null || kill -KILL "$pid" 2>/dev/null || true
  done
  if [[ -n "$KV_SOCKET_DIR" ]]; then
    rm -f "$KV_SOCKET_DIR/events.sock"
    if [[ -d "$KV_SOCKET_DIR/eviction" ]]; then rm -rf "$KV_SOCKET_DIR/eviction"; fi
    rmdir "$KV_SOCKET_DIR"
  fi
  if [[ -n "$SSD_CREATED" && -d "${SSD_ROOT:-}" ]]; then rm -rf "$SSD_ROOT"; fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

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
exec > >(trap '' INT TERM; exec tee -a "$OUT/run.log") 2>&1
if [[ "$ENABLE_SSD" == 1 ]] && command -v findmnt >/dev/null; then
  findmnt -T "$SSD_ROOT" -o SOURCE,FSTYPE,TARGET >"$OUT/ssd-filesystem.txt" || true
fi

start_bg() { # usage: start_bg log cmd…
  local log=$1; shift
  setsid "$@" >"$log" 2>&1 &
  local pid=$!
  PIDS+=("$pid")
  echo "started pid=$pid log=$log: $*"
}

wait_http() {
  local url=$1 name=$2 timeout=${3:-300} pid=$4 t=0
  until curl -sf --max-time 1 "$url" >/dev/null 2>&1; do
    kill -0 "$pid" 2>/dev/null || { echo "$name exited; see logs in $OUT" >&2; exit 1; }
    t=$((t + 1))
    if (( t >= timeout )); then echo "timeout waiting for $name ($url)" >&2; exit 1; fi
    sleep 1
  done
  kill -0 "$pid" 2>/dev/null || { echo "$name exited; see logs in $OUT" >&2; exit 1; }
  echo "$name ready"
}

# KV transfer / events JSON for new vLLM OffloadingConnector
# vLLM binds IPC endpoints. Keep the publisher inside a private directory.
KV_SOCKET_DIR=$(mktemp -d /tmp/park-kv-XXXXXX)
KV_ENDPOINT="ipc://$KV_SOCKET_DIR/events.sock"
if [[ "$ENGINE_HOOKS" == 1 ]]; then mkdir "$KV_SOCKET_DIR/eviction"; fi
EXTRA=$(printf '"cpu_bytes_to_use": %s, "self_describing_kv_events": true' "$CPU_BYTES")
if [[ "$ENABLE_SSD" == 1 ]]; then
  EXTRA=$(printf '%s, "spec_name": "TieringOffloadingSpec", "secondary_tiers": [{"type":"fs","root_dir":"%s","enable_kv_events":true,"locality":"LOCAL"}]' \
    "$EXTRA" "$SSD_ROOT")
fi
KV_TRANSFER=$(printf '{"kv_connector":"OffloadingConnector","kv_role":"kv_both","kv_connector_extra_config":{%s}}' "$EXTRA")
KV_EVENTS=$(printf '{"enable_kv_cache_events":true,"publisher":"zmq","endpoint":"%s","topic":"kv-events"}' "$KV_ENDPOINT")

VLLM_CMD=(env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU_INDEX"
  HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-0}" VLLM_NO_USAGE_STATS=1
  VLLM_DISABLE_REQUEST_ID_RANDOMIZATION=1
  "$VLLM_PYTHON" -m vllm.entrypoints.cli.main serve "$MODEL"
  --host 127.0.0.1 --port "$VLLM_PORT"
  --enable-scale-out
  --served-model-name "$MODEL"
  --enable-prefix-caching --enable-prompt-tokens-details
  --max-model-len "$MAX_MODEL_LEN" --max-num-seqs "$MAX_NUM_SEQS"
  --dtype "$DTYPE" --gpu-memory-utilization "$GPU_MEM_UTIL"
  --kv-transfer-config "$KV_TRANSFER"
  --kv-events-config "$KV_EVENTS")
[[ "$ENFORCE_EAGER" == 1 ]] && VLLM_CMD+=(--enforce-eager)
if [[ "$ENABLE_YARN" == 1 ]]; then
  VLLM_CMD+=(--hf-overrides '{"max_position_embeddings":131072,"use_sliding_window":false,"sliding_window":null,"rope_parameters":{"factor":4.0,"original_max_position_embeddings":32768,"rope_theta":1000000,"rope_type":"yarn"}}')
fi
GPU_KV_BYTES=${CHECK_GPU_KV_BYTES:-$TRACE_GPU_KV_BYTES}
if [[ -n "$GPU_KV_BYTES" ]]; then VLLM_CMD+=(--kv-cache-memory-bytes "$GPU_KV_BYTES"); fi
if [[ "$ENGINE_HOOKS" == 1 ]]; then
  VLLM_CMD=(env PARK_EVICTION_MAILBOX="$KV_SOCKET_DIR/eviction" PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
    "${VLLM_CMD[@]}" --scheduler-cls adapter.vllm_scheduler.ParkScheduler --no-async-scheduling --block-size 64)
fi

CONTROLLER_CMD=("$PYTHON" -m park.receiver --run-id "$RUN_ID" --port "$CONTROLLER_PORT"
  --calibration-root "$CALIBRATION_ROOT" --profile "$PROFILE" --max-prefix-tokens "$CAP")
if [[ "$ENGINE_HOOKS" == 1 ]]; then
  CONTROLLER_CMD+=(--adapter-mode vllm-scheduler)
else
  CONTROLLER_CMD+=(--adapter-mode vllm-http)
fi
if [[ "$TRACE_STREAM" == 1 || "$LEAD_BENCH" == 1 ]]; then CONTROLLER_CMD+=(--trace-actions); fi
start_bg "$OUT/controller.log" "${CONTROLLER_CMD[@]}"
wait_http "http://127.0.0.1:$CONTROLLER_PORT/status" controller 60 "${PIDS[-1]}"
curl -fsS --max-time 5 "http://127.0.0.1:$CONTROLLER_PORT/status" >"$OUT/controller-startup.json"
CALIBRATION_ID=$("$PYTHON" -c 'import sys,json; print(json.load(sys.stdin)["calibration_id"])' <"$OUT/controller-startup.json")
MODEL_REVISION=$("$PYTHON" -c 'import sys,json; print(json.load(sys.stdin)["model_revision"])' <"$OUT/controller-startup.json")
echo "calibration_id=$CALIBRATION_ID"
VLLM_CMD+=(--revision "$MODEL_REVISION")
start_bg "$OUT/vllm.log" "${VLLM_CMD[@]}"
wait_http "http://127.0.0.1:$VLLM_PORT/v1/models" vllm 600 "${PIDS[-1]}"

PROBE_SESSION=$("$PYTHON" -c 'import uuid; print(f"park-readiness-{uuid.uuid4().hex}")')
ADAPTER_CMD=("$VLLM_PYTHON" -m adapter
  --controller "http://127.0.0.1:$CONTROLLER_PORT"
  --vllm "http://127.0.0.1:$VLLM_PORT/v1/completions"
  --kv-events "$KV_ENDPOINT"
  --probe-session "$PROBE_SESSION"
  --listen "127.0.0.1:$ADAPTER_PORT"
  --gpu-bytes "$ADAPTER_GPU_BYTES" --cpu-bytes "$CPU_BYTES"
  --calibration-id "$CALIBRATION_ID" --model "$MODEL" --max-model-len "$MAX_MODEL_LEN"
  --stream-id "engine:$RUN_ID")
[[ "$ENABLE_SSD" == 1 ]] && ADAPTER_CMD+=(--ssd-bytes "$SSD_BYTES")
[[ "$ENGINE_HOOKS" == 1 ]] && ADAPTER_CMD+=(--eviction-mailbox "$KV_SOCKET_DIR/eviction")
start_bg "$OUT/adapter.log" "${ADAPTER_CMD[@]}"
ADAPTER_URL="http://127.0.0.1:$ADAPTER_PORT"
wait_http "$ADAPTER_URL/health" "adapter subscriber" 60 "${PIDS[-1]}"
PROBE=$("$PYTHON" -c '
import json, random, sys
model, session_id = sys.argv[1:]
rng = random.Random(session_id)
print(json.dumps({"model": model, "session_id": session_id,
                  "prompt": [rng.randrange(1000, 10000) for _ in range(128)],
                  "max_tokens": 1, "temperature": 0}))
' "$MODEL" "$PROBE_SESSION")
for _ in 1 2 3; do
  if curl -sf --max-time 1 "$ADAPTER_URL/ready" >/dev/null; then break; fi
  curl -fsS --max-time 60 -H 'Content-Type: application/json' -d "$PROBE" \
    "http://127.0.0.1:$VLLM_PORT/v1/completions" >"$OUT/kv-readiness-probe.json"
  sleep 1
done
wait_http "$ADAPTER_URL/ready" "adapter KV event probe" 5 "${PIDS[-1]}"

if [[ "$ENGINE_HOOK_CHECK" == 1 ]]; then
  "$VLLM_PYTHON" benchmarks/verify_engine_hooks.py \
    --controller "http://127.0.0.1:$CONTROLLER_PORT" --adapter "$ADAPTER_URL" \
    --model "$MODEL" --out "$OUT/engine-hook-verification.json"
  exit
fi

if [[ "$LEAD_BENCH" == 1 ]]; then
  read -r -a lead_offsets <<< "$LEAD_OFFSETS_MS"
  read -r -a abandon_offsets <<< "$LEAD_ABANDON_MS"
  LEAD_CMD=("$VLLM_PYTHON" benchmarks/bench_prefetch_lead.py
    --controller "http://127.0.0.1:$CONTROLLER_PORT" --adapter "$ADAPTER_URL" \
    --vllm "http://127.0.0.1:$VLLM_PORT" --model "$MODEL" --source "$PREFETCH_SOURCE" \
    --prefix-tokens "$PREFETCH_PREFIX" --fill-tokens "$((CAP - 1))" --out "$OUT/lead-benchmark" \
    --repeats "$LEAD_REPEATS" --first-repetition "$LEAD_FIRST_REPETITION" --seed "$LEAD_SEED"
    --leads-ms "${lead_offsets[@]}" --abandon-ms "${abandon_offsets[@]}")
  if [[ "$PREFETCH_SOURCE" == ssd && -n "$LEAD_MIN_DISK_FREE_MIB" ]]; then
    LEAD_CMD+=(--disk-dir "$SSD_ROOT" --min-disk-free-mib "$LEAD_MIN_DISK_FREE_MIB")
  fi
  [[ "$LEAD_ABANDON_ONLY" == 1 ]] && LEAD_CMD+=(--abandon-only)
  "${LEAD_CMD[@]}"
  exit
fi

if (( PREFETCH_PAIRS > 0 )); then
  "$VLLM_PYTHON" benchmarks/bench_live_prefetch.py \
    --controller "http://127.0.0.1:$CONTROLLER_PORT" --adapter "$ADAPTER_URL" \
    --vllm "http://127.0.0.1:$VLLM_PORT" --model "$MODEL" --pairs "$PREFETCH_PAIRS" \
    --source "$PREFETCH_SOURCE" --lead-ms "$PREFETCH_LEAD_MS" \
    --prefix-tokens "$PREFETCH_PREFIX" --fill-tokens "$((CAP - 1))" --out "$OUT/benchmark"
  exit
fi

if [[ "$PREFETCH_CHECK" == 1 ]]; then
  "$VLLM_PYTHON" benchmarks/verify_live_prefetch.py \
    --controller "http://127.0.0.1:$CONTROLLER_PORT" --adapter "$ADAPTER_URL" \
    --vllm "http://127.0.0.1:$VLLM_PORT" --model "$MODEL" --source "$PREFETCH_SOURCE" \
    --prefix-tokens "$PREFETCH_PREFIX" --fill-tokens "$((CAP - 1))" --out "$OUT/prefetch-verification.json"
  exit
fi

REPLAY=("$VLLM_PYTHON" benchmarks/run_replay.py
  --events "$EVENTS"
  --signals-url "http://127.0.0.1:$CONTROLLER_PORT/events"
  --vllm-url "http://127.0.0.1:$ADAPTER_PORT/v1/completions"
  --model "$MODEL" --start "$START" --hours "$HOURS" --speed "$SPEED"
  --cap "$CAP" --seed "$SEED" --delay-ms "$DELAY_MS" --out "$OUT/replay")
[[ -n "$SESSIONS" ]] && REPLAY+=(--sessions "$SESSIONS")
[[ "$KEEP_LONG" == 1 ]] && REPLAY+=(--keep-long)
[[ "$TRACE_SIGNALS" == 0 ]] && REPLAY+=(--no-signals)
[[ "$TRACE_TYPING" == 0 ]] && REPLAY+=(--no-typing)
[[ -n "$TRACE_WITHDRAWALS" ]] && REPLAY+=(--synthetic-withdrawals "$TRACE_WITHDRAWALS")
if [[ "$TRACE_STREAM" == 1 ]]; then
  REPLAY+=(--stream --status-url "http://127.0.0.1:$CONTROLLER_PORT/status"
    --metrics-url "http://127.0.0.1:$VLLM_PORT/metrics")
fi

printf 'config MODE=%s SSD=%s YARN=%s CAP=%s MAX_MODEL_LEN=%s OUT=%s SSD_ROOT=%s\n' \
  "$MODE" "$ENABLE_SSD" "$ENABLE_YARN" "$CAP" "$MAX_MODEL_LEN" "$OUT" "${SSD_ROOT:-}"
"${REPLAY[@]}"
curl -fsS --max-time 2 "$ADAPTER_URL/ready" >/dev/null
echo "replay finished → $OUT/replay"
