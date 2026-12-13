# PARK controller contract, version 1

This branch implements a CPU-only policy/controller prototype. It does not move
KV tensors or implement vLLM block management. All modules under [park/](../park/)
use the standard library. Aima owns the emitter/request generator; Arsh owns the
engine adapter. The controller owns causal signal state, policy preferences,
destination reservations, and action/result bookkeeping.

## Implementation and status

| Component | Location | State |
|---|---|---|
| Shared hand-set heuristic | [policy.py](../park/policy.py) | Used by controller and existing logical replay |
| Typed event/cache/action contracts | [types.py](../park/types.py) | Immutable dataclasses with input validation |
| Asynchronous controller | [controller.py](../park/controller.py) | Implemented and CPU-tested |
| Emitter-envelope translation | [emitter_adapter.py](../park/emitter_adapter.py) | Supports Aima's current envelope |
| Loopback receiver and adapter endpoints | [receiver.py](../park/receiver.py) | Implemented; HTTP smoke-tested |
| Manual clock and fake backend | [fake_backend.py](../park/fake_backend.py) | Contract tests only; no inference |
| Real engine execution | Arsh's adapter | Still required |

The existing replay shares the heuristic equations, not this asynchronous
controller's entire state machine. Its legacy simulated transfer semantics remain
unchanged. A before/after comparison on the bounded dataset matched metrics,
per-request records, action logs, and the selected TTL for all four policies.
The fake backend may retain CPU/SSD backing replicas after prefetch, whereas the
legacy replay collapses residency to one tier after completion. These are distinct
execution models and must not be presented as identical serving simulations.

## Quick checks

From the repository root:

```bash
python3 -m unittest discover -s benchmarks -p 'test_controller*.py'
python3 -m unittest discover -s benchmarks -p 'test_emitter_adapter.py'
python3 -m park.demo
```

The demo shows `away → demote` and `typing → prefetch` with separate acceptance
and completion. It uses illustrative costs and fake byte movement.

Start the receiver with saved legacy calibration:

```bash
python3 -m park.receiver --run-id park-smoke-01 --calibration-root results
```

This binds `127.0.0.1:8765`, compatible with the emitter's default `/events` URL.
It reports its calibration identity and 16K calibrated limit at startup. It
creates no cache by itself: signals before engine feedback update signal state
but produce no invented cache actions. Stop with Ctrl+C. It is a loopback-only
development service, not an authenticated deployment endpoint.

## Policy preserved from replay

The shared [HeuristicConfig](../park/policy.py) exposes the existing assumptions:

| State | Initial reuse probability |
|---|---:|
| typing | 0.90 |
| away | 0.03 |
| awaiting | 0.28 |
| agent_tool | 0.70 |
| idle/default | 0.13 |

Probability decays as `p * exp(-age_seconds / 180)`. With restoration cost `R` in
milliseconds, prefix footprint `M` in MiB, holding price `H=0.0005` ms/(MiB-s),
and horizon `T=30` seconds:

```text
prefetch if p * R > 0.18 * R + H * M * T
demote if away, or p * CPU_restore < H * M * T
```

GPU-pressure victims use lowest decayed probability, then oldest use and session
ID. Waiting background prefetches use highest decayed probability, with session
ID breaking ties. An issued prefetch keeps its GPU reservation against other
background intents. A waiting prefetch can displace a resident prefix only at a
strictly higher probability. Foreground pressure can still cancel a prefetch.
CPU/SSD pressure uses oldest use. The first idle check is after eight seconds;
retained entries are reconsidered after the horizon. Both activity and lifecycle
are retained separately, while the heuristic uses the latest observed signal to
preserve the original model. A learned joint estimator is not implemented.

The new controller additionally protects active requests, waits for real action
feedback, and reclaims capacity one victim at a time. It can therefore produce
different timing/actions from the legacy instantaneous replay even with the same
decision equations. Numeric correctness and engine capacity remain adapter duties.

## Aima: signals and clocks

The adapter was checked against emitter source from upstream main commit
`debd230dd78d6e8941858e1f4cb0d02d480d03e7`, now merged into `policy`.
The existing envelope is accepted:

```json
{
  "seq": 42,
  "session_id": "session-a",
  "kind": "typing",
  "category": "activity",
  "trace_time": 21359400.0,
  "sent_at": 1800000000.0
}
```

Supported kinds are typing/away (activity), and awaiting/agent_tool/closed
(lifecycle). Wrong categories, extra truth/token fields, negative sequences,
and invalid timestamps are rejected. `sent_at` is optional. `seq` is monotonic
within a run; the controller tracks it per session/context/producer stream.
Use a fresh `run_id` for a new emitter run. This is not a global packet-loss
detector; the existing emitter/mock-receiver logs cover transport diagnostics.

**Clock rule:** the current bridge stamps events at controller receipt using its
monotonic clock. Aima already schedules delivery on the shared replay clock, so
configured delays affect when signals become available. Raw trace timestamps and
sender wall-clock timestamps are not passed off as engine-monotonic timestamps.
The default heuristic's decay starts at receipt. Source-age-aware decay would
need an explicit shared clock mapping; it is not inferred from unsynchronized
`sent_at` values. Delayed/duplicate signals with older sequence numbers are dropped.

The existing envelope has no context version. Compatibility mode assigns
**version zero**, not whichever version happens to be newest on arrival. After
an explicit reset, version-zero messages are stale. Multi-context integration
must agree on version-tagged events or inject `EmitterAdapter(context_at=...)`
with a causal `(session_id, trace_time) → version` mapping. Never relabel a late
pre-reset signal as belonging to a newer context. Appending history changes the
cache key; an explicit context reset increments the context version.

The generator's request body currently supplies the session as `user`; its
internal round/reset data is not an engine lifecycle feed. Arsh must associate
actual engine request IDs and cache identities with sessions. Source-provider
cache counters must not determine actual hits or controller residency.

## Arsh: event and snapshot feedback

The Python API is `Controller.observe(snapshot)`, `handle(event)`, `tick()`,
`pressure(tier, required_free_bytes, exclude_sessions=..., snapshot=...)`, and
`complete(result, snapshot)`. Each returns newly proposed `Action` objects.
Call these on one serialized control loop. The HTTP receiver does this on one
server thread and polls timers while idle. In-process hosts must schedule ticks;
`next_deadline()` returns the next timer that needs attention.

Engine lifecycle events use [SessionEvent](../park/types.py):

```json
{
  "session_id": "session-a",
  "context_version": 0,
  "stream_id": "engine:run-1",
  "sequence": 7,
  "timestamp": 1234.5,
  "kind": "request_started",
  "request_id": "actual-engine-request-id"
}
```

`request_started` and `request_finished` require matching request IDs. Overlapping
requests are tracked independently. Old-context finishes release old-request
protection without overwriting newer context state. A `reset` must carry a higher
context version. Engine references remain protected through a reset, and live
requests remain protected after a `closed` hint. A later real request or typing
hint can reopen the session. The controller drops a close hint that predates the
latest typing hint or lifecycle event in the same context. Event timestamps must
be finite seconds in the controller clock domain, no later than receipt. Do not
send token truth or future request times. The first snapshot starts idle decay.
Signal ordering starts with the first accepted event in the context, including
a reset when one creates that context.

An [EngineSnapshot](../park/types.py) is an atomic authoritative report containing:

- Increasing `revision`; identical revisions must have identical contents.
- `calibration_id`, matching the controller's configured engine/model/context
  cost identity. The receiver reports its identity at `/status`.
- Physical free bytes for GPU, CPU, SSD, including other workloads' usage.
- Total usable tier capacities, excluding weights/workspaces where applicable.
  These optional fields should be supplied by real adapters; without totals,
  the controller cannot identify a prefix larger than the entire pool early.
- Cache entries and engine-accounted reservation IDs.

Each cache entry contains session ID, context version, immutable opaque
`cache_key`, valid token extent, per-replica byte footprint, resident tiers,
`evictable`, and last-used time. One whole prefix per session/context is supported.
Different contexts can coexist during cleanup. A changed prefix/extent/layout
requires a different key. Report only complete valid replicas, not partial copies.
The same byte layout is assumed across tiers; compressed/partial-prefix storage
is outside this prototype.

The adapter computes real block/prefix identity, sharing, and reference safety.
`evictable=False` protects entries even without a controller request event. An
action releases this session/context's claim, not every shared physical block.
The engine reports actual freed bytes; the controller does not assume releasing
one shared claim freed its whole logical footprint.

## Action and acknowledgement rules

Actions contain a unique `action_id`, kind, session/context/key, source/target,
tokens/bytes, reason, issue time, and optional lease or cancellation target.
Default action namespaces are unique per controller incarnation. If supplying
`controller_id` explicitly, change it across restarts so late results cannot
collide with newly issued actions.

| Kind | Adapter responsibility |
|---|---|
| retain | Treat as a bounded retention preference until `lease_until`; it does not override active references or capacity safety |
| demote | Reserve destination, copy safely, then release the specified source claim |
| prefetch | Restore the exact prefix to GPU; backing CPU/SSD copies may remain |
| release | Release only `source` tier if specified, otherwise all claims for the identified session/context/key |
| cancel | Stop or reconcile `cancels_action_id`; do not refund still-active transfer reservations |

The adapter must revalidate identity, references, and capacity when accepting and
finishing actions. `accepted` means queued/started, not completed. Controller
residency changes only from authoritative snapshots, never from a proposed action.
The destination is charged immediately as a controller reservation. If the engine
already allocated it, include its ID in `reserved_action_ids` so it is not counted
twice. Source bytes remain occupied until a completed copy safely releases them.

Terminal results (completed/rejected/cancelled) require a current snapshot.
A completed transfer must expose its correct destination. Completed demotion
must no longer expose its source claim. A finished/cancelled action must not
retain an engine reservation ID. If cancellation loses a race to completion,
report the actual state; old-context data is cleaned up rather than becoming a
new-context cache hit. Stale snapshot/results are ignored; resubmit reconciled
feedback with a current snapshot. Rejected proposals are not retried on every
timer tick without new causal input or a changed snapshot.

`pressure` is a foreground-capacity hold: it remains active until explicitly
cleared with `required_free_bytes=0`. Demotion to CPU or SSD can allocate a new
replica only from free capacity above the destination tier's hold and pending
reservations. An existing destination replica can be reused with zero additional
space. Background GPU prefetch is suppressed while a GPU demand hold exists.
Reserve/admit the demand request and clear its hold on
the adapter's serialized control loop: after admission, call
`pressure('gpu', 0, snapshot=current_engine_snapshot)` to install the new usage
and clear the hold atomically before background prefetch can run. Reclamation
tries eligible victims in priority order and skips proposals blocked by a prior
rejection. Each reclamation pass stops at the first action it can issue. The
controller uses authoritative feedback to determine how much capacity was freed.
A shared-reference release may free no capacity.

A timeout requests cancellation; it never assumes a transfer stopped or frees
memory without acknowledgement. The adapter must recover/reconcile stuck work.
Durable controller recovery and production service supervision remain future work.

## HTTP endpoints

| Endpoint | Body / response |
|---|---|
| POST /events | Existing Aima signal envelope |
| POST /engine/events | Request lifecycle or reset SessionEvent |
| POST /engine/snapshot | EngineSnapshot, with caches as JSON objects and tiers/IDs as lists |
| GET /actions | Unaccepted proposals, delivered at least once; adapter deduplicates IDs |
| POST /engine/results | ActionResult fields plus `snapshot` (required for terminal results) |
| POST /engine/pressure | `tier`, `required_free_bytes`, optional `exclude_sessions` and admission `snapshot` |
| GET /status | Calibration ID/range, snapshot revision, pending count, counters |

POST responses include newly proposed actions. Returning an action in a response
does not acknowledge it; proposals remain pollable until accepted. All JSON bodies
are limited to 1 MiB. A five-second socket inactivity timeout applies from
connection setup, including request-line, header, and body reads. The prototype
uses no tensor serialization over HTTP.

## Calibration and remaining integration work

The core accepts an immutable cost provider with `get('cpu'|'disk', tokens)` in
milliseconds and rejects nonfinite/negative costs or provider range errors before
installing a snapshot. It uses actual reported byte footprint for holding cost.
Set an explicit calibration identity in real integration; `unconfigured` is only
for tests/examples, not a validated model/context identity.

The runnable receiver currently reuses the legacy metadata-checked native 1K–16K
loader, including its explicit interpolation-to-zero below 1K. Logical replay
and stress tests can select extended Native or YaRN profiles. Keep initial
emitter/generator smoke runs within that limit (same `--cap 16384` on both), or
inject an appropriately validated profile before using larger engine caches.
Signal-only runs provide no inference or serving-performance evidence.

Next agree on context-version propagation, connect Arsh's real snapshots/results,
and test a small GPU↔CPU run before SSD or long-context concurrency. The merged
dataset includes round indices for the request generator.
