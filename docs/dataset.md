# Dataset schema and integration notes

Aima's collection pipeline is documented in the
[benchmark and dataset guide](benchmarking.md#dataset-pipeline-setup). The
[dataset walkthrough](../notebooks/view_dataset.ipynb) explains pause and signal
generation. This document describes the updated export merged into `naufal`.

## Source and provenance

The update is from `origin/aima` commit
`df0579fd5d5a103a6983499591c27da87f29ea54`, including commits `02f96b6`,
`332aa11`, and `df0579f`. It changes the
[exporter](../scripts/export_events.py),
[full archive](../data/events/events_q0.5_best_shrink1.csv.zip), and
[200-session sample](../data/events/events_q0.5_best_shrink1_n200.csv).
The [provenance record](../data/events/provenance.json) contains current file
hashes and preserves the initial import record in its history. Raw prompts and
token IDs are unavailable. Source token counts are not Qwen tokenizer identities.

## Event fields

| Field | Meaning in the current exporter |
|---|---|
| `time` | Seconds from trace start, rounded to milliseconds |
| `kind` | request, agent_tool, awaiting, typing, away, or closed |
| `sid` | Source session identifier |
| `round_index` | Source round number within the session (request rows only) |
| `append_tokens` | Nonnegative increase in post-round input+output count; includes output growth |
| `input_tokens` | Source `input_tokens_total` for the round |
| `output_tokens` | Source output-token count |
| `cache_tokens` | `input_tokens + output_tokens`, a logical post-round size |
| `prefill_tokens` | Derived growth-based input estimate; see formula below |
| `provider_cached_tokens` | Source `rounds.prefix_tokens`, renamed in the export |
| `shrinks_to` | Input-token count when post-round size decreases; otherwise blank |
| `signal_truth` | Offline signal label; never a policy input |

Request-only numeric fields are blank on signal/tool events. Presence hints are
model-derived scenarios, not recorded editor telemetry. `agent_tool` and awaiting
states derive from source lifecycle/timing events.

## What the new token fields mean

The exporter sorts source rounds by `(session_id, round_index)` before computing
these quantities. Let `I` be current input tokens, `O` output tokens, `P` the
previous round's post-round cache size (zero at session start), and `C` the source
provider-cached counter. A missing source `C` is treated as zero only in the
derived-prefill calculation; the exported provider field itself remains missing.

```text
post_round = I + O
growth = post_round - P
append_tokens = max(growth, 0)

if growth < 0:
    prefill_tokens = max(I - C, 0)
else:
    prefill_tokens = max(I - P, 0)
```

Thus `prefill_tokens` is not universally provider-uncached input, nor only tokens
typed by a user. It can include initial context or tool results. It and
`provider_cached_tokens` are generally not complementary: their sum differs from
input tokens on 648,871 of 665,453 requests. That is descriptive, not an invariant
violation under this exporter formula. The new fields should not be interpreted
as a conservation equation without changing and validating their definitions.

The source provider counter describes the recorded source run. It does not
establish exact shared token identity, the longest possible common prefix, or
whether PARK's cache will hit. The current
[logical replay](../benchmarks/replay_events.py) continues using its explicit
size-based reuse scenario and ignores these two new fields.

TraceLab v0.0.2 sets Claude's `prefix_tokens` from `cache_read_input_tokens`.
Its newly appended bucket includes ordinary uncached input and cache writes.
For Codex, `prefix_tokens` comes from `cached_input_tokens`. The remainder of
the input goes into the append bucket and the source exposes no separate
cache-write count. [TraceLab v0.0.2 accounting](https://github.com/uw-syfi/TraceLab/blob/v0.0.2/docs/prompt_cache_accounting.md)

Reading the current export in `(sid, round_index)` order gives these counts.
“First round” means the first exported request for each session.

| Provider | Requests | Sessions | First rounds with a positive counter | Shrinks with a positive counter | Later counters above previous post-round size |
|---|---:|---:|---:|---:|---:|
| Claude | 305,445 | 5,319 | 3,120 | 1,668 | 1,174 |
| Codex | 360,008 | 2,739 | 2,670 | 12,049 | 12,613 |

Every request has a counter between zero and its input length. The counts above
show why the counter cannot identify the precise previous-round token sequence
or tell us which blocks survived a compacted history. The request generator
uses the counter as a synthetic cut point on shrink rows and uses the serving
engine's usage for measured cache hits. [Request generator](../benchmarks/generate_requests.py)

## Merge audit

See the [full audit](../results/dataset-audit-aima-02/report-v2.json).

- 8,058 sessions, 1,386,496 events, and 665,453 requests.
- Both added fields populated on every request, nonnegative integers, and no
  values exceeding the corresponding input-token count.
- No timestamp regressions or input+output/post-round-count mismatches.
- 74 existing chronological growth discrepancies; checking the prefill formula
  in timestamp order likewise finds 74 discrepancies. The exporter calculates
  in round order, then sorts events by time. This audit used the export before
  `round_index` was added. The current archive includes it.
- Original exported columns and row order in the full archive were compared
  against the pre-merge archive. Earlier audits and replay outputs retain their
  original source hashes; they must not be relabelled as runs on the new archive.

The [audit script](../benchmarks/audit_events.py) supports old exports and checks
the optional new-column pair when present. Missing/noninteger/negative values
or values above input bounds are invalid for request rows. Sum differences and
chronological-formula differences are reported separately from hard validation.

## Remaining work

1. ~~Export `round_index` and reconcile chronological/round-order discrepancies.~~
   Done. Sorting requests by `(sid, round_index)` gives consistent growth. 35 Claude
   tool-result rounds (28 sessions) have a request time earlier than the previous
   round (median 115 s), likely from parallel tool or sub-agent execution; token
   fields are computed in round order, so they are correct, only out of time order.
2. Carry explicit context resets and versioned cache identities through the live
   engine adapter. Use engine-reported cache hits and transfer completions for
   PARK's runtime decisions.

## Activity data for the prefetch confidence model

The current export contains **53,453 typing hints**, all labelled `correct` by
the generator. It estimates a typing start from a pause that ends in a submitted
message. The typing-hint stress test supplies synthetic draft interruptions and
false starts. Estimating their real rates requires observing draft episodes as
they happen. [Signal-generation logic](../scripts/make_signals.py) ·
[Current export audit](../results/dataset-audit-current-01/report.json)

For a collection pilot, record timestamped `start`, `pause`, `resume`,
`discard`, and `submit` events linked by a pseudonymous session, context version,
and draft ID. Match submission to the resulting request ID when available.
Clock or observation-window metadata lets a draft with unknown outcome be
counted as censored rather than inferred to be abandoned. These fields support
estimating submission probability as a function of time since activity, and
checking calibration on held-out sessions without collecting draft text or
individual keystrokes.
