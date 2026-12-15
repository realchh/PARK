# Live replay with typing withdrawals

The December 15, 2026 runs used one RTX A6000 with vLLM 0.35.0 and the same pinned Qwen2.5-Coder-7B YaRN configuration as the [overnight study](../overnight-2026-12-15/report.md). Each arm started a fresh engine with a 960 MiB GPU KV pool, a 1 GiB CPU tier, and an SSD tier on the local NVMe filesystem. All prompts used a 16K token cap. The HTTP adapter used the native vLLM scheduler and its normal 8 GiB controller budget, so the 960 MiB engine pool set the physical contention.

Both windows ran at 1×. The quiet window had four requests from two sessions. The busy window had 27 requests from six sessions with overlapping requests. The control omitted typing, the original arm used the exported signal stream, and the interrupted arm added one or two synthetic starts withdrawn after 500 ms. All arms kept the original foreground request and lifecycle timelines. The synthetic start times were chosen from trace-time gaps with a prior request. Live timing can still leave that prior request in flight.

[Launcher and settings](run.sh) · [Quiet withdrawal schedule](quiet-withdrawals.json) · [Busy withdrawal schedule](busy-withdrawals.json)

## What the comparison measures

TTFT is computed on successful requests with identical token prompt hashes across all three arms. Occupancy and byte counters cover the whole arm. Action logs identify prefixes available at typing time and prefetch completions confirmed before the next request or a competing activity signal. Whole-arm byte differences can include foreground restores and scheduling changes. The [isolated withdrawal figure](../../figures/live-prefetch-withdrawal.png) provides the per-trial transfer cost.

The first quiet interrupted attempt exposed a sequencing bug when the replay appended synthetic signals to the real trace. The later real typing hint was delivered with a lower sequence number, so PARK rejected it as stale. The corrected replay orders the merged stream by trace time before assigning sequence numbers. The excluded raw attempt remains in `quiet-interrupted-out-of-order` for diagnosis.

## Results

Every request matched across its three arms, with four identical prompts in the quiet window and 27 in the busy window. Every request and signal succeeded, and there were zero controller actions pending at teardown.

| Window and arm | Median TTFT (s) | p95 TTFT (s) | p95 scheduled to first token (s) | Mean GPU cache (MiB) | SSD read (GiB) | GPU upload (GiB) |
|---|---:|---:|---:|---:|---:|---:|
| Quiet, typing off | 1.79 | 2.80 | 2.84 | 792.1 | 0.810 | 0.810 |
| Quiet, original hints | 1.41 | 2.79 | 2.81 | 795.4 | 0.813 | 0.813 |
| Quiet, original hints plus withdrawals | 1.44 | 2.85 | 2.87 | 793.2 | 0.813 | 0.813 |
| Busy, typing off | 20.04 | 75.90 | 125.91 | 914.7 | 145.76 | 7.57 |
| Busy, original hints | 19.05 | 81.70 | 181.67 | 917.9 | 326.03 | 3.46 |
| Busy, original hints plus withdrawals | 25.96 | 95.49 | 157.27 | 915.3 | 201.07 | 6.75 |

Scheduled time to first token adds the replay's submission lag to measured TTFT. On the quiet target request, typing-off TTFT was **896 ms**, original-hint TTFT was **156 ms**, and TTFT with withdrawals was **159 ms**. In the last arm PARK cancelled the synthetic prefetch and still verified GPU readiness from the later original hint. [Quiet comparison](quiet-comparison.json)

In the busy original-hints arm, five of seven typing hints arrived while a request was active, one had no evictable replica, and one found a complete SSD replica. The last hint led to a verified prefetch before its follow-up. That follow-up took 38.79 s with typing off, 48.44 s with original hints, and 42.84 s with withdrawals. In the interrupted arm one synthetic hint started an SSD warmup that PARK cancelled, while the other arrived during an active request and issued no prefetch. The busy logs also show repeats of the prefetch proposal for the same prefix. [Busy comparison](busy-comparison.json) · [Busy original action log](busy-original/controller.log) · [Busy interrupted action log](busy-interrupted/controller.log)

The busy control's 146 GiB of reported SSD reads show that substantial filesystem promotion traffic was present with typing off. The narrow CPU tier and high GPU occupancy make this a stress case. Use the busy table to show how a verified prefetch can coexist with worse foreground latency under contention. Each arm has one replay, so the busy p95 and byte differences are descriptive for this window.
