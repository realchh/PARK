# PARK overnight benchmarks on December 15, 2026

The live tests use one RTX A6000, vLLM 0.35.0, and the pinned Qwen2.5-Coder-7B checkpoint at `0396a76181e127dfc13e5c5ec48a8cee09938b02`. Both tiers use FP16 with the measured YaRN profile `yarn-128k:42ffdbf405f2921e`.

The isolated sweeps stage an 8,192- or 36,864-token prefix with a complete replica in the source tier. A disjoint fill evicts the GPU copy before each trial. The foreground request adds 256 tokens and streams 16 output tokens directly from vLLM. The benchmark sends its request lifecycle events to PARK. Lead times are nominal offsets from typing, with the observed offsets in the trial logs. The no-signal controls use the longest lead in each sweep. Away signals represent abandoned typing in the trials without a foreground request.

The trace comparisons use fresh engines at 1× with the full event trace and capped synthetic token-ID prompts. The selected windows contain a prior request, intervening traffic in another session, and a typing signal before the target's next request. Their configs reproduce the native vLLM eviction path with the optional PARK scheduler hook disabled. Engine cache capacities are 960 MiB at the 16K cap and 2,400 MiB at the 40K cap. The controller's 8 GiB budget allows speculative requests to compete through the engine's native scheduler. Each comparison only pairs successful requests with identical prompt hashes, and the controller log identifies prefetches that completed before the target request was submitted.

[Queue status](status.tsv) · [Trace launcher](run_remaining.sh) · [Bounded sweep launcher](run_bounded_sweeps.sh) · [Final check launcher](run_final_checks.sh)

## Final controlled results

The corrected sweeps contain 660 valid trials. The table uses the shortest tested lead time where every prefix was fully on GPU by the foreground deadline.

| Backing tier and prefix | Lead | Ready at deadline | Median on-demand TTFT | Median TTFT at that lead |
|---|---:|---:|---:|---:|
| CPU, 8K | 400 ms | 16/16 | 210 ms | 117 ms |
| CPU, 36K | 600 ms | 12/12 | 470 ms | 163 ms |
| SSD, 8K | 1000 ms | 12/12 | 584 ms | 130 ms |
| SSD, 36K | 2500 ms | 12/12 | 2,019 ms | 179 ms |

At 50 ms of typing, 8K CPU withdrawal still incurred 444.5 MiB of GPU upload per trial. At 100 ms, 8K SSD withdrawal incurred 444.5 MiB of disk reads per trial and zero reported GPU upload. At 500 ms, 36K SSD withdrawal incurred 1.97 GiB of disk reads per trial and zero reported GPU upload. These results measure the cost of an explicit withdrawal signal.

[Full offsets, byte counters, and action timings](lead-sweeps-summary.json)

## 8K CPU lead time

Both 8K CPU runs had 192 valid trials. In the corrected run, the 16-trial on-demand control had median TTFT of 210 ms. At 200 ms of lead, the median was 111 ms and 2 of 16 prefixes were fully on GPU at submission. At 400 ms, all 16 prefixes were ready and median TTFT was 117 ms.

The 50 and 100 ms withdrawal groups each recorded 16 completed cancellation actions, zero completed prefetches, and 444.5 MiB uploaded per trial. At 200 ms, the corrected run recorded 6 completed cancellation actions and 16 completed prefetches. Those counters record different actions, and the transfer bytes capture the unnecessary work. [Initial 8K CPU run](lead-cpu-8k/lead-benchmark/summary.json) · [Corrected 8K CPU run](lead-cpu-8k-fixed/lead-benchmark/summary.json)

## Matched 1× live traces

All four comparisons returned the expected token counts with zero request errors and all 18 prompt pairs matched. The table reports TTFT for each window's first typing-triggered follow-up. The first window was replayed with both CPU and SSD as the backing tier.

| Window and cap | Matched requests | Actual lead | Verified prefetch time | Follow-up TTFT, signals off | Follow-up TTFT, signals on |
|---|---:|---:|---:|---:|---:|
| [A, CPU, 16K](trace-cpu-a-comparison.json) | 4 | 2.14 s | 280 ms | 280 ms | 139 ms |
| [B, CPU, 16K](trace-cpu-b-comparison.json) | 4 | 3.35 s | No prefetch | 284 ms | 279 ms |
| [C, CPU, 40K](trace-cpu-c-comparison.json) | 6 | 2.57 s | No prefetch | 516 ms | 518 ms |
| [A, SSD, 16K](trace-ssd-a-comparison.json) | 4 | 2.14 s | 916 ms | 883 ms | 157 ms |

Both window A prefetches restored 16,320 tokens and completed before the follow-up. The SSD controller saw an evictable SSD-only replica at typing time. Disk read volume was 830 MiB with signals off and 833 MiB with signals on. The prefetch moved the restore earlier in the timeline. [CPU actions](trace-cpu-a-1/controller.log) · [SSD actions](trace-ssd-a-1/controller.log)

The hardware characterization's YaRN curve at 16,320 tokens evaluates to 117 ms for CPU and 878 ms for SSD. The corresponding live signal-to-completion measurements were 280 and 916 ms. The live protocol includes controller delivery, vLLM scheduling and warmup, and feedback that confirms GPU readiness. These values measure the lead time needed by the serving stack.

At the relevant typing event in window C, the previous request had finished, but the controller snapshot had no complete cache replica for that session. The initial window B run recorded action outcomes and request timing. It issued no prefetch, and it preceded the addition of cache snapshots at typing time. The controller received and settled all issued actions before replay ended. Short, selected windows and the capped inputs limit any aggregate throughput or latency claim. [Window C typing state](trace-cpu-c-1/controller.log)

## Lead times in the source trace

The trace has 53,453 typing hints with a median 32.75 s to the next same-session request. A request follows within 2.5 s for 1.7% of hints, within 5 s for 5.4%, within 30 s for 47.1%, and within 60 s for 69.0%. All exported typing hints have a later request, consistent with how they were derived. These timings describe the trace's lead-time distribution. The withdrawal trials supply the explicit interruption cases. [Full distribution by reported provider reuse](typing_lead_coverage.json)

## Launcher recovery

vLLM's filesystem tier retains files for unique prefixes until the engine is torn down. The original unbounded 36K SSD run was stopped and replaced with three independent four-repetition batches. The replacement uses distinct synthetic prompt seeds and stops before the next trial if free SSD space falls below 64 GiB.

The original launcher could lose its teardown on `SIGTERM` when its logging pipe closed. The next CPU sweep briefly connected to the old SSD services, so both interrupted result sets are excluded. The fixed launcher tears down its own services and temporary cache and checks port availability before startup. The timeout smoke verified service and cache cleanup, and an occupied-port smoke verified startup rejection. [Interrupted run records](status.tsv) · [Timeout smoke log](launcher-termination-smoke/run.log)

## Controller capability correction

The first bounded 36K SSD batch had 56 valid requests and withdrawal trials. It exposed 30,053 release proposals the HTTP adapter could not execute. With more closed sessions still in the engine's snapshot, the time from proposing a 3 s lead prefetch to the adapter accepting it grew from 179 ms in the first repetition to 3,349 ms in the fourth. Demand TTFT stayed near 2 s across the four controls.

The launcher now configures the controller's supported actions before it processes any hints. HTTP mode permits CPU and SSD prefetch and cancellation. Scheduler-hook mode also permits GPU demotion and GPU-only release. This prevents retries of unsupported actions as new snapshots and events arrive. The corrected sweeps use new engines and separate output paths. The original complete batch is kept for comparison. [Pre-fix controller log](lead-ssd-36k-batch-0/controller.log) · [Pre-fix batch summary](lead-ssd-36k-batch-0/lead-benchmark/summary.json)

The first corrected batch repeated the same 56 cases and seeds. All trials were valid. Median proposal-to-acceptance fell from 712 ms to 43 ms, and the measured maximum fell from 4,487 ms to 65 ms. At 2.5 s of lead, ready prefixes rose from 1 of 4 to 4 of 4, and median foreground TTFT fell from 569 ms to 176 ms. The corrected on-demand control was 2,032 ms. [Corrected batch summary](lead-ssd-36k-fixed-0/lead-benchmark/summary.json) · [Sweep aggregate](lead-sweeps-summary.json)

The corrected 36K CPU sweep reached its 45-minute launcher timeout after 140 valid cases. The aggregate keeps the first 11 complete repetitions and excludes the eight rows of the interrupted repetition. A fresh run of that repetition uses its original seed sequence and reversed case order. [Interrupted CPU sweep](lead-cpu-36k-retry/lead-benchmark/summary.json)

Across the three corrected 36K SSD batches, the adapter accepted 156 prefetch actions. Median acceptance took 39 ms and the longest observed acceptance took 65 ms. The scheduler-hook smoke verified a backed GPU-to-CPU demotion and a successful foreground stream. [Scheduler-hook verification](scheduler-hook-smoke/engine-hook-verification.json)

The replacement 36K CPU repetition completed with 12 valid trials using the original case order. [Replacement repetition](lead-cpu-36k-final-repeat/lead-benchmark/summary.json)
