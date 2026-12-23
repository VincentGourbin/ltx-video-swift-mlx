---
type: Pitfall
title: Memory.cacheLimit = 0 disables the MLX cache, it does not restore the default
description: 'resetCacheLimit() wrote 0 at the end of every generation, so everything after the first run in a process ran without a buffer cache, other MLX models included. The limit found before the run is now saved and restored.'
tags: [memory, performance, cache, mlx-swift, multi-run]
timestamp: 2026-12-23T00:00:00Z
---

`LTXMemoryManager.resetCacheLimit()` and `setPhase(.idle)` set
`Memory.cacheLimit = 0`, with a comment reading "reset to default". MLX
documents 0 as "disable the cache": freed buffers go back to Metal and are
allocated again at the next operation.

# Who was affected

The limit is process-wide and was written at the end of a run, so the first
generation was never affected:

- `generateVideo` and `generateRetake` set no limit for denoising, so from the
  second run in a process they denoised with no cache.
- `generateLipDub` sets 2 GB before denoising; only its earlier phases (text
  encoding, reference encoding) ran without a cache.
- Any other MLX model in the same host app inherited the 0.
- One-shot CLI runs were not affected.

A run that threw during the VAE decode had the opposite problem: the 512 MB
decode limit stayed in place.

# The fix

`setPhase` saves the limit it finds before its first override, and
`resetCacheLimit()` restores it. The three entry points call it from a `defer`,
so errors restore it too.

# Measured effect

No reliable speedup, and no change in peak memory. M3 Max 96 GB, Release,
`2.5-distilled` qint8, 768x512x25, video only, all weights kept resident, chained
runs in one process. "Old" is the same binary with the limit set to 0 before
the run, which is the state the old code left behind. The first run of each
series is a warm-up and is left out.

| Series | Order and total time |
|---|---|
| 20 s pauses | fixed 55.9 s, old 74.1 s, old 148.0 s, fixed 92.9 s |
| 120 s pauses | old 51.0 s, fixed 44.9 s, fixed 45.3 s, old 45.9 s |

- **Time**: with 120 s pauses the two neighbouring pairs differ by 12 % and
  1 %, two runs per arm: not separable from noise. In the 20 s series the fixed
  runs were faster, but identical runs drifted by up to 2x, so its ratios are
  not usable.
- **Memory**: peak active memory is 40.63 GB in both arms. The cache peaks at
  9.2 GB instead of 0.6 GB, and the process footprint is 0.6 to 2.4 GB higher.
- **Output**: identical frames in both arms at the same seed.

Not measured: larger sizes, audio, retake, LipDub, and other MLX models in the
host app. Models with short steps are more exposed: tight limits cost YuE2
+32 % at 4 bits. The fix is justified by correctness for the host app, not by
an LTX speedup.

This pitfall is not offered as the explanation of the "second LipDub run takes
2x" note in [generation-baselines-m3max](../benchmarks/generation-baselines-m3max.md),
since LipDub denoises under its own 2 GB limit.

# Guarded by

`CacheLimitPhaseTests` checks save and restore. The `defer` in each entry point
is not covered by a test: that needs a full generation. The benchmark above
checked by hand that `generateVideo` restores the limit.
