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

# Not measured yet

The time and memory effect on LTX is unknown. Tight limits cost YuE2 +32 % at
4 bits, but its steps are far shorter than LTX's. This pitfall is not offered
as the explanation of the "second LipDub run takes 2x" note in
[generation-baselines-m3max](../benchmarks/generation-baselines-m3max.md),
since LipDub denoises under its own 2 GB limit.

# Guarded by

`CacheLimitPhaseTests` checks save and restore. The `defer` in each entry point
is not covered by a test: that needs a full generation.
