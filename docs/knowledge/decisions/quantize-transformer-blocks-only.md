---
type: Decision
title: qint8 and int4 quantize the transformer blocks only
description: 'The layers outside the blocks stay in bf16. On 2.5-distilled video this cuts the per-step error against bf16 by 10-40 % in qint8 and 8-17 % in int4, for 0.2-0.3 GB.'
tags: [quantization, qint8, int4, adaln, memory]
timestamp: 2026-12-23T00:00:00Z
---

Uniform quantization used to convert every `Linear`, including the patch
projections, the output projection and the AdaLN timestep embeddings. Every
block depends on those layers. `--mixed-precision` already left them in bf16.

# Measurement

M3 Max, `2.5-distilled`, video only, one prompt, mlx-swift 0.33.1. Relative RMS
error of the predicted velocity against bf16, each step fed the **bf16 run's
input**, mean of the 11 steps:

| | qint8, all layers | qint8, blocks only | int4, all layers | int4, blocks only |
| --- | --- | --- | --- | --- |
| 256x256x9, seed 42 | 5.5 % | 3.5 % | 34.7 % | 30.4 % |
| 256x256x9, seed 7 | 8.9 % | 5.3 % | 35.0 % | 29.1 % |
| 768x512x25, seed 42 | 2.7 % | 2.4 % | 22.4 % | 20.4 % |
| 768x512x25, seed 7 | 3.6 % | 2.9 % | 24.3 % | 22.4 % |

The mean improves in all 8 comparisons; a few single steps get slightly worse.
Memory after loading: 12.99 to 13.18 GB in qint8, 6.88 to 7.18 GB in int4. No
speed difference stood out from the variation between identical runs.

Keeping only the first timestep layer (`emb.linear_1`) was also tried, on seed
42. At 768x512 it gains almost nothing (2.70 to 2.66 % in qint8).

With audio (512x512x73, a spoken sentence, seed 42), the new setting gives clean
frames and a normal sound level in qint8 (-20.9 dBFS RMS) and int4 (-21.5,
against -20.5 with the old setting). The speech itself was not scored.

# Not covered

The error of the audio stream, LTX-2.3, `dev`, LoRA training, and whether the
gain is visible to the eye.
