---
type: Decision
title: Moved to mlx-swift 0.33.1 - the 28 % output shift was not a regression
description: 'Supersedes the September rejection. With identical inputs, bf16 denoising steps agree to 2e-5 between 0.31.6 and 0.33.1; the shift in the final video is trajectory sensitivity. qint8 also changes because 0.33.1 fixes a quantizer bug.'
tags: [mlx-swift, dependency-bump, quantization, parity, m5]
timestamp: 2026-12-23T00:00:00Z
---

[The September bump](mlx-swift-main-bump-rejected-2026-09.md) was rejected on a
~28 % shift of the final output. That compared one number at the end of 11
denoising steps, each fed by the previous one. This time each step was compared
with the **same input** replayed in both versions.

# bf16: no change beyond rounding

M3 Max, `2.5-distilled`, seed 42, video only, same prompt embeddings. Relative
RMS against 0.31.6:

| | 256x256x9 | 768x512x25 |
| --- | --- | --- |
| 0.33.1, same input at each step: worst step | 1.5e-5 | 2.2e-5 |
| 0.33.1, latent upscaler and video VAE | identical | identical |
| 0.33.1, free run: final frames | 13 % | 2.4 % |
| 0.31.6 against itself, initial noise perturbed by 0.1 %: final frames | 32 % | 6.1 % |

The last row is the control September lacked: 0.31.6 alone moves further than
the bump does. **Do not judge a bump on free-run output.** Replay inputs.

# qint8: 0.33.1 fixes a quantizer bug

With qint8, steps differ by up to 1.4 %, and the difference survives float32
arithmetic, so it is not rounding. It is the weights: 5 transformer layers
quantize differently (`adaln_single.emb.linear_1`, and `ff.project_out` in
blocks 0, 3, 5 and 47). With equal inputs every other operation agrees to 3e-5.

`affine_quantize` started its running maximum at `w_max = 0`. A group of 64
weights that are all negative got a range stretched to zero, and lost precision.
0.33.1 starts at the lowest value. 0.33.0 still has the bug.

One group out of 16 384 is affected in the timestep embedding, and that layer
conditions every block. Its error against the original bf16 weights:

| sigma | old quantizer | 0.33.1 |
| --- | --- | --- |
| 1.0 | 2.42 % | 2.30 % |
| 0.975 | 1.10 % | 1.06 % |
| 0.725 | 0.95 % | 0.93 % |

Not acted on: quantizing that layer costs 1-2 % by itself in either version. It
is 2 MB; leaving it in bf16 is worth testing.

# Python parity

15 tests in 7 suites pass on 0.31.6 and on the new versions with near-identical
errors: transformer, dual-stream audio, connector, conv VAE encoder and
decoder, audio VAE with vocoder, spatial upscaler. The references were
regenerated with the upstream LTX-2 commit `a95ab85` (2026-08-26): newer
upstream changed the API `transformer_reference.py` calls.

# Pins

- `mlx-swift` accepts 0.33.1 and later 0.33.x, because 0.33.0 still has the
  quantizer bug. flux-2-swift-mlx and yue2-mlx-swift pin 0.33.0 exactly as of
  today, so a host app needs newer releases of both to resolve with this one.
- `mlx-swift-lm` follows tags (3.33.0), no longer its `main` branch.

# Consequences

- A given seed no longer gives the exact same video as before.
- The M5 workaround is removed, see
  [nax-splitk-gemm-m5-black-video](../pitfalls/nax-splitk-gemm-m5-black-video.md).

# Not covered

M5 hardware, int4, retake, LipDub, training, the diffusion decoder, the
duration head, LTX-2.3 real weights, and speed (timings varied too much between
identical runs to compare).
