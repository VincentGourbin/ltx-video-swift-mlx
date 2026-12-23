# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Swift Package implementing LTX-2 (Lightricks Text-to-Video 2) video generation optimized for Apple Silicon using MLX. This is a port of the Python implementation at https://github.com/Acelogic/LTX-2-MLX.

## Build

Build the CLI with `xcodebuild` (commands in README.md). `swift build` is only for
syntax checking: its binary fails at runtime with "metallib not found".

## Model Constraints

**Frame count**: Must be `8n + 1` (valid: 9, 17, 25, ..., 481). Max 481 = 20 s at 24 fps, the RoPE positional range (`maxPos[0]` = 20 s). **LipDub is capped lower — ~233 frames per segment**: its audio reference sits at negative RoPE positions, so the audio stream spans twice the segment duration. Chain longer dialogue with `continuationTailPath` (image mode); in video mode, slice the reference video and re-run per slice.

**Resolution**: Must be divisible by 32. Recommended: 512x512, 768x512, 512x768, 832x480, 1024x576

**Model variants** — see `ltx-video models`, backed by `LTXModelCatalog.swift`:
- `distilled` / `dev` (LTX-2.3, ~46 GB, open repo, Gemma 3 encoder) — runnable
- `2.5-distilled` / `2.5-dev` (LTX-2.5, ~70 GB, **gated** repo, Gemma 4 encoder) —
  fully runnable (t2v/i2v, audio, `--frames auto`, upscale chain, dev
  single-stage). What 2.5 changes is measured in
  [docs/knowledge](docs/knowledge/investigations/ltx-2.5-checkpoint-diff-2026-08.md).

Every checkpoint and auxiliary model (upscalers, LoRAs) carries its licence,
gating and HuggingFace URL in the catalog. Gated repos need the licence
accepted on the model page plus a token (`--hf-token`, `$HF_TOKEN`, or
`~/.cache/huggingface/token`).

## Engineering Knowledge Base

`docs/knowledge/` is an [OKF](https://github.com/GoogleCloudPlatform/knowledge-catalog/blob/main/okf/SPEC.md)
bundle of measured, durable engineering knowledge: benchmarks, decisions with
rationale, verified pitfalls, investigation records, diagnostic playbooks.
**Read [docs/knowledge/index.md](docs/knowledge/index.md) before debugging
performance, LipDub quality, weight loading, or build/test tooling** — most
traps in those areas have already been root-caused and documented there.
When you root-cause something new or measure something durable, add a concept
to the bundle (and a line to its `log.md`) instead of leaving it in a PR
description.

## Implementation Notes

- Use MLX lazy evaluation to minimize memory usage
- The Python reference uses JAX-style operations; MLX has similar APIs
- Target platform: macOS 26.3+ (Tahoe, Apple Silicon)
- INSTRUCTIONS.md is the original porting plan, kept for history: its file names, models and signatures no longer match the code
