# Aether: learning journal

**How [aether-infer](https://github.com/seshuthota/aether-infer), an LLM inference engine for
phones, was built from scratch, one measured step at a time.**

The engine lives in its own repository. This one keeps everything around it: the original plan,
the build history, the raw numbers behind every published result, and a learning site that
explains the concepts from first principles.

**Read it here: <https://seshuthota.github.io/Aether/>**

## What's in this repository

| Path | What it holds |
| --- | --- |
| [`From_Scratch_Android_Inference_Engine_Plan.md`](From_Scratch_Android_Inference_Engine_Plan.md) | The plan the engine was built from: scope, phase order and the success criteria for each phase |
| [`IMPLEMENTATION.md`](IMPLEMENTATION.md) | The build history, phase by phase |
| [`results/`](results/) | Raw measurements with their conditions (cores, temperature, power) for every phase and feature, and the release comparison against llama.cpp ([`results/release/`](results/release/README.md)) |
| [`plans/`](plans/) | Design notes written before each piece of work |
| [`site/`](site/) | The learning site: a static site (no build step) that teaches each concept to a beginner |
| [`videos/`](videos/) | Narrated explainer films (memory bandwidth, alignment, the roofline model, core topology), animated with Manim |
| [`notes/`](notes/) | Per-phase study notes |
| [`src/`](src/) | Learning exercises (crate `aether-learn`) that run against the engine's kernels |

## The learning site

The site follows the engine's phases and explains each idea before naming it:

- **Foundations:** how an LLM makes text, cross-compiling Rust for Android, measuring time
  honestly on a phone.
- **The machine:** the memory hierarchy, alignment, cores and pinning, bandwidth, the roofline
  model, power and heat, profiling with simpleperf, all measured on a Snapdragon 8 Elite.
- **The model:** GGUF files, tokenizers, embeddings and RMSNorm, attention, RoPE, the KV cache,
  the MLP and residual stream, sampling, and the forward pass in code.

Every number on the site was measured on the phone, and anything that isn't a measurement is
labelled as an illustration.

## Rules the project followed

- **Write everything from scratch.** Other engines (llama.cpp, PyTorch, Hugging Face
  `transformers`) are used as references to check numbers against, never as code to copy.
- **Verify against an external reference.** Kernels are checked against numpy/PyTorch, models
  against Hugging Face logits, and quantization and perplexity against llama.cpp.
- **Measure, then claim.** Every speed number has its run conditions committed beside it,
  including the runs where llama.cpp was faster.

Target device throughout: iQOO 13 (Snapdragon 8 Elite, SM8750).
