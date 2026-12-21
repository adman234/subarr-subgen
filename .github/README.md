# subarr-subgen + Parakeet (fork)

This fork adds a `TRANSCRIBE_BACKEND=parakeet` option that transcribes
subtitles with NVIDIA **Parakeet TDT 0.6B v3** (int8) on the **CPU** through
[onnx-asr](https://github.com/istupakov/onnx-asr). No GPU or VRAM is used.
Everything else is upstream [coaxk/subarr-subgen](https://github.com/coaxk/subarr-subgen)
unchanged.

- **How it is built:** the fork is a thin layer in [`fork/`](/fork/README.md):
  one new module (`fork/parakeet_backend.py`), two small edits to `subgen.py`
  (`fork/patches/`), and an image layer (`fork/Dockerfile`) on top of
  upstream's image, which is built from upstream's `docker/Dockerfile`
  unchanged. Syncing upstream is a routine merge; see
  [`fork/README.md`](/fork/README.md) for the steps and the list of fork-only
  files, and [`fork/RELEASES.md`](/fork/RELEASES.md) for the fork's history.
- **Images** (built by `.github/workflows/fork-image.yml` from
  `fork/docker-bake.hcl`, after a real-model smoke test,
  `fork/parakeet-smoke.py`):

  | Variant | Image | Base | Use |
  |---|---|---|---|
  | CPU | `ghcr.io/adman234/subarr-subgen:latest` (`:cpu-<sha7>`) | upstream's Dockerfile with `ubuntu:22.04` in place of the CUDA base | lean, no GPU at all |
  | GPU | `ghcr.io/adman234/subarr-subgen:gpu` (`:gpu-<sha7>`) | upstream's Dockerfile as is (CUDA base) | Whisper detection/fallback on an NVIDIA GPU; Parakeet still on CPU |

  Every push to `main` and a weekly run build both images from the same
  commit; pull requests build them without pushing. Neither image has torch
  (upstream 2026.12.4 dropped stable-ts and torch).
- **Unraid templates:**
  - CPU: `wget -O /boot/config/plugins/dockerMan/templates-user/my-subarr-subgen-parakeet.xml https://raw.githubusercontent.com/adman234/subarr-subgen/main/unraid/subarr-subgen-parakeet.xml`
  - GPU: `wget -O /boot/config/plugins/dockerMan/templates-user/my-subarr-subgen-parakeet-gpu.xml https://raw.githubusercontent.com/adman234/subarr-subgen/main/unraid/subarr-subgen-parakeet-gpu.xml`
- **Language:** the language the caller sends (Bazarr's `?language=`, media
  metadata) is always used. Only when it is missing does `WHISPER_MODEL` detect
  it, on `DETECT_LANGUAGE_LENGTH` seconds from `DETECT_LANGUAGE_OFFSET`
  (upstream's settings and defaults, 30 s from 90 s; a shorter file uses its
  last window), up to ten 30 s windows.
- **Coverage:** Parakeet v3 handles bg, hr, cs, da, nl, en, et, fi, fr, de, el,
  hu, it, lv, lt, mt, pl, pt, ro, sk, sl, es, sv, ru, uk. Other languages and
  `task=translate` go to `WHISPER_MODEL` (`PARAKEET_FALLBACK=whisper`) or fail
  (`PARAKEET_FALLBACK=none`).
- **Completion webhook language:** for `task=translate` the
  `WEBHOOK_URL_COMPLETED` payload reports `en`, the language the subtitle is
  written in, not the source language (fork patch 0002).
- **Memory:** with the Parakeet backend, models load on the first job
  (`EAGER_MODEL_LOAD=false`) and unload with upstream's
  `CLEAR_VRAM_ON_COMPLETE` / `MODEL_CLEANUP_DELAY` cleanup. Parakeet and
  Silero VAD are stored under `MODEL_PATH/onnx-asr/`.

| Variable | Default | Meaning |
|---|---|---|
| `TRANSCRIBE_BACKEND` | `faster-whisper` (baked by upstream) | `parakeet` enables this backend |
| `PARAKEET_MODEL` | `nemo-parakeet-tdt-0.6b-v3` | any onnx-asr Parakeet model |
| `PARAKEET_MODEL_REVISION` | (pinned) | Hugging Face revision of the Parakeet model. The v2/v3 models and Silero VAD are pinned to the revisions the smoke test passed (`MODEL_REVISIONS` in `fork/parakeet_backend.py`); `main` follows the newest upload. A copy of another revision is downloaded again once. |
| `PARAKEET_QUANTIZATION` | `int8` | `none` for fp32 |
| `PARAKEET_THREADS` | `0` | 0 = one per CPU the container is pinned to |
| `PARAKEET_FALLBACK` | `whisper` | `none` to fail unsupported languages instead |
| `PARAKEET_LANGUAGES` | (model default) | override the supported-language list |
| `PARAKEET_MAX_SEGMENT_S` | `20` | longest VAD segment sent to Parakeet |
| `PARAKEET_BATCH_SIZE` | `1` | VAD segments per encoder call; higher = more peak RAM for little CPU speedup |
| `PARAKEET_ALLOW_AMX` | `false` | Before the first model loads, the backend refuses Intel AMX to the process (a seccomp filter on `arch_prctl(ARCH_REQ_XCOMP_PERM)`), because on some VMs ONNX Runtime 1.23's AMX int8 kernels return wrong results ([onnxruntime#33247](https://github.com/microsoft/onnxruntime/issues/33247)). `true` skips that. |
| `PARAKEET_CPU_MEM_ARENA` | `false` | `true` re-enables ONNX Runtime's CPU arena (keeps its peak memory for the life of the model) |
| `PARAKEET_VAD_THRESHOLD` / `_MIN_SILENCE_MS` / `_SPEECH_PAD_MS` | `0.5` / `300` / `100` | Silero VAD tuning |
| `EAGER_MODEL_LOAD` | `false` | Parakeet only: `true` loads Parakeet as soon as subgen creates the model (startup, and before each job after an unload). With `faster-whisper`, upstream always loads the model at startup in the background. |

With the Parakeet backend, Whisper-only settings (`SUBGEN_KWARGS`, per-language
kwargs and prompts) apply only to the Whisper fallback. Upstream's startup log
still prints `Backend: faster-whisper` first; the next line,
`Backend: parakeet (...)`, is the one that counts.

This page is the fork's own README (`.github/README.md`, which GitHub shows
in place of the root one). Upstream's README, with the setup, settings and
API documentation, is [`README.md`](/README.md), unchanged.
