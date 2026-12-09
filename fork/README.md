# The fork layer

`adman234/subarr-subgen` is [coaxk/subarr-subgen](https://github.com/coaxk/subarr-subgen)
("upstream" below) plus a Parakeet transcription backend. Since the 2026.12.4
port the fork is a thin layer that does not edit upstream's files, so syncing
upstream is a plain merge.

## How the layer fits

| Step | Upstream does | The fork adds |
|---|---|---|
| Patched tree | `scripts/apply-patches.sh` applies `patches/series` to the McCloudS/subgen submodule in `upstream/` | `fork/apply.sh` runs that, then applies `fork/patches/series` and copies `fork/parakeet_backend.py` into `upstream/` |
| Checks | `scripts/validate-patched.py` | `fork/validate.py` |
| Image | `docker/Dockerfile` (CUDA base) | `fork/docker-bake.hcl` builds upstream's `docker/Dockerfile` unchanged as a base (for the cpu image with `ubuntu:22.04` swapped in for the CUDA base by name), then `fork/Dockerfile` on top: onnx-asr (`fork/requirements.txt`) and `parakeet_backend.py` |
| CI | `pr.yml`, `security.yml`, `release.yml`, ... | `.github/workflows/fork-image.yml`: smoke test on every PR, push and week; images pushed to GHCR from `main` only |

The hook into upstream's code is `fork/patches/0001-parakeet-backend-hook.patch`,
4 added lines in `subgen.py`:

- `resolve_transcribe_backend()` accepts `parakeet`. Every
  `transcribe_backend == 'whispercpp'` branch then takes the faster-whisper
  path, which is what Parakeet uses.
- `start_model()` rebinds the local name `faster_whisper` to
  `parakeet_backend` when the backend is `parakeet`, so upstream's own
  `faster_whisper.WhisperModel(...)` line builds a `ParakeetHybridModel`.
  That object has faster-whisper's `transcribe()` (returns segments with word
  timestamps plus an info object), `detect_language()` and
  `model.unload_model()`, so upstream's pipeline, detection endpoints and idle
  unload work unchanged.

`fork/patches/0002-webhook-written-language.patch` (3 lines) makes the
completion webhook report `en` for a translate. Drop it when upstream fixes
the same thing.

## Fork-only files

Everything here is the fork's; upstream never touches these paths, so they
never conflict:

- `fork/` (this directory): `parakeet_backend.py`, `patches/`, `apply.sh`,
  `validate.py`, `Dockerfile`, `docker-bake.hcl`, `requirements.txt`,
  `parakeet-smoke.py`, `README.md`, `RELEASES.md`
- `.github/workflows/fork-image.yml`
- `tests/test_parakeet_backend.py`, `tests/test_fork_layer.py`,
  `tests/test_translate_naming.py`
- `unraid/` (templates and icon), `summary.md`, `renovate.json`

Upstream files the fork still edits (these can conflict on a merge):

- `README.md`: the fork section above the first `---` only.
- `.trivyignore.yaml`: the fork's filelock entries (upstream has one of them).
- `.github/workflows/image-staleness.yml`: checks the fork's own image.
- `scripts/sticky-issue.sh`: creates a missing label first.
- `.github/dependabot.yml`: deleted (Renovate is used instead).

`docker/Dockerfile`, `docker/constraints.txt`, `patches/`, `RELEASES.md`,
`CHANGELOG.md` and `scripts/validate-patched.py` are upstream's, byte for
byte. `tests/test_fork_layer.py` fails if Parakeet shows up in them.

## Syncing upstream (routine)

1. `git fetch upstream --tags` and branch from `main`:
   `git checkout -b sync-upstream-<version> main`.
2. `git merge --no-ff <tag>` (for example `v2026.12.4-r1`). Conflicts can only
   be in the files listed above as "still edits"; for anything else take
   upstream's side (`git checkout --theirs <file>`).
3. `git submodule update --init upstream`, then `bash fork/apply.sh`.
   - Upstream patches fail: upstream's problem, the release is broken; stop.
   - A fork patch fails: upstream changed the lines around the hook. Re-make
     the edit by hand in `upstream/subgen.py` (after upstream's patches are
     applied), then regenerate the patch from `upstream/` with
     `git diff > ../fork/patches/<name>.patch` (keep the header lines) and
     `git add -A subgen.py` before the next one.
4. `python scripts/validate-patched.py && python fork/validate.py`.
5. `python -m pytest -q` (Python 3.11+). `tests/test_fork_layer.py` fails if
   upstream moved its base image (update `CUDA_BASE` in
   `fork/docker-bake.hcl`) or left Ubuntu 22.04 (update the python path in
   `fork/Dockerfile`).
6. With onnx-asr, onnxruntime, faster-whisper and ffmpeg installed:
   `python fork/parakeet-smoke.py <model dir> <english.wav>`.
7. Re-check `.trivyignore.yaml` if upstream changed `docker/constraints.txt`.
8. Push the branch and open a PR. `fork-image.yml` runs the same checks and
   builds both images without pushing. Merge to `main` (merge commit) when it
   is green; that publishes `:latest` and `:gpu`.
9. Add a row to `fork/RELEASES.md`.

The test images can be built anywhere with Docker after step 3:

```
rm -rf build && mkdir build && cp -a upstream/. build/ && rm -rf build/.git && cp docker/constraints.txt build/
docker buildx bake -f fork/docker-bake.hcl cpu --set cpu.tags=subgen:test --set cpu.output=type=docker
```

On a Windows checkout convert `build/` to LF line endings first.
