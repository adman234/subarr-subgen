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
- `.github/README.md`: the fork's front page. GitHub shows it in place of the
  root `README.md`, which stays upstream's.
- `.github/workflows/fork-image.yml` (build, smoke test, publish) and
  `.github/workflows/fork-image-staleness.yml` (weekly check of the published
  `:latest`; the fork's copy of upstream's `image-staleness.yml`)
- `tests/test_parakeet_backend.py`, `tests/test_fork_layer.py`,
  `tests/test_translate_naming.py`
- `unraid/` (templates and icon), `summary.md`, `renovate.json`

The only change to an upstream file is a deletion: `.github/dependabot.yml`
(Renovate is used instead). Everything else upstream ships, including
`README.md`, `.trivyignore.yaml`, every workflow under `.github/workflows/`
other than the two `fork-*` ones, `docker/`, `patches/`, `scripts/`,
`RELEASES.md` and `CHANGELOG.md`, is upstream's byte for byte, so GitHub's
"Sync fork" merges it without conflicts. Keep it that way: a fork change goes
into a fork-only file, never into an upstream one. `tests/test_fork_layer.py`
fails if Parakeet shows up in upstream's Docker and patch files.

Upstream's workflows that only make sense in coaxk's repo stay in the tree
but are disabled in this repo's Actions tab: `image-staleness` (checks
coaxk's image; the fork has its own). A disabled workflow stays disabled
across syncs.

## Syncing upstream (routine)

Normally: click **Sync fork** on `main` on GitHub. The merge goes straight to
`main`, and `fork-image.yml` then applies the patches, runs the tests and the
real-model smoke test, and publishes `:latest` and `:gpu` only if all of that
passes (a red run notifies you and publishes nothing). Sync when you are ready
for the new upstream version to reach the running install.

Use the steps below instead when Sync fork reports a conflict, when the
`fork-image` run on `main` fails after a sync (usually a fork patch that no
longer applies), or when you want to review an upstream release in a PR first:

1. `git fetch upstream --tags` and branch from `main`:
   `git checkout -b sync-upstream-<version> main`.
2. `git merge --no-ff <tag>` (for example `v2026.12.4-r1`). The only possible
   conflict is `.github/dependabot.yml` (modify/delete): keep it deleted
   (`git rm .github/dependabot.yml`). For any other file take upstream's side
   (`git checkout --theirs <file>`).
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
7. The fork layer adds only onnx-asr (pure Python, no new dependencies) to
   upstream's image, so upstream's `.trivyignore.yaml` and `security.yml`
   cover the fork image too. If the trivy gate goes red, the fix goes to
   upstream; the fork does not carry its own exceptions.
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
