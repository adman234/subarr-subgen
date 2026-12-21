# syntax=docker/dockerfile:1
#
# Fork layer: the Parakeet backend on top of upstream's image. Fork-only file.
#
# fork/docker-bake.hcl builds upstream's docker/Dockerfile UNCHANGED as the
# `subgen-base` context (for the cpu variant with ubuntu:22.04 swapped in for
# the CUDA base image), then this file on top. So a sync with upstream never
# has to merge Dockerfile or constraints changes: they come in as they are.
#
# Upstream's image has no pip (purged in its security-upgrade layer), so the
# one extra package is installed in a throwaway stage and copied in. That stage
# must run the base image's Python (3.10), so pip picks versions the image can
# import; renovate.json keeps Renovate from moving it.

FROM python:3.10-slim AS onnx-asr
COPY --from=fork requirements.txt /fork-requirements.txt
RUN python3 -m pip install --no-cache-dir --disable-pip-version-check --no-deps \
        --target /out -r /fork-requirements.txt

FROM subgen-base

# Upstream's image is Ubuntu 22.04 with python3.10; pip-installed packages live here.
COPY --from=onnx-asr /out/ /usr/local/lib/python3.10/dist-packages/
COPY --from=fork parakeet_backend.py /subgen/

# Fail the build when the layer does not fit the base: onnx-asr's dependencies
# must already be in upstream's image, and the hook must be in subgen.py.
RUN python3 -c "import importlib.metadata as m, onnx_asr, onnxruntime, numpy, huggingface_hub, parakeet_backend; \
print('onnx-asr', m.version('onnx-asr'), 'onnxruntime', onnxruntime.__version__, 'numpy', numpy.__version__, 'huggingface_hub', huggingface_hub.__version__); \
src = open('/subgen/subgen.py', encoding='utf-8').read(); \
assert 'import parakeet_backend as faster_whisper' in src, 'fork hook 0001 missing from subgen.py'"

ARG VARIANT=cpu
LABEL org.opencontainers.image.description="McCloudS/subgen + subarr patches + Parakeet (onnx-asr, CPU) backend (${VARIANT} image)"
LABEL org.opencontainers.image.source="https://github.com/adman234/subarr-subgen"
