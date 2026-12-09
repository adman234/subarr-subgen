#!/bin/bash
# Phase 5 quality study: run each arm twice over the Phase 2 corpus.
# Throwaway container, no published port, own network and model volume.
# subgen-next and its volume are never touched; only its compose file is READ for the settings.
set -uo pipefail
SP=/mnt/c/Users/juddh/AppData/Local/Temp/claude/s/080194696563/scratchpad/phase5
OUT=$SP/out
AUDIO=/mnt/c/Projects/subarr/study/audio
RUNNER=/mnt/c/Projects/subarr/scripts/phase2_run_arm.py
NET=subgen-study-net
VOL=subgen-study-models
NAME=subgen-study
TOOLS=dspilot-deps-subgen-upstream:f1b7959
REF=ghcr.io/coaxk/subarr-subgen:2026.08.1-r22
CAND=subarr-subgen-phase3:notorch-32e0093
mkdir -p "$OUT"

# The settings subgen-next runs with, minus the ones that only matter to the live stack.
cd /mnt/c/DockerContainers/subgen-next
docker compose config --format json | python3 -c '
import json, sys
env = json.load(sys.stdin)["services"]["subgen-next"]["environment"]
keep = ["TZ", "WEBHOOKPORT", "WHISPER_THREADS", "CONCURRENT_TRANSCRIPTIONS", "TRANSCRIBE_DEVICE",
        "WHISPER_MODEL", "MODEL_PATH", "COMPUTE_TYPE", "CUDA_CACHE_PATH", "WHISPER_MAX_CONTEXT",
        "PYTHONUNBUFFERED", "SUBGEN_KWARGS", "SUBGEN_KWARGS_LANG_JA", "TRANSCRIBE_OR_TRANSLATE",
        "DEBUG", "UPDATE", "MONITOR", "CLEAR_VRAM_ON_COMPLETE", "LOG_LEVEL"]
for k in keep:
    v = " ".join(str(env[k]).split()) if k.startswith("SUBGEN_KWARGS") else str(env[k])
    print(f"{k}={v}")
' > "$SP/arm.env" || { echo "env extraction failed"; exit 1; }
echo "settings: $(cut -d= -f1 "$SP/arm.env" | tr '\n' ' ')"

docker network inspect $NET >/dev/null 2>&1 || docker network create $NET >/dev/null
docker volume inspect $VOL >/dev/null 2>&1 || docker volume create $VOL >/dev/null

run_arm() {
  local arm=$1 image=$2
  echo "=== $arm ($image) start $(date '+%F %T')"
  docker rm -f $NAME >/dev/null 2>&1
  docker run -d --name $NAME --network $NET --gpus 1 --device /dev/dxg:/dev/dxg \
    --cpus 2 --memory 8g --env-file "$SP/arm.env" -v $VOL:/subgen/models "$image" >/dev/null || { echo "$arm: container did not start"; return 1; }
  # wait until the server answers (the model may still be loading or downloading; jobs wait for it)
  docker run --rm --network $NET --user 1000:1000 $TOOLS python -c '
import sys, time, urllib.request
for i in range(180):
    try:
        urllib.request.urlopen("http://subgen-study:9000/status", timeout=5); print("server up after", i * 5, "s"); sys.exit(0)
    except Exception as e:
        last = e; time.sleep(5)
print("server never answered:", last); sys.exit(1)
' || { docker logs --tail 40 $NAME; docker rm -f $NAME >/dev/null; return 1; }
  docker run --rm --network $NET --user 1000:1000 \
    -v "$RUNNER":/s/phase2_run_arm.py:ro -v "$AUDIO":/audio:ro -v "$OUT":/out \
    $TOOLS python /s/phase2_run_arm.py --arm "$arm" --url http://subgen-study:9000 --audio /audio --out /out
  local rc=$?
  docker logs $NAME > "$OUT/$arm.container.log" 2>&1
  echo "$arm image id: $(docker inspect -f '{{.Image}}' $NAME)" | tee "$OUT/$arm.image.txt"
  docker rm -f $NAME >/dev/null
  echo "=== $arm end rc=$rc $(date '+%F %T') srt=$(ls "$OUT/$arm" 2>/dev/null | grep -c '\.srt$')"
  return $rc
}

# usage: run_study.sh <arm>=<ref|cand> ...   e.g. ref-r22-run2=ref
CAND=${CAND_IMAGE:-$CAND}
for spec in "$@"; do
  arm=${spec%%=*}; kind=${spec##*=}
  if [ "$kind" = ref ]; then img=$REF; else img=$CAND; fi
  set -- "$arm" "$img"
  run_arm "$1" "$2" || { echo "STOPPED at $1"; exit 1; }
done
echo "ALL ARMS DONE $(date '+%F %T')"
