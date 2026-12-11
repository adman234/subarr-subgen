#!/usr/bin/env bash
# Build the fork's patched tree in upstream/:
#   1. scripts/apply-patches.sh   upstream's (coaxk) patch stack, unchanged
#   2. fork/patches/series        the fork's few edits to subgen.py
#   3. fork/*.py                  fork-only modules, copied in beside subgen.py
#
# Idempotent: step 1 resets upstream/ to the pinned commit first.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
UPSTREAM_DIR="$REPO_ROOT/upstream"
FORK_DIR="$REPO_ROOT/fork"

bash "$REPO_ROOT/scripts/apply-patches.sh"

# apply-patches.sh resets tracked files only; drop fork files left by a previous run.
git -C "$UPSTREAM_DIR" clean -fdq -- parakeet_backend.py

echo
echo "fork patches:"
applied=0
while IFS= read -r line || [[ -n "$line" ]]; do
  [[ "$line" =~ ^[[:space:]]*# ]] && continue
  [[ -z "${line// }" ]] && continue
  patch_file="$FORK_DIR/patches/$line"
  printf "  applying %s ... " "$line"
  if ! git -C "$UPSTREAM_DIR" apply --index "$patch_file"; then
    echo "FAILED"
    echo "fork patch failed: $line (see docs/upstream-sync.md, 'Fork layer')" >&2
    exit 4
  fi
  echo "ok"
  applied=$((applied + 1))
done < "$FORK_DIR/patches/series"

cp "$FORK_DIR/parakeet_backend.py" "$UPSTREAM_DIR/parakeet_backend.py"
echo "applied $applied fork patch(es); copied parakeet_backend.py into upstream/."
