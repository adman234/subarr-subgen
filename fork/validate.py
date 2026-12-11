#!/usr/bin/env python3
"""Check that the fork layer landed in upstream/ (run after fork/apply.sh).

upstream's scripts/validate-patched.py checks upstream's patch stack; this
checks the fork's few hooks, so a sync that quietly drops one fails here.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SUBGEN = ROOT / "upstream" / "subgen.py"
BACKEND = ROOT / "upstream" / "parakeet_backend.py"

CHECKS = [
    ("    if value == 'parakeet':  # [FORK 0001]",
     "0001: TRANSCRIBE_BACKEND=parakeet is a backend name"),
    ("        return 'parakeet'",
     "0001: resolve_transcribe_backend() returns 'parakeet'"),
    ("                    import parakeet_backend as faster_whisper",
     "0001: start_model() builds the Parakeet model"),
    ("model = faster_whisper.WhisperModel(",
     "0001: start_model() still builds the model with faster_whisper.WhisperModel(...)"),
    ("written_language = LanguageCode.ENGLISH if transcription_type == 'translate' else output_language",
     "0002: a translate's webhook language is English"),
    ("send_completion_webhook(file_path, subtitle_file_path, written_language, transcription_type)",
     "0002: the completion webhook reports the written language"),
]


def main() -> int:
    if not SUBGEN.exists():
        print(f"missing {SUBGEN}; run fork/apply.sh first", file=sys.stderr)
        return 2
    text = SUBGEN.read_text(encoding="utf-8")
    failed = 0
    for needle, what in CHECKS:
        ok = needle in text
        failed += not ok
        print(f"FORK VALIDATE: {'ok  ' if ok else 'FAIL'} {what}")
    ok = BACKEND.exists() and BACKEND.read_bytes() == (ROOT / "fork" / "parakeet_backend.py").read_bytes()
    failed += not ok
    print(f"FORK VALIDATE: {'ok  ' if ok else 'FAIL'} parakeet_backend.py copied into upstream/")
    print("FORK VALIDATE: all checks passed." if not failed else f"FORK VALIDATE: {failed} check(s) failed.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
