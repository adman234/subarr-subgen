#!/usr/bin/env python3
"""Real-model smoke test for the Parakeet backend (fork/parakeet_backend.py).

Downloads Parakeet TDT 0.6B v3 (int8), Silero VAD and Whisper tiny into
MODEL_ROOT, then transcribes a known English clip:

    python fork/parakeet-smoke.py <model_root> <english.wav>

Needs onnx-asr, onnxruntime, faster-whisper and ffmpeg (not the patched tree).
"""

import os
import re
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "."))

import parakeet_backend  # noqa: E402


def words_only(text: str) -> str:
    """Lowercase, punctuation-free text: Parakeet's punctuation varies with quantization."""
    return " ".join(re.sub(r"[^\w\s']", " ", text.lower()).split())


def run(model, wav, **kwargs):
    segments, info = model.transcribe(wav, **kwargs)
    segments = list(segments)
    return segments, info, " ".join(s.text.strip() for s in segments)


def main() -> None:
    root, wav = sys.argv[1], sys.argv[2]
    os.environ.pop("EAGER_MODEL_LOAD", None)
    # The same call subgen's start_model() makes; the hook routes it here.
    model = parakeet_backend.WhisperModel("tiny", download_root=root, device="cpu", compute_type="int8")

    t0 = time.time()
    segments, info, text = run(model, wav, language="en", task="transcribe", beam_size=5,
                               word_timestamps=True, vad_filter=True)
    print(text)
    guard = parakeet_backend.amx_guard()
    print(f"AMX guard: {guard}")
    if sys.platform.startswith("linux") and not os.getenv("PARAKEET_ALLOW_AMX"):
        assert guard == "installed", guard
    print(f"transcribed in {time.time() - t0:.1f}s (incl. download), language={info.language}, duration={info.duration:.1f}s")
    assert "ask not what your country can do for you" in words_only(text), text
    assert info.language == "en" and info.duration > 10
    words = [w for s in segments for w in s.words]
    assert words and all(w.end >= w.start for w in words)
    assert [w.start for w in words] == sorted(w.start for w in words)
    assert model._whisper is None, "Whisper must not load when the caller supplies the language"

    det = model.detect_language(parakeet_backend.to_waveform(wav))
    print(f"detect_language: {det[:2]}")
    assert det[0] == "en", det

    _s, auto_info, auto_text = run(model, wav, language=None)
    assert auto_info.language == "en" and "country" in auto_text.lower(), (auto_info.language, auto_text)

    fw_segments, fw_info = model.transcribe(wav, language="en", task="translate", beam_size=1)
    print(f"translate fallback via Whisper: {' '.join(s.text for s in fw_segments).strip()[:80]}")

    model.model.unload_model()
    assert model._asr is None and model._whisper is None

    # Second load must come from the completed local copy, not a new download.
    marker = os.path.join(root, "onnx-asr", "nemo-parakeet-tdt-0.6b-v3-int8", ".subgen-complete")
    assert os.path.isfile(marker), marker
    t1 = time.time()
    _s, _i, again = run(model, wav, language="en")
    assert "country" in again.lower()
    print(f"reload + transcribe from cache: {time.time() - t1:.1f}s")
    print("PARAKEET SMOKE: ok")


if __name__ == "__main__":
    main()
