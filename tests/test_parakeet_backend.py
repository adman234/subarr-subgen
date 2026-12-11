"""Unit tests for fork/parakeet_backend.py, with fake models.

The module is loaded straight from fork/, so these run without applying any
patches. Needs numpy; the ONNX Runtime tests also need onnxruntime.
scripts/parakeet-smoke.py covers the real models.
"""

import importlib.util
import io
import pathlib
import sys

import pytest

np = pytest.importorskip("numpy")

ROOT = pathlib.Path(__file__).resolve().parent.parent
BACKEND = ROOT / "fork" / "parakeet_backend.py"

spec = importlib.util.spec_from_file_location("parakeet_backend", BACKEND)
pb = importlib.util.module_from_spec(spec)
sys.modules["parakeet_backend"] = pb
spec.loader.exec_module(pb)


class _Seg:
    def __init__(self, start, end, text, tokens, timestamps):
        self.start, self.end, self.text = start, end, text
        self.tokens, self.timestamps = tokens, timestamps
        self.logprobs = [-0.1] * len(tokens)


class _FakeAsr:
    def recognize(self, wave, sample_rate):
        return iter([_Seg(0.5, 3.0, "Hello there.", [" Hello", " there", "."], [0.0, 0.4, 0.8])])


class _FakeWhisper:
    loaded = 0
    detect_calls = []

    def __init__(self):
        _FakeWhisper.loaded += 1

    def detect_language(self, audio=None, **kwargs):
        _FakeWhisper.detect_calls.append((len(audio), kwargs))
        return ("de", 0.9, [])

    def transcribe(self, audio, **kwargs):
        return ("whisper", kwargs.get("language"), kwargs.get("task"), kwargs.get("beam_size"))


def _model(**kw):
    _FakeWhisper.loaded = 0
    _FakeWhisper.detect_calls = []
    m = pb.ParakeetHybridModel(whisper_loader=_FakeWhisper, model_root="/nonexistent",
                               detect_seconds=30, detect_offset=90, **kw)
    m._asr = _FakeAsr()
    return m


def _consume(result):
    """What subgen does with a faster-whisper result: drain segments, read words."""
    segments, info = result
    segments = list(segments)
    words = [{"word": w.word.strip(), "start": w.start, "end": w.end} for s in segments for w in s.words]
    return segments, info, words


def test_words_group_subword_tokens_and_offset_by_segment():
    words = pb.words_from_segment(10.0, 14.0, [" Hello", ",", " wor", "ld", "."], [0.0, 0.4, 0.8, 1.0, 1.3], None)
    assert [w["word"] for w in words] == [" Hello,", " world."]
    assert words[0]["start"] == 10.0 and words[0]["end"] == 10.8
    assert words[1]["start"] == 10.8 and words[1]["end"] <= 14.0


def test_result_has_faster_whisper_shape():
    m = _model()
    segments, info, words = _consume(m.transcribe(np.zeros(16000 * 4, np.float32), language="en",
                                                  task="transcribe", beam_size=5, vad_filter=True,
                                                  word_timestamps=True))
    assert info.language == "en" and info.duration == 4.0
    assert len(segments) == 1 and segments[0].text.strip() == "Hello there."
    assert [w["word"] for w in words] == ["Hello", "there."]
    assert all(0 <= w.probability <= 1 for w in segments[0].words)
    assert segments[0].start == words[0]["start"] and segments[0].end >= words[-1]["end"]


def test_supplied_language_never_loads_whisper():
    m = _model()
    _consume(m.transcribe(np.zeros(16000 * 4, np.float32), language="en"))
    assert _FakeWhisper.loaded == 0


def test_missing_language_is_detected_then_transcribed_by_parakeet():
    m = _model()
    _segments, info, _words = _consume(m.transcribe(np.zeros(16000 * 200, np.float32), language=None))
    assert info.language == "de" and info.language_probability == 0.9
    assert _FakeWhisper.loaded == 1
    # The window starts at DETECT_LANGUAGE_OFFSET and lasts DETECT_LANGUAGE_LENGTH.
    assert _FakeWhisper.detect_calls[0][0] == 16000 * 30


def test_short_clip_detection_uses_its_last_window():
    assert pb.detect_start(40, 90, 30) == 10
    assert pb.detect_start(20, 90, 30) == 0
    assert pb.detect_start(200, 90, 30) == 90


def test_unsupported_language_and_translate_fall_back_to_whisper_with_kwargs():
    m = _model()
    assert m.transcribe(np.zeros(16000, np.float32), language="ja", beam_size=5) == ("whisper", "ja", "transcribe", 5)
    assert m.transcribe(np.zeros(16000, np.float32), language="en", task="translate") == ("whisper", "en", "translate", None)


def test_fallback_none_raises():
    m = _model(fallback="none")
    with pytest.raises(RuntimeError):
        m.transcribe(np.zeros(16000, np.float32), language="ja")


def test_detect_language_is_whispers():
    m = _model()
    assert m.detect_language(np.zeros(16000, np.float32))[0] == "de"
    assert _FakeWhisper.loaded == 1


def test_unload_drops_both_models():
    m = _model()
    m._ensure_whisper()
    m.model.unload_model()
    assert m._asr is None and m._whisper is None


def test_bytesio_input_is_read(monkeypatch):
    seen = {}

    def fake_decode(source, data):
        seen["source"], seen["data"] = source, data
        return np.zeros(16000, np.float32)

    monkeypatch.setattr(pb, "_ffmpeg_decode", fake_decode)
    buf = io.BytesIO(b"RIFFxxxx")
    buf.read()
    wave = pb.to_waveform(buf)
    assert seen == {"source": "pipe:0", "data": b"RIFFxxxx"} and len(wave) == 16000


def test_same_frame_tokens_stay_monotonic():
    # TDT repetition loop: every token stamped at the same frame.
    toks = [" a", " little", " bit", " of", " a", " little", " bit", "."]
    words = pb.words_from_segment(570.0, 581.4, toks, [9.9] * len(toks), [-0.1] * len(toks))
    assert all(a["end"] <= b["start"] for a, b in zip(words, words[1:]))
    assert all(w["end"] > w["start"] for w in words)


def test_overlapping_vad_segments_stay_monotonic():
    class _LoopAsr:
        def recognize(self, wave, sample_rate):
            toks = [" little", " bit", " of", " a", " little", " bit", "."]
            yield _Seg(570.0, 581.4, "x", toks, [9.9] * len(toks))
            yield _Seg(581.3, 583.0, "Okay.", [" Okay", "."], [0.0, 0.3])

    m = _model()
    m._asr = _LoopAsr()
    segments, _info, words = _consume(m.transcribe(np.zeros(16000, np.float32), language="en"))
    starts = [w["start"] for w in words]
    assert starts == sorted(starts)
    assert segments[1].start >= segments[0].end


def test_whisper_model_factory_keeps_subgens_arguments(monkeypatch, tmp_path):
    monkeypatch.delenv("EAGER_MODEL_LOAD", raising=False)
    m = pb.WhisperModel("tiny", download_root=str(tmp_path), device="cpu", compute_type="int8")
    assert isinstance(m, pb.ParakeetHybridModel)
    assert m.model_root == str(tmp_path) and m._asr is None and m._whisper is None
    assert m.model is m  # subgen's cleanup calls model.model.unload_model()


def test_eager_model_load_preloads_parakeet(monkeypatch, tmp_path):
    monkeypatch.setenv("EAGER_MODEL_LOAD", "true")
    loaded = []
    monkeypatch.setattr(pb.ParakeetHybridModel, "preload", lambda self: loaded.append(self))
    pb.WhisperModel("tiny", download_root=str(tmp_path))
    assert len(loaded) == 1


def test_detection_defaults_follow_subgens_env(monkeypatch):
    monkeypatch.delenv("DETECT_LANGUAGE_LENGTH", raising=False)
    monkeypatch.delenv("DETECT_LANGUAGE_OFFSET", raising=False)
    m = pb.ParakeetHybridModel(whisper_loader=lambda: None, model_root="/x")
    assert (m.detect_seconds, m.detect_offset) == (30, 90)
    subgen = (ROOT / "upstream" / "subgen.py")
    if subgen.exists():
        text = subgen.read_text(encoding="utf-8")
        assert "os.getenv('DETECT_LANGUAGE_LENGTH', 30)" in text
        assert "os.getenv('DETECT_LANGUAGE_OFFSET', 90)" in text


def test_onnx_arena_off_and_batch_one_by_default(monkeypatch, tmp_path):
    pytest.importorskip("onnxruntime")
    monkeypatch.delenv("PARAKEET_CPU_MEM_ARENA", raising=False)
    monkeypatch.delenv("PARAKEET_BATCH_SIZE", raising=False)
    m = pb.ParakeetHybridModel(whisper_loader=lambda: None, model_root=str(tmp_path))
    so = m._session_options()
    assert so.enable_cpu_mem_arena is False
    assert m.batch_size == 1


def test_onnx_memory_knobs_are_configurable(monkeypatch, tmp_path):
    pytest.importorskip("onnxruntime")
    monkeypatch.setenv("PARAKEET_CPU_MEM_ARENA", "true")
    monkeypatch.setenv("PARAKEET_BATCH_SIZE", "8")
    m = pb.ParakeetHybridModel(whisper_loader=lambda: None, model_root=str(tmp_path))
    assert m._session_options().enable_cpu_mem_arena is True
    assert m.batch_size == 8
