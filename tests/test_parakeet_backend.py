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
    # batch_size is required, as onnx-asr 0.13+ takes it here rather than in with_vad()
    def recognize(self, wave, sample_rate, batch_size):
        assert batch_size >= 1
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
        def recognize(self, wave, sample_rate, batch_size):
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


# ---- pinned model revisions -------------------------------------------------------------------

V3 = "istupakov/parakeet-tdt-0.6b-v3-onnx"


@pytest.fixture()
def fake_hub(monkeypatch):
    """A stand-in huggingface_hub that records the revision of every download."""
    import types
    calls = []
    hub = types.ModuleType("huggingface_hub")
    hub.snapshot_download = lambda repo_id, **kw: calls.append(("snapshot", repo_id, kw.get("revision")))
    hub.hf_hub_download = lambda repo_id, filename, **kw: calls.append(("file", repo_id, kw.get("revision")))
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    monkeypatch.delenv("PARAKEET_MODEL_REVISION", raising=False)
    return hub, calls


def _onnx_asr_like_load(path):
    """What onnx_asr.load_model does: import the hub functions at call time and download the repo."""
    from huggingface_hub import hf_hub_download, snapshot_download
    hf_hub_download(V3, "config.json", local_dir=path)
    snapshot_download(V3, local_dir=path)
    snapshot_download("someone/else", local_dir=path)
    pathlib.Path(path).mkdir(parents=True, exist_ok=True)
    return "model"


def test_every_parakeet_repo_is_pinned():
    for name in ("nemo-parakeet-tdt-0.6b-v3", "nemo-parakeet-tdt-0.6b-v2", "silero"):
        assert len(pb.model_revision(name)) == 40


def test_downloads_use_the_pinned_revision_for_that_repo_only(fake_hub, tmp_path):
    hub, calls = fake_hub
    snapshot = hub.snapshot_download
    target = str(tmp_path / "m")
    assert pb.ParakeetHybridModel._load_into(target, _onnx_asr_like_load, "nemo-parakeet-tdt-0.6b-v3") == "model"
    pin = pb.MODEL_REVISIONS[V3]
    assert calls == [("file", V3, pin), ("snapshot", V3, pin), ("snapshot", "someone/else", None)]
    assert hub.snapshot_download is snapshot  # restored
    assert (tmp_path / "m" / ".subgen-complete").read_text().strip() == f"revision={pin}"


def test_revision_override_and_main(fake_hub, monkeypatch, tmp_path):
    _hub, calls = fake_hub
    monkeypatch.setenv("PARAKEET_MODEL_REVISION", "abc123")
    assert pb.model_revision("nemo-parakeet-tdt-0.6b-v3") == "abc123"
    assert pb.model_revision("silero") == pb.MODEL_REVISIONS["istupakov/silero-vad-onnx"]
    monkeypatch.setenv("PARAKEET_MODEL_REVISION", "main")
    pb.ParakeetHybridModel._load_into(str(tmp_path / "m"), _onnx_asr_like_load, "nemo-parakeet-tdt-0.6b-v3")
    assert calls[0] == ("file", V3, None)


def _complete(tmp_path, text):
    target = tmp_path / "m"
    target.mkdir()
    (target / ".subgen-complete").write_text(text)
    return str(target)


def test_a_copy_of_the_pinned_revision_loads_without_download(fake_hub, tmp_path):
    _hub, calls = fake_hub
    target = _complete(tmp_path, f"revision={pb.MODEL_REVISIONS[V3]}\n")
    seen = []
    pb.ParakeetHybridModel._load_into(target, lambda p: seen.append(p), "nemo-parakeet-tdt-0.6b-v3")
    assert seen == [target] and calls == []


def test_an_older_copy_is_downloaded_again(fake_hub, tmp_path):
    target = _complete(tmp_path, "ok\n")  # written before revisions were pinned
    assert pb.ParakeetHybridModel._load_into(target, _onnx_asr_like_load, "nemo-parakeet-tdt-0.6b-v3") == "model"
    assert (tmp_path / "m" / ".subgen-complete").read_text().startswith("revision=")
    assert not (tmp_path / "m.partial").exists()


def test_a_failed_download_keeps_the_older_copy(fake_hub, tmp_path):
    target = _complete(tmp_path, "ok\n")
    seen = []

    def load(path):
        if path.endswith(".partial"):
            raise OSError("offline")
        seen.append(path)
        return "old"

    assert pb.ParakeetHybridModel._load_into(target, load, "nemo-parakeet-tdt-0.6b-v3") == "old"
    assert seen == [target] and (tmp_path / "m" / ".subgen-complete").read_text() == "ok\n"


def test_a_failed_first_download_raises(fake_hub, tmp_path):
    def load(path):
        raise OSError("offline")

    with pytest.raises(OSError):
        pb.ParakeetHybridModel._load_into(str(tmp_path / "m"), load, "nemo-parakeet-tdt-0.6b-v3")


# ---- AMX guard (microsoft/onnxruntime#33247) --------------------------------------------------

def test_amx_filter_is_eight_bpf_instructions():
    code = pb._amx_filter()
    assert len(code) == 8 * 8


def test_amx_guard_can_be_turned_off_and_runs_once(monkeypatch):
    monkeypatch.setitem(pb._AMX_GUARD, "state", "")
    monkeypatch.setenv("PARAKEET_ALLOW_AMX", "true")
    assert pb.amx_guard() == "allowed"
    monkeypatch.setenv("PARAKEET_ALLOW_AMX", "false")
    assert pb.amx_guard() == "allowed"  # decided once per process


def test_amx_guard_is_linux_x86_only(monkeypatch):
    monkeypatch.setitem(pb._AMX_GUARD, "state", "")
    monkeypatch.delenv("PARAKEET_ALLOW_AMX", raising=False)
    monkeypatch.setattr(pb.sys, "platform", "win32")
    assert pb.amx_guard() == "not-applicable"


@pytest.mark.skipif(not sys.platform.startswith("linux") or __import__("platform").machine() != "x86_64",
                    reason="seccomp filter is Linux x86-64 only")
def test_amx_guard_refuses_the_permission_request_in_every_thread():
    """In a child process (a seccomp filter cannot be removed): after the guard, asking for AMX tile data fails
    with EPERM, also from a thread started before the guard, and other arch_prctl calls still work."""
    import subprocess
    import textwrap
    code = textwrap.dedent(f"""
        import ctypes, importlib.util, sys, threading
        spec = importlib.util.spec_from_file_location("parakeet_backend", {str(BACKEND)!r})
        pb = importlib.util.module_from_spec(spec); sys.modules["parakeet_backend"] = pb; spec.loader.exec_module(pb)
        libc = ctypes.CDLL(None, use_errno=True)
        go, done, out = threading.Event(), threading.Event(), {{}}
        def early():
            go.wait()
            out["thread"] = (libc.syscall(158, 0x1023, 18), ctypes.get_errno())
            done.set()
        threading.Thread(target=early).start()
        print(pb.amx_guard())
        rc = libc.syscall(158, 0x1023, 18); err = ctypes.get_errno()
        go.set(); done.wait(5)
        perm = ctypes.c_ulong(0)
        print(rc, err, out["thread"], libc.syscall(158, 0x1022, ctypes.byref(perm)))
    """)
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60, check=False)
    assert r.returncode == 0, r.stderr
    state, result = r.stdout.splitlines()[:2]
    assert state == "installed", r.stdout
    assert result == "-1 1 (-1, 1) 0", result  # EPERM in this thread and the early one; ARCH_GET_XCOMP_PERM works
