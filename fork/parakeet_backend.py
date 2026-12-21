"""Parakeet (onnx-asr, CPU) transcription backend for subgen. Fork-only file.

Selected with TRANSCRIBE_BACKEND=parakeet. Transcription runs NVIDIA Parakeet
TDT (default nemo-parakeet-tdt-0.6b-v3, int8) on the CPU through onnx-asr and
ONNX Runtime, so it uses no VRAM.

How it plugs into subgen (fork/patches/0001-parakeet-backend-hook.patch):
subgen's start_model() builds its global ``model`` with
``faster_whisper.WhisperModel(...)``. With TRANSCRIBE_BACKEND=parakeet the hook
makes that name resolve to this module, so the same call returns a
``ParakeetHybridModel`` instead. That object answers the parts of faster-whisper's
WhisperModel API subgen uses:

* ``transcribe(audio, **kwargs)`` returns ``(segments, info)`` like
  faster-whisper: a generator of segments with word timestamps, and an info
  object with ``language`` and ``duration``. subgen's own pipeline (progress,
  word extraction, subtitle segmentation, SRT/VTT/LRC writers, offsets) then
  runs unchanged.
* The language subgen passes in (Bazarr's ``language`` param, Plex/Jellyfin
  metadata, ...) is always used when present. Only when it is missing does the
  Whisper model (WHISPER_MODEL) detect it.
* Languages Parakeet cannot transcribe, and ``task=translate``, go to that
  Whisper model (PARAKEET_FALLBACK=whisper) or fail (PARAKEET_FALLBACK=none).
* ``detect_language(...)`` is Whisper's, so every detection endpoint works.
* ``model.model.unload_model()`` frees both models, so CLEAR_VRAM_ON_COMPLETE
  and MODEL_CLEANUP_DELAY unload them from RAM when subgen is idle.

Both models load lazily: Parakeet on the first transcription it handles, Whisper
only when detection or a fallback needs it. EAGER_MODEL_LOAD=true loads Parakeet
as soon as subgen creates the model (at startup and before each job).
"""

from __future__ import annotations

import ctypes
import gc
import io
import logging
import math
import os
import platform
import shutil
import struct
import subprocess
import sys
import threading
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Callable, Iterator

import numpy as np

SAMPLE_RATE = 16000

# Parakeet TDT 0.6B v3: the 25 European languages it was trained on.
PARAKEET_V3_LANGUAGES = frozenset({
    "bg", "hr", "cs", "da", "nl", "en", "et", "fi", "fr", "de", "el", "hu", "it",
    "lv", "lt", "mt", "pl", "pt", "ro", "sk", "sl", "es", "sv", "ru", "uk",
})
PARAKEET_V2_LANGUAGES = frozenset({"en"})

# A word's end is the next word's start, capped so a pause after the last word
# of a sentence does not stretch that word across the silence.
_MAX_WORD_DURATION_S = 1.5
_MIN_WORD_DURATION_S = 0.05
_COMPLETE_MARKER = ".subgen-complete"

# The Hugging Face revisions fork/parakeet-smoke.py was last run against. onnx-asr
# downloads a repo's newest files, and istupakov's repos change under it: on
# 2026-12-20 "Update INT8 decoder quantization" made v3 int8 transcribe garbage
# with onnx-asr 0.12.0. Move a pin only together with a passing smoke test.
# PARAKEET_MODEL_REVISION overrides the Parakeet model's pin ("main" = newest).
MODEL_REVISIONS = {
    "istupakov/parakeet-tdt-0.6b-v3-onnx": "676e7dfc730a954fba4463b3c03611ab513fa273",  # 2026-12-13
    "istupakov/parakeet-tdt-0.6b-v2-onnx": "5ac8d5d6b28c87dea37b33896e08e89bf2d352cb",  # 2026-12-13
    "istupakov/silero-vad-onnx": "4eb445749f1adca3812a6a971e870c7d344d733d",  # 2026-12-13
}
# onnx-asr's names for those repos (onnx_asr/resolver.py).
_MODEL_REPOS = {
    "nemo-parakeet-tdt-0.6b-v3": "istupakov/parakeet-tdt-0.6b-v3-onnx",
    "nemo-parakeet-tdt-0.6b-v2": "istupakov/parakeet-tdt-0.6b-v2-onnx",
    "silero": "istupakov/silero-vad-onnx",
}


def model_revision(name: str) -> str:
    """The pinned revision for an onnx-asr model name or repo id, '' when it follows the repo's newest files."""
    repo = _MODEL_REPOS.get(name, name)
    rev = MODEL_REVISIONS.get(repo, "")
    if name != "silero":
        rev = os.getenv("PARAKEET_MODEL_REVISION", "").strip() or rev
    return "" if rev == "main" else rev


@contextmanager
def _pinned_downloads(name: str):
    """While onnx-asr loads ``name``, its Hugging Face downloads of that repo use the pinned revision.

    onnx-asr has no revision argument; it calls huggingface_hub.snapshot_download and hf_hub_download
    (imported at call time), so both are wrapped here for that one repo.
    """
    rev = model_revision(name)
    repo = _MODEL_REPOS.get(name, name)
    if not rev:
        yield
        return
    import huggingface_hub as hub

    originals = {fn: getattr(hub, fn) for fn in ("snapshot_download", "hf_hub_download")}

    def pinned(fn):
        def call(repo_id, *args, **kwargs):
            if repo_id == repo:
                kwargs.setdefault("revision", rev)
            return fn(repo_id, *args, **kwargs)
        return call

    for attr, fn in originals.items():
        setattr(hub, attr, pinned(fn))
    try:
        yield
    finally:
        for attr, fn in originals.items():
            setattr(hub, attr, fn)


# --------------------------------------------------------------------------
# faster-whisper shaped result objects
# --------------------------------------------------------------------------

@dataclass
class Word:
    start: float
    end: float
    word: str
    probability: float


@dataclass
class Segment:
    id: int
    start: float
    end: float
    text: str
    words: list = field(default_factory=list)
    seek: int = 0
    tokens: list = field(default_factory=list)
    avg_logprob: float = 0.0
    compression_ratio: float = 1.0
    no_speech_prob: float = 0.0
    temperature: float = 0.0


@dataclass
class TranscriptionInfo:
    language: str | None
    language_probability: float
    duration: float
    duration_after_vad: float
    all_language_probs: list | None = None


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

def _normalize_language(language) -> str | None:
    if language is None:
        return None
    code = str(language).strip().lower().replace("_", "-").split("-")[0]
    if not code or code in ("none", "und", "unknown"):
        return None
    return code


def _env_bool(name: str, default: bool) -> bool:
    val = os.getenv(name)
    if val is None or not val.strip():
        return default
    return val.strip().lower() in ("1", "true", "yes", "on")


# ---- AMX guard ---------------------------------------------------------------------------------
# Some VMs on Intel CPUs with AMX (Sapphire/Emerald Rapids; GitHub's runners among
# them) grant a process AMX tile permission but do not restore the tile registers
# after a context switch. ONNX Runtime's AMX int8 GEMM then returns wrong numbers at
# random: Parakeet int8 turned the smoke test's clip into "And so my fellow. Yeah,
# What's your Yeah". microsoft/onnxruntime#33247, fixed in releases that need
# Python 3.11, while the image is Python 3.10 (onnxruntime 1.23.2).
# Before the first model loads, a seccomp filter makes the AMX permission request
# (arch_prctl ARCH_REQ_XCOMP_PERM) fail with EPERM, so ONNX Runtime (and
# CTranslate2's oneDNN for Whisper) use their AVX-512/AVX2 int8 kernels instead.
# Bare-metal hosts lose little; PARAKEET_ALLOW_AMX=true skips the guard.

_AMX_GUARD = {"state": ""}
_SYS_ARCH_PRCTL = 158
_SYS_SECCOMP = 317
_ARCH_GET_XCOMP_PERM = 0x1022
_ARCH_REQ_XCOMP_PERM = 0x1023
_XFEATURE_XTILEDATA = 18
_AUDIT_ARCH_X86_64 = 0xC000003E


def _amx_filter() -> bytes:
    """Classic BPF: arch_prctl(ARCH_REQ_XCOMP_PERM, ...) on x86-64 returns EPERM, everything else is allowed."""
    ld, jeq, ret = 0x20, 0x15, 0x06  # BPF_LD|W|ABS, BPF_JMP|JEQ|K, BPF_RET|K
    allow, eperm = 0x7FFF0000, 0x00050000 | 1  # SECCOMP_RET_ALLOW, SECCOMP_RET_ERRNO | EPERM
    prog = [
        (ld, 0, 0, 4),                          # A = seccomp_data.arch
        (jeq, 0, 5, _AUDIT_ARCH_X86_64),        # not x86-64: allow
        (ld, 0, 0, 0),                          # A = seccomp_data.nr
        (jeq, 0, 3, _SYS_ARCH_PRCTL),           # not arch_prctl: allow
        (ld, 0, 0, 16),                         # A = low 32 bits of args[0]
        (jeq, 0, 1, _ARCH_REQ_XCOMP_PERM),      # another arch_prctl: allow
        (ret, 0, 0, eperm),
        (ret, 0, 0, allow),
    ]
    return b"".join(struct.pack("=HBBI", *ins) for ins in prog)


def amx_guard() -> str:
    """Refuse AMX tile permission for this process (all threads) before ONNX Runtime asks for it.

    Returns the state, also logged once: "installed", "already-granted" (too late: something got AMX
    first), "allowed" (PARAKEET_ALLOW_AMX), "not-applicable" (not Linux x86-64) or "failed: <why>".
    """
    if _AMX_GUARD["state"]:
        return _AMX_GUARD["state"]
    state = _install_amx_guard()
    _AMX_GUARD["state"] = state
    log = logging.warning if state.startswith(("failed", "already")) else logging.info
    log(f"AMX guard: {state}")
    return state


def _install_amx_guard() -> str:
    if _env_bool("PARAKEET_ALLOW_AMX", False):
        return "allowed"
    if not sys.platform.startswith("linux") or platform.machine().lower() not in ("x86_64", "amd64"):
        return "not-applicable"
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        libc.syscall.restype = ctypes.c_long
        perm = ctypes.c_ulong(0)
        if libc.syscall(_SYS_ARCH_PRCTL, _ARCH_GET_XCOMP_PERM, ctypes.byref(perm)) == 0 \
                and perm.value & (1 << _XFEATURE_XTILEDATA):
            return "already-granted"
        if libc.prctl(38, 1, 0, 0, 0) != 0:  # PR_SET_NO_NEW_PRIVS, needed for an unprivileged filter
            return f"failed: no_new_privs errno {ctypes.get_errno()}"
        code = _amx_filter()
        buf = ctypes.create_string_buffer(code, len(code))

        class SockFprog(ctypes.Structure):
            _fields_ = [("len", ctypes.c_ushort), ("filter", ctypes.c_void_p)]

        fprog = SockFprog(len(code) // 8, ctypes.cast(buf, ctypes.c_void_p))
        # seccomp(SECCOMP_SET_MODE_FILTER, SECCOMP_FILTER_FLAG_TSYNC, ...): every thread, not just this one.
        if libc.syscall(_SYS_SECCOMP, 1, 1, ctypes.byref(fprog)) != 0:
            return f"failed: seccomp errno {ctypes.get_errno()}"
        return "installed"
    except (OSError, AttributeError) as e:
        return f"failed: {e}"


def _default_threads() -> int:
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        return max(1, os.cpu_count() or 1)


def supported_languages(model_name: str) -> frozenset[str]:
    """Languages the configured Parakeet model can transcribe."""
    override = os.getenv("PARAKEET_LANGUAGES", "").strip()
    if override:
        return frozenset(_normalize_language(c) for c in override.replace("|", ",").split(",") if c.strip())
    if "parakeet" in model_name and "v2" in model_name:
        return PARAKEET_V2_LANGUAGES
    return PARAKEET_V3_LANGUAGES


def detect_start(total_secs: float, offset: float, length: float) -> float:
    """Start of the language-detection window. Same rule as subgen's detect_start():
    the offset skips intro music, and a clip shorter than offset + length uses its
    last ``length`` seconds instead."""
    offset = max(0, offset or 0)
    if total_secs >= offset + length:
        return offset
    return max(0.0, total_secs - length)


def words_from_segment(seg_start: float, seg_end: float, tokens, timestamps, logprobs,
                       floor: float = 0.0) -> list[dict]:
    """Group onnx-asr subword tokens into word dicts.

    onnx-asr turns the SentencePiece word marker into a leading space, so a
    token starting with a space begins a new word. Token timestamps are
    relative to the VAD segment.

    Words are forced to be monotonic and non-overlapping (starting no earlier
    than ``floor`` / the previous word's end). The TDT decoder can stamp several
    tokens with the same frame (e.g. a repetition loop), and the minimum word
    duration would otherwise push a word's end past the next word's start.
    """
    tokens = tokens or []
    timestamps = timestamps or []
    logprobs = logprobs or []
    grouped: list[dict] = []
    for i, (tok, ts) in enumerate(zip(tokens, timestamps)):
        lp = logprobs[i] if i < len(logprobs) else 0.0
        if not grouped or tok.startswith(" "):
            grouped.append({"text": tok, "start": float(ts), "logprobs": [lp]})
        else:
            grouped[-1]["text"] += tok
            grouped[-1]["logprobs"].append(lp)

    words = []
    last_end = floor
    for j, g in enumerate(grouped):
        text = g["text"]
        if not text.strip():
            continue
        if not text.startswith(" "):
            text = " " + text
        start = max(seg_start + g["start"], last_end)
        next_start = seg_start + grouped[j + 1]["start"] if j + 1 < len(grouped) else seg_end
        end = min(next_start, start + _MAX_WORD_DURATION_S, seg_end)
        end = max(end, start + _MIN_WORD_DURATION_S)
        start, end = round(start, 3), round(end, 3)
        last_end = end
        prob = float(np.exp(np.mean(g["logprobs"]))) if g["logprobs"] else 1.0
        words.append({
            "word": text,
            "start": start,
            "end": end,
            "probability": min(max(prob, 0.0), 1.0),
        })
    return words


def to_waveform(audio, input_sr: int | None = None) -> np.ndarray:
    """Turn any audio form subgen passes to model.transcribe() into float32 16 kHz mono.

    subgen passes a file path, a BytesIO of an encoded file (WAV from a chosen
    audio track, an uploaded file), or a float32 16 kHz numpy array (raw PCM).
    """
    if isinstance(audio, np.ndarray):
        wave = audio
        if wave.dtype == np.int16:
            wave = wave.astype(np.float32) / 32768.0
        wave = wave.astype(np.float32, copy=False)
        if wave.ndim > 1:
            wave = wave.mean(axis=-1 if wave.shape[-1] <= 8 else 0)
        if input_sr and input_sr != SAMPLE_RATE:
            new_len = int(round(len(wave) * SAMPLE_RATE / input_sr))
            wave = np.interp(np.linspace(0, len(wave), new_len, endpoint=False),
                             np.arange(len(wave)), wave).astype(np.float32)
        return wave

    if isinstance(audio, (str, os.PathLike)):
        return _ffmpeg_decode(str(audio), None)
    if isinstance(audio, io.IOBase) or hasattr(audio, "read"):
        if hasattr(audio, "seek"):
            audio.seek(0)
        audio = audio.read()
    if isinstance(audio, (bytes, bytearray, memoryview)):
        data = bytes(audio)
        try:
            return _ffmpeg_decode("pipe:0", data)
        except RuntimeError:
            if input_sr:
                # Headerless s16le PCM.
                return to_waveform(np.frombuffer(data[: len(data) // 2 * 2], np.int16), input_sr)
            raise
    raise TypeError(f"Unsupported audio input type: {type(audio).__name__}")


def _ffmpeg_decode(source: str, data: bytes | None) -> np.ndarray:
    """Decode any audio/video ffmpeg understands to float32 16 kHz mono."""
    cmd = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-i", source,
           "-vn", "-sn", "-dn", "-f", "s16le", "-acodec", "pcm_s16le", "-ac", "1", "-ar", str(SAMPLE_RATE), "pipe:1"]
    proc = subprocess.run(cmd, input=data, capture_output=True, check=False)
    if proc.returncode != 0 or not proc.stdout:
        raise RuntimeError(f"ffmpeg could not decode audio: {proc.stderr.decode(errors='replace').strip()[-300:]}")
    return np.frombuffer(proc.stdout, np.int16).astype(np.float32) / 32768.0


# --------------------------------------------------------------------------
# the model
# --------------------------------------------------------------------------

class ParakeetHybridModel:
    """Parakeet for transcription; a Whisper model for detection and fallback."""

    def __init__(
        self,
        *,
        whisper_loader: Callable[[], object],
        model_root: str,
        model_name: str | None = None,
        quantization: str | None = None,
        threads: int | None = None,
        fallback: str | None = None,
        detect_seconds: int | None = None,
        detect_offset: int | None = None,
        max_segment_s: float | None = None,
    ):
        self._whisper_loader = whisper_loader
        self.model_root = model_root
        self.model_name = model_name or os.getenv("PARAKEET_MODEL", "nemo-parakeet-tdt-0.6b-v3")
        quant = quantization if quantization is not None else os.getenv("PARAKEET_QUANTIZATION", "int8")
        self.quantization = None if str(quant).strip().lower() in ("", "none", "fp32") else str(quant).strip().lower()
        env_threads = int(os.getenv("PARAKEET_THREADS", "0") or 0)
        self.threads = threads or env_threads or _default_threads()
        self.fallback = (fallback or os.getenv("PARAKEET_FALLBACK", "whisper")).strip().lower()
        # Same env names and defaults as subgen's detection settings.
        if detect_seconds is None:
            detect_seconds = int(os.getenv("DETECT_LANGUAGE_LENGTH", "30"))
        if detect_offset is None:
            detect_offset = int(os.getenv("DETECT_LANGUAGE_OFFSET", "90"))
        self.detect_seconds = max(1, int(detect_seconds))
        self.detect_offset = max(0, int(detect_offset))
        self.max_segment_s = float(max_segment_s or os.getenv("PARAKEET_MAX_SEGMENT_S", "20"))
        # onnx-asr defaults to 8 VAD segments per encoder call (8 x 20 s padded
        # batch). On CPU batching barely helps throughput but multiplies peak
        # activation memory, so default to 1.
        self.batch_size = max(1, int(os.getenv("PARAKEET_BATCH_SIZE", "1")))
        self.languages = supported_languages(self.model_name)

        self._lock = threading.RLock()
        self._asr = None
        self._whisper = None
        # subgen calls model.model.unload_model() on cleanup / config switch.
        self.model = self

    # ------------------------------------------------------------------ loading
    def _session_options(self):
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.intra_op_num_threads = self.threads
        so.inter_op_num_threads = 1
        # ORT's CPU arena grows to the largest batch it has seen and never gives
        # memory back; VAD batches change shape on every call, so it also
        # fragments. Off by default: RSS then tracks the current batch.
        so.enable_cpu_mem_arena = _env_bool("PARAKEET_CPU_MEM_ARENA", False)
        so.enable_mem_pattern = so.enable_cpu_mem_arena
        return so

    def _local_dir(self, name: str) -> str:
        suffix = f"-{self.quantization}" if self.quantization else ""
        safe = name.replace("/", "--")
        return os.path.join(self.model_root, "onnx-asr", f"{safe}{suffix}")

    @staticmethod
    def _load_into(target: str, load: Callable[[str], object], name: str = ""):
        """Load a model from ``target``, downloading it there first if needed.

        onnx-asr treats an existing directory as an offline model, so a download
        cut short would otherwise never be retried. Downloads go to a
        ``.partial`` directory that is only renamed once loading succeeded.
        The marker records the revision: a copy of another revision (or an older
        "ok" marker) is downloaded again, and kept if that download fails.
        """
        marker = os.path.join(target, _COMPLETE_MARKER)
        want = f"revision={model_revision(name) or 'main'}"
        have = ""
        if os.path.isfile(marker):
            with open(marker, encoding="utf-8") as f:
                have = f.read().strip()
            if have == want or (want == "revision=main" and have):
                return load(target)
        partial = target + ".partial"
        shutil.rmtree(partial, ignore_errors=True)
        os.makedirs(os.path.dirname(target), exist_ok=True)
        try:
            with _pinned_downloads(name):
                obj = load(partial)
        except Exception:
            shutil.rmtree(partial, ignore_errors=True)
            if not have:
                raise
            logging.warning(f"Could not download {name} ({want}); using the copy in {target} ({have})", exc_info=True)
            return load(target)
        if os.path.isdir(target):
            shutil.rmtree(target, ignore_errors=True)
        os.replace(partial, target)
        with open(marker, "w", encoding="utf-8") as f:
            f.write(want + "\n")
        return obj

    def _ensure_parakeet(self):
        amx_guard()
        with self._lock:
            if self._asr is not None:
                return self._asr
            import onnx_asr

            providers = ["CPUExecutionProvider"]
            logging.info(
                f"Loading Parakeet model {self.model_name} (quantization={self.quantization or 'fp32'}, "
                f"threads={self.threads}, batch={self.batch_size}) from {self._local_dir(self.model_name)}"
            )
            asr = self._load_into(
                self._local_dir(self.model_name),
                lambda path: onnx_asr.load_model(
                    self.model_name, path, quantization=self.quantization,
                    sess_options=self._session_options(), providers=providers,
                ),
                self.model_name,
            )
            vad = self._load_into(
                os.path.join(self.model_root, "onnx-asr", "silero-vad"),
                lambda path: onnx_asr.load_vad(
                    "silero", path, sess_options=self._session_options(), providers=providers,
                ),
                "silero",
            )
            # onnx-asr 0.13+ takes batch_size in recognize(), not in with_vad().
            self._asr = asr.with_vad(
                vad,
                max_speech_duration_s=self.max_segment_s,
                min_silence_duration_ms=float(os.getenv("PARAKEET_VAD_MIN_SILENCE_MS", "300")),
                speech_pad_ms=float(os.getenv("PARAKEET_VAD_SPEECH_PAD_MS", "100")),
                threshold=float(os.getenv("PARAKEET_VAD_THRESHOLD", "0.5")),
            ).with_timestamps()
            logging.info("Parakeet model loaded")
            return self._asr

    def _ensure_whisper(self):
        amx_guard()
        with self._lock:
            if self._whisper is None:
                logging.info("Loading Whisper model for language detection / fallback")
                self._whisper = self._whisper_loader()
            return self._whisper

    def preload(self) -> None:
        self._ensure_parakeet()

    def unload_model(self) -> None:
        with self._lock:
            if self._whisper is not None:
                try:
                    self._whisper.model.unload_model()
                except Exception as e:
                    logging.debug(f"Whisper unload: {e}")
            self._whisper = None
            self._asr = None
        gc.collect()
        logging.info("Parakeet backend: models unloaded")

    # ---------------------------------------------------------------- detection
    def detect_language(self, *args, **kwargs):
        """faster-whisper's detect_language(), on the Whisper model."""
        return self._ensure_whisper().detect_language(*args, **kwargs)

    def _detect_wave(self, wave: np.ndarray) -> tuple[str | None, float]:
        total = len(wave) / SAMPLE_RATE
        start = detect_start(total, self.detect_offset, self.detect_seconds)
        first = int(start * SAMPLE_RATE)
        clip = wave[first:first + self.detect_seconds * SAMPLE_RATE]
        if len(clip) == 0:
            return None, 0.0
        n_windows = max(1, min(10, math.ceil(len(clip) / SAMPLE_RATE / 30)))
        whisper = self._ensure_whisper()
        try:
            detected = whisper.detect_language(audio=clip, vad_filter=True, language_detection_segments=n_windows)
        except Exception as e:
            # vad_filter can leave nothing on music-only clips; retry without it.
            logging.debug(f"Language detection with VAD failed ({e}); retrying without VAD")
            detected = whisper.detect_language(audio=clip, language_detection_segments=n_windows)
        language, prob = detected[0], float(detected[1] or 0.0)
        logging.info(f"Whisper language detection: {language} (p={prob:.2f}, {len(clip) / SAMPLE_RATE:.0f}s)")
        return language, prob

    # ------------------------------------------------------------ transcription
    def transcribe(self, audio, language=None, task="transcribe", **kwargs):
        """faster-whisper's WhisperModel.transcribe(): returns (segments, info).

        Whisper-only kwargs (beam_size, vad_filter, SUBGEN_KWARGS, ...) are
        ignored by Parakeet and passed through unchanged to a Whisper fallback.
        """
        task = (task or "transcribe").lower()
        lang = _normalize_language(language)
        wave = to_waveform(audio)
        prob = 1.0

        if not lang and task == "transcribe":
            detected, prob = self._detect_wave(wave)
            lang = _normalize_language(detected)

        if task == "transcribe" and lang in self.languages:
            duration = len(wave) / SAMPLE_RATE
            info = TranscriptionInfo(language=lang, language_probability=prob,
                                     duration=duration, duration_after_vad=duration)
            return self._parakeet_segments(wave, lang), info

        reason = "translation requested" if task != "transcribe" else f"language '{lang}' not supported by {self.model_name}"
        if self.fallback != "whisper":
            raise RuntimeError(f"Parakeet backend cannot handle this file: {reason} (PARAKEET_FALLBACK={self.fallback})")
        logging.info(f"Parakeet: {reason}; falling back to Whisper")
        return self._ensure_whisper().transcribe(wave, language=lang, task=task, **kwargs)

    def _parakeet_segments(self, wave: np.ndarray, lang: str) -> Iterator[Segment]:
        asr = self._ensure_parakeet()
        total = len(wave) / SAMPLE_RATE
        last_end = 0.0
        count = 0
        for seg in asr.recognize(wave, sample_rate=SAMPLE_RATE, batch_size=self.batch_size):
            text = (seg.text or "").strip()
            if not text:
                continue
            words = words_from_segment(seg.start, seg.end, seg.tokens, seg.timestamps, seg.logprobs,
                                       floor=last_end)
            start = round(max(seg.start, last_end), 3)
            end = round(max(seg.end, start), 3)
            if words:
                start = words[0]["start"]
                end = max(words[-1]["end"], start)
            last_end = end
            yield Segment(id=count + 1, start=start, end=end, text=" " + text,
                          words=[Word(**w) for w in words])
            count += 1
        logging.info(f"Parakeet transcription complete: {count} segments, {total:.0f}s audio, language={lang}")


_announced = False


def WhisperModel(*args, **kwargs) -> ParakeetHybridModel:
    """Stand-in for faster_whisper.WhisperModel, called by subgen's start_model().

    The arguments are subgen's, for the Whisper model; they are kept for the
    lazy detection/fallback load. Parakeet models go under ``download_root``
    (subgen's MODEL_PATH) in ``onnx-asr/``.
    """
    def load_whisper():
        import faster_whisper

        return faster_whisper.WhisperModel(*args, **kwargs)

    hybrid = ParakeetHybridModel(whisper_loader=load_whisper,
                                 model_root=kwargs.get("download_root") or os.getenv("MODEL_PATH", "./models"))
    global _announced
    if not _announced:
        _announced = True
        whisper_name = args[0] if args else kwargs.get("model_size_or_path")
        logging.info(f"Backend: parakeet ({hybrid.model_name}, {hybrid.quantization or 'fp32'}, CPU, "
                     f"fallback={hybrid.fallback}); WHISPER_MODEL={whisper_name} is used for language "
                     f"detection and fallback only")
    if _env_bool("EAGER_MODEL_LOAD", False):
        hybrid.preload()
    return hybrid

