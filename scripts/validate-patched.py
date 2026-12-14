#!/usr/bin/env python3
"""Validate that the patched upstream/subgen.py meets subarr's structural
contract. Runs after apply-patches.sh.

Gates, written against the 2026.12 port (patch rev v5.0), in order:
  1. compile() of the patched source, then AST signatures (reverse, ignore_forced)
  2. AST: gen_subtitles_queue reports a _queue_result(<outcome>) on every return
  3. text: TEXT_CHECKS needles present, ABSENT_CHECKS needles absent
  4. the launcher, the failed-load release, the config-switch lock, skip
     reasons and per-file task naming

Exits non-zero with a clear message on first failure. This is the
"would subarr-subgen actually work?" gate; a clean run means the image
is safe to build.

Mirrors update_subgen_v4.py's STEP 7 (compile) and STEP 8 (AST) gates.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
TARGET = REPO / "upstream" / "subgen.py"
LAUNCHER = REPO / "upstream" / "launcher.py"


def fail(msg: str) -> None:
    print(f"VALIDATE: FAIL — {msg}", file=sys.stderr)
    sys.exit(1)


def ok(msg: str) -> None:
    print(f"VALIDATE: ok — {msg}")


TEXT_CHECKS = [
    ("language_specific_kwargs", "patch 0001 (per-lang kwargs)"),
    ("--- [Startup] Eager model load check ---", "patch 0002 (eager-load)"),
    (
        "self._processing[task_id] = self._queued.pop(task_id,",
        "patch 0007 (DQ type-tracking)",
    ),
    ('@app.get("/queue")', "patch 0007 (/queue endpoint)"),
    (
        "from fastapi.responses import JSONResponse, StreamingResponse",
        "patch 0006 (JSONResponse import)",
    ),
    (
        '"walked": 0, "skipped": 0, "already_in_queue": 0, "no_audio": 0,',
        "patch 0004 (/batch outcome counts)",
    ),
    (
        'return JSONResponse(summary, status_code=200 if summary.get("walked", 0) else 404)',
        "patch 0004 (/batch JSONResponse)",
    ),
    ('@app.post("/config")', "patch 0022 (/config endpoint)"),
    (
        "\"runtime_config\": transcribe_backend != 'whispercpp',",
        "patch 0022 (runtime_config capability)",
    ),
    ("subarr_subgen_release_tag", "patch 0022 (release tag emission)"),
    (
        '"concurrent_transcriptions": concurrent_transcriptions',
        "patch 0023 (concurrent_transcriptions capability)",
    ),
    (
        '"request_ignore_forced": True',
        "patch 0024 (request_ignore_forced capability)",
    ),
    (
        "ignore_forced = ignore_forced_subtitles if ignore_forced_override is None else ignore_forced_override",
        "patch 0024 (per-request forced override logic)",
    ),
    ("def path_is_allowed", "patch 0025 (#13 containment helper)"),
    ("SUBGEN_PATH_ALLOWLIST", "patch 0025 (#13 containment allowlist env)"),
    ("if not path_is_allowed(audio_path):", "patch 0025 (#13 /asr containment)"),
    (
        'if not all(path_is_allowed(part) and path_is_allowed(path_mapping(part)) for part in directory.split("|")):',
        "patch 0025 (#13 /batch containment)",
    ),
    ("if not path_is_allowed(mapped):", "patch 0025 (#13 /detect containment)"),
    (
        "track: Union[int, None] = Query(default=None, ge=0, le=31)",
        "patch 0026 (#17 detect track param)",
    ),
    (
        '        if track is not None:\n            out_kwargs["map"] = f"0:a:{track}"',
        "patch 0026 (#17 per-track ffmpeg map)",
    ),
    ("model_load_lock = threading.RLock()", "patch 0027 (#6 swap RLock)"),
    (
        '        "model": whisper_model,\n        "compute_type": compute_type,',
        "patch 0027 (#6 live model in caps)",
    ),
    (
        '"detect_language_track": True',
        "patch 0027 (#17 detect_language_track capability)",
    ),
    ("def _perform_config_switch", "patch 0029 (#6 async switch fn)"),
    ("def _async_config_switch", "patch 0029 (#6 async switch thread)"),
    ("wait: bool = Query(default=True)", "patch 0029 (#6 /config wait param)"),
    (
        '"config_switch": _config_switch_snapshot(),',
        "patch 0029 (#6 /queue config_switch)",
    ),
    (
        "        return dict(_config_switch_state)",
        "patch 0029 (#6 the snapshot is a copy)",
    ),
    (
        "\"async_config\": transcribe_backend != 'whispercpp',",
        "patch 0029 (#6 async_config capability)",
    ),
    # patch 0048 (subarr#498). subarr must be able to SEE the effective skip
    # list, because audio_language_override substitutes into the skip check
    # rather than bypassing it, so forwarding a verified 'en' to an install
    # that skips English audio skips the file instead of transcribing it.
    (
        '"skip_audio_languages": [',
        "patch 0048 (#498 effective skip list advertised)",
    ),
    # patch 0050 (subarr#505). subarr must be able to SEE what this instance
    # can PRODUCE, not just what it will skip. Whisper writes one language
    # per job -- always English in translate mode -- so without this subarr
    # queues a row wanting a language this instance cannot make, forever.
    (
        '"transcribe_or_translate": transcribe_or_translate,',
        "patch 0050 (#505 output task advertised)",
    ),
    (
        '"subtitle_language_name": subtitle_language_name or "",',
        "patch 0050 (#505 output naming advertised)",
    ),
    (
        '"preferred_audio_languages": [',
        "patch 0062 (#633 preferred audio languages advertised)",
    ),
    (
        '"force_detected_language_to": force_detected_language_to.to_iso_639_1() or None,',
        "patch 0062 (#633 forced detected language advertised)",
    ),
    # The port carries one patch_rev line.
    # Update this needle with it.
    (
        "subarr_subgen_patch_rev = 'v5.1'",
        "patch 0072 (patch_rev v5.1)",
    ),
    # --- patch 0054 (#69: direct-task claim) ------------------------------
    # perform_model_cleanup() reads "is the system idle" and then unloads
    # the model, holding model_cleanup_lock across both. Incrementing
    # active_direct_tasks alone leaves a window between that read and the
    # unload in which a request runs against a model being torn down, which
    # surfaced as "No model replica is available in this thread" on live
    # Bazarr detect calls. The claim must take model_cleanup_lock, and BOTH
    # direct paths must go through it -- a re-port that keeps the helper but
    # restores a bare increment at either call site brings the race back.
    ("def direct_task_claim():", "patch 0054 (#69 direct-task claim exists)"),
    (
        "\n".join(
            [
                "    with model_cleanup_lock:",
                "        with active_direct_tasks_lock:",
                "            active_direct_tasks += 1",
            ]
        ),
        "patch 0054 (#69 claim excludes the cleanup)",
    ),
    (
        "        claim = direct_task_claim()\n        await asyncio.to_thread(claim.__enter__)",
        "patch 0054 (#69 /detect-language claims)",
    ),
    ("with direct_task_claim():", "patch 0054 (#69 robust detect claims)"),
    # --- patch 0039 (#458 follow-on: per-request bypass_skip) -------------
    # The bypass must reach should_skip_file. Every link in the chain is
    # asserted separately: a missing kwarg anywhere in
    # /batch -> transcribe_existing -> gen_subtitles_queue -> should_skip_file
    # silently falls back to the default False, so the endpoint accepts
    # bypass_skip=true, returns 200, and still skips the file. That reads to
    # the user as "the button does nothing" with no error anywhere.
    (
        "bypass_skip: bool = Query(default=False),",
        "patch 0039 (bypass_skip on /batch)",
    ),
    ("bypass_skip=bypass_skip,", "patch 0039 (threaded from /batch)"),
    (
        "bypass_skip: bool = False, **task_kwargs",
        "patch 0039 (gen_subtitles_queue accepts it)",
    ),
    (
        '        skip_options["bypass_skip"] = True',
        "patch 0039 (reaches should_skip_file)",
    ),
    (
        "audio_langs=audio_langs, **skip_options):",
        "patch 0039 (the skip options reach should_skip_file)",
    ),
    ("    if bypass_skip:", "patch 0039 (the early-out exists)"),
    ('"bypass_skip": True,', "patch 0039 (capability advertised)"),
    # --- patch 0037 (#458 image-based subs are not coverage) -------------
    # The env gate exists and defaults OFF. Image subs are the norm on DVD
    # and Blu-ray rips, so an accidental default-on would queue thousands
    # of unannounced transcriptions.
    (
        "ignore_image_subtitles = convert_to_bool(os.getenv('IGNORE_IMAGE_SUBTITLES', False))",
        "patch 0037 (#458 IGNORE_IMAGE_SUBTITLES env, default off)",
    ),
    # BOTH naming schemes are in the deny set. ffprobe says
    # 'hdmv_pgs_subtitle', PyAV says 'pgssub', and THIS code path reads
    # PyAV -- so a set carrying only the ffprobe spellings matches 1 of 4
    # and the whole patch becomes a silent no-op that still applies clean
    # and still passes every structural check. Assert the PyAV spellings
    # specifically: they are the ones that actually fire at runtime.
    ("'hdmv_pgs_subtitle', 'pgssub'", "patch 0037 (#458 PGS: both spellings)"),
    ("'dvd_subtitle', 'dvdsub'", "patch 0037 (#458 VobSub: both spellings)"),
    ("'dvb_subtitle', 'dvbsub'", "patch 0037 (#458 DVB: both spellings)"),
    # The internal (embedded stream) check consults the codec.
    (
        "if ignore_image_subtitles and is_image_subtitle_codec(stream.get('codec_name')):",
        "patch 0037 (#458 internal check reads the codec)",
    ),
    # The external (sidecar) check consults the filename.
    (
        "if ignore_image_subtitles and is_image_subtitle_file(os.path.join(video_folder, file_name)):",
        "patch 0037 (#458 external check screens sidecars)",
    ),
    # Reported as the RUNTIME value so subarr can tell an actionable gap
    # from an un-fillable one (the #79 precedent).
    (
        '"ignore_image_subtitles": bool(ignore_image_subtitles),',
        "patch 0037 (#458 runtime capability exposed)",
    ),
    # patch 0041 (subarr#483). Upstream excludes forced EMBEDDED tracks and
    # says why in its own docstring, but never screened SIDECARS, so a
    # .en.forced.srt counted as full English coverage and the file was
    # skipped forever. Assert the sidecar screen specifically: the embedded
    # half already existed and would mask a dropped patch.
    (
        'any(part.lower() == "forced" for part in subtitle_parts)',
        "patch 0041 (#483 external check screens forced sidecars)",
    ),
    # The per-request override must reach the sidecar check too, or a caller
    # can bypass forced-exclusion for embedded tracks and silently not for
    # external ones.
    (
        "only_match_subgen_subtitles=only_match_subgen_subtitles, ignore_forced_override=ignore_forced_override",
        "patch 0041 (#483 override reaches the external check)",
    ),
    # patch 0065 (subarr#669). /batch carries the per-reason breakdown, and
    # check 4 says which copy (embedded or sidecar) matched.
    (
        '"pending_language_detect": 0, "skip_reasons": {}}',
        "patch 0065 (#669 /batch reports skip_reasons)",
    ),
    (
        "_target_sub_internal.set(bool(internal))",
        "patch 0065 (#669 check 4 names embedded vs sidecar)",
    ),
    ('"model_load": _model_load_snapshot(),', "patch 0002 (/queue model_load)"),
    (
        "def start_startup_model_check():",
        "patch 0002 (the startup load runs on a thread)",
    ),
    ("def _empty_torch_cuda_cache() -> bool:", "patch 0070 (no-torch cache helper)"),
    ('        if e.name != "torch":', "patch 0070 (only an absent torch is silent)"),
    (
        "    with model_cleanup_lock:\n        pass\n",
        "patch 0071 (start_model waits for a cleanup that is unloading)",
    ),
    ("def _runtime_models() -> tuple:", "patch 0072 (#691 runtime model names)"),
    (
        "\"runtime_models\": list(_runtime_models()) if transcribe_backend != 'whispercpp' else [],",
        "patch 0072 (#691 /queue runtime_models)",
    ),
]

ABSENT_CHECKS = [
    ("stable_whisper", "stable-ts is gone (no stable_whisper anywhere)"),
    ("_ALLOWED_RUNTIME_MODELS", "patch 0072 replaced the fixed model allowlist"),
]


def check_text(code: str) -> None:
    for needle, label in TEXT_CHECKS:
        if needle not in code:
            fail(f"text: missing — {label} (needle: {needle!r})")
        ok(label)
    for needle, label in ABSENT_CHECKS:
        if needle in code:
            fail(f"text: present — {label} (needle: {needle!r})")
        ok(label)


def fn_args(tree, name):
    for n in ast.walk(tree):
        if isinstance(n, ast.FunctionDef) and n.name == name:
            return [a.arg for a in n.args.args]
    return None


def validate_queue_outcomes(tree) -> None:
    """Patch 0004: every return of gen_subtitles_queue reports _queue_result(<outcome>)."""
    fn = next(
        (
            n
            for n in ast.walk(tree)
            if isinstance(n, ast.FunctionDef) and n.name == "gen_subtitles_queue"
        ),
        None,
    )
    if fn is None:
        fail("gen_subtitles_queue() not found - patch 0004")
    outcomes = set()
    stack = list(fn.body)
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            continue
        if isinstance(node, ast.Return):
            v = node.value
            if not (
                isinstance(v, ast.Call)
                and isinstance(v.func, ast.Name)
                and v.func.id == "_queue_result"
                and v.args
                and isinstance(v.args[0], ast.Constant)
                and isinstance(v.args[0].value, str)
            ):
                fail(
                    f"gen_subtitles_queue() returns without _queue_result(<outcome>) "
                    f"at line {node.lineno} - patch 0004"
                )
            outcomes.add(v.args[0].value)
        stack.extend(ast.iter_child_nodes(node))
    missing = {
        "already_active",
        "no_audio",
        "skipped",
        "detect_pending",
        "queued",
    } - outcomes
    if missing:
        fail(
            f"gen_subtitles_queue() never reports outcome(s) {sorted(missing)} - patch 0004"
        )
    ok("gen_subtitles_queue reports an outcome on every return")


def validate_launcher() -> None:
    """Patch 0044: this fork must never re-download its own code at runtime.

    Upstream's launcher fetches subgen.py / launcher.py / language_code.py from
    McCloudS/subgen at container start, which silently replaces the entire patch
    stack with vanilla code while the image tag and OCI labels still advertise a
    patch rev (coaxk/subarr-subgen#59).

    The real contract here is an ABSENCE (no download call survives), and an
    absence check is exactly the kind that can pass while measuring nothing. So
    it is paired with three positives: a guard that is defined but never called,
    or a launch target that BRANCH can still rename, would each leave the
    download reachable while the absence assertion stayed green.
    """
    if not LAUNCHER.is_file():
        fail(f"{LAUNCHER} not found - did you run apply-patches.sh?")
    code = LAUNCHER.read_text(encoding="utf-8")

    try:
        compile(code, str(LAUNCHER), "exec")
    except SyntaxError as e:
        fail(f"launcher.py compile() failed: {e}")
    ok("launcher.py compile() passed")

    tree = ast.parse(code)

    # Positive 1: the guard exists.
    if not any(
        isinstance(n, ast.FunctionDef) and n.name == "warn_self_update_disabled"
        for n in ast.walk(tree)
    ):
        fail("launcher.py has no warn_self_update_disabled() - patch 0044 not landed")
    ok("patch 0044 (warn_self_update_disabled defined)")

    # Positive 2: and it is actually CALLED. A defined-but-unwired guard would
    # satisfy the assertion above while doing nothing at runtime.
    if not any(
        isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id == "warn_self_update_disabled"
        for n in ast.walk(tree)
    ):
        fail("warn_self_update_disabled() is defined but never called - patch 0044")
    ok("patch 0044 (warn_self_update_disabled wired into main)")

    # Positive 3: the launch target is a literal. BRANCH=<name> renames it to
    # subgen-<name>.py upstream, which this image does not contain, and that
    # re-arms the download-if-missing arm with no opt-in from the operator.
    if 'subgen_script_to_run = "subgen.py"' not in code:
        fail("subgen_script_to_run is not pinned to a literal subgen.py - patch 0044")
    ok("patch 0044 (launch target pinned to the baked subgen.py)")

    # Positive 4 (patch 0046): --install is reported like the other inputs.
    if "getattr(args, 'install', False)" not in code:
        fail("--install is not reported by self_update_requests() - patch 0046")
    ok("patch 0046 (--install reported as an ignored input)")

    # ── The contract itself ──────────────────────────────────────────────
    # As of patch 0046 this fork downloads NOTHING at runtime, so the gate is
    # simply that download_from_github has zero call sites. That is strictly
    # stronger than the filename allow-list this replaced, which could only
    # catch the three names it happened to know about and let requirements.txt
    # through because it was passed by variable rather than as a literal.
    callers = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id == "download_from_github"
    ]
    if callers:
        fail(
            "launcher.py still downloads at runtime, %d call site(s) at line(s) %s"
            " - patch 0044/0046 not landed"
            % (len(callers), ", ".join(str(n.lineno) for n in callers))
        )
    ok("patch 0044/0046 (download_from_github has zero call sites)")

    # And nothing re-resolves the pinned dependency set at runtime either.
    installers = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id == "install_packages_from_requirements"
    ]
    if installers:
        fail(
            "launcher.py still pip-installs at runtime (line %s) - patch 0046 not landed"
            % ", ".join(str(n.lineno) for n in installers)
        )
    ok("patch 0046 (no runtime pip install over the pinned deps)")


def handler_calls(node, callee):
    """True when an `except` handler somewhere under `node` calls `callee`."""
    for h in ast.walk(node):
        if isinstance(h, ast.ExceptHandler):
            for sub in ast.walk(h):
                if (
                    isinstance(sub, ast.Call)
                    and isinstance(sub.func, ast.Name)
                    and sub.func.id == callee
                ):
                    return True
    return False


def validate_failed_load_release(tree) -> None:
    """Patch 0058 (#77): a failed model load must hand its CUDA pool memory back.

    CTranslate2's cuda_malloc_async allocator returns freed memory to the
    driver only at the next synchronisation, so a load that fails with OOM
    leaves the VRAM held on an idle server. The helper has to run from the
    FAILURE path of start_model() (every runtime load, including the /config
    swap and its rollback). The startup load goes through start_model() too, so
    its failure path is the same handler.
    """
    name = "release_cuda_pool_after_failed_load"
    if not any(
        isinstance(n, ast.FunctionDef) and n.name == name for n in ast.walk(tree)
    ):
        fail(f"{name}() is not defined - patch 0058 not landed")
    start_model = next(
        (
            n
            for n in ast.walk(tree)
            if isinstance(n, ast.FunctionDef) and n.name == "start_model"
        ),
        None,
    )
    if start_model is None or not handler_calls(start_model, name):
        fail(
            f"start_model() does not call {name}() from an except handler - patch 0058"
        )
    main_blocks = [
        n
        for n in tree.body
        if isinstance(n, ast.If)
        and isinstance(n.test, ast.Compare)
        and isinstance(n.test.left, ast.Name)
        and n.test.left.id == "__name__"
    ]
    startup = next(
        (
            n
            for n in ast.walk(tree)
            if isinstance(n, ast.FunctionDef) and n.name == "startup_model_check"
        ),
        None,
    )
    if startup is None or not any(
        isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id == "start_model"
        for n in ast.walk(startup)
    ):
        fail("startup_model_check() does not load through start_model() - patch 0058")
    if not any(
        isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id == "start_startup_model_check"
        for b in main_blocks
        for n in ast.walk(b)
    ):
        fail("the main block does not start the startup model check - patch 0002")
    ok("patch 0058 (#77 failed loads release the CUDA pool, both load sites)")


def validate_config_switch_lock(tree) -> None:
    """Patch 0027: the /config switch and every model load hold model_load_lock."""
    for name in ("_config_switch_locked", "start_model"):
        fn = next(
            (
                n
                for n in ast.walk(tree)
                if isinstance(n, ast.FunctionDef) and n.name == name
            ),
            None,
        )
        held = fn is not None and any(
            isinstance(n, ast.With)
            and any(
                isinstance(i.context_expr, ast.Name)
                and i.context_expr.id == "model_load_lock"
                for i in n.items
            )
            for n in ast.walk(fn)
        )
        if not held:
            fail(f"{name}() does not hold model_load_lock in a with block - patch 0027")
    ok("patch 0027 (#6 the switch and every load hold model_load_lock)")


def validate_skip_reasons(tree) -> None:
    """Patch 0065 (subarr#669): every should_skip_file skip records WHY.

    /batch reports skip_reasons so subarr can tell an embedded-subtitle skip
    (benign) from an audio-language skip. A branch that returns a bare True
    skips without a reason and subarr files it as "unknown" again. Upstream
    adds skip rules over time, so this gate makes a re-port that brings in a
    new bare `return True` fail loudly instead of silently degrading.
    """
    fn = next(
        (
            n
            for n in ast.walk(tree)
            if isinstance(n, ast.FunctionDef) and n.name == "should_skip_file"
        ),
        None,
    )
    if fn is None:
        fail("should_skip_file() not found - patch 0065")
    bare = [
        n.lineno
        for n in ast.walk(fn)
        if isinstance(n, ast.Return)
        and isinstance(n.value, ast.Constant)
        and n.value.value is True
    ]
    if bare:
        fail(
            f"should_skip_file() has a bare `return True` at line(s) {bare}: tag it with _skip_because(<reason>) - patch 0065"
        )
    tagged = [
        n
        for n in ast.walk(fn)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id == "_skip_because"
    ]
    if len(tagged) < 11:
        fail(
            f"should_skip_file() tags only {len(tagged)} skip branches, expected at least 11 - patch 0065"
        )
    ok(
        f"patch 0065 (#669 every should_skip_file skip carries a reason, {len(tagged)} branches)"
    )


def validate_task_naming(tree) -> None:
    """Patch 0067 (coaxk/subarr-subgen#89): naming and skip checks follow the per-file task.

    The WORK already used the per-file task, but the naming helper,
    name_subtitle, should_skip_file and the language-detection hop still read
    the global transcribe_or_translate. A per-request task then wrote the right
    text under the wrong language name (or skipped the wrong sidecar). Every
    link in that chain is asserted separately: any one reverted leaves the
    output misnamed while the transcription itself still looks correct.
    """
    names = [
        "define_subtitle_language_naming",
        "name_subtitle",
        "should_skip_file",
        "gen_subtitles",
        "gen_subtitles_queue",
        "detect_language_task",
        "_effective_task",
    ]
    found = {}
    for n in ast.walk(tree):
        if isinstance(n, ast.FunctionDef) and n.name in names:
            found.setdefault(n.name, n)
    missing = [name for name in names if name not in found]
    if missing:
        fail(f"missing function(s) {missing} - patch 0067")

    for name in (
        "define_subtitle_language_naming",
        "name_subtitle",
        "should_skip_file",
    ):
        params = found[name].args.args + found[name].args.kwonlyargs
        if not any(a.arg == "task" for a in params):
            fail(f"{name}() has no `task` parameter - patch 0067")

    for name in ("define_subtitle_language_naming", "should_skip_file"):
        for sub in ast.walk(found[name]):
            if (
                isinstance(sub, ast.Compare)
                and isinstance(sub.left, ast.Name)
                and sub.left.id == "transcribe_or_translate"
            ):
                fail(
                    f"{name}() compares the global transcribe_or_translate directly "
                    f"at line {sub.lineno} - patch 0067"
                )

    def calls(fn_node, callee):
        return [
            n
            for n in ast.walk(fn_node)
            if isinstance(n, ast.Call)
            and isinstance(n.func, ast.Name)
            and n.func.id == callee
        ]

    def has_task_kw(call, value_name):
        return any(
            kw.arg == "task"
            and isinstance(kw.value, ast.Name)
            and kw.value.id == value_name
            for kw in call.keywords
        )

    for call in calls(found["gen_subtitles"], "name_subtitle"):
        if not has_task_kw(call, "transcription_type"):
            fail(
                f"gen_subtitles() calls name_subtitle() without task=transcription_type "
                f"at line {call.lineno} - patch 0067"
            )

    def spreads_task_options(call):
        spreads = any(
            kw.arg is None
            and isinstance(kw.value, ast.Name)
            and kw.value.id == "skip_options"
            for kw in call.keywords
        )
        if not spreads:
            return False
        return any(
            isinstance(a, ast.Assign)
            and len(a.targets) == 1
            and isinstance(a.targets[0], ast.Subscript)
            and isinstance(a.targets[0].value, ast.Name)
            and a.targets[0].value.id == "skip_options"
            and isinstance(a.targets[0].slice, ast.Constant)
            and a.targets[0].slice.value == "task"
            and isinstance(a.value, ast.Name)
            and a.value.id == "transcription_type"
            for a in ast.walk(found["gen_subtitles_queue"])
        )

    for call in calls(found["gen_subtitles_queue"], "should_skip_file"):
        if not (has_task_kw(call, "transcription_type") or spreads_task_options(call)):
            fail(
                f"gen_subtitles_queue() calls should_skip_file() without "
                f"task=transcription_type at line {call.lineno} - patch 0067"
            )
    for call in calls(found["should_skip_file"], "name_subtitle"):
        if not has_task_kw(call, "task"):
            fail(
                f"should_skip_file() calls name_subtitle() without task=task "
                f"at line {call.lineno} - patch 0067"
            )

    for call in calls(found["name_subtitle"], "define_subtitle_language_naming"):
        if not has_task_kw(call, "task"):
            fail(
                f"name_subtitle() calls define_subtitle_language_naming() without "
                f"task=task at line {call.lineno} - patch 0067"
            )

    task_dicts = 0
    for sub in ast.walk(found["gen_subtitles_queue"]):
        if not isinstance(sub, ast.Dict):
            continue
        for key, value in zip(sub.keys, sub.values):
            if (
                isinstance(key, ast.Constant)
                and key.value == "transcribe_or_translate"
                and isinstance(value, ast.Name)
                and value.id == "transcription_type"
            ):
                task_dicts += 1
    if task_dicts < 2:
        fail(
            f"gen_subtitles_queue() carries the per-file task in only {task_dicts} "
            f"task dict(s), expected 2 (detect + transcribe) - patch 0067"
        )
    ok("patch 0067 (#89 naming and skip checks follow the per-file task)")


def main() -> int:
    if not TARGET.is_file():
        fail(f"{TARGET} not found — did you run apply-patches.sh?")
    code = TARGET.read_text(encoding="utf-8")

    # Gate 1: compile
    try:
        compile(code, str(TARGET), "exec")
    except SyntaxError as e:
        fail(f"compile() failed: {e}")
    ok("compile() passed")

    tree = ast.parse(code)

    # Gate 2-4: function signatures + returns
    te_args = fn_args(tree, "transcribe_existing")
    if not te_args or "reverse" not in te_args:
        fail(f"transcribe_existing missing 'reverse' arg (got {te_args})")
    ok(f"transcribe_existing{tuple(te_args)} has reverse")

    ba_args = fn_args(tree, "batch")
    if not ba_args or "reverse" not in ba_args:
        fail(f"batch() missing 'reverse' arg (got {ba_args})")
    ok(f"batch{tuple(ba_args)} has reverse")

    # Gate: patch 0024 (per-request ignore_forced threading)
    if "ignore_forced" not in (ba_args or []):
        fail(
            f"batch() missing 'ignore_forced' arg (got {ba_args}) — patch 0024 not landed"
        )
    ok("batch() has ignore_forced (patch 0024)")

    ssf_args = fn_args(tree, "should_skip_file")
    if not ssf_args or "ignore_forced_override" not in ssf_args:
        fail(
            f"should_skip_file missing 'ignore_forced_override' (got {ssf_args}) — patch 0024"
        )
    ok("should_skip_file has ignore_forced_override (patch 0024)")

    hisl_args = fn_args(tree, "has_internal_subtitle_in_language")
    if not hisl_args or "ignore_forced_override" not in hisl_args:
        fail(
            f"has_internal_subtitle_in_language missing 'ignore_forced_override' (got {hisl_args}) — patch 0024"
        )
    ok("has_internal_subtitle_in_language has ignore_forced_override (patch 0024)")

    validate_queue_outcomes(tree)

    check_text(code)

    validate_launcher()
    validate_failed_load_release(tree)
    validate_config_switch_lock(tree)
    validate_skip_reasons(tree)
    validate_task_naming(tree)

    print()
    print("VALIDATE: all gates passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
