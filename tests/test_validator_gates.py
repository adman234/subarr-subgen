"""Each gate in scripts/validate-patched.py must pass on the ported tree and must
fire when the thing it guards is removed.

The patched source is read from PATCHED_SUBGEN_DIR when set, else <repo>/upstream.
When it is absent the whole module is skipped.
"""

from __future__ import annotations

import ast
import importlib.util
import os
import shutil
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
PATCHED_DIR = Path(os.environ.get("PATCHED_SUBGEN_DIR") or (REPO / "upstream"))
_SUBGEN = PATCHED_DIR / "subgen.py"
_LAUNCHER = PATCHED_DIR / "launcher.py"


def _no_patched_tree(reason: str) -> None:
    # A developer checkout without the patches applied may skip. CI may not:
    # there the patched tree is the thing under test, and a skip would be a hole.
    if os.environ.get("CI"):
        raise RuntimeError(f"{reason}: run scripts/apply-patches.sh")
    pytest.skip(reason, allow_module_level=True)


if not _SUBGEN.is_file():
    _no_patched_tree(f"no patched subgen.py in {PATCHED_DIR}")
PATCHED = _SUBGEN.read_text(encoding="utf-8")
if "subarr_subgen_patch_rev" not in PATCHED:
    _no_patched_tree(
        f"{_SUBGEN} is not a patched subgen.py (no subarr_subgen_patch_rev)"
    )
if not _LAUNCHER.is_file():
    _no_patched_tree(f"no launcher.py in {PATCHED_DIR}")

_spec = importlib.util.spec_from_file_location(
    "validate_patched", REPO / "scripts" / "validate-patched.py"
)
vp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(vp)


def mutate(old: str, new: str, code: str = PATCHED, count: int = -1) -> str:
    assert old in code, f"mutation anchor not found: {old!r}"
    mutated = code.replace(old, new, count)
    assert mutated != code, "mutation changed nothing"
    return mutated


def mutate_in_function(name: str, old: str, new: str) -> str:
    """Replace `old` only on the lines of `def name`."""
    tree = ast.parse(PATCHED)
    fn = next(
        n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name
    )
    lines = PATCHED.splitlines(keepends=True)
    body = "".join(lines[fn.lineno - 1 : fn.end_lineno])
    new_body = mutate(old, new, body)
    mutated = (
        "".join(lines[: fn.lineno - 1]) + new_body + "".join(lines[fn.end_lineno :])
    )
    assert mutated != PATCHED
    return mutated


@pytest.fixture
def run(tmp_path, monkeypatch, capsys):
    def _run(code=None, launcher=None):
        target = tmp_path / "subgen.py"
        target.write_text(
            PATCHED if code is None else code, encoding="utf-8", newline="\n"
        )
        lau = tmp_path / "launcher.py"
        if launcher is None:
            shutil.copyfile(_LAUNCHER, lau)
        else:
            lau.write_text(launcher, encoding="utf-8", newline="\n")
        monkeypatch.setattr(vp, "TARGET", target)
        monkeypatch.setattr(vp, "LAUNCHER", lau)
        capsys.readouterr()
        try:
            rc = vp.main()
        except SystemExit as e:
            rc = e.code
        return rc, capsys.readouterr().err

    return _run


def test_v1_ported_tree_passes(run):
    rc, err = run()
    assert rc == 0
    assert "FAIL" not in err


@pytest.mark.parametrize(
    "needle,label", vp.TEXT_CHECKS, ids=[label for _, label in vp.TEXT_CHECKS]
)
def test_v2_every_text_needle_is_live(needle, label, capsys):
    mutated = mutate(needle, "")
    capsys.readouterr()
    with pytest.raises(SystemExit):
        vp.check_text(mutated)
    err = capsys.readouterr().err
    assert "text: missing" in err
    assert label in err


def test_v4_absent_needle_comes_back(capsys):
    capsys.readouterr()
    with pytest.raises(SystemExit):
        vp.check_text(PATCHED + "\nimport stable_whisper\n")
    assert "text: present" in capsys.readouterr().err


def test_v5_bare_return(run):
    rc, err = run(
        mutate('return _queue_result("skipped", False)', "return False", count=1)
    )
    assert rc == 1
    assert "returns without _queue_result" in err


def test_v6_outcome_never_reported(run):
    rc, err = run(
        mutate('_queue_result("no_audio", False)', '_queue_result("skipped", False)')
    )
    assert rc == 1
    assert "never reports outcome(s) ['no_audio']" in err


def test_v7_handler_call_gone_from_start_model(run):
    rc, err = run(
        mutate(
            "                release_cuda_pool_after_failed_load()  # [PATCH 0058]\n",
            "                pass\n",
        )
    )
    assert rc == 1
    assert "start_model() does not call" in err


def test_v8_startup_check_loads_some_other_way(run):
    rc, err = run(
        mutate_in_function(
            "startup_model_check", "        start_model()\n", "        pass\n"
        )
    )
    assert rc == 1
    assert "does not load through start_model()" in err


def test_v9_main_block_does_not_start_it(run):
    rc, err = run(
        mutate("    start_startup_model_check()  # [PATCH 0002]\n", "    pass\n")
    )
    assert rc == 1
    assert "main block does not start" in err


def test_v10_switch_lets_go_of_lock(run):
    rc, err = run(
        mutate(
            "    with model_load_lock:  # [PATCH 0027] no other thread loads a model during the switch",
            "    if True:",
        )
    )
    assert rc == 1
    assert "_config_switch_locked() does not hold model_load_lock" in err


def test_v10b_load_lets_go_of_lock(run):
    rc, err = run(
        mutate_in_function(
            "start_model", "    with model_load_lock:\n", "    if True:\n"
        )
    )
    assert rc == 1
    assert "start_model() does not hold model_load_lock" in err


_TASK_LINE = '        skip_options["task"] = transcription_type\n'
_CALL_TAIL = "audio_langs=audio_langs, **skip_options):"


def test_v11_task_never_enters_options(run):
    rc, err = run(mutate(_TASK_LINE, "        pass\n"))
    assert rc == 1
    assert "without task=transcription_type" in err


def test_v11b_options_carry_other_value(run):
    rc, err = run(
        mutate(_TASK_LINE, '        skip_options["task"] = transcribe_or_translate\n')
    )
    assert rc == 1
    assert "without task=transcription_type" in err


def test_v11c_other_dict_spread_into_call(capsys):
    mutated = mutate(_CALL_TAIL, "audio_langs=audio_langs, **dict(skip_options)):")
    capsys.readouterr()
    with pytest.raises(SystemExit):
        vp.validate_task_naming(ast.parse(mutated))
    assert "without task=transcription_type" in capsys.readouterr().err


def test_v12_options_never_reach_call(run):
    rc, err = run(mutate(_CALL_TAIL, "audio_langs=audio_langs):"))
    assert rc == 1
    assert "FAIL" in err


def test_v13_explicit_keyword_still_passes():
    mutated = mutate(
        _CALL_TAIL, "audio_langs=audio_langs, task=transcription_type, **skip_options):"
    )
    vp.validate_task_naming(ast.parse(mutated))


# V14: every other gate of validate_task_naming (patch 0067). The file these
# replace, tests/test_task_naming_0067.py, mutated them against the v4.42 tree.
# Each row is (function to mutate in, or None for the whole file; old; new; the
# text the gate must fail with).
_TASK_NAMING_MUTATIONS = [
    pytest.param(
        None,
        "def _effective_task(",
        "def _effective_task_gone(",
        "missing function(s)",
        id="a-helper-gone",
    ),
    pytest.param(
        None,
        "def name_subtitle(file_path: str, language: LanguageCode, task=None)",
        "def name_subtitle(file_path: str, language: LanguageCode)",
        "name_subtitle() has no `task` parameter",
        id="b-parameter-gone",
    ),
    pytest.param(
        "should_skip_file",
        "_effective_task(task) == 'translate'",
        "transcribe_or_translate == 'translate'",
        "should_skip_file() compares the global transcribe_or_translate",
        id="c-global-compared-in-skip",
    ),
    pytest.param(
        "define_subtitle_language_naming",
        "_effective_task(task) == 'translate'",
        "transcribe_or_translate == 'translate'",
        "define_subtitle_language_naming() compares the global transcribe_or_translate",
        id="d-global-compared-in-naming",
    ),
    pytest.param(
        "gen_subtitles",
        "name_subtitle(file_path, output_language, task=transcription_type)",
        "name_subtitle(file_path, output_language)",
        "gen_subtitles() calls name_subtitle() without task=transcription_type",
        id="e-output-name-ignores-task",
    ),
    pytest.param(
        "should_skip_file",
        "name_subtitle(file_path, target_language, task=task)",
        "name_subtitle(file_path, target_language, task=None)",
        "should_skip_file() calls name_subtitle() without task=task",
        id="f-skip-check-name-ignores-task",
    ),
    pytest.param(
        "name_subtitle",
        "subtitle_language_naming_type, task=task)",
        "subtitle_language_naming_type)",
        "name_subtitle() calls define_subtitle_language_naming() without task=task",
        id="g-naming-call-ignores-task",
    ),
    pytest.param(
        "gen_subtitles_queue",
        """'type': "detect_language", 'transcribe_or_translate': transcription_type}""",
        """'type': "detect_language"}""",
        "in only 1 task dict(s)",
        id="h-detect-task-drops-the-task",
    ),
    pytest.param(
        "gen_subtitles_queue",
        "'transcribe_or_translate': transcription_type,",
        "'transcribe_or_translate': transcribe_or_translate,",
        "in only 1 task dict(s)",
        id="i-queued-task-takes-the-global",
    ),
]


@pytest.mark.parametrize("function, old, new, message", _TASK_NAMING_MUTATIONS)
def test_v14_every_task_naming_gate_goes_red(function, old, new, message, capsys):
    assert PATCHED.count(old) >= 1, f"mutation anchor not found: {old!r}"
    mutated = (
        mutate(old, new) if function is None else mutate_in_function(function, old, new)
    )
    capsys.readouterr()
    with pytest.raises(SystemExit):
        vp.validate_task_naming(ast.parse(mutated))
    assert message in capsys.readouterr().err
