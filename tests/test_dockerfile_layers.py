"""#63: every image update re-downloaded ~4.4 GB, even for a one-line patch.

Since 2026-12-08 the image ships without torch (upstream 2026.12.4 dropped
stable-ts), so the 4 GB layer below is history. The layer order rule stays, and
the torch pins became a guard that torch does not come back.

Measured on GHCR: r8 -> r9 and r9 -> r10 each shared the CUDA base layers but
shipped a NEW 4.0 GB torch layer and a new 252 MB apt layer. Two causes:

1. The release tag was declared (ARG + ENV) at the TOP of the Dockerfile. A
   changed ARG is a cache miss for every later RUN, so each release rebuilt
   apt and torch.
2. The release build had no persistent layer cache, and `pip install -U torch`
   was unpinned, so a rebuild produced a new 4 GB blob (and could silently move
   torch).

The guard: heavy, rarely-changing layers first and pinned; the security
upgrade in its own later layer, forced fresh by a date build-arg (a cached apt
layer silently stops shipping security patches -- see the subarr lesson); the
release metadata last; a registry cache on the release build.
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCKERFILE = ROOT / "docker" / "Dockerfile"
RELEASE = ROOT / ".github" / "workflows" / "release.yml"
BUILD_SH = ROOT / "scripts" / "build.sh"


def _instructions() -> list[str]:
    """Dockerfile instructions with line continuations joined and comments dropped."""
    out: list[str] = []
    buf = ""
    for raw in DOCKERFILE.read_text(encoding="utf-8").splitlines():
        line = raw.rstrip()
        if not buf and (not line.strip() or line.lstrip().startswith("#")):
            continue
        if line.lstrip().startswith("#"):
            continue
        if line.endswith("\\"):
            buf += line[:-1] + " "
            continue
        buf += line
        out.append(buf.strip())
        buf = ""
    return out


def _index(pred) -> int:
    for i, ins in enumerate(_instructions()):
        if pred(ins):
            return i
    raise AssertionError("instruction not found")


def _requirements_run() -> int:
    return _index(
        lambda s: s.startswith("RUN") and "requirements.txt" in s and "pip install" in s
    )


CONSTRAINTS = ROOT / "docker" / "constraints.txt"
GONE = ("torch", "torchaudio", "stable_whisper")


# Flags may sit between the command and `install` (pip --no-cache-dir install,
# apt-get -y install), so match up to the next shell separator.
_PIP_INSTALL = re.compile(r"\bpip[0-9.]*\b[^&|;]*\binstall\b")
_APT_INSTALL = re.compile(r"\bapt(?:-get)?\b[^&|;]*\binstall\b")


def test_nothing_installs_torch():
    # 2026-12-08: upstream 2026.12.4 dropped stable-ts, the only thing here that
    # needed torch. Measured on a GPU with and without it: identical subtitles,
    # same VRAM, 9.47 GB against 21 GB. A torch install that comes back is 4 GB
    # nobody asked for.
    for ins in _instructions():
        assert "download.pytorch.org" not in ins, ins
        if ins.startswith("RUN") and _PIP_INSTALL.search(ins):
            assert not re.search(r"\b(torch|torchaudio|stable-ts\S*)\b(?!\.)", ins), ins


def test_the_constraints_pin_no_torch_and_no_stable_ts():
    names = {
        re.split(r"[=<>!~ ]", line, maxsplit=1)[0].strip().lower().replace("_", "-")
        for line in CONSTRAINTS.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    }
    assert names, "constraints.txt holds no pins"
    bad = sorted(
        n for n in names if n in ("torch", "torchaudio") or n.startswith("stable-ts")
    )
    assert not bad, f"constraints.txt still pins {bad}"


def test_the_requirements_install_is_constrained():
    ins = _instructions()[_requirements_run()]
    assert "-c /constraints.txt" in ins, ins


def test_every_pip_install_is_constrained():
    # One unconstrained install anywhere (before or after the build check) puts
    # back the unpinned resolve that #73 removed, and can pull torch in after
    # the check that refuses it has already run.
    installs = [
        s for s in _instructions() if s.startswith("RUN") and _PIP_INSTALL.search(s)
    ]
    assert installs, "no pip install found"
    for ins in installs:
        assert "-c /constraints.txt" in ins, ins


def test_pip_setuptools_and_wheel_are_purged_by_name_and_checked():
    # 2026-12-08: `purge --auto-remove python3-pip` alone left jammy's
    # setuptools 59.6.0 in one of two local builds of the same Dockerfile. The
    # auto-installed marks live in /var/lib/apt, which is a cache mount shared
    # between builds. Nothing shadows that copy now torch is gone.
    ins = _instructions()
    purges = [
        i for i, s in enumerate(ins) if s.startswith("RUN") and "apt-get purge" in s
    ]
    assert len(purges) == 1, purges
    purge = ins[purges[0]]
    assert purges[0] > _requirements_run(), (
        "pip must still be there for the requirements install"
    )
    for pkg in (
        "python3-pip",
        "python3-setuptools",
        "python3-wheel",
        "python3-pkg-resources",
        "python3-distutils",
        "python3-lib2to3",
    ):
        assert re.search(rf"apt-get purge[^&|;]*\b{pkg}\b", purge), (
            f"{pkg} is not purged by name"
        )
    after = purge.split("apt-get purge", 1)[1]
    assert "find_spec" in after and "assert not left" in after, (
        "no check after the purge"
    )
    for name in ("pip", "setuptools", "pkg_resources", "wheel"):
        assert f"'{name}'" in after, (
            f"the check after the purge does not look for {name}"
        )
    later = [
        s
        for s in ins[purges[0] + 1 :]
        if s.startswith("RUN") and (_APT_INSTALL.search(s) or _PIP_INSTALL.search(s))
    ]
    assert not later, f"an install after the purge can bring them back: {later}"


def test_the_build_refuses_an_image_that_grew_torch_back():
    # pip installs whatever a dependency asks for. The image must refuse to
    # build when torch, torchaudio or stable-ts is importable after the
    # requirements install, and when the packages subgen needs are not.
    ins = _instructions()
    req = _requirements_run()
    checks = [i for i, s in enumerate(ins) if s.startswith("RUN") and "find_spec" in s]
    assert checks, "no build-time check for packages that must be absent"
    assert min(checks) > req, "the check must run after the requirements install"
    check = ins[min(checks)]
    for name in GONE:
        assert re.search(rf"assert\s+\S*find_spec\('{name}'\) is None", check), (
            f"the check does not assert that {name} is absent"
        )
    m = re.search(r"\bimport ([^;]+);", check)
    assert m, check
    imported = {part.strip().split(" as ")[0] for part in m.group(1).split(",")}
    for name in ("faster_whisper", "ctranslate2", "av"):
        assert name in imported, f"the check does not import {name}"


def test_the_backend_is_named_and_the_queue_file_is_off():
    env = " ".join(s for s in _instructions() if s.startswith("ENV"))
    assert re.search(r"\bTRANSCRIBE_BACKEND=faster-whisper(?![\w-])", env), env
    assert re.search(r'\bQUEUE_FILE=""', env), env
    assert "CUSTOM_REGROUP" not in env, env


def test_release_metadata_comes_after_every_heavy_layer():
    ins = _instructions()
    last_run = max(i for i, s in enumerate(ins) if s.startswith("RUN"))
    for name in ("RELEASE_TAG", "PATCH_REV", "UPSTREAM_VERSION"):
        first = _index(
            lambda s, n=name: s.startswith(("ARG", "ENV", "LABEL")) and n in s
        )
        assert first > last_run, (
            f"{name} is referenced at instruction {first}, before a RUN at {last_run}"
        )
    assert _index(lambda s: "SUBARR_SUBGEN_RELEASE_TAG" in s) > last_run


def test_the_package_install_before_the_requirements_does_not_upgrade():
    ins = _instructions()
    req = _requirements_run()
    for s in ins[:req]:
        if s.startswith("RUN") and "apt-get" in s:
            assert "apt-get upgrade" not in s, (
                "an upgrade before the requirements layer would bust it whenever it refreshes"
            )


def test_the_security_upgrade_is_its_own_later_layer_refreshed_by_a_date_arg():
    ins = _instructions()
    req = _requirements_run()
    arg = _index(lambda s: s.startswith("ARG APT_REFRESH"))
    upgrade = _index(lambda s: s.startswith("RUN") and "apt-get upgrade" in s)
    assert req < arg < upgrade, (req, arg, upgrade)
    # The RUN must REFERENCE the arg, or a changed value is not a cache miss.
    assert "APT_REFRESH" in ins[upgrade], ins[upgrade]


def test_the_release_build_uses_a_registry_cache_and_a_daily_apt_refresh():
    wf = RELEASE.read_text(encoding="utf-8")
    assert re.search(
        r"cache-from:\s*type=registry,ref=ghcr\.io/coaxk/subarr-subgen:buildcache", wf
    ), "no cache-from"
    assert re.search(
        r"cache-to:\s*type=registry,ref=ghcr\.io/coaxk/subarr-subgen:buildcache,mode=max",
        wf,
    ), "no cache-to"
    assert re.search(r"APT_REFRESH=\$\{\{\s*steps\.\w+\.outputs\.\w+\s*\}\}", wf), (
        "release build does not pass APT_REFRESH"
    )


def test_local_and_ci_scan_builds_refresh_apt_too():
    sh = BUILD_SH.read_text(encoding="utf-8")
    assert "APT_REFRESH=" in sh, (
        "scripts/build.sh (PR and trivy builds) must pass APT_REFRESH"
    )
