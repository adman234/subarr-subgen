"""The fork layer (fork/) stays in step with upstream's files it builds on.

Fork-only test. These catch an upstream sync that changes something the fork
relies on without a merge conflict to point at it.
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FORK = ROOT / "fork"


def test_cpu_swap_names_upstreams_base_image():
    # base-cpu replaces upstream's FROM image with ubuntu:22.04 by name. If
    # upstream moves its base and this is not updated, the "cpu" image would
    # quietly be built on the CUDA base.
    from_line = re.search(r"^FROM\s+(\S+)", (ROOT / "docker" / "Dockerfile").read_text(encoding="utf-8"), re.M)
    bake = (FORK / "docker-bake.hcl").read_text(encoding="utf-8")
    cuda_base = re.search(r'variable "CUDA_BASE"\s*\{\s*default\s*=\s*"([^"]+)"', bake)
    assert from_line and cuda_base
    assert cuda_base.group(1) == from_line.group(1), (
        "update CUDA_BASE in fork/docker-bake.hcl to upstream's docker/Dockerfile FROM image")


def test_fork_layer_python_path_matches_upstream_base():
    # fork/Dockerfile copies onnx-asr into python3.10's dist-packages.
    dockerfile = (FORK / "Dockerfile").read_text(encoding="utf-8")
    assert "/usr/local/lib/python3.10/dist-packages/" in dockerfile
    assert "ubuntu22.04" in (ROOT / "docker" / "Dockerfile").read_text(encoding="utf-8"), (
        "upstream left Ubuntu 22.04: check the python version in fork/Dockerfile")


def test_fork_series_lists_exactly_the_fork_patches():
    listed = [ln.strip() for ln in (FORK / "patches" / "series").read_text(encoding="utf-8").splitlines()
              if ln.strip() and not ln.lstrip().startswith("#")]
    on_disk = sorted(p.name for p in (FORK / "patches").glob("*.patch"))
    assert sorted(listed) == on_disk


def test_fork_patches_touch_only_subgen_py():
    for patch in (FORK / "patches").glob("*.patch"):
        files = set(re.findall(r"^\+\+\+ b/(\S+)", patch.read_text(encoding="utf-8"), re.M))
        assert files == {"subgen.py"}, (patch.name, files)


def test_upstream_files_carry_no_fork_edits():
    # The fork's whole point: these stay byte-for-byte upstream's, so a sync
    # merges them without conflicts.
    for rel in ("docker/Dockerfile", "docker/constraints.txt", "patches/series", "scripts/apply-patches.sh"):
        text = (ROOT / rel).read_text(encoding="utf-8").lower()
        assert "parakeet" not in text and "onnx-asr" not in text, rel


def test_fork_image_workflow_builds_with_bake():
    wf = (ROOT / ".github" / "workflows" / "fork-image.yml").read_text(encoding="utf-8")
    assert "fork/docker-bake.hcl" in wf and "bash fork/apply.sh" in wf
    assert "python fork/validate.py" in wf
