import datetime
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.upstream_versions import (
    Change,
    FileChange,
    Report,
    UpstreamError,
    Version,
    collect,
    render,
)

REPO_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_DATE = "2026-12-01T09:00:00+00:00"


def git_env(tmp_path):
    config = tmp_path / "git-config-empty"
    config.write_text("", encoding="utf-8")
    env = os.environ.copy()
    env.update(
        {
            "GIT_AUTHOR_NAME": "T",
            "GIT_AUTHOR_EMAIL": "t@example.invalid",
            "GIT_COMMITTER_NAME": "T",
            "GIT_COMMITTER_EMAIL": "t@example.invalid",
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_CONFIG_GLOBAL": str(config),
            "GIT_CEILING_DIRECTORIES": str(tmp_path),
        }
    )
    return env


@pytest.fixture(autouse=True)
def controlled_git_environment(tmp_path, monkeypatch):
    config = tmp_path / "git-config-process"
    config.write_text("", encoding="utf-8")
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(config))
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))


class Repo:
    def __init__(self, path, env):
        self.path = path
        self.env = env

    def git(self, *args, date=None):
        env = dict(self.env)
        if date is not None:
            env["GIT_AUTHOR_DATE"] = date
            env["GIT_COMMITTER_DATE"] = date
        result = subprocess.run(
            ["git", "-C", str(self.path), *args],
            capture_output=True,
            encoding="utf-8",
            env=env,
        )
        assert result.returncode == 0, result.stderr
        return result.stdout

    def write(self, name, content):
        target = self.path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            target.write_bytes(content)
        else:
            target.write_text(content, encoding="utf-8")

    def commit(self, subject, date=DEFAULT_DATE):
        self.git("add", "-A", date=date)
        self.git("commit", "-q", "-m", subject, date=date)
        return self.head()

    def head(self):
        return self.git("rev-parse", "HEAD").strip()


def make_repo(tmp_path, name="repo"):
    env = git_env(tmp_path)
    path = tmp_path / name
    result = subprocess.run(
        ["git", "init", "-q", "-b", "main", str(path)],
        capture_output=True,
        encoding="utf-8",
        env=env,
    )
    assert result.returncode == 0, result.stderr
    return Repo(path, env)


def run_script(args, env):
    return subprocess.run(
        [sys.executable, "scripts/upstream_versions.py", *args],
        cwd=REPO_ROOT,
        capture_output=True,
        encoding="utf-8",
        env=env,
    )


def sha40(prefix):
    return prefix + "0" * (40 - len(prefix))


def make_report(**kwargs):
    values = {
        "base_sha": sha40("aaaaaaa"),
        "base_version": "1.0",
        "head_sha": sha40("bbbbbbb"),
        "head_version": "1.0",
        "head_date": datetime.date(2026, 12, 8),
        "versions": (),
        "unversioned_changes": (),
        "unversioned_files": (),
    }
    values.update(kwargs)
    return Report(**values)


def versions_n(n):
    return tuple(
        Version(
            name=f"1.{i}",
            sha=sha40(f"{i:07d}"),
            date=datetime.date(2026, 1, 1),
            changes=(),
            files=(),
        )
        for i in range(1, n + 1)
    )


def changes_block(text):
    return text.split("Changes:\n", 1)[1].split("\n\nFiles:", 1)[0].split("\n")


def files_block(text):
    return text.split("Files:\n", 1)[1].rstrip("\n").split("\n")


# ---------------------------------------------------------------- collect


def test_c1_base_is_head(tmp_path):
    repo = make_repo(tmp_path)
    repo.write("subgen.py", "subgen_version = '1.0'\n")
    head = repo.commit("base")
    report = collect(str(repo.path), head)
    assert report.versions == ()
    assert report.unversioned_changes == ()
    assert report.unversioned_files == ()
    assert report.base_sha == report.head_sha


def test_c2_one_version(tmp_path):
    repo = make_repo(tmp_path)
    repo.write("subgen.py", "subgen_version = '1.0'\n")
    base = repo.commit("base", date="2026-12-01T09:00:00+00:00")
    repo.write("a.py", "a = 1\n")
    a_sha = repo.commit("A", date="2026-12-02T09:00:00+00:00")
    repo.write("subgen.py", "subgen_version = '1.1'\n")
    b_sha = repo.commit("B", date="2026-12-03T09:00:00+00:00")

    report = collect(str(repo.path), base)

    assert len(report.versions) == 1
    version = report.versions[0]
    assert version.name == "1.1"
    assert version.sha == b_sha
    assert version.changes == (Change(a_sha, "A"),)
    files = {f.path: f for f in version.files}
    assert set(files) == {"a.py", "subgen.py"}
    assert files["subgen.py"] == FileChange("subgen.py", 1, 1)


def test_c3_two_versions_oldest_first(tmp_path):
    repo = make_repo(tmp_path)
    repo.write("subgen.py", "subgen_version = '1.0'\n")
    base = repo.commit("base", date="2026-12-01T09:00:00+00:00")
    repo.write("a.py", "a = 1\n")
    a_sha = repo.commit("A", date="2026-12-02T09:00:00+00:00")
    repo.write("subgen.py", "subgen_version = '1.1'\n")
    b_sha = repo.commit("B", date="2026-12-03T09:00:00+00:00")
    repo.write("b.py", "b = 1\n")
    repo.commit("C", date="2026-12-04T09:00:00+00:00")
    repo.write("subgen.py", "subgen_version = '1.2'\n")
    d_sha = repo.commit("D", date="2026-12-05T09:00:00+00:00")

    report = collect(str(repo.path), base)

    assert [v.name for v in report.versions] == ["1.1", "1.2"]
    assert report.versions[0].sha == b_sha
    assert report.versions[1].sha == d_sha
    assert a_sha not in [c.sha for c in report.versions[1].changes]


def test_e6_a_git_command_that_fails_after_the_checks_raises(tmp_path, monkeypatch):
    import scripts.upstream_versions as module

    repo = make_repo(tmp_path)
    repo.write("subgen.py", "subgen_version = '1.0'\n")
    base = repo.commit("base", date="2026-12-01T09:00:00+00:00")
    repo.write("subgen.py", "subgen_version = '1.1'\n")
    repo.commit("B", date="2026-12-02T09:00:00+00:00")
    real_git = module._git

    def git_with_a_failing_log(upstream_dir, *args):
        if args[0] == "log":
            return subprocess.CompletedProcess(
                args, 128, stdout="", stderr="fatal: planted failure\n"
            )
        return real_git(upstream_dir, *args)

    monkeypatch.setattr(module, "_git", git_with_a_failing_log)

    with pytest.raises(UpstreamError) as caught:
        collect(str(repo.path), base)

    assert str(caught.value) == f"git log failed in {repo.path}: fatal: planted failure"


def test_c4_commit_after_last_version_is_unversioned(tmp_path):
    repo = make_repo(tmp_path)
    repo.write("subgen.py", "subgen_version = '1.0'\n")
    base = repo.commit("base", date="2026-12-01T09:00:00+00:00")
    repo.write("subgen.py", "subgen_version = '1.1'\n")
    repo.commit("version 1.1", date="2026-12-02T09:00:00+00:00")
    repo.write("x.py", "x = 1\n")
    x_sha = repo.commit("after", date="2026-12-03T09:00:00+00:00")

    report = collect(str(repo.path), base)

    assert report.unversioned_changes == (Change(x_sha, "after"),)
    assert FileChange("x.py", 1, 0) in report.unversioned_files
    for version in report.versions:
        assert x_sha not in [c.sha for c in version.changes]


def test_c5_commits_without_version_change(tmp_path):
    repo = make_repo(tmp_path)
    repo.write("subgen.py", "subgen_version = '1.0'\n")
    base = repo.commit("base", date="2026-12-01T09:00:00+00:00")
    repo.write("a.py", "a = 1\n")
    a_sha = repo.commit("A", date="2026-12-02T09:00:00+00:00")
    repo.write("b.py", "b = 1\n")
    b_sha = repo.commit("B", date="2026-12-03T09:00:00+00:00")

    report = collect(str(repo.path), base)

    assert report.versions == ()
    assert report.unversioned_changes == (Change(b_sha, "B"), Change(a_sha, "A"))


def test_c6_version_and_other_file_commit_is_in_own_changes(tmp_path):
    repo = make_repo(tmp_path)
    repo.write("subgen.py", "subgen_version = '1.0'\n")
    base = repo.commit("base", date="2026-12-01T09:00:00+00:00")
    repo.write("subgen.py", "subgen_version = '1.1'\n")
    repo.write("a.py", "a = 1\n")
    x_sha = repo.commit("X", date="2026-12-02T09:00:00+00:00")

    report = collect(str(repo.path), base)

    assert len(report.versions) == 1
    assert report.versions[0].name == "1.1"
    assert x_sha in [c.sha for c in report.versions[0].changes]


def test_c7_side_branch_commit_in_changes(tmp_path):
    repo = make_repo(tmp_path)
    repo.write("subgen.py", "subgen_version = '1.0'\n")
    base = repo.commit("base", date="2026-12-01T09:00:00+00:00")
    repo.git("checkout", "-q", "-b", "side")
    repo.write("d.py", "d = 1\n")
    d_sha = repo.commit("D", date="2026-12-02T09:00:00+00:00")
    repo.git("checkout", "-q", "main")
    repo.git(
        "merge", "--no-ff", "-m", "Merge side", "side", date="2026-12-03T09:00:00+00:00"
    )
    merge_sha = repo.head()
    repo.write("subgen.py", "subgen_version = '1.1'\n")
    repo.commit("version 1.1", date="2026-12-04T09:00:00+00:00")

    report = collect(str(repo.path), base)

    assert len(report.versions) == 1
    shas = [c.sha for c in report.versions[0].changes]
    assert d_sha in shas
    assert merge_sha not in shas


def test_c8_removed_version_line_is_not_boundary(tmp_path):
    repo = make_repo(tmp_path)
    repo.write("subgen.py", "subgen_version = '1.0'\n")
    base = repo.commit("base", date="2026-12-01T09:00:00+00:00")
    repo.write("subgen.py", "x = 1\n")
    repo.commit("remove version line", date="2026-12-02T09:00:00+00:00")
    repo.write("subgen.py", "subgen_version = '2.0'\n")
    restore_sha = repo.commit("restore version line", date="2026-12-03T09:00:00+00:00")

    report = collect(str(repo.path), base)

    assert len(report.versions) == 1
    assert report.versions[0].name == "2.0"
    assert report.versions[0].sha == restore_sha


def test_c9_missing_subgen_at_base(tmp_path):
    repo = make_repo(tmp_path)
    repo.write("README.md", "hello\n")
    base = repo.commit("base", date="2026-12-01T09:00:00+00:00")
    repo.write("subgen.py", "subgen_version = '3.0'\n")
    repo.commit("add subgen", date="2026-12-02T09:00:00+00:00")

    report = collect(str(repo.path), base)

    assert report.base_version is None
    assert len(report.versions) == 1
    assert report.versions[0].name == "3.0"


def test_c10_version_can_go_back(tmp_path):
    repo = make_repo(tmp_path)
    repo.write("subgen.py", "subgen_version = '1.0'\n")
    base = repo.commit("base", date="2026-12-01T09:00:00+00:00")
    repo.write("subgen.py", "subgen_version = '1.1'\n")
    repo.commit("version 1.1", date="2026-12-02T09:00:00+00:00")
    repo.write("subgen.py", "subgen_version = '1.0'\n")
    repo.commit("version back to 1.0", date="2026-12-03T09:00:00+00:00")

    report = collect(str(repo.path), base)

    assert tuple(v.name for v in report.versions) == ("1.1", "1.0")


def test_c11_binary_file(tmp_path):
    repo = make_repo(tmp_path)
    repo.write("subgen.py", "subgen_version = '1.0'\n")
    base = repo.commit("base", date="2026-12-01T09:00:00+00:00")
    repo.write("subgen.py", "subgen_version = '1.1'\n")
    repo.write("logo.bin", b"\x00\x01\x02")
    repo.commit("binary", date="2026-12-02T09:00:00+00:00")

    report = collect(str(repo.path), base)

    assert FileChange("logo.bin", None, None) in report.versions[0].files


def test_c12_committer_date_utc(tmp_path):
    repo = make_repo(tmp_path)
    repo.write("subgen.py", "subgen_version = '1.0'\n")
    base = repo.commit("base", date="2026-12-01T09:00:00+00:00")
    repo.write("subgen.py", "subgen_version = '1.1'\n")
    repo.commit("version 1.1", date="2026-12-08T09:00:00+11:00")

    report = collect(str(repo.path), base)

    assert report.versions[0].date == datetime.date(2026, 12, 7)
    assert report.head_date == datetime.date(2026, 12, 7)


def test_c13_tag_and_short_sha(tmp_path):
    repo = make_repo(tmp_path)
    repo.write("subgen.py", "subgen_version = '1.0'\n")
    base = repo.commit("base", date="2026-12-01T09:00:00+00:00")
    repo.git("tag", "v-base")
    repo.write("subgen.py", "subgen_version = '1.1'\n")
    repo.commit("version 1.1", date="2026-12-02T09:00:00+00:00")

    assert collect(str(repo.path), "v-base").base_sha == base
    assert collect(str(repo.path), base[:7]).base_sha == base


def test_c14_double_quoted_version(tmp_path):
    repo = make_repo(tmp_path)
    repo.write("subgen.py", "subgen_version = '1.0'\n")
    base = repo.commit("base", date="2026-12-01T09:00:00+00:00")
    repo.write("subgen.py", 'subgen_version = "2027.1.0"\n')
    repo.commit("version 2027.1.0", date="2026-12-02T09:00:00+00:00")

    report = collect(str(repo.path), base)

    assert report.versions[0].name == "2027.1.0"


def test_c15_version_changed_on_merged_branch(tmp_path):
    repo = make_repo(tmp_path)
    repo.write("subgen.py", "subgen_version = '1.0'\n")
    base = repo.commit("base", date="2026-12-01T09:00:00+00:00")
    repo.git("checkout", "-q", "-b", "side")
    repo.write("subgen.py", "subgen_version = '1.5'\n")
    d_sha = repo.commit("D", date="2026-12-02T09:00:00+00:00")
    repo.git("checkout", "-q", "main")
    repo.git(
        "merge", "--no-ff", "-m", "Merge side", "side", date="2026-12-03T09:00:00+00:00"
    )
    merge_sha = repo.head()

    report = collect(str(repo.path), base)

    assert len(report.versions) == 1
    assert report.versions[0].sha == merge_sha
    shas = [c.sha for c in report.versions[0].changes]
    assert d_sha in shas
    assert merge_sha not in shas


def test_c16_base_and_head_versions(tmp_path):
    repo = make_repo(tmp_path)
    repo.write("subgen.py", "subgen_version = '1.0'\n")
    base = repo.commit("base", date="2026-12-01T09:00:00+00:00")
    repo.write("subgen.py", "subgen_version = '1.2'\n")
    repo.commit("version 1.2", date="2026-12-02T09:00:00+00:00")

    report = collect(str(repo.path), base)

    assert report.base_version == "1.0"
    assert report.head_version == "1.2"


# ----------------------------------------------------------------- errors


def test_e1_not_a_git_repository(tmp_path, monkeypatch):
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))
    env = git_env(tmp_path)
    plain = tmp_path / "plain"
    plain.mkdir()

    with pytest.raises(UpstreamError) as excinfo:
        collect(str(plain), "HEAD")
    assert str(excinfo.value) == f"{plain} is not a git repository"

    out = tmp_path / "github-output.txt"
    result = run_script([str(plain), "HEAD", "--github-output", str(out)], env)

    assert result.returncode == 2
    assert result.stdout == ""
    assert result.stderr == f"error: {plain} is not a git repository\n"
    assert not out.exists()


def test_e2_base_is_not_a_commit(tmp_path, monkeypatch):
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))
    repo = make_repo(tmp_path)
    repo.write("subgen.py", "subgen_version = '1.0'\n")
    repo.commit("base")
    base = "deadbeef" * 5
    expected = (
        f"base {base} is not a commit in {repo.path} (a shallow clone does not hold it)"
    )

    with pytest.raises(UpstreamError) as excinfo:
        collect(str(repo.path), base)
    assert str(excinfo.value) == expected

    out = tmp_path / "github-output.txt"
    out.write_text("keep=1\n", encoding="utf-8")
    result = run_script([str(repo.path), base, "--github-output", str(out)], repo.env)

    assert result.returncode == 2
    assert result.stdout == ""
    assert result.stderr == f"error: {expected}\n"
    assert out.read_text(encoding="utf-8") == "keep=1\n"


def test_e3_base_not_ancestor(tmp_path, monkeypatch):
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))
    repo = make_repo(tmp_path)
    repo.write("subgen.py", "subgen_version = '1.0'\n")
    repo.commit("base", date="2026-12-01T09:00:00+00:00")
    repo.git("checkout", "-q", "-b", "feature")
    repo.write("f.py", "f = 1\n")
    feature_sha = repo.commit("F", date="2026-12-02T09:00:00+00:00")
    repo.git("checkout", "-q", "main")
    repo.write("m.py", "m = 1\n")
    repo.commit("M", date="2026-12-03T09:00:00+00:00")
    expected = f"base {feature_sha} is not an ancestor of HEAD in {repo.path}"

    with pytest.raises(UpstreamError) as excinfo:
        collect(str(repo.path), feature_sha)
    assert str(excinfo.value) == expected

    out = tmp_path / "github-output.txt"
    out.write_text("keep=1\n", encoding="utf-8")
    result = run_script(
        [str(repo.path), feature_sha, "--github-output", str(out)], repo.env
    )

    assert result.returncode == 2
    assert result.stdout == ""
    assert result.stderr == f"error: {expected}\n"
    assert out.read_text(encoding="utf-8") == "keep=1\n"


def test_e4_max_versions_must_be_at_least_one(tmp_path):
    repo = make_repo(tmp_path)
    repo.write("subgen.py", "subgen_version = '1.0'\n")
    repo.commit("base")

    zero = run_script([str(repo.path), "HEAD", "--max-versions", "0"], repo.env)
    assert zero.returncode == 2
    assert zero.stdout == ""

    one = run_script([str(repo.path), "HEAD", "--max-versions", "1"], repo.env)
    assert one.returncode == 0


def test_e5_today_must_be_iso_date(tmp_path):
    repo = make_repo(tmp_path)
    repo.write("subgen.py", "subgen_version = '1.0'\n")
    repo.commit("base")

    result = run_script([str(repo.path), "HEAD", "--today", "12/08/2026"], repo.env)

    assert result.returncode == 2
    assert result.stdout == ""


# ----------------------------------------------------------------- render


EXPECTED_R1 = """\
## Upstream versions past our base

- Base: `5a33d42` (subgen `2026.12.4`)
- Upstream HEAD: `0c1d2e3` (subgen `2026.12.6`)
- Versions past the base: 2
- Newest upstream commit: 2026-12-20 (3 days ago)

### Not yet in a version

Changes:
- `0c1d2e3` `README: fix a typo`

Files:
- `README.md` +1 -1

### 2026.12.6 (2026-12-19, `89abcde`)

Changes:
- `7777777` `Fix the thing (#410)`
- `6666666` `Add a logo`

Files:
- `logo.png` binary
- `subgen.py` +12 -3

### 2026.12.5 (2026-12-12, `4444444`)

Changes:
- (version line only)

Files:
- `subgen.py` +1 -1
"""


def test_r1_full_example(tmp_path):
    report = Report(
        base_sha=sha40("5a33d42"),
        base_version="2026.12.4",
        head_sha=sha40("0c1d2e3"),
        head_version="2026.12.6",
        head_date=datetime.date(2026, 12, 20),
        versions=(
            Version(
                name="2026.12.5",
                sha=sha40("4444444"),
                date=datetime.date(2026, 12, 12),
                changes=(),
                files=(FileChange("subgen.py", 1, 1),),
            ),
            Version(
                name="2026.12.6",
                sha=sha40("89abcde"),
                date=datetime.date(2026, 12, 19),
                changes=(
                    Change(sha40("7777777"), "Fix the thing (#410)"),
                    Change(sha40("6666666"), "Add a logo"),
                ),
                files=(
                    FileChange("logo.png", None, None),
                    FileChange("subgen.py", 12, 3),
                ),
            ),
        ),
        unversioned_changes=(Change(sha40("0c1d2e3"), "README: fix a typo"),),
        unversioned_files=(FileChange("README.md", 1, 1),),
    )

    text = render(report, today=datetime.date(2026, 12, 23))

    assert text == EXPECTED_R1


def test_r2_no_versions_no_unversioned(tmp_path):
    report = make_report(head_date=datetime.date(2026, 12, 8))
    expected = (
        "## Upstream versions past our base\n"
        "\n"
        "- Base: `aaaaaaa` (subgen `1.0`)\n"
        "- Upstream HEAD: `bbbbbbb` (subgen `1.0`)\n"
        "- Versions past the base: 0\n"
        "- Newest upstream commit: 2026-12-08 (0 days ago)\n"
        "\n"
        "No upstream version past the base.\n"
    )
    assert render(report, today=datetime.date(2026, 12, 8)) == expected


def test_r3_days_ago(tmp_path):
    report = make_report(head_date=datetime.date(2026, 12, 8))
    assert "- Newest upstream commit: 2026-12-08 (0 days ago)" in render(
        report, today=datetime.date(2026, 12, 8)
    )
    assert "- Newest upstream commit: 2026-12-08 (1 day ago)" in render(
        report, today=datetime.date(2026, 12, 9)
    )
    assert "- Newest upstream commit: 2026-12-08 (2 days ago)" in render(
        report, today=datetime.date(2026, 12, 10)
    )
    assert "- Newest upstream commit: 2026-12-08 (0 days ago)" in render(
        report, today=datetime.date(2026, 12, 7)
    )


def test_r4_max_versions(tmp_path):
    ten = render(make_report(versions=versions_n(10)), max_versions=10)
    names = re.findall(r"^### (\S+) \(", ten, re.MULTILINE)
    assert len(names) == 10
    assert "- Versions past the base: 10" in ten
    assert "older" not in ten

    eleven = render(make_report(versions=versions_n(11)), max_versions=10)
    names = re.findall(r"^### (\S+) \(", eleven, re.MULTILINE)
    assert names == [f"1.{i}" for i in range(11, 1, -1)]
    assert "- Versions past the base: 11" in eleven
    assert eleven.endswith("_1 older version not shown._\n")

    twelve = render(make_report(versions=versions_n(12)), max_versions=10)
    names = re.findall(r"^### (\S+) \(", twelve, re.MULTILINE)
    assert names == [f"1.{i}" for i in range(12, 2, -1)]
    assert "- Versions past the base: 12" in twelve
    assert twelve.endswith("_2 older versions not shown._\n")


def test_r5_list_cap_changes_and_files(tmp_path):
    changes_25 = tuple(Change(sha40(f"{i:07d}"), f"c{i}") for i in range(25))
    text = render(
        make_report(
            versions=(
                Version(
                    "1.1", sha40("1111111"), datetime.date(2026, 1, 1), changes_25, ()
                ),
            )
        )
    )
    assert len(changes_block(text)) == 25
    assert "- ... and" not in text

    changes_26 = tuple(Change(sha40(f"{i:07d}"), f"c{i}") for i in range(26))
    text = render(
        make_report(
            versions=(
                Version(
                    "1.1", sha40("1111111"), datetime.date(2026, 1, 1), changes_26, ()
                ),
            )
        )
    )
    block = changes_block(text)
    assert len(block) == 26
    assert block[-1] == "- ... and 1 more"

    files_25 = tuple(FileChange(f"f{i}.py", 1, 0) for i in range(25))
    text = render(
        make_report(
            versions=(
                Version(
                    "1.1", sha40("1111111"), datetime.date(2026, 1, 1), (), files_25
                ),
            )
        )
    )
    assert len(files_block(text)) == 25
    assert "- ... and" not in text

    files_26 = tuple(FileChange(f"f{i}.py", 1, 0) for i in range(26))
    text = render(
        make_report(
            versions=(
                Version(
                    "1.1", sha40("1111111"), datetime.date(2026, 1, 1), (), files_26
                ),
            )
        )
    )
    block = files_block(text)
    assert len(block) == 26
    assert block[-1] == "- ... and 1 more"


def test_r6_subject_truncation(tmp_path):
    exact = "a" * 120
    text = render(
        make_report(
            versions=(
                Version(
                    "1.1",
                    sha40("1111111"),
                    datetime.date(2026, 1, 1),
                    (Change(sha40("2222222"), exact),),
                    (),
                ),
            )
        )
    )
    assert "`" + exact + "`" in text

    longer = "b" * 121
    text = render(
        make_report(
            versions=(
                Version(
                    "1.1",
                    sha40("1111111"),
                    datetime.date(2026, 1, 1),
                    (Change(sha40("2222222"), longer),),
                    (),
                ),
            )
        )
    )
    assert "`" + "b" * 117 + "...`" in text
    assert longer not in text


def test_r7_backticks_replaced(tmp_path):
    text = render(
        make_report(
            versions=(
                Version(
                    "1.1",
                    sha40("1111111"),
                    datetime.date(2026, 1, 1),
                    (Change(sha40("abcdef1"), "Fix `x` for @someone (#12)"),),
                    (FileChange("a`b.py", 1, 0),),
                ),
            )
        )
    )
    assert "- `abcdef1` `Fix 'x' for @someone (#12)`" in text
    assert "- `a'b.py` +1 -0" in text


def test_r8_base_version_none(tmp_path):
    report = make_report(base_version=None, base_sha=sha40("aaaaaaa"))
    text = render(report, today=datetime.date(2026, 12, 8))
    assert "- Base: `aaaaaaa` (subgen version line not found)" in text


def test_r9_empty_changes(tmp_path):
    text = render(
        make_report(
            versions=(
                Version(
                    "1.1",
                    sha40("1111111"),
                    datetime.date(2026, 1, 1),
                    (),
                    (FileChange("subgen.py", 1, 1),),
                ),
            )
        )
    )
    assert "- (version line only)" in text


def test_r11_empty_subject(tmp_path):
    text = render(
        make_report(
            versions=(
                Version(
                    "1.1",
                    sha40("1111111"),
                    datetime.date(2026, 1, 1),
                    (Change(sha40("aaaaaaa"), ""), Change(sha40("bbbbbbb"), "   ")),
                    (),
                ),
            )
        )
    )
    assert "- `aaaaaaa` `(no subject)`" in text
    assert "- `bbbbbbb` `(no subject)`" in text


def test_r12_unversioned_files_empty(tmp_path):
    report = make_report(
        unversioned_changes=(Change(sha40("ccccccc"), "look at this"),),
        unversioned_files=(),
    )
    text = render(report, today=datetime.date(2026, 12, 8))
    assert "Files:\n- (no file changes)" in text


def test_r10_unversioned_block_after_no_versions_line(tmp_path):
    report = make_report(
        versions=(),
        unversioned_changes=(Change(sha40("ccccccc"), "look at this"),),
        unversioned_files=(FileChange("c.py", 1, 0),),
    )
    text = render(report, today=datetime.date(2026, 12, 8))
    no_versions = text.index("No upstream version past the base.")
    unversioned = text.index("### Not yet in a version")
    assert "No upstream version past the base.\n\n### Not yet in a version" in text
    assert no_versions < unversioned


# ------------------------------------------------------------------- main


def make_two_version_repo(tmp_path):
    repo = make_repo(tmp_path)
    repo.write("subgen.py", "subgen_version = '1.0'\n")
    base = repo.commit("base", date="2026-12-01T09:00:00+00:00")
    repo.write("a.py", "a = 1\n")
    repo.commit("A", date="2026-12-02T09:00:00+00:00")
    repo.write("subgen.py", "subgen_version = '1.1'\n")
    repo.commit("version 1.1", date="2026-12-03T09:00:00+00:00")
    repo.write("b.py", "b = 1\n")
    repo.commit("B", date="2026-12-04T09:00:00+00:00")
    repo.write("subgen.py", "subgen_version = '1.2'\n")
    repo.commit("version 1.2", date="2026-12-05T09:00:00+00:00")
    repo.write("c.py", "c = 1\n")
    repo.commit("C", date="2026-12-06T09:00:00+00:00")
    return repo, base


def test_m1_github_output_and_stdout(tmp_path):
    repo, base = make_two_version_repo(tmp_path)
    out = tmp_path / "github-output.txt"
    out.write_text("keep=1\n", encoding="utf-8")

    result = run_script(
        [str(repo.path), base, "--today", "2026-12-09", "--github-output", str(out)],
        repo.env,
    )

    assert result.returncode == 0
    today = datetime.date(2026, 12, 9)
    assert result.stdout == render(collect(str(repo.path), base), today=today)
    assert out.read_text(encoding="utf-8") == "keep=1\nversions=2\nunversioned=1\n"


def test_m2_no_github_output(tmp_path):
    repo, base = make_two_version_repo(tmp_path)

    result = run_script([str(repo.path), base, "--today", "2026-12-09"], repo.env)

    assert result.returncode == 0
    today = datetime.date(2026, 12, 9)
    assert result.stdout == render(collect(str(repo.path), base), today=today)


def test_m3_utf8_subject(tmp_path):
    repo = make_repo(tmp_path)
    repo.write("subgen.py", "subgen_version = '1.0'\n")
    base = repo.commit("base", date="2026-12-01T09:00:00+00:00")
    repo.write("a.py", "a = 1\n")
    repo.commit("Añadir café", date="2026-12-02T09:00:00+00:00")

    result = run_script([str(repo.path), base], repo.env)

    assert result.returncode == 0
    assert "Añadir café" in result.stdout


def test_m4_default_today(tmp_path):
    repo = make_repo(tmp_path)
    repo.write("subgen.py", "subgen_version = '1.0'\n")
    base = repo.commit("base", date="2026-12-01T09:00:00+00:00")

    result = run_script([str(repo.path), base], repo.env)

    assert result.returncode == 0
    assert re.search(
        r"^- Newest upstream commit: \d{4}-\d{2}-\d{2} \(\d+ days? ago\)$",
        result.stdout,
        re.MULTILINE,
    )


def test_m6_no_versions_github_output(tmp_path):
    repo = make_repo(tmp_path)
    repo.write("subgen.py", "subgen_version = '1.0'\n")
    repo.commit("base")
    out = tmp_path / "github-output.txt"

    result = run_script([str(repo.path), "HEAD", "--github-output", str(out)], repo.env)

    assert result.returncode == 0
    assert out.read_text(encoding="utf-8") == "versions=0\nunversioned=0\n"
    assert "No upstream version past the base." in result.stdout


def test_m5_max_versions_one(tmp_path):
    repo, base = make_two_version_repo(tmp_path)
    out = tmp_path / "github-output.txt"

    result = run_script(
        [
            str(repo.path),
            base,
            "--max-versions",
            "1",
            "--today",
            "2026-12-09",
            "--github-output",
            str(out),
        ],
        repo.env,
    )

    assert result.returncode == 0
    headings = [
        line
        for line in result.stdout.splitlines()
        if line.startswith("### ") and line != "### Not yet in a version"
    ]
    assert len(headings) == 1
    assert "_1 older version not shown._" in result.stdout
    assert out.read_text(encoding="utf-8") == "versions=2\nunversioned=1\n"


def test_m7_unversioned_counts_commits_not_files(tmp_path):
    repo = make_repo(tmp_path)
    repo.write("subgen.py", "subgen_version = '1.0'\n")
    base = repo.commit("base")
    repo.write("a.py", "a = 1\n")
    repo.write("b.py", "b = 1\n")
    repo.write("c.py", "c = 1\n")
    repo.commit("one commit, three files")
    out = tmp_path / "github-output.txt"

    result = run_script([str(repo.path), base, "--github-output", str(out)], repo.env)

    assert result.returncode == 0
    assert out.read_text(encoding="utf-8") == "versions=0\nunversioned=1\n"


def test_e7_a_bare_repository_is_not_a_work_tree(tmp_path):
    repo = make_repo(tmp_path)
    repo.write("subgen.py", "subgen_version = '1.0'\n")
    base = repo.commit("base")
    bare = tmp_path / "bare.git"
    repo.git("clone", "-q", "--bare", str(repo.path), str(bare))

    with pytest.raises(UpstreamError) as caught:
        collect(str(bare), base)

    assert str(caught.value) == f"{bare} is not a git repository"
