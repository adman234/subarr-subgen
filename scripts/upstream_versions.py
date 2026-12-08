import argparse
import datetime
import re
import subprocess
import sys
from dataclasses import dataclass

VERSION_LINE = re.compile(r"^subgen_version\s*=\s*['\"]([^'\"]+)['\"]", re.MULTILINE)


class UpstreamError(Exception):
    pass


@dataclass(frozen=True)
class Change:
    sha: str
    subject: str


@dataclass(frozen=True)
class FileChange:
    path: str
    added: int | None
    deleted: int | None


@dataclass(frozen=True)
class Version:
    name: str
    sha: str
    date: datetime.date
    changes: tuple[Change, ...]
    files: tuple[FileChange, ...]


@dataclass(frozen=True)
class Report:
    base_sha: str
    base_version: str | None
    head_sha: str
    head_version: str | None
    head_date: datetime.date
    versions: tuple[Version, ...]
    unversioned_changes: tuple[Change, ...]
    unversioned_files: tuple[FileChange, ...]


def _git(upstream_dir, *args):
    return subprocess.run(
        ["git", "-C", str(upstream_dir), "-c", "core.quotepath=false", *args],
        capture_output=True,
        encoding="utf-8",
        errors="replace",
    )


def _git_ok(upstream_dir, *args):
    result = _git(upstream_dir, *args)
    if result.returncode != 0:
        detail = result.stderr.strip().splitlines()
        raise UpstreamError(
            f"git {args[0]} failed in {upstream_dir}: {detail[-1] if detail else 'no message'}"
        )
    return result.stdout


def _lines(text):
    return [line for line in text.split("\n") if line != ""]


def _version_at(upstream_dir, sha):
    result = _git(upstream_dir, "show", f"{sha}:subgen.py")
    if result.returncode != 0:
        return None
    match = VERSION_LINE.search(result.stdout)
    if match is None:
        return None
    return match.group(1)


def _numstat(upstream_dir, old, new):
    stdout = _git_ok(upstream_dir, "diff", "--numstat", "--no-renames", old, new)
    files = []
    for line in _lines(stdout):
        added_text, deleted_text, path = line.split("\t", 2)
        if added_text == "-":
            files.append(FileChange(path, None, None))
        else:
            files.append(FileChange(path, int(added_text), int(deleted_text)))
    return tuple(files)


def _log(upstream_dir, old, new):
    stdout = _git_ok(
        upstream_dir, "log", "--no-merges", "--format=%H%x1f%s", f"{old}..{new}"
    )
    changes = []
    for line in _lines(stdout):
        sha, subject = line.split("\x1f", 1)
        changes.append(Change(sha, subject))
    return changes


def _commit_date(upstream_dir, sha):
    text = _git_ok(upstream_dir, "show", "-s", "--format=%cI", sha).strip()
    return (
        datetime.datetime.fromisoformat(text).astimezone(datetime.timezone.utc).date()
    )


def _is_version_line_only(upstream_dir, sha):
    parents = _git_ok(upstream_dir, "show", "-s", "--format=%P", sha).split()
    if len(parents) != 1:
        return False
    stat = _git_ok(upstream_dir, "diff", "--numstat", "--no-renames", f"{sha}^1", sha)
    return stat.rstrip("\n") == "1\t1\tsubgen.py"


def collect(upstream_dir, base):
    work_tree = _git(upstream_dir, "rev-parse", "--is-inside-work-tree")
    if work_tree.returncode != 0 or work_tree.stdout.strip() != "true":
        raise UpstreamError(f"{upstream_dir} is not a git repository")

    resolved = _git(
        upstream_dir,
        "rev-parse",
        "--verify",
        "--quiet",
        "--end-of-options",
        f"{base}^{{commit}}",
    )
    base_sha = resolved.stdout.strip()
    if resolved.returncode != 0 or len(base_sha) != 40:
        raise UpstreamError(
            f"base {base} is not a commit in {upstream_dir} (a shallow clone does not hold it)"
        )

    ancestor = _git(upstream_dir, "merge-base", "--is-ancestor", base_sha, "HEAD")
    if ancestor.returncode != 0:
        raise UpstreamError(f"base {base} is not an ancestor of HEAD in {upstream_dir}")

    head_sha = _git_ok(upstream_dir, "rev-parse", "HEAD").strip()
    base_version = _version_at(upstream_dir, base_sha)
    head_version = _version_at(upstream_dir, head_sha)

    main_line = _lines(
        _git_ok(
            upstream_dir, "rev-list", "--first-parent", "--reverse", f"{base_sha}..HEAD"
        )
    )

    boundaries = []
    current = base_version
    for sha in main_line:
        version = _version_at(upstream_dir, sha)
        if version is not None and version != current:
            boundaries.append((sha, version))
            current = version

    versions = []
    previous = base_sha
    for sha, name in boundaries:
        files = _numstat(upstream_dir, previous, sha)
        changes = _log(upstream_dir, previous, sha)
        if _is_version_line_only(upstream_dir, sha):
            changes = [change for change in changes if change.sha != sha]
        versions.append(
            Version(
                name=name,
                sha=sha,
                date=_commit_date(upstream_dir, sha),
                changes=tuple(changes),
                files=files,
            )
        )
        previous = sha

    last = boundaries[-1][0] if boundaries else base_sha
    if last == head_sha:
        unversioned_changes = ()
        unversioned_files = ()
    else:
        unversioned_changes = tuple(_log(upstream_dir, last, "HEAD"))
        unversioned_files = _numstat(upstream_dir, last, "HEAD")

    return Report(
        base_sha=base_sha,
        base_version=base_version,
        head_sha=head_sha,
        head_version=head_version,
        head_date=_commit_date(upstream_dir, head_sha),
        versions=tuple(versions),
        unversioned_changes=unversioned_changes,
        unversioned_files=unversioned_files,
    )


def _short(sha):
    return sha[:7]


def _version_label(version):
    if version is None:
        return "(subgen version line not found)"
    return f"(subgen `{version}`)"


def _subject_text(subject):
    subject = subject.replace("`", "'")
    if not subject.strip():
        return "(no subject)"
    if len(subject) > 120:
        subject = subject[:117] + "..."
    return subject


def _capped(lines, total):
    if total > 25:
        return lines[:25] + [f"- ... and {total - 25} more"]
    return lines


def _change_lines(changes):
    if not changes:
        return ["- (version line only)"]
    lines = [
        f"- `{_short(change.sha)}` `{_subject_text(change.subject)}`"
        for change in changes
    ]
    return _capped(lines, len(changes))


def _file_lines(files):
    if not files:
        return ["- (no file changes)"]
    lines = []
    for file_change in files:
        path = file_change.path.replace("`", "'")
        if file_change.added is None:
            lines.append(f"- `{path}` binary")
        else:
            lines.append(f"- `{path}` +{file_change.added} -{file_change.deleted}")
    return _capped(lines, len(files))


def _unversioned_block(report):
    lines = ["### Not yet in a version", "", "Changes:"]
    lines.extend(_change_lines(report.unversioned_changes))
    lines.extend(["", "Files:"])
    lines.extend(_file_lines(report.unversioned_files))
    return "\n".join(lines)


def _version_block(version):
    lines = [
        f"### {version.name} ({version.date.isoformat()}, `{_short(version.sha)}`)",
        "",
        "Changes:",
    ]
    lines.extend(_change_lines(version.changes))
    lines.extend(["", "Files:"])
    lines.extend(_file_lines(version.files))
    return "\n".join(lines)


def render(report, max_versions=10, today=None):
    if today is None:
        today = datetime.datetime.now(datetime.timezone.utc).date()

    days = (today - report.head_date).days
    if days < 0:
        days = 0
    if days == 1:
        days_text = "1 day ago"
    else:
        days_text = f"{days} days ago"

    header = "\n".join(
        [
            "## Upstream versions past our base",
            "",
            f"- Base: `{_short(report.base_sha)}` {_version_label(report.base_version)}",
            f"- Upstream HEAD: `{_short(report.head_sha)}` {_version_label(report.head_version)}",
            f"- Versions past the base: {len(report.versions)}",
            f"- Newest upstream commit: {report.head_date.isoformat()} ({days_text})",
        ]
    )

    blocks = [header]
    if not report.versions:
        blocks.append("No upstream version past the base.")
    if report.unversioned_changes:
        blocks.append(_unversioned_block(report))

    version_blocks = [_version_block(version) for version in reversed(report.versions)]
    blocks.extend(version_blocks[:max_versions])

    if len(report.versions) > max_versions:
        older = len(report.versions) - max_versions
        word = "version" if older == 1 else "versions"
        blocks.append(f"_{older} older {word} not shown._")

    return "\n\n".join(blocks) + "\n"


def _parse_max_versions(value):
    try:
        number = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid int value: {value!r}") from None
    if number < 1:
        raise argparse.ArgumentTypeError("must be 1 or more")
    return number


def _parse_today(value):
    try:
        return datetime.datetime.strptime(value, "%Y-%m-%d").date()
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a YYYY-MM-DD date: {value!r}") from None


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", newline="\n")

    parser = argparse.ArgumentParser()
    parser.add_argument("upstream_dir")
    parser.add_argument("base")
    parser.add_argument("--max-versions", type=_parse_max_versions, default=10)
    parser.add_argument("--today", type=_parse_today, default=None)
    parser.add_argument("--github-output", default=None)
    args = parser.parse_args(argv)

    try:
        report = collect(args.upstream_dir, args.base)
    except UpstreamError as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 2

    text = render(report, max_versions=args.max_versions, today=args.today)

    if args.github_output is not None:
        with open(args.github_output, "a", encoding="utf-8", newline="\n") as handle:
            handle.write(f"versions={len(report.versions)}\n")
            handle.write(f"unversioned={len(report.unversioned_changes)}\n")

    sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
