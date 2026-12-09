# Spec: list the upstream subgen versions past our base (`scripts/upstream_versions.py`)

Revision 2, 2026-12-08 (after one spec-check pass). Repo `coaxk/subarr-subgen`, base commit `712966b` (`origin/main`).

## 1. Where the work happens

- A checkout of `coaxk/subarr-subgen` at `712966b`. LF, UTF-8.
- Create exactly two files, and change nothing else:
  - `scripts/upstream_versions.py` (new)
  - `tests/test_upstream_versions.py` (new)
- The repo root `conftest.py` puts the repo root on `sys.path`, so a test imports
  `from scripts.upstream_versions import ...` (as `tests/test_capability_audit.py` does with
  `scripts.capability_audit`). Do not add `scripts/__init__.py`.
- Python 3.11 and 3.12 must both run it. Standard library only. `git` is on PATH.
- Never kill a process by image name (`pkill python`, `killall`). Stop only a PID you started.

## 2. What it is for

Upstream (McCloudS/subgen) publishes no tags and no releases. A version is a change of the line
`subgen_version = '2026.12.4'` in `subgen.py` on the main line of history. The script reads a
local clone of upstream and prints, as Markdown, every version that came after a given base
commit, and for each one the commits and the files it holds. A weekly workflow posts that text
to a GitHub issue. (The workflow is NOT part of this task.)

## 3. Command line

```
python scripts/upstream_versions.py <upstream_dir> <base> [--max-versions N] [--today YYYY-MM-DD] [--github-output PATH]
```

- `upstream_dir`: a git work tree. `base`: anything `git rev-parse` resolves to a commit (full
  sha, short sha, tag).
- `--max-versions N`: integer, default 10, must be 1 or more.
- `--today YYYY-MM-DD`: the date "days ago" is counted from. Default: today's date in UTC.
  Parse it with `datetime.datetime.strptime(value, "%Y-%m-%d").date()` (NOT `fromisoformat`,
  which also takes `20261208`).
- `--github-output PATH`: when given and the run succeeds, APPEND exactly two lines to that
  file (create it if missing): `versions=<N>` and `unversioned=<M>`, each ended by `\n`, where N
  is the number of versions found (all of them, not only the ones printed) and M the number of
  entries in `unversioned_changes`.
- Success: the Markdown on stdout, exit code 0. Also when there is no version past the base.
  Write it with `sys.stdout.write(text)` (not `print`: the text already ends with its one
  `
`). Append to the `--github-output` file BEFORE writing to stdout.
- Failure: exit code 2, one line on stderr that starts with `error: `, NOTHING on stdout, and
  the `--github-output` file is not created and not changed. The cases:

  | Case | stderr line |
  |---|---|
  | `upstream_dir` is not a git work tree | `error: <upstream_dir> is not a git repository` |
  | `base` does not resolve to a commit | `error: base <base> is not a commit in <upstream_dir> (a shallow clone does not hold it)` |
  | `base` is not an ancestor of `HEAD` (and is not `HEAD`) | `error: base <base> is not an ancestor of HEAD in <upstream_dir>` |
  | `--max-versions` under 1 or not an integer | argparse's own error (exit code 2) |
  | `--today` not a `YYYY-MM-DD` date | argparse's own error (exit code 2) |

  `<base>` and `<upstream_dir>` in the messages are the arguments as they were given. The
  cases are tested in the order of the table, and the first that holds is the one reported.
- At the start of `main`, when `sys.stdout` has a `reconfigure` method, call
  `sys.stdout.reconfigure(encoding="utf-8", newline="\n")`.

## 4. The module

Everything below is importable from `scripts.upstream_versions`. Use `import datetime` (so the
names are `datetime.date`, `datetime.datetime`, `datetime.timezone`). Run git with `subprocess.run`,
a LIST of arguments (never `shell=True`), `capture_output=True`, `encoding="utf-8"`,
`errors="replace"`, as `["git", "-C", str(upstream_dir), "-c", "core.quotepath=false", ...]`.

```python
class UpstreamError(Exception): ...          # str(e) is the message WITHOUT the "error: " prefix

@dataclass(frozen=True)
class Change:
    sha: str        # full 40-character sha
    subject: str    # the commit subject line, unchanged

@dataclass(frozen=True)
class FileChange:
    path: str
    added: int | None      # None for a binary file
    deleted: int | None    # None for a binary file

@dataclass(frozen=True)
class Version:
    name: str                       # the new value of subgen_version
    sha: str                        # full sha of the boundary commit
    date: datetime.date             # committer date of the boundary commit, as a UTC date
    changes: tuple[Change, ...]     # newest first (git log order)
    files: tuple[FileChange, ...]   # in git's order

@dataclass(frozen=True)
class Report:
    base_sha: str                   # full sha
    base_version: str | None
    head_sha: str                   # full sha
    head_version: str | None
    head_date: datetime.date        # committer date of HEAD, as a UTC date
    versions: tuple[Version, ...]   # OLDEST first
    unversioned_changes: tuple[Change, ...]
    unversioned_files: tuple[FileChange, ...]

def collect(upstream_dir, base) -> Report        # raises UpstreamError for the three cases of section 3
def render(report, max_versions=10, today=None) -> str   # today: datetime.date; None = today's UTC date
def main(argv=None) -> int                        # argv None = sys.argv[1:]; returns the exit code
```

The file ends with `if __name__ == "__main__": raise SystemExit(main())`.

### 4.1 `collect`

1. `upstream_dir` is a work tree when `git -C <dir> rev-parse --is-inside-work-tree` exits 0
   AND its stdout, stripped, is `true`. Resolve `base` with
   `git rev-parse --verify --quiet --end-of-options <base>^{commit}` (exit 0 and a 40-character
   sha on stdout; anything else = not a commit). The ancestor test is
   `git merge-base --is-ancestor <base_sha> HEAD`: exit 0 = ancestor (`base == HEAD` is an
   ancestor), ANY other exit code = not an ancestor.
2. **The version at a commit** is the first match of the regular expression
   `^subgen_version\s*=\s*['"]([^'"]+)['"]` (multi-line mode) in `git show <sha>:subgen.py`.
   No such file at that commit, or no match: `None`.
3. **Main line** = `git rev-list --first-parent --reverse <base_sha>..HEAD` (oldest first).
4. **Boundaries.** Start with `current` = the version at the base. Walk the main line oldest
   first. For each commit read its version `v`. When `v` is not `None` and `v != current`, the
   commit is a boundary for version `v`, and `current = v`. When `v` is `None`, nothing happens
   and `current` keeps its value.
5. **For each boundary `B`**, with `P` = the previous boundary, or the base for the first one:
   - `files`: `git diff --numstat --no-renames <P> <B>`, one `FileChange` per line; a line
     whose counts are `-` is a binary file (`added=None, deleted=None`). Split each line
     with `split("	", 2)`.
   - `changes`: `git log --no-merges --format=%H%x1f%s <P>..<B>` (every non-merge commit
     reachable from `B` and not from `P`, on any branch that was merged in), newest first.
     Then remove `B` itself from that list when `B` is a version-line-only commit: `B` has
     exactly one parent and `git diff --numstat --no-renames <B>^1 <B>` is exactly the one
     line `1\t1\tsubgen.py`. Any other boundary commit that is not a merge stays in the list.
   - `date`: `git show -s --format=%cI <B>`, parsed with `datetime.datetime.fromisoformat` and
     converted to UTC before taking the date.
6. **Unversioned**: with `L` = the last boundary, or the base when there is none:
   `unversioned_changes` = the same `git log --no-merges` listing for `<L>..HEAD`, and
   `unversioned_files` = `git diff --numstat --no-renames <L> HEAD`. Both empty when
   `L == HEAD`.

### 4.2 `render`

The text is built from lines joined with `\n` and ends with exactly one `\n`. `sha7` means the
first 7 characters of a sha. A blank line separates the blocks exactly as in the example.

Example (a report with two versions, one commit after the last one, base version `2026.12.4`,
`today` three days after the HEAD date):

```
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
```

Rules:

- **Header.** Always the title line and the four list lines. A version that is `None` prints
  as `(subgen version line not found)` in place of ``(subgen `X`)``.
  `Versions past the base:` is `len(report.versions)`, whatever `max_versions` is.
- **Days ago.** `d = (today - report.head_date).days`; a negative `d` counts as 0. Text:
  `0 days ago`, `1 day ago`, `2 days ago`, and so on.
- **No versions.** When `report.versions` is empty, the line `No upstream version past the base.`
  follows the header as its own block (a blank line before it).
- **`### Not yet in a version`** is printed only when `report.unversioned_changes` is not empty.
  It comes right after the header (after the `No upstream version` line when that is there) and
  before every version.
- **Versions** are printed NEWEST first: heading ``### <name> (<date>, `<sha7>`)``, then a
  `Changes:` block and a `Files:` block.
- **`--max-versions`.** Only the newest `max_versions` versions are printed. When more exist,
  the LAST block of the text is `_K older versions not shown._`, or `_1 older version not
  shown._` for K = 1. With exactly `max_versions` versions there is no such line.
- **A change line** is ``- `<sha7>` `<subject>` ``. The subject is inside a code span on
  purpose: GitHub must not turn `#410` into a link to OUR repo or `@name` into a mention.
  In the subject every backtick becomes `'`. A subject longer than 120 characters is cut to its
  first 117 characters plus `...`; one of exactly 120 characters is printed whole. The cut is
  made after the backticks were replaced.
- **An empty `changes`** prints the one line `- (version line only)`.
- **An empty subject** (the empty string, or only white space) prints as `(no subject)` inside
  the code span.
- **An empty `files`** (possible only under `### Not yet in a version`: a commit and its
  revert) prints the one line `- (no file changes)`.
- **A file line** is ``- `<path>` +<added> -<deleted>``, or ``- `<path>` binary``. In the path
  every backtick becomes `'`.
- **List cap.** A `Changes:` or `Files:` list longer than 25 entries prints its first 25 and
  then the line `- ... and K more`. A list of exactly 25 prints all 25 and no such line. The
  same cap holds inside `### Not yet in a version`.

## 5. Tests: `tests/test_upstream_versions.py`

Use pytest and `tmp_path`. Build every repository the tests need inside `tmp_path` with real
`git` commands. Never use the history of the checkout the tests run in (it has one commit in
the build sandbox and a long history elsewhere).

Write a helper in the test file that runs git for the test repos with this environment, so no
machine setting can change a result: a copy of `os.environ` plus `GIT_AUTHOR_NAME=T`,
`GIT_AUTHOR_EMAIL=t@example.invalid`, `GIT_COMMITTER_NAME=T`,
`GIT_COMMITTER_EMAIL=t@example.invalid`, `GIT_CONFIG_NOSYSTEM=1`, and `GIT_CONFIG_GLOBAL` set to
the path of an EMPTY file created under `tmp_path`. Create repos with `git init -q -b main`.
A commit takes its date from `GIT_AUTHOR_DATE` and `GIT_COMMITTER_DATE`, which the helper sets
per commit (for example `2026-12-08T09:00:00+11:00`). Every `subprocess.run` in the test file
passes `encoding="utf-8"`. The helper environment also sets `GIT_CEILING_DIRECTORIES` to
`str(tmp_path)`, and every subprocess run of the script in the tests gets that same
environment, so a plain directory under `tmp_path` is never taken for part of some outer
repository.

`render` tests build `Report` objects by hand (no git). `main` tests run the script as a
subprocess: `[sys.executable, "scripts/upstream_versions.py", ...]` with `cwd` = the repo root
(`Path(__file__).resolve().parent.parent`).

One test per case, named `test_<id>_<words>` with the id in lower case (`test_c1_...`):

**collect**
- **C1** base is HEAD: `versions == ()`, `unversioned_changes == ()`, `unversioned_files == ()`,
  `base_sha == head_sha`.
- **C2** one version: base has `subgen_version = '1.0'`; commit A edits `a.py`; commit B changes
  only the version line to `'1.1'`. `versions` has one entry, `name == "1.1"`, `sha` is B's full
  sha, `changes` is exactly A (B is not in it), `files` holds `a.py` and `subgen.py` with
  `subgen.py` as `added=1, deleted=1`.
- **C3** two versions come back oldest first, and a commit of the first version is not in the
  `changes` of the second.
- **C4** a commit after the last version line change is in `unversioned_changes` and its file in
  `unversioned_files`, and is in no version.
- **C5** commits but no version change: `versions == ()` and `unversioned_changes` holds them.
- **C6** a commit that changes the version line AND another file is a boundary and IS in its own
  `changes`.
- **C7** a side branch commit D merged into `main` with `git merge --no-ff`, then a
  version-line-only commit: `changes` holds D and does not hold the merge commit.
- **C8** a commit that removes the version line from `subgen.py` is not a boundary; a later
  commit that puts the line back with a new value is one. Exactly one version.
- **C9** `subgen.py` does not exist at the base (`base_version is None`); a later commit adds
  it with a version: one version.
- **C10** the version goes `1.0` (base), `1.1`, then back to `1.0`: two versions, names
  `("1.1", "1.0")`.
- **C11** a binary file (bytes containing `\x00`) added in a version is
  `FileChange(path, None, None)`.
- **C12** a boundary commit and a HEAD commit made with committer date
  `2026-12-08T09:00:00+11:00` have `date` and `head_date` equal to `datetime.date(2026, 12, 7)`.
- **C13** `base` given as a tag name and as a 7-character sha both give `base_sha` = the full
  sha.
- **C14** `subgen_version = "2027.1.0"` (double quotes) is read as `2027.1.0`.
- **C15** the version line is changed on a side branch, and the branch is merged with
  `--no-ff`: the boundary is the MERGE commit (`versions[0].sha` is the merge's sha), the merge
  commit is not in `changes`, and the side branch commit is.
- **C16** `head_version` and `base_version` hold the values at HEAD and at the base.

**errors** (through `collect` and through the subprocess)
- **E1** a directory that is not a repository: `collect` raises `UpstreamError`; the subprocess
  exits 2, stdout is `""`, stderr is exactly the line of section 3, and a `--github-output` path
  that did not exist still does not exist.
- **E2** a base that names no commit (`deadbeef` repeated to 40 characters): the same checks,
  with its own stderr line; here the `--github-output` file existed with the content `keep=1\n`
  and still reads exactly `keep=1\n`.
- **E3** a base that is a commit on a branch that was never merged into HEAD: the same checks
  with its own stderr line.
- **E4** `--max-versions 0`: exit code 2, stdout `""`. `--max-versions 1` on the same repo: exit
  code 0.
- **E5** `--today 12/08/2026`: exit code 2, stdout `""`.

**render**
- **R1** a hand-built `Report` matching the example of 4.2 renders to exactly the example text
  (compare the whole string).
- **R2** no versions and no unversioned changes: the header, a blank line,
  `No upstream version past the base.`, and one final `\n`.
- **R3** days: `today == head_date` gives `0 days ago`; one day later `1 day ago`; two days
  later `2 days ago`; `today` BEFORE `head_date` gives `0 days ago`.
- **R4** `max_versions=10`: ten versions print ten headings and no `older` line; eleven print the
  ten NEWEST and end with `_1 older version not shown._`; twelve end with
  `_2 older versions not shown._`. In all three the header says the true count (10, 11, 12).
- **R5** list cap, for `changes` and for `files` separately: 25 entries print 25 lines and no
  `more` line; 26 print 25 and `- ... and 1 more`.
- **R6** a subject of exactly 120 characters is printed whole; one of 121 is printed as its
  first 117 characters plus `...`.
- **R7** a subject ``Fix `x` for @someone (#12)`` prints as the line
  ``- `<sha7>` `Fix 'x' for @someone (#12)` ``; a path ``a`b.py`` prints as `a'b.py`.
- **R8** `base_version=None` prints `- Base: `<sha7>` (subgen version line not found)`.
- **R9** a version with `changes == ()` prints `- (version line only)`.
- **R11** a subject `""` and a subject `"   "` both print as ``- `<sha7>` `(no subject)` ``.
- **R12** unversioned changes with `unversioned_files == ()` print `- (no file changes)` under
  `Files:`.
- **R10** with unversioned changes and no versions, the `### Not yet in a version` block comes
  after the `No upstream version past the base.` line.

**main** (subprocess)
- **M1** on a repo with two versions and one commit after them, with `--today` given: exit code
  0, stdout equals `render(collect(repo, base), today=<that date>)`, and a `--github-output` file
  that held `keep=1\n` now reads `keep=1\nversions=2\nunversioned=1\n`.
- **M2** without `--github-output`: exit code 0 and the same stdout.
- **M3** a commit subject `Añadir café` is in stdout unchanged (the subprocess is read with
  `encoding="utf-8"`).
- **M4** without `--today`: exit code 0 and stdout has a line matching
  `^- Newest upstream commit: \d{4}-\d{2}-\d{2} \(\d+ days? ago\)$`.
- **M6** on a repo where base is HEAD, the `--github-output` file reads
  `versions=0
unversioned=0
` and stdout holds `No upstream version past the base.`.
- **M5** `--max-versions 1` on the two-version repo prints one version heading and
  `_1 older version not shown._`, and the `--github-output` file says `versions=2`.

## 6. Verification

- `python3 -m pytest -q -p no:cacheprovider tests/test_upstream_versions.py` : every test passes.
- `python3 -m pytest -q -p no:cacheprovider tests/test_capability_audit.py` : `42 passed`, as
  before the change.

## 7. Commit

Stage the two files BY NAME. Subject line:

```
scripts: upstream_versions.py lists the upstream versions past a base commit
```

No body, no trailers. Do not push.

## 8. Known and deliberately left

- Commits after the last version that are ALL merge commits: `unversioned_changes` is empty,
  so the `### Not yet in a version` block is not printed even when files differ.
- A `--github-output` path in a missing directory is not handled (a traceback).
- A path that git quotes (control characters) is printed as git prints it.
- `git` missing from PATH is not handled (a traceback).
- The workflow step, `scripts/upstream.port-base` and the `docs/upstream-sync.md` section are
  written by the main session, not in this task.
