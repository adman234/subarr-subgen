"""Score the Phase 5 arms with subarr's own study metrics (the Phase 2 scorer).

PHASE5_EXCLUDED_STEM=<stem prefix> PYTHONPATH=C:/Projects/subarr/src python score.py <out dir> [<phase2 out dir>]
"""

import os
import sys
from pathlib import Path

from subarr.study.metrics import aggregate, evaluate_gate, sample_for_srt

# Stem prefix of the one study clip excluded from every arm (as in Phase 2).
# Clip names are library release names, so the value stays out of this public repo:
# set PHASE5_EXCLUDED_STEM locally. Empty means nothing is excluded.
EXCLUDED = os.environ.get("PHASE5_EXCLUDED_STEM", "")


def load(arm_dir: Path):
    samples = {}
    for srt in sorted(arm_dir.glob("*.srt")):
        if EXCLUDED and srt.stem.startswith(EXCLUDED):
            continue
        samples[srt.stem] = sample_for_srt(srt.stem, srt.read_text(encoding="utf-8"))
    return samples


def row(name, samples):
    post = aggregate(name, list(samples.values()), stage="post")
    pre = aggregate(name, list(samples.values()), stage="pre")
    print(
        f"{name:<18} clips {post.clips:>2}  cues {post.cue_count:>5}  "
        f"pre {pre.over_25_cps_share * 100:6.2f}%  post {post.over_25_cps_share * 100:6.2f}%  "
        f"overlaps {post.overlaps}"
    )
    return post


def identical(a: Path, b: Path) -> str:
    names = sorted(p.name for p in a.glob("*.srt"))
    same = sum(
        1
        for n in names
        if (b / n).is_file() and (a / n).read_bytes() == (b / n).read_bytes()
    )
    return f"{same}/{len(names)} files byte-identical"


def main() -> int:
    out = Path(sys.argv[1])
    arms = {d.name: load(d) for d in sorted(out.iterdir()) if d.is_dir()}
    results = {name: row(name, s) for name, s in arms.items()}
    if len(sys.argv) > 2:
        for d in sorted(Path(sys.argv[2]).iterdir()):
            if d.is_dir() and d.name.startswith("arm3"):
                row(f"phase2 {d.name}", load(d))
    clipsets = {name: set(s) for name, s in arms.items()}
    first = next(iter(clipsets.values()))
    print(
        "same clip set in every arm:",
        all(c == first for c in clipsets.values()),
        len(first),
    )
    for stem in ("ref-r22", "cand-v5.0"):
        r1, r2 = results.get(f"{stem}-run1"), results.get(f"{stem}-run2")
        if r1 and r2:
            noise = abs(r1.over_25_cps_share - r2.over_25_cps_share) * 100
            print(
                f"{stem}: run-to-run {noise:.2f}pp, {identical(out / f'{stem}-run1', out / f'{stem}-run2')}"
            )
    for run in ("run1", "run2"):
        ref, cand = results.get(f"ref-r22-{run}"), results.get(f"cand-v5.0-{run}")
        if ref and cand:
            print(run, evaluate_gate(candidate=cand, reference=ref).reason)
    return 0


if __name__ == "__main__":
    sys.exit(main())
