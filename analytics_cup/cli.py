"""Command line.

  python3 main.py                              every match of the SkillCorner open data, then the pooled analysis (the default)
  python3 main.py --match 1925299              one match (1925299 and 1996435 have body pose data)
  python3 main.py --match 1925299 1996435      several matches, then the pooled analysis of them
  python3 main.py --match 1925299 --check 25   also a sheet of 25 breaks to check on video
  python3 main.py --match 1925299 --replay 5   also replays of the 5 most dangerous breaks (3-D on the body-pose matches)
  python3 main.py --score outputs/1925299/check/check_sheet.csv     agreement between the code and your checks
  python3 main.py --match 1925299 --tracking-only                    tracking alone (no events, no phases of play)

Each match is written to outputs/<match>/ (report.md, charts/, tables/); several matches also to outputs/all_matches/.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from analytics_cup import config


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="main.py", description="Where and why a defence breaks: SkillCorner open data.")
    p.add_argument("--match", type=int, nargs="+", default=None, metavar="ID",
                   help="match id(s); without it, every match of the open data (body pose: 1925299, 1996435)")
    p.add_argument("--all", action="store_true", help="every match of the open data (the default when --match is not given)")
    p.add_argument("--out", type=Path, default=config.OUT_DIR, help="output folder (default outputs/)")
    p.add_argument("--check", type=int, default=0, metavar="N", help="write a sheet of N breaks to check on video")
    p.add_argument("--replay", type=int, default=0, metavar="N",
                   help="replays of the N most dangerous breaks: top view, plus 3-D with the skeletons on the body-pose matches")
    p.add_argument("--score", type=Path, metavar="SHEET", help="score a filled check sheet and stop")
    p.add_argument("--no-pose", action="store_true", help="do not read or download the body pose (head direction)")
    p.add_argument("--tracking-only", action="store_true",
                   help="ignore the events and the phases of play: possessions from the tracking, shots and pressing not_available")
    p.add_argument("--no-cache", action="store_true", help="parse the tracking again")
    p.add_argument("--figures", action="store_true",
                   help="copy the README's two figures of the first match to figures/ (figure_1.png, figure_2.png)")
    p.add_argument("-q", "--quiet", action="store_true")
    return p


README_FIGURES = (("2_where_it_broke.png", "figure_1.png"), ("12_decision_1.png", "figure_2.png"))


def figures(charts_dir: Path, dest: Path) -> list:
    """Copy the README's two figures (where the defence broke; information, decision, execution) to dest."""
    import shutil
    dest.mkdir(parents=True, exist_ok=True)
    out = []
    for src, name in README_FIGURES:
        if (charts_dir / src).exists():
            shutil.copyfile(charts_dir / src, dest / name)
            out.append(dest / name)
    return out


def main(argv=None) -> int:
    from analytics_cup import analysis, check, load, pooled, replay
    a = build_parser().parse_args(argv)
    if a.score:
        if not a.score.exists():
            print(f"no such sheet: {a.score}", file=sys.stderr)
            return 2
        check.print_score(check.score(a.score))
        return 0
    ids = a.match
    if a.all or not ids:
        ids = load.open_match_ids()
        if not ids:
            print("could not list the open-data matches (offline?) and none are in data/raw: use --match ID", file=sys.stderr)
            return 2
    summaries, failed = [], []
    for mid in ids:
        if not a.quiet:
            print(f"[match {mid}]")
        try:
            res = analysis.run(mid, a.out / str(mid), use_cache=not a.no_cache, pose=not a.no_pose, verbose=not a.quiet,
                               events=not a.tracking_only)
        except Exception as exc:                                     # noqa: BLE001 - one bad match must not stop the others
            if len(ids) == 1:
                raise
            print(f"  skipped: {exc}", file=sys.stderr)
            failed.append(mid)
            continue
        if a.check:
            path = check.write(res, a.out / str(mid), n=a.check)
            if not a.quiet:
                print(f"  check sheet: {path}")
        if a.replay:
            paths = replay.export(res, a.out / str(mid), a.replay, verbose=not a.quiet)
            if not a.quiet and paths:
                print(f"  {len(paths)} replay(s) in {a.out / str(mid) / 'replays'}")
        if a.figures and mid == ids[0]:
            fig_paths = figures(a.out / str(mid) / "charts", Path("figures"))
            if not a.quiet:
                print(f"  README figures: {', '.join(str(x) for x in fig_paths)}")
        summaries.append(pooled.summary(res))
        del res
    if len(summaries) > 1:
        out = pooled.write(pooled.pool(summaries), a.out / "all_matches")
        if not a.quiet:
            print(f"[all matches] {len(summaries)} matches pooled -> {out}")
    if failed:
        print(f"matches skipped: {failed}", file=sys.stderr)
    return 0
