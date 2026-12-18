"""All matches together: which factors go with dangerous breaks, with enough breaks to say so.

One match gives a few dozen breaks per team, too few to tell whether a factor matters. Pooled over the matches of the open data
(several hundred breaks), the question becomes answerable as an association (not an effect): after a break with this factor, how
often did a shot follow, compared with the breaks without it? The episodes are pooled too (what the opponents got, the balls won). Every match keeps its own measured pressing distance and its own usual gap; only the counts are
pooled. Written to outputs/all_matches/: report.md, charts/, tables/.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from analytics_cup import causes, config


def summary(res) -> dict:
    """What a match contributes to the pooled analysis (the tables only, not the tracking)."""
    m = res.m
    br = res.breaks.copy()
    br["match"] = m.match_id
    f = res.funnel.copy()
    f["match"] = m.match_id
    fi = res.findings.copy()
    fi["match"] = m.match_id
    b = res.blocks.copy()
    b["match"] = m.match_id
    sc = res.scanning.copy()
    sc["match"] = m.match_id
    g = m.goals if m.goals is not None else pd.DataFrame(columns=["is_home"])
    return {"match": m.match_id, "home": m.team(True), "away": m.team(False),
            "score": f"{int(g['is_home'].astype(bool).sum())}-{int((~g['is_home'].astype(bool)).sum())}",
            "press_m": res.press["value"], "breaks": br, "funnel": f, "blocks": b, "scanning": sc, "findings": fi}


def pool(summaries: list) -> dict:
    br = pd.concat([s["breaks"] for s in summaries], ignore_index=True)
    fu = pd.concat([s["funnel"] for s in summaries], ignore_index=True)
    bl = pd.concat([s["blocks"] for s in summaries], ignore_index=True)
    matches = pd.DataFrame([{k: s[k] for k in ("match", "home", "away", "score", "press_m")} | {"breaks": len(s["breaks"])}
                            for s in summaries])
    teams = fu.groupby("defending").agg(matches=("match", "nunique"), episodes=("episodes", "sum"),
                                        possession_recovered=("possession_recovered", "sum"),
                                        progression_prevented=("progression_prevented", "sum"),
                                        no_major_threat_conceded=("no_major_threat_conceded", "sum"),
                                        outcome_inconclusive=("outcome_inconclusive", "sum"),
                                        progressed=("progressed", "sum"), box=("box", "sum"), shot=("shot", "sum"),
                                        on_target=("on_target", "sum"), goal=("goal", "sum")).reset_index()
    blocks = bl.groupby("block").agg(minutes=("minutes", "sum"), breaks=("breaks", "sum"), to_shot=("to_shot", "sum"),
                                     goals=("goals", "sum"), back_line_m=("back_line_m", "median")).reset_index()
    blocks["breaks_per_10min"] = 10 * blocks["breaks"] / blocks["minutes"]
    blocks["shot_share"] = blocks["to_shot"] / blocks["breaks"].replace(0, np.nan)
    comp = causes.compare(br, by=None) if len(br) else pd.DataFrame()
    scans = [s["scanning"] for s in summaries if len(s["scanning"])]
    scanning = pd.concat(scans, ignore_index=True) if scans else pd.DataFrame()
    fis = [s["findings"] for s in summaries if len(s.get("findings", []))]
    findings = pd.concat(fis, ignore_index=True) if fis else pd.DataFrame()
    return {"breaks": br, "matches": matches, "teams": teams, "blocks": blocks, "compare": comp, "scanning": scanning,
            "findings": findings,
            "compare_teams": causes.compare(br, by="defending") if len(br) else pd.DataFrame()}


def chart(p: dict, out: Path) -> Path | None:
    """For every factor: share of breaks followed by a shot with the factor and without it, 90 % intervals."""
    from analytics_cup.charts import INK, INK2, _page, _save
    c = p["compare"]
    if c.empty:
        return None
    skipped = int((c["association"] == "insufficient sample").sum())
    c = c[c["association"] != "insufficient sample"].sort_values("difference", ascending=True).reset_index(drop=True)
    if c.empty:
        return None
    n_br, n_m = len(p["breaks"]), p["matches"]["match"].nunique()
    fig = _page("Which factors go with the breaks that became shots?",
                f"All {n_br} breaks of the middle or back line in {n_m} matches: how often a shot followed when the factor was "
                "there (dark) and when it was not (light). Lines: 90 % intervals. Factors ordered by the difference.",
                f"Only the breaks where a factor could be evaluated; {skipped} factor(s) not shown (fewer than "
                f"{config.MIN_GROUP_N} evaluated breaks with or without them). ◆ = the 90 % "
                "interval of the difference excludes 0: an observed association, not an effect (breaks with a factor can differ in "
                "other ways; with many factors some associations appear by chance).")
    ax = fig.add_axes([0.27, 0.18, 0.50, 0.65])
    y = np.arange(len(c))
    for yy, r in zip(y, c.itertuples()):
        ax.plot([r.low_without, r.high_without], [yy - 0.12] * 2, color="#f4b58c", lw=3, solid_capstyle="round")
        ax.plot([r.low_with, r.high_with], [yy + 0.12] * 2, color="#b8461b", lw=3, solid_capstyle="round")
        ax.scatter(r.rate_without, yy - 0.12, color="white", edgecolor="#e5763d", s=55, zorder=3, linewidth=1.5)
        ax.scatter(r.rate_with, yy + 0.12, color="#b8461b", s=55, zorder=3)
        ax.text(1.02, yy, f"{100 * r.rate_with:.0f} % of {r.breaks_with}  vs  {100 * r.rate_without:.0f} % of {r.breaks_without}"
                + f"  ({r.excluded_not_available + r.excluded_not_applicable} not evaluated)"
                + ("  ◆" if r.association == "observed association" else ""), transform=ax.get_yaxis_transform(), va="center",
                fontsize=8.5, color=INK)
    ax.set_yticks(y, [f"{r.factor}\n{r.level} · {r.process} · {r.status.replace('_', ' ')}" for r in c.itertuples()], fontsize=8.6)
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0 %", "25 %", "50 %", "75 %", "100 %"])
    ax.set_xlabel("breaks followed by a shot", color=INK2)
    ax.grid(axis="x", color="#e3e3e3")
    ax.set_axisbelow(True)
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([], [], marker="o", ls="-", color="#b8461b", label="with the factor"),
                        Line2D([], [], marker="o", ls="-", color="#f4b58c", markerfacecolor="white", markeredgecolor="#e5763d",
                               label="without it")], loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.52, 0.055))
    return _save(fig, out, "pooled_factors")


def report(p: dict) -> str:
    from analytics_cup.report import _pct, _table
    c, br = p["compare"], p["breaks"]
    L = ["# All matches: which factors go with dangerous breaks", "",
         f"{len(p['matches'])} matches, {len(br)} breaks of the middle or back line, {int((br['level'] >= 2).sum()) if len(br) else 0} "
         "followed by a shot.", "", "## Matches", "", _table(p["matches"].round(1)), "",
         "## The episodes, per defending team", "", _table(p["teams"]), ""]
    if len(c):
        clear = c[c["association"] == "observed association"].sort_values("difference", ascending=False)
        L += ["## The factors", "",
              "Among the breaks where the factor could be evaluated: how often a shot followed with it and without it. Observed "
              f"association = the 90 % Newcombe interval of the difference excludes 0 (needs {config.MIN_GROUP_N} evaluated breaks on "
              "each side); it is not an effect.", "",
              _table(c.assign(**{"with": [f"{_pct(a, b)} of {b}" for a, b in zip(c["shot_with"], c["breaks_with"])],
                                 "without": [f"{_pct(a, b)} of {b}" for a, b in zip(c["shot_without"], c["breaks_without"])]})
                     .assign(**{"not evaluated": c["excluded_not_available"] + c["excluded_not_applicable"]})
                     .sort_values("difference", ascending=False)[["factor", "level", "process", "status", "with", "without",
                                                                    "not evaluated", "association"]]), "",
              "Observed with more shots: " + (", ".join(clear[clear["difference"] > 0]["factor"]) or "none on this sample") + ".",
              "Observed with fewer shots: " + (", ".join(clear[clear["difference"] < 0]["factor"]) or "none on this sample") + ".", ""]
    L += ["## Block height, all matches", "", _table(p["blocks"].round(2)), ""]
    if len(p["scanning"]):
        L += ["## Body pose: checks per minute (matches with body pose)", "",
              _table(p["scanning"].drop(columns="player_id").sort_values("head_turns_per_min", ascending=False).round(1)), ""]
    return "\n".join(L)


def write(p: dict, out_dir: Path) -> Path:
    out_dir = Path(out_dir)
    t = out_dir / "tables"
    t.mkdir(parents=True, exist_ok=True)
    p["breaks"].to_csv(t / "breaks_all_matches.csv", index=False)
    p["matches"].to_csv(t / "matches.csv", index=False)
    p["teams"].to_csv(t / "teams.csv", index=False)
    p["blocks"].to_csv(t / "block_height.csv", index=False)
    p["compare"].to_csv(t / "factors_shot_rate.csv", index=False)
    p["compare_teams"].to_csv(t / "factors_shot_rate_per_team.csv", index=False)
    if len(p["findings"]):
        p["findings"].to_csv(t / "findings_all_matches.csv", index=False)
    if len(p["scanning"]):
        p["scanning"].to_csv(t / "body_pose_scanning.csv", index=False)
    chart(p, out_dir / "charts")
    (out_dir / "report.md").write_text(report(p))
    return out_dir

