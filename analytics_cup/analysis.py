"""The whole analysis of one match, in order, and the tables it writes.

  1  sequences   the defensive episodes (every opponent possession): what the opponent got, how it ended, the good defending
  2  breakdown   the moments the ball got past our middle or back line, and what followed each one
  3  causes      what was observed at each break: factors with a status, a level, a step of the process and a confidence
  4  blocks      the block (low, medium, high, transition) of every break, and the time defended in each
     goalmouth   how much of the goal the defence hid from the ball in shooting range and at every shot
     sight       what the defenders saw and how they turned and stood (body-pose matches)
  5  levels      the answer per team, per unit and per player, and the moments to watch
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from analytics_cup import blocks, breakdown, causes, check, decision, goalmouth, levels, sequences, sight
from analytics_cup.load import Match, load_match


@dataclass
class Result:
    m: Match
    possessions: pd.DataFrame
    shots: pd.DataFrame
    breaks: pd.DataFrame
    funnel: pd.DataFrame
    teams: pd.DataFrame
    lines: pd.DataFrame
    players: pd.DataFrame
    ida: pd.DataFrame
    compare: pd.DataFrame
    moments: pd.DataFrame
    press: dict
    gaps: dict
    blocks: pd.DataFrame
    scanning: pd.DataFrame
    goalmouth: dict
    information: pd.DataFrame
    findings: pd.DataFrame = field(default_factory=pd.DataFrame)
    states: pd.DataFrame = field(default_factory=pd.DataFrame)       # (break, factor, state, reason) for the diagnostics
    pressure: pd.DataFrame = field(default_factory=pd.DataFrame)     # every opponent spell with the ball: pressure, cover, next
    pressure_summary: pd.DataFrame = field(default_factory=pd.DataFrame)
    player_possessions: pd.DataFrame = field(default_factory=pd.DataFrame)
    goal_attribution: pd.DataFrame = field(default_factory=pd.DataFrame)
    decisions: pd.DataFrame = field(default_factory=pd.DataFrame)       # the decision model (experimental)
    notes: list = field(default_factory=list)


def analyse(m: Match, review: dict | None = None) -> Result:
    pp = sequences.finishing_touches(m, sequences.player_possessions(m))   # v1.7.1: finishes the events miss
    poss = sequences.possessions(pp)
    sh = sequences.shots(m, pp)
    br = breakdown.find(m, pp, poss)
    br = breakdown.outcome_after(br, pp, poss, sh)
    press = causes.press_distance(m)
    gaps = {d: causes.usual_gap(m, pp, d) for d in (True, False)}
    st_rows: list = []
    br = causes.describe(m, br, press["value"], gaps, states=st_rows)
    states = pd.DataFrame(st_rows, columns=["break", "key", "state", "reason"])
    br["defending"] = [m.team(bool(d)) for d in br["def_home"]] if len(br) else pd.Series(dtype=str)
    lad = sequences.episodes(m, pp, sequences.ladder(m, pp, poss, sh, br))
    notes = list(m.notes)
    if not np.isfinite(press["value"]):
        notes.append(f"only {press['n']} pressing actions in the events: the pressing distance is not measured, so the factors that "
                     "need it (pressure, marking, one against one) are left out")
    if m.phases is None:
        notes.append("no phases of play: the block height and the defensive phase of every episode are not_available "
                     "(the factors are judged in every phase)")
    if review:
        notes.append(f"{len(review)} factor(s) judged on video in the check sheet: confirmed potential failures become "
                     "confirmed_failure, rejected ones are kept but marked")
    blk = blocks.table(m, br, blocks.exposure(m))
    fi = causes.findings(m, br, press, gaps, review)
    ga = sequences.goal_attribution(m, pp, sh, lad)
    if len(ga) and not ga["attributed"].all():
        notes.append(f"{int((~ga['attributed']).sum())} goal(s) not credited to any possession (see diagnostics.md)")
    cp = sequences.carrier_pressure(m, pp, br, press["value"])
    return Result(m, lad, sh, br, levels.funnel(m, lad), levels.team_table(m, br, lad, press, gaps), levels.line_table(br),
                  levels.player_table(m, br, lad, cp), levels.ida(br), causes.compare(br), levels.moments(m, br), press, gaps, blk,
                  sight.scanning(m, pp), goalmouth.analyse(m, pp, sh), sight.minutes(m, pp), fi, states, cp,
                  sequences.pressure_summary(cp), pp, ga, decision.analyse(m, br, press["value"]), notes)


def run(match_id, out_dir: Path, use_cache: bool = True, pose: bool = True, verbose: bool = True, charts: bool = True,
        events: bool = True) -> Result:
    """Load, analyse, write the tables, the charts and the report of one match into out_dir. A filled check sheet already in
    out_dir/check is read: the factors judged there are marked confirmed or rejected."""
    from analytics_cup import charts as charts_mod, report
    m = load_match(match_id, use_cache=use_cache, pose=pose, verbose=verbose, events=events)
    out_dir = Path(out_dir)
    res = analyse(m, review=check.confirmations(out_dir / "check" / "check_sheet.csv"))
    tables = out_dir / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    write_tables(res, tables)
    if charts:
        charts_mod.draw_all(res, out_dir / "charts")
    (out_dir / "report.md").write_text(report.text(res))
    (out_dir / "diagnostics.md").write_text(report.diagnostics(res))
    if verbose:
        f = res.funnel
        for r in f.itertuples():
            print(f"  {r.defending} defending: {r.episodes} episodes; ball recovered {r.possession_recovered}, progression "
                  f"prevented {r.progression_prevented}; {r.progressed} past a line, {r.box} into the box, {r.shot} shots, "
                  f"{r.goal} goals")
        print(f"  written to {out_dir}")
    return res


def write_tables(res: Result, d: Path) -> None:
    m = res.m
    br = res.breaks.copy()
    if len(br):
        for c in ("passer", "receiver", "marker", "presser"):
            br[c + "_name"] = [levels.name(m, p) for p in br[c]]
        br["clock"] = [m.clock(int(i)) for i in br["t1"]]
        br["frame_pass"] = m.frames[br["t0"].to_numpy(int)]
        br["frame_reception"] = m.frames[br["t1"].to_numpy(int)]
        br["factors"] = [levels.causes_of(r) for _, r in br.iterrows()]
        for k in causes.KEYS:                       # each factor as its state: present / absent / not_available / not_applicable
            br[k] = br.pop(k + "_state")
        for c in causes.POSE_INDICATORS:
            br[c] = br[c].astype(object).where(br[c].notna(), "not_available")
    br.to_csv(d / "breaks.csv", index=False)
    ep = res.possessions.copy()
    if len(ep):
        ep["won_by_name"] = [levels.name(m, p) for p in ep["won_by"]]
    ep.to_csv(d / "episodes.csv", index=False)
    res.findings.to_csv(d / "findings.csv", index=False)
    if len(res.decisions):
        dz = res.decisions.drop(columns="def_home").copy()
        dz["marker_name"] = [levels.name(m, p) for p in dz["marker"]]
        dz["group_best_player_name"] = [levels.name(m, p) for p in dz["group_best_player"]]
        dz.to_csv(d / "decisions.csv", index=False)
    breakdown.group_agreement(m, res.player_possessions).to_csv(d / "estimated_lines_check.csv", index=False)
    if len(res.pressure):
        cp = res.pressure.drop(columns="def_home").copy()
        for c in ("carrier", "presser", "cover_by"):
            cp[c + "_name"] = [levels.name(m, p) for p in cp[c]]
        cp.to_csv(d / "carrier_pressure.csv", index=False)
        res.pressure_summary.to_csv(d / "pressure_summary.csv", index=False)
    if m.pose_sync is not None:
        ps = m.pose_sync
        pd.DataFrame(ps["checks"], columns=["check", "value", "criterion", "result"]).assign(status=ps["status"]).to_csv(
            d / "body_pose_sync.csv", index=False)
        pd.DataFrame([{"reason": k, "skeletons": v} for k, v in ps["excluded"].items()], columns=["reason", "skeletons"]).to_csv(
            d / "body_pose_excluded.csv", index=False)
    sh = res.shots.copy()
    if len(sh):
        sh["team"] = [m.team(bool(a)) for a in sh["att_home"]]
        sh["shooter_name"] = [levels.name(m, p) for p in sh["shooter"]]
    sh.to_csv(d / "shots.csv", index=False)
    if m.goals is not None:
        m.goals.to_csv(d / "goals.csv", index=False)
        res.goal_attribution.to_csv(d / "goal_attribution.csv", index=False)
    res.funnel.to_csv(d / "funnel.csv", index=False)
    res.teams.to_csv(d / "teams.csv", index=False)
    res.lines.to_csv(d / "lines.csv", index=False)
    res.players.to_csv(d / "players.csv", index=False)
    res.ida.to_csv(d / "information_decision_execution.csv", index=False)
    res.compare.to_csv(d / "factors_shot_rate.csv", index=False)
    res.blocks.drop(columns="def_home").to_csv(d / "block_height.csv", index=False)
    if len(res.scanning):
        res.scanning.to_csv(d / "body_pose_scanning.csv", index=False)
    if len(res.information):
        res.information.assign(minutes=res.information["bin"].map(sight.bin_label)).to_csv(d / "body_pose_information_5min.csv",
                                                                                           index=False)
    gm = res.goalmouth
    if len(gm["summary"]):
        gm["summary"].drop(columns="def_home").to_csv(d / "goal_mouth.csv", index=False)
        gm["profile"].drop(columns="def_home").to_csv(d / "goal_mouth_profile.csv", index=False)
        gm["shots"].drop(columns="def_home", errors="ignore").to_csv(d / "goal_mouth_shots.csv", index=False)
    res.moments.to_csv(d / "moments_to_watch.csv", index=False)
    rc = res.goalmouth["radius"]
    pd.DataFrame([{"measure": "pressing distance R (m)", "value": res.press["value"], "low_90": res.press["low"],
                   "high_90": res.press["high"], "n": res.press["n"]},
                  {"measure": "contact radius of a player (m)", "value": rc["value"], "low_90": rc["low"], "high_90": rc["high"],
                   "n": rc["n"]},
                  {"measure": "shooting range (m from the goal centre)", "value": res.goalmouth["range_m"], "low_90": np.nan,
                   "high_90": np.nan, "n": len(res.shots)}]
                 + [{"measure": f"usual gap middle-back line, {m.team(dd)} (m)", "value": v, "low_90": np.nan, "high_90": np.nan,
                     "n": np.nan} for dd, v in res.gaps.items()]).to_csv(d / "measured.csv", index=False)
