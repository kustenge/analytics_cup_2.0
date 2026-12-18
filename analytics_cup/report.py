"""The written report of a match (report.md), for a coach or an analyst: a defensive summary, at most five key findings, the
episodes to watch, the player and unit insights, and recommendations only where the evidence supports one. Every number is
counted on the data of this match; the full tables are in tables/."""
from __future__ import annotations

import numpy as np
import pandas as pd

from analytics_cup import config
from analytics_cup.causes import EXPECT, KEYS, LABEL, SOURCE
from analytics_cup.levels import name

PHASES = ["Organized Defence", "Defensive Transition", "Defensive Set Pieces", "Restart & Reorganization"]
COVERAGE = {
    "Organized Defence": ("implemented", "episodes, breaks and every factor; block height"),
    "Defensive Transition": ("implemented", "episodes, breaks, factors; time until more defenders than attackers behind the ball"),
    "Defensive Set Pieces": ("partial", "episodes and their outcome; the line and pressure factors are not judged; no set-piece "
                             "marking analysis"),
    "Restart & Reorganization": ("partial", "episodes are tagged only when the events say how the possession began "
                                 "(start_type / game_interruption_before); no reorganization measure"),
}
ADVICE = {
    "didnt_go": "Marking runners: when his man is within reach at the pass, the marker goes with him at the pass, not at the "
                "reception.",
    "too_late": "Reacting to runs: the marker went, but too late to close his man; work on starting the run as the passer "
                "shapes to pass.",
    "beaten": "One against one: the defender goal-side of a dribbler lost that position; work on delaying (staying goal-side) "
              "rather than winning the ball.",
    "kept_onside": "Back-line height: one defender deeper than the rest kept a runner onside; the line holds one height when the "
                   "ball can be played behind it.",
    "not_dropping": "Unpressed ball: with nobody pressing the passer, the back line stood or stepped up; it drops as the pass "
                    "is played.",
    "not_checked": "Scanning: the marker's head did not turn to his man in the 3 s before the ball was played to him; turn the "
                   "head to the man before the pass, not after.",
    "no_pressure": "Pressure on the passer: breaks with nobody pressing the ball became shots more often; review the distance "
                   "from the nearest player to the ball in those moments.",
    "handover": "Hand-overs: receivers between two defenders, owned by neither; agree who takes the runner as he crosses from "
                "one zone to the next.",
    "no_cover": "Cover: the presser had nobody behind him; the nearest teammate covers the presser when he goes.",
    "lines_apart": "Distances between the lines: the space between middle and back line was larger than usual at these breaks.",
    "outnumbered": "Numbers behind the ball: as many attackers as defenders behind the ball at the reception.",
    "blind_side": "Positioning: the receiver was on the marker's blind side (ball and man not visible together).",
    "out_of_view": "Scanning: the marker's head was turned away from his man at the pass.",
    "body_away": "Body orientation: the man was behind the marker's chest at the pass and he had to turn.",
    "nobody_saw": "Collective scanning: no outfield player's head was turned to the receiver at the pass.",
    "line_blind": "Line orientation: every player of the broken line stood with ball and receiver more than 90 deg apart; "
                  "open the body so that ball and the space behind are both in view.",
    "no_shift": "Shifting: when the ball was switched, the block's centre did not follow it; the whole block slides towards "
                "the ball side as the switch travels.",
}


def _table(df: pd.DataFrame) -> str:
    if df.empty:
        return "_none_\n"
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in df.itertuples(index=False):
        out.append("| " + " | ".join("" if (isinstance(v, float) and np.isnan(v)) else (f"{v:.1f}" if isinstance(v, float) else str(v))
                                     for v in r) + " |")
    return "\n".join(out) + "\n"


def _pct(k, n) -> str:
    return f"{100 * k / n:.0f} %" if n else "-"


def _num(v, fmt=".1f", none="not_available") -> str:
    return none if v is None or not np.isfinite(v) else format(v, fmt)


# ------------------------------------------------------------------------------------------------------------ the pieces
def _reasons(x: pd.DataFrame) -> str:
    """'n left out: reason (k), ...' for the rows of x that were not evaluated."""
    if x.empty:
        return ""
    c = x["reason"].replace("", "not stated").value_counts()
    return f"{len(x)} not evaluated: " + ", ".join(f"{why} ({n})" for why, n in c.items())


def summary(res) -> list:
    m, f, t = res.m, res.funnel, res.teams.set_index("def_home")
    out = []
    for r in f.itertuples():
        tt = t.loc[r.def_home]
        n = r.episodes
        line = (f"- **{r.defending}** defended **{n} episodes**. Outcomes favourable to the defence (each counted on its own): ball "
                f"recovered in **{r.possession_recovered}** ({_pct(r.possession_recovered, n)}), progression prevented in "
                f"{r.progression_prevented}, no major threat (no box entry, no shot) in {r.no_major_threat_conceded}"
                + (f", ball won right after our pressing in {int(r.defensive_action_success)}" if m.events is not None else "")
                + f"; {r.outcome_inconclusive} could not be read (half over, ball not located). The opponent got past our estimated "
                f"middle or back line in {r.progressed}, into the box in {r.box}, "
                + (f"shot in {r.shot} ({r.on_target} on target) and scored " if m.events is not None else
                   "shots not_available (no events), scored ")
                + f"{r.goal}.")
        ga = res.goal_attribution
        if len(ga):                                           # v1.6: every goal found is accounted for
            against = ga[ga["scoring"] == m.team(not r.def_home)]
            loose = int((~against["attributed"].astype(bool)).sum())
            if loose:
                line += (f" {loose} more goal{'s' if loose > 1 else ''} conceded could not be credited to an episode (diagnostics, "
                         "section 6).")
        if np.isfinite(tt["won_at_m_median"]):
            line += f" The ball was won a median {tt['won_at_m_median']:.0f} m from our goal."
        if tt["transitions"]:
            line += (f" After losing the ball ({int(tt['transitions'])} transitions), more defenders than attackers stood behind "
                     f"the ball in {int(tt['transition_recovered'])} of them (median {_num(tt['transition_recovery_s_median'])} s).")
        cp = res.pressure[res.pressure["def_home"] == r.def_home] if len(res.pressure) else res.pressure
        ps = res.pressure_summary.set_index("defending").loc[r.defending] if len(res.pressure_summary) else None
        if ps is not None and ps["evaluated"]:
            pr = cp[cp["pressure"] == "present"]
            npr = cp[cp["pressure"] == "absent"]
            line += (f" **Pressure on the ball carrier:** pressed in {_pct(ps['pressed'], ps['evaluated'])} of {int(ps['evaluated'])} "
                     f"evaluated spells; the ball was won next after {_pct(ps['ball_won_pressed'], len(pr))} of the pressed spells "
                     f"and {_pct(ps['ball_won_not_pressed'], len(npr))} of the others ({ps['ball_won_association']}); the presser had "
                     f"cover in {int(ps['cover_present'])} of {int(ps['pressed'])} ({int(ps['cover_not_available'])} not available).")
            left = cp[~cp["pressure"].isin(["present", "absent"])]
            if len(left):
                line += f" {_reasons(left)}."
        elif len(cp):
            line += f" Pressure on the ball carrier: {_reasons(cp)}."
        out.append(line)
    return out


def key_findings(res, k_max: int = 5) -> list:
    """At most k_max findings, each with its evidence and why it matters for the defending: the most frequent potential failure
    of each team before a shot, any observed association, the ball won, the goal mouth at the shots, the body pose."""
    m, br, fi = res.m, res.breaks, res.findings
    cand = []
    live = fi[fi["review"] != "rejected"] if len(fi) else fi
    for d in (True, False):
        t = m.team(d)
        g = live[(live["defending"] == t) & live["status"].isin(["potential_failure", "confirmed_failure"])] if len(live) else live
        if len(g):
            c = g.groupby("key").agg(n=("break", "nunique"), shot=("consequence", lambda s: int(s.str.contains("shot|goal|target").sum())),
                                     conf=("status", lambda s: int((s == "confirmed_failure").sum())))
            c = c.sort_values(["shot", "n"], ascending=False)
            k = c.index[0]
            if c.loc[k, "n"] >= 2 or c.loc[k, "shot"] >= 1:
                conf = g[g["key"] == k]["confidence"].value_counts()
                ev = int(br[br["defending"] == t][k + "_state"].isin(["present", "absent"]).sum()) if len(br) else 0
                cand.append((1, f"{t}: *{LABEL[k]}* is the most frequent potential failure before the chances conceded.",
                             f"{int(c.loc[k, 'n'])} of {ev} evaluated breaks, {int(c.loc[k, 'shot'])} went on to a shot"
                             + (f", {int(c.loc[k, 'conf'])} confirmed on video" if c.loc[k, "conf"] else ", not yet checked on video")
                             + f". Expectation: {EXPECT[k]}. Confidence: "
                             + ", ".join(f"{v} {n}" for n, v in conf.items()) + f". Source: findings.csv ({SOURCE[k]}).",
                             "It is the deviation from an explicit expectation that repeats where it costs most: the part of the "
                             "defending a coach can work on (a plausible contribution, not a proven cause)."))
    c = res.compare
    if len(c):
        a = c[(c["association"] == "observed association") & (c["rate_with"] > c["rate_without"])]
        for r in a.sort_values("difference", ascending=False).head(1).itertuples():
            cand.append((2, f"{r.group}: breaks with *{r.factor}* became shots more often than breaks without it.",
                         f"{_pct(r.shot_with, r.breaks_with)} of {r.breaks_with} breaks v {_pct(r.shot_without, r.breaks_without)} of "
                         f"{r.breaks_without} (90 % interval of the difference {100 * r.diff_low:.0f} to {100 * r.diff_high:.0f} points: "
                         f"an observed association; {r.excluded_not_available + r.excluded_not_applicable} breaks not evaluated). "
                         "Source: factors_shot_rate.csv.",
                         "It separates the breaks that become chances from those that do not; whether it is the reason needs the "
                         "video (other differences between those breaks are possible)."))
    f = res.funnel
    if int(f["episodes"].sum()):
        cand.append((3, "Outcomes favourable to the defence: " + "; ".join(
            f"{r.defending} recovered the ball in {_pct(r.possession_recovered, r.episodes)} of its {r.episodes} episodes and "
            f"prevented any progression in {r.progression_prevented}" for r in f.itertuples()) + ".",
                     "Counted from the possessions (ball recovered: our next possession in open play; progression prevented: no line "
                     "broken, no box entry, no shot, the ball no closer to our goal). Source: episodes.csv. Confidence: high for the "
                     "counts; why they happened is not known.",
                     "A defence is also what it stops. But a favourable outcome is not proof of good defending: the opponent may simply "
                     "have erred; the episodes to watch are listed below."))
    ps = res.pressure_summary
    if len(ps) and (ps["evaluated"] > 0).any():
        cand.append((3, "Pressure on the ball carrier: " + "; ".join(
            f"{r.defending} pressed {_pct(r.pressed, r.evaluated)} of {r.evaluated} evaluated spells, the presser covered in "
            f"{r.cover_present} of {r.pressed}" for r in ps.itertuples() if r.evaluated) + ".",
                     "Pressed = an outfield defender within R of the carrier; cover = a teammate goal-side of the presser within R. "
                     "Ball won next after pressing: " + "; ".join(
                         f"{r.defending} {r.ball_won_pressed} ({r.ball_won_association})" for r in ps.itertuples() if r.evaluated)
                     + ". Source: carrier_pressure.csv (tracking + events).",
                     "Pressure and cover are what a defence does to win the ball back; whether they are followed by a regain is an "
                     "association, not an effect."))
    gm = res.goalmouth
    if len(gm["shots"]):
        s = gm["shots"]
        cand.append((4, "At the shots: " + "; ".join(
            f"{d} hid a median {g['hidden_with_keeper_pct'].median():.0f} % of the goal (keeper included), "
            f"{int(g['aimed_at_open_part'].sum())} of {len(g)} shots aimed at a part nobody hid" for d, g in s.groupby("defending")) + ".",
                     f"Seen from the ball, bodies as discs of the measured contact radius ({gm['radius']['value']:.2f} m); height "
                     "ignored. Source: goal_mouth_shots.csv (tracking + events).",
                     "The last moment the defence can act: how much of the goal the bodies closed when the ball was struck."))
    if res.m.head is not None and len(br):
        p = br[(br["kind"] == "pass") & br["check_known"].astype(bool)]
        if len(p):
            ba = br[br["body_away"].astype(bool) & br["turn_s"].notna()]
            ts = ba["turn_s"].replace(np.inf, np.nan)
            cand.append((5, f"Body pose (experimental): in {_pct(int(p['not_checked'].sum()), len(p))} of {len(p)} evaluated passes "
                            "that broke a line the marker's head had not turned to his man in the 3 s before.",
                         (f"When the man was behind his chest, the marker turned to him in a median {ts.median():.1f} s "
                          f"({int(ba['turn_s'].map(np.isinf).sum())} did not turn before the end of the break)."
                          if ts.notna().any() else "No marker with his man behind his chest at the pass.")
                         + " Head and chest from SkillCorner's skeleton (sync: " + str((m.pose_sync or {}).get("status", "-"))
                         + "); a head direction is a proxy: what he perceived is not known. Source: breaks.csv.",
                         "Information comes before the decision: a marker whose head never turns to his man can only react to him."))
    cand.sort(key=lambda x: x[0])
    return cand[:k_max]


def episode_table(res, n_bad: int = 12, n_good: int = 3) -> pd.DataFrame:
    """The episodes to watch: the breaks that reached the box or a shot (most dangerous first), then the best regains."""
    m, br, ep = res.m, res.breaks, res.possessions
    rows = []
    if len(br):
        g = br.rename_axis("bi").reset_index().merge(ep[["possession", "got_level", "phase"]].rename(columns={"phase": "ep_phase"}), on="possession", how="left")
        g = g[g["got_level"] >= 2].sort_values(["got_level", "level", "t1"], ascending=[False, False, True])
        g = g.drop_duplicates("possession", keep="first").head(n_bad)
        for _, r in g.iterrows():
            fs = res.findings[res.findings["break"] == r["bi"]]
            order = {"confirmed_failure": 0, "potential_failure": 1, "inconclusive": 2, "vulnerability": 3}
            fs = fs.assign(o=fs["status"].map(order)).sort_values("o")
            top = fs.iloc[0] if len(fs) else None
            players = ", ".join(dict.fromkeys(p for p in [name(m, r["marker"]), name(m, r["presser"]) if r["no_pressure"] else ""] if p))
            rows.append({"time": r["clock"], "defending": r["defending"],
                         "context": f"{r['ep_phase']} · {r['block']} · {r['line']} broken ({r['kind']})",
                         "players": players or "-",
                         "finding": "; ".join(f"{x.factor} ({x.status.replace('_', ' ')})" for x in fs.itertuples()) or
                                    "none of the measured factors",
                         "evidence": top["evidence"] if top is not None else "-",
                         "consequence": ep.loc[ep["possession"] == r["possession"], "got"].iloc[0],
                         "confidence": top["confidence"] if top is not None else "-"})
    if len(ep):
        good = ep[(ep["possession_recovered"] == True) & (ep["progression_prevented"] == True)].sort_values(  # noqa: E712
            ["won_after_press", "won_at_m"], ascending=[False, False]).head(n_good)
        for r in good.itertuples():
            rows.append({"time": r.clock, "defending": r.defending, "context": f"{r.phase}",
                         "players": name(m, r.won_by) or "-",
                         "finding": "ball recovered, progression prevented" + (" (right after our pressing)" if r.won_after_press else ""),
                         "evidence": f"won {_num(r.won_at_m, '.0f')} m from our goal after {r.duration_s:.0f} s; {r.presses} pressing "
                                     "action(s) in the episode",
                         "consequence": "nothing", "confidence": "high"})
    return pd.DataFrame(rows, columns=["time", "defending", "context", "players", "finding", "evidence", "consequence", "confidence"])


def recommendations(res) -> list:
    """Only where the evidence supports one: a potential failure seen at least twice with at least one break that went on to a
    shot (rejected on video excluded), or a factor with an observed association with shots."""
    m, fi, c = res.m, res.findings, res.compare
    out = []
    for d in (True, False):
        t = m.team(d)
        g = fi[(fi["defending"] == t) & (fi["review"] != "rejected")] if len(fi) else fi
        pf = g[g["status"].isin(["potential_failure", "confirmed_failure"])] if len(g) else g
        keys = []
        for k, h in pf.groupby("key") if len(pf) else []:
            shots = int(h["consequence"].str.contains("shot|goal|target").sum())
            if h["break"].nunique() >= 2 and shots >= 1:
                keys.append((k, f"{h['break'].nunique()} breaks, {shots} before a shot" +
                             (f", {int((h['status'] == 'confirmed_failure').sum())} confirmed on video" if (h["status"] == "confirmed_failure").any() else
                              ", not yet checked on video")))
        cc = c[(c["group"] == t) & (c["association"] == "observed association") & (c["rate_with"] > c["rate_without"])] if len(c) else c
        for r in cc.itertuples():
            if r.key not in [k for k, _ in keys]:
                keys.append((r.key, f"observed association: {_pct(r.shot_with, r.breaks_with)} of breaks with it became shots v "
                                    f"{_pct(r.shot_without, r.breaks_without)} without"))
        for k, why in keys:
            clocks = ", ".join(g[g["key"] == k]["clock"].drop_duplicates().head(6))
            out.append(f"- **{t}, {LABEL[k].lower()}.** {ADVICE[k]} Evidence: {why}. Watch: {clocks}.")
    return out


def coverage(res) -> pd.DataFrame:
    ep = res.possessions
    rows = []
    for ph in PHASES + ["other", "unknown"]:
        n = int((ep["phase"] == ph).sum()) if len(ep) else 0
        if ph in COVERAGE:
            st, what = COVERAGE[ph]
        elif ph == "other":
            st, what = "not covered", "direct play and chaotic phases: counted, not analysed apart"
        else:
            st, what = "not_available", "no SkillCorner phase of play for these possessions (or none at all): phase not known"
        if n or ph in COVERAGE:
            rows.append({"phase": ph, "episodes": n, "status": st, "what is analysed": what})
    return pd.DataFrame(rows)


def availability(res) -> pd.DataFrame:
    m = res.m
    R = res.press["value"]
    sync = m.pose_sync or {}
    rows = [("possessions", "events" if m.events is not None else "tracking (possession field)", "available"),
            ("shots, on target", "events + ball", "available" if m.events is not None else "not_available"),
            ("pressing distance R and the factors that use it", f"{res.press['n']} pressing actions",
             "available" if np.isfinite(R) else "not_available"),
            ("phases of play, block height", "phases of play", "available" if m.phases is not None else "not_available"),
            ("decision model (experimental)", "tracking + R", "available" if len(res.decisions) and
             (res.decisions["state"] == "evaluated").any() else "not_available"),
            ("body pose (head, chest, turning, stance)", f"sync: {sync.get('status', 'no file')}",
             "available" if m.head is not None else "not_available")]
    return pd.DataFrame(rows, columns=["what", "from", "status"])


# ------------------------------------------------------------------------------------------------------------ the report
def text(res) -> str:
    m, br = res.m, res.breaks
    home, away = m.team(True), m.team(False)
    g = m.goals if m.goals is not None else pd.DataFrame()
    score = f"{int(g['is_home'].sum())}-{int((~g['is_home'].astype(bool)).sum())}" if len(g) else "0-0"
    want = (m.meta.get("home_team_score"), m.meta.get("away_team_score"))
    if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in want) and f"{int(want[0])}-{int(want[1])}" != score:
        score += f" (match file: {int(want[0])}-{int(want[1])}; goal detection incomplete, see diagnostics)"
    L = [f"# Defensive analysis: {home} v {away} (match {m.match_id}), {score}", "",
         f"Every possession of the opponent is a defensive episode: what the opponent got, how it ended, and, where a line broke, "
         f"what was observed (information, decision, execution; one player, a unit, the team). Data: {m.mode}. A factor is observed, "
         "not proven: *vulnerability* = a space the opponent could use; *potential failure* = an explicit expectation not met; "
         "*confirmed* only after a check on video; *inconclusive* = nobody clearly owned the receiver.", ""]
    fu = res.funnel.drop(columns=["def_home", "won_ball", "won_after_press"])
    if m.events is None:
        fu = fu.assign(shot="not_available", on_target="not_available", defensive_action_success="not_available")
    L += ["## Defensive Summary", ""] + summary(res) + ["",
          _table(fu.rename(columns={
              "possession_recovered": "ball recovered", "progression_prevented": "progression prevented",
              "no_major_threat_conceded": "no major threat", "defensive_action_success": "won right after pressing",
              "outcome_inconclusive": "inconclusive", "progressed": "past a line", "box": "into the box", "on_target": "on target"})), ""]
    L += ["## Key Findings", ""]
    kf = key_findings(res)
    for i, (_, what, ev, why) in enumerate(kf, start=1):
        L += [f"{i}. **{what}** {ev} *Why it matters:* {why}"]
    if not kf:
        L += ["No finding is supported by this match's data."]
    L += ["", "## Episode Analysis", "",
          "The episodes that reached our box or a shot (most dangerous first), then the best regains. All factors of every break: "
          "`tables/findings.csv`.", "", _table(episode_table(res)), ""]
    L += ["## Player / Unit Insights", "", "**Players.** Involved = marker of the receiver, or nearest defender when nobody "
          "pressed the ball; involved is not guilty. Inconclusive = he was nearest at the pass but did not own the receiver.", ""]
    pl = res.players
    if len(pl):
        show = pl[(pl["involved"] > 0) | (pl["won_ball"] > 0)].groupby("team").head(8)
        cols = ["team", "player", "minutes", "involved", "to_shot", "potential_failures", "inconclusive", "won_ball", "won_after_press"]
        if m.events is not None:
            cols.append("presses")
        L += [_table(show[cols].rename(columns={"to_shot": "to a shot", "potential_failures": "potential failures",
                                                "won_ball": "ball won", "won_after_press": "won after press"})), ""]
    if len(res.scanning):
        L += ["Body pose (experimental), while the opponent had the ball: share of time his head pointed within 90 deg of the "
              "ball, and head turns away from the ball per minute (a proxy of scanning, not of what he saw).", "",
              _table(res.scanning[["team", "player", "minutes_seen", "head_to_ball_pct", "head_turns_per_min"]].groupby("team").head(6).round(1)), ""]
    if len(br):
        un = []
        names = {"no_pressure": "nobody pressed", "no_cover": "pressed without cover", "handover": "no single marker",
                 "lines_apart": "lines apart", "kept_onside": "kept onside", "not_dropping": "back line not dropping",
                 "line_blind": "line blind to the receiver", "outnumbered": "outnumbered", "no_shift": "block did not shift"}
        for d in (True, False):
            gb = br[br["def_home"] == d]
            row = {"defending": m.team(d), "breaks": len(gb)}
            for k, lab in names.items():
                ev = int(gb[k + "_state"].isin(["present", "absent"]).sum())
                row[lab] = f"{int(gb[k].sum())} of {ev}" if ev else "not evaluated"
            un.append(row)
        L += ["**Units and team** (relations between players, not averages of them): breaks with each unit or collective factor, "
              "of the breaks where it could be evaluated (the others: data missing or the question did not arise; see "
              "`diagnostics.md`).", "", _table(pd.DataFrame(un)), ""]
    t = res.teams
    L += [_table(pd.DataFrame({"defending": t["defending"], "block length m (median)": t["length_m_median"],
                               "at the breaks": t["length_m_at_breaks"], "block width m (median)": t["width_m_median"],
                               "at the breaks ": t["width_m_at_breaks"]}).round(1)), ""]
    dz = res.decisions
    if len(dz) and (dz["state"] == "evaluated").any():
        rows = []
        for t_, g in dz[dz["state"] == "evaluated"].groupby("defending"):
            best = g["best"].map(lambda k: {"0": "stay", "A": "press", "B": "his man", "C": "cover", "D": "drop"}.get(k, k))
            rows.append({"defending": t_, "passes evaluated": len(g), "chose the best": f"{int(g['chosen_is_best'].sum())} of {len(g)}",
                         "decision efficiency (median)": _num(100 * g["decision_efficiency"].median(), ".0f") + " %",
                         "execution loss (median, points)": _num(100 * g["execution_loss"].median(), "+.1f"),
                         "most frequent best option": best.mode().iloc[0] if len(best) else "-"})
        left = dz[dz["state"] != "evaluated"]
        L += ["**Decision at the passes that broke a line (EXPERIMENTAL model).** For the marker: the danger left after each option "
              "(stay, press, go with his man, cover, drop), the best, the one he chose (direction of his real move), and how much "
              "his real position fell short of the chosen option. Danger = the goal-weighted space between ball and goal the "
              "attackers would reach first (pitch control; reaction time and spread from the literature). The model values only "
              "the space behind the ball, so it leans towards dropping: read its best option as a question for the video, not an "
              "answer. Per pass: `tables/decisions.csv`; pages `12_decision_*`." + (f" {_reasons(left)}." if len(left) else ""), "",
              _table(pd.DataFrame(rows)), ""]
    gm = res.goalmouth
    if len(gm["summary"]):
        L += ["Goal mouth (seen from the ball in shooting range, bodies as discs of the measured contact radius):", "",
              _table(gm["summary"].drop(columns="def_home").round(1)), ""]
    if len(res.blocks):
        L += ["Block height (SkillCorner phases of play; back line height measured on the tracking):", "",
              _table(res.blocks.drop(columns="def_home").round(1)), ""]
    L += ["## Recommendations", ""]
    rec = recommendations(res)
    L += rec if rec else ["No recommendation: no potential failure recurred before a shot and no factor showed an observed "
                          "association with shots in this match. The evidence does not support one."]
    L += ["", "Recommendations rest on one match: watch the listed moments (`--check`) before acting on them.", ""]
    stt = br[[k + "_state" for k in KEYS]].stack().value_counts() if len(br) else pd.Series(dtype=int)
    L += ["## Data, method and coverage", "", _table(availability(res)), "", _table(coverage(res)), "",
          f"- Observations: {len(br)} breaks, {len(res.possessions)} episodes. Of the {len(br) * len(KEYS)} factor evaluations "
          f"possible, {int(stt.get('present', 0) + stt.get('absent', 0))} were made; {int(stt.get('not_available', 0))} not_available "
          f"(data missing) and {int(stt.get('not_applicable', 0))} not_applicable (the question did not arise) are left out of every "
          "count and comparison. Reasons, sample sizes and every technical check: `diagnostics.md`.",
          f"- Pressing distance R = {_num(res.press['value'])} m (90 % interval {_num(res.press['low'])}-{_num(res.press['high'])}, "
          f"{res.press['n']} pressing actions).",
          "- Usual gap between middle and back line: " + ", ".join(f"{m.team(d)} {_num(v)} m" for d, v in res.gaps.items()) + ".",
          f"- Fixed: field of view {config.FIELD_OF_VIEW_DEG:.0f} deg; ownership and scanning window 3 s; runs read "
          f"{config.CARRY_LOOKBACK_S:.0f} s before the line; a shot followed {config.SHOT_WINDOW_S:.0f} s; keeper's reach 2 m.",
          "- Links between a factor and what followed are *plausible contributions* (it came first, in the same episode) or "
          "*observed associations* (shot rates with and without it); no result here is a supported causal effect.", ""]
    if res.notes:
        L += ["Notes:", ""] + [f"- {n}" for n in res.notes] + [""]
    return "\n".join(L)


def diagnostics(res) -> str:
    """The technical report: every state and why, every comparison with its sample, the body-pose checks, the estimated lines,
    the goals' attribution, the thresholds. Kept apart from the coach's report."""
    from analytics_cup import breakdown, causes
    m, br = res.m, res.breaks
    L = [f"# Diagnostics: match {m.match_id} ({m.team(True)} v {m.team(False)})", "",
         f"Data: {m.mode}. Everything below supports report.md; nothing here is a finding by itself.", ""]
    # 1. the states of the factors
    L += ["## 1. Factor states", "",
          "present / absent = evaluated; not_available = data missing; not_applicable = the question does not arise at that break. "
          "Only the evaluated breaks enter any count or comparison.", ""]
    if len(br):
        L += [_table(causes.state_counts(br).drop(columns="key")), ""]
        st = res.states.merge(br[["defending"]], left_on="break", right_index=True)
        why = st[st["state"].isin(["not_available", "not_applicable"])].groupby(["key", "state", "reason"]).size()
        why = why.reset_index(name="breaks").assign(factor=lambda x: x["key"].map(LABEL))
        L += ["Why a factor was not evaluated:", "", _table(why[["factor", "state", "reason", "breaks"]]), ""]
    # 2. comparisons
    c = res.compare
    L += ["## 2. Shot rates with and without each factor", "",
          f"Only evaluated breaks. With at least {config.MIN_GROUP_N} on each side: 90 % "
          "Wilson intervals of the two rates and the 90 % Newcombe interval of their difference (observed association when it "
          "excludes 0). Fewer: insufficient sample, no interval. With many factors compared, some associations appear by chance; "
          "none is an effect.", ""]
    if len(c):
        cc = c.copy()
        for col in ("rate_with", "rate_without", "low_with", "high_with", "low_without", "high_without", "difference", "diff_low",
                    "diff_high"):
            cc[col] = (100 * cc[col]).round(0)
        L += [_table(cc[["group", "factor", "evaluated", "excluded_not_available", "excluded_not_applicable", "breaks_with",
                         "shot_with", "rate_with", "breaks_without", "shot_without", "rate_without", "diff_low", "diff_high",
                         "association"]]), ""]
    # 3. pressure on the ball carrier
    cp, ps = res.pressure, res.pressure_summary
    L += ["## 3. Defensive success: pressure on the ball carrier and cover", ""]
    if len(cp):
        L += [_table(ps.round(2)), ""]
        left = cp[~cp["pressure"].isin(["present", "absent"])]
        if len(left):
            L += ["Spells not evaluated:", "", _table(left.groupby(["defending", "pressure", "reason"]).size().reset_index(name="spells")), ""]
    else:
        L += ["_no spell_", ""]
    # 3b. the decision model
    L += ["## 3b. Decision model (experimental)", "",
          f"Top speed {_num(__import__('analytics_cup.decision', fromlist=['x']).max_speed(m))} m/s (measured, quantile "
          f"{config.VMAX_QUANTILE}); reaction {config.REACT_S} s and control spread {config.CONTROL_SIGMA_S} s (literature, assumed); "
          f"grid {config.GRID_M} m; a marker who moved less than {config.MOVE_MIN_M} m stayed.", ""]
    if len(res.decisions):
        L += [_table(res.decisions.drop(columns="def_home").round(3)), ""]
    # 4. body pose
    ps_ = m.pose_sync
    L += ["## 4. Body pose", ""]
    if ps_ is None:
        L += ["No body-pose file for this match: every pose indicator is not_available.", ""]
    else:
        from analytics_cup import config as C, sight
        L += [f"Status: **{ps_['status']}**" + (f" ({'; '.join(ps_['reasons'])})" if ps_["reasons"] else "") + ". The thresholds are "
              "provisional (config.py): the pose indicators are experimental.", "",
              _table(pd.DataFrame(ps_["checks"]).astype(str)), "",
              f"Skeletons read at the tracking frames: {ps_['skeletons_read']:,}. Usable head {100 * np.nan_to_num(ps_['head_share']):.0f} %, "
              f"chest {100 * np.nan_to_num(ps_['chest_share']):.0f} %, legs {100 * np.nan_to_num(ps_['legs_share']):.0f} %. No joint is "
              "interpolated; frames without a chest inside a turn are counted (turn_gap_frames in breaks.csv).", ""]
        if ps_["excluded"]:
            L += ["Left out, by reason:", "",
                  _table(pd.DataFrame([{"reason": k, "skeletons": v} for k, v in ps_["excluded"].items()])), ""]
        L += ["Indicators by lag tolerance (a warning is accepted only within it):", "",
              _table(pd.DataFrame([{"group": g, "indicators": w, "tolerance_s": C.POSE_LAG_TOLERANCE_S[g],
                                    "usable here": "yes" if sight.pose_usable(m, g)[0] else "no: " + sight.pose_usable(m, g)[1]}
                                   for g, w in (("moment", "head and chest at the pass, chest-to-ball, stance, no head turned"),
                                                ("window", "head not turned to his man for 3 s"),
                                                ("turn", "turning time and speed"),
                                                ("profile", "head turns per minute, 5-minute information pages"))])), ""]
    # 5. estimated lines
    L += ["## 5. Estimated lines (geometric groups)", "",
          "How often each geometric group held the players the match sheet lists for it, while the opponent had the ball (one "
          "frame a second). A check of the geometry, not a confirmation of the tactical lines.", "",
          _table(breakdown.group_agreement(m, res.player_possessions).round(3)), ""]
    # 6. goals
    L += ["## 6. Goals and the possessions they are credited to", "",
          "A goal belongs to the last possession of the scoring team before it when nobody else had the ball in between, when "
          "the defending team only touched it (2 s or less: a deflection, a block, a parry), or when the ball was not seen in "
          "the goal. Goals found from the ball, the score in the events, `lead_to_goal`, the kick-off after them and the final "
          "score of the match file (`evidence`).", "",
          _table(res.goal_attribution) if len(res.goal_attribution) else "_no goal_\n", ""]
    # 7. thresholds
    from analytics_cup import config as C
    rc = res.goalmouth["radius"]
    L += ["## 7. Measured values and settings", "",
          f"- Pressing distance R = {_num(res.press['value'])} m (90 % interval {_num(res.press['low'])}-{_num(res.press['high'])}, "
          f"{res.press['n']} pressing actions; needs {C.MIN_PRESSES}).",
          f"- Contact radius {_num(rc['value'], '.2f')} m; shooting range {_num(res.goalmouth['range_m'], '.0f')} m.",
          "- Usual gap between the estimated middle and back lines: " + ", ".join(f"{m.team(d)} {_num(v)} m" for d, v in res.gaps.items()) + ".",
          f"- Minimum sample for a comparison: {C.MIN_GROUP_N} evaluated breaks (or spells) on each side; intervals at 90 % "
          f"(z = {C.Z_90}).",
          f"- Completeness: a team is complete at a frame when as many outfield players are located as at any frame within "
          f"{C.COMPLETE_WINDOW_S:.0f} s.",
          f"- Body pose: joint error limit {C.POSE_MAX_ERROR_CM:.0f} cm; sync sample every {C.SYNC_EVERY_S:.0f} s, lag searched "
          f"+-{C.SYNC_LAG_FRAMES} pose frames, at least {C.SYNC_MIN_SAMPLES} samples, identity > {C.SYNC_IDENTITY_MIN:.0%}.", ""]
    if res.notes:
        L += ["## Notes", ""] + [f"- {n}" for n in res.notes] + [""]
    return "\n".join(L)
