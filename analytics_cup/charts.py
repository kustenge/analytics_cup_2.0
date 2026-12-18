"""The charts of a match, each answering one question, in the order information - decision - execution (16:9, white page).

  1_defensive_funnel    Defensive funnel: how far did each opponent possession get, and what did the defence stop?
  2_where_it_broke      Where did the defence break, and what followed?
  3_factors             What was observed at the breaks: information, decision, execution?
  4_process             Information, decision or execution: one player, a unit or the team?
  5_players             Which defenders won the ball, and which were involved in the breaks?
  6_block_evolution.gif How the defensive block moved through the match (5-minute windows)
  7_block_height        Which way of defending let the opponent through most often?
  8_body_pose           Where did the defenders' heads point? (matches with body pose only)
  9_information_<team>  Head towards the ball and the nearest attacker, 5 minutes at a time (matches with body pose only)
  10_goal_mouth         How much of the goal was exposed, and where did the shots go?
  11_pressure           Did we press the ball carrier, and what came next? (defensive success)
  12_decision_<n>       Information, decision, execution at the most dangerous passes, the whole team on the pitch
                        (decision model EXPERIMENTAL)

Colours. A graded value (a share, a rate, a danger) goes from red (the worst value on the page) through yellow (the average)
to green (the best); the number is always written beside it. Categories (teams, kinds of factor) use their own colours.
"""
from __future__ import annotations

import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, to_rgb  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Wedge  # noqa: E402

from analytics_cup import breakdown, config  # noqa: E402
from analytics_cup.causes import KEYS, LABEL, LEVEL, PROCESS  # noqa: E402
from analytics_cup.levels import PROCESSES, TIERS, causes_of, name  # noqa: E402

INK, INK2, GRID = "#1f1f1f", "#5f6368", "#e3e3e3"
RED, YELLOW, GREEN, NA_COLOR = "#d73027", "#fee08b", "#1a9850", "#e9e9e9"
RYG = LinearSegmentedColormap.from_list("ryg", [RED, "#fc8d59", YELLOW, "#91cf60", GREEN])
# ordinal outcomes: what a break / a possession produced (green = nothing, red = a goal)
LEVEL_COLOR = {0: GREEN, 1: YELLOW, 2: "#fdae61", 3: "#f46d43", 4: "#a50026"}
LEVEL_NAME = {0: "nothing", 1: "past a line, no shot", 2: "shot off target", 3: "shot on target", 4: "goal"}
PROCESS_COLOR = {"information": "#56B4E9", "decision": "#0072B2", "execution": "#CC79A7"}
PROCESS_TEXT = {"information": "INFORMATION: what he could know", "decision": "DECISION: what he chose",
                "execution": "EXECUTION: how he did it"}
TIER_TEXT = {"individual": "player", "unit": "unit", "collective": "team"}
WON_COLOR = GREEN
DEF_COLOR, ATT_COLOR = "#0072B2", "#E69F00"
W_IN, H_IN, DPI = 13.33, 7.5, 150

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})


def grade(values, better: str = "low", centre: float | None = None, lo: float | None = None, hi: float | None = None) -> np.ndarray:
    """0 (worst) .. 0.5 (the average, or `centre`) .. 1 (best) for every value; NaN stays NaN. better: 'low' or 'high'."""
    v = np.asarray(values, float)
    ok = np.isfinite(v)
    out = np.full(v.shape, np.nan)
    if not ok.any():
        return out
    lo = float(np.nanmin(v)) if lo is None else lo
    hi = float(np.nanmax(v)) if hi is None else hi
    c = float(np.nanmean(v)) if centre is None else centre
    c = min(max(c, lo), hi)
    t = np.full(v.shape, 0.5)
    below, above = ok & (v <= c), ok & (v > c)
    if c > lo:
        t[below] = 0.5 * (v[below] - lo) / (c - lo)
    if hi > c:
        t[above] = 0.5 + 0.5 * (v[above] - c) / (hi - c)
    t = np.clip(t, 0, 1)
    out[ok] = (1 - t[ok]) if better == "low" else t[ok]
    return out


def ryg(values, better: str = "low", **kw) -> list:
    """The red-yellow-green colour of every value (grey when NaN)."""
    return [RYG(g) if np.isfinite(g) else NA_COLOR for g in np.atleast_1d(grade(values, better, **kw))]


def text_on(colour) -> str:
    r, g, b = to_rgb(colour)
    return "white" if 0.2126 * r + 0.7152 * g + 0.0722 * b < 0.45 else INK


def ball_icon(ax, x, y, size: float = 150, zorder: int = 7) -> None:
    """A football: a goal on the charts."""
    ax.scatter(x, y, s=size, color="white", edgecolor=INK, linewidth=1.3, zorder=zorder)
    ax.scatter(x, y, s=size * 0.28, marker="p", color=INK, zorder=zorder + 1)


def ball_handle(label: str = "goal") -> Line2D:
    return Line2D([], [], marker="o", ls="", markerfacecolor="white", markeredgecolor=INK, markersize=10, label=label)


def name_pos(m, pid) -> str:
    """'4 J. Smith (CB)': number, name and listed position."""
    s = name(m, pid)
    if not s:
        return s
    role = m.roster.at[int(pid), "role"] if "role" in m.roster else None
    return f"{s} ({role})" if isinstance(role, str) and role else s


def _page(title: str, subtitle: str, note: str = ""):
    fig = plt.figure(figsize=(W_IN, H_IN), dpi=DPI, facecolor="white")
    fig.text(0.5, 0.96, title, fontsize=17, weight="bold", color=INK, va="top", ha="center")
    fig.text(0.5, 0.905, "\n".join(textwrap.wrap(subtitle, 178)), fontsize=10.2, color=INK2, va="top", ha="center",
             multialignment="center")
    if note:
        fig.text(0.5, 0.015, "\n".join(textwrap.wrap(note, 190)), fontsize=8.3, color=INK2, va="bottom", ha="center",
                 multialignment="center")
    return fig


def _save(fig, out: Path, name: str) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    p = out / f"{name}.png"
    fig.savefig(p, dpi=DPI, facecolor="white")
    plt.close(fig)
    return p


def pitch(ax, L: float, W: float, half: bool = False, color: str = "#9aa0a6", xmax: float | None = None):
    """A pitch with the defended goal on the left (x = -L/2); half=True shows the defending half plus 10 m (or up to xmax)."""
    lw = 1.0
    ax.add_patch(plt.Rectangle((-L / 2, -W / 2), L, W, fill=False, ec=color, lw=lw))
    ax.plot([0, 0], [-W / 2, W / 2], color=color, lw=lw)
    ax.add_patch(plt.Circle((0, 0), 9.15, fill=False, ec=color, lw=lw))
    for s in (-1, 1):
        x = s * L / 2
        ax.add_patch(plt.Rectangle((x if s < 0 else x - 16.5, -20.16), 16.5, 40.32, fill=False, ec=color, lw=lw))
        ax.add_patch(plt.Rectangle((x if s < 0 else x - 5.5, -9.16), 5.5, 18.32, fill=False, ec=color, lw=lw))
        ax.plot([x, x], [-3.66, 3.66], color=INK, lw=3)
    right = xmax if xmax is not None else (10 if half else L / 2)
    ax.set_xlim(-L / 2 - 2, right + 2)
    ax.set_ylim(-W / 2 - 2, W / 2 + 2)
    ax.set_aspect("equal")
    ax.axis("off")


def _hbar_axes(ax):
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)


# ---------------------------------------------------------------------------------------------------------------------
GOT_CATS = [(0, "no line broken, no box, no shot", GREEN), (1, "past our estimated middle or back line", "#d9ef8b"),
            (2, "into our box", YELLOW), (3, "shot off target", "#fdae61"), (4, "shot on target", "#f46d43"), (5, "goal", "#a50026")]
WON_CATS = [("possession_recovered", "ball recovered"), ("progression_prevented", "progression prevented"),
            ("no_major_threat_conceded", "no major threat (no box, no shot)"),
            ("defensive_action_success", "won right after our pressing"), ("outcome_inconclusive", "could not be read")]


FUNNEL = [(0, "opponent possessions", "#bdbdbd"), (1, "past our middle or back line", "#d9ef8b"),
          (2, "into our box, or a shot", YELLOW), (3, "a shot", "#fdae61"), (4, "a shot on target", "#f46d43"), (5, "a goal", "#a50026")]


def funnel(res, out: Path) -> Path:
    """The defensive funnel: how many opponent possessions got at least that far (each possession once), and the outcomes
    favourable to the defence (each counted on its own)."""
    m, ep = res.m, res.possessions
    fig = _page("Defensive funnel: how far did the opponent get?",
                "Left: every possession of the opponent, and how many of them got at least as far as each step (a possession that "
                "scored also counts in every step above). Right: the outcomes favourable to the defence, each counted on its own.",
                "Ball recovered: the next possession was ours, in open play. Progression prevented: no line broken, no box entry, no "
                "shot, and the ball no closer to our goal at the end than at the start. A favourable outcome is not proof of good "
                "defending (the opponent may have erred). Lines are estimated geometric groups, not the coach's lines.")
    for k, d in enumerate((True, False)):
        g = ep[ep["def_home"] == d] if len(ep) else ep
        n = len(g)
        top = 0.79 - 0.385 * k
        lv = g["got_level"].to_numpy(int) if n else np.array([], int)
        goals = int((lv == 5).sum())
        shots = int((lv >= 3).sum())
        fig.text(0.5, top + 0.04, f"{m.team(d)} defending: {n} possessions · {shots} to a shot conceded · {goals} to a goal conceded",
                 fontsize=12.5, weight="bold", color=INK, ha="center")
        ax = fig.add_axes([0.24, top - 0.30, 0.30, 0.30])
        vals = [n if s_ == 0 else int((lv >= s_).sum()) for s_, _, _ in FUNNEL]
        y = np.arange(len(FUNNEL))[::-1]
        mx = max(max(vals) if vals else 1, 1)
        for yy, v, (_, lab, c) in zip(y, vals, FUNNEL):
            ax.barh(yy, v, left=(mx - v) / 2, color=c, height=0.78, edgecolor="white")
            ax.text(mx + mx * 0.04, yy, f"{v}" + (f"  ({100 * v / n:.0f} %)" if n and v else ""), va="center", fontsize=9, color=INK)
            ax.text(-mx * 0.04, yy, lab, va="center", ha="right", fontsize=9, color=INK)
        ax.set_xlim(-mx * 0.02, mx * 1.3)
        ax.set_ylim(-0.6, len(FUNNEL) - 0.4)
        ax.axis("off")
        bx = fig.add_axes([0.70, top - 0.30, 0.18, 0.30])
        keys = [(c, lab) for c, lab in WON_CATS if not (c == "defensive_action_success" and m.events is None)]
        wv = [int((g[c] == True).sum()) if n else 0 for c, _ in keys]  # noqa: E712 - None = not decidable
        y2 = np.arange(len(keys))[::-1]
        bx.barh(y2, wv, color=[WON_COLOR if c != "outcome_inconclusive" else "#BDBDBD" for c, _ in keys], height=0.62)
        mx2 = max(max(wv) if wv else 1, 1)
        for yy, v in zip(y2, wv):
            bx.text(v + mx2 * 0.03, yy, f"{v}" + (f" ({100 * v / n:.0f} %)" if n and v else ""), va="center", fontsize=8.8, color=INK)
        bx.set_yticks(y2, [lab for _, lab in keys], fontsize=8.8)
        bx.set_xlim(0, mx2 * 1.6)
        _hbar_axes(bx)
        if k == 0:
            ax.set_title("How far the opponent got", loc="center", fontsize=10.5, color=INK2)
            bx.set_title("Outcomes favourable to the defence", loc="center", fontsize=10.5, color=INK2)
    return _save(fig, out, "1_defensive_funnel")


ZONE_X = (0.0, 16.5, 35.0, np.inf)              # depth bands, metres from our goal line: box, edge of the box to 35 m, beyond
ZONE_Y = (-np.inf, -20.16, 20.16, np.inf)       # lanes: one wing, the width of the box, the other wing


def zone_counts(m, g) -> tuple:
    """(breaks, to a shot, to a goal) in the 3 x 3 zones (depth from our goal line x lane) where the ball was received."""
    n, s, gl = np.zeros((3, 3), int), np.zeros((3, 3), int), np.zeros((3, 3), int)
    for r in g.itertuples():
        _, _, bx1, by1 = m.norm(bool(r.def_home), int(r.t1))
        if not (np.isfinite(bx1) and np.isfinite(by1)):
            continue
        i = int(np.searchsorted(ZONE_X, bx1 + m.L / 2, side="right") - 1)
        j = int(np.searchsorted(ZONE_Y, by1, side="right") - 1)
        i, j = min(max(i, 0), 2), min(max(j, 0), 2)
        n[i, j] += 1
        s[i, j] += int(r.level >= 2)
        gl[i, j] += int(r.level >= 4)
    return n, s, gl


def chain_counts(g) -> dict:
    """Breaks, the possessions they belong to, and how many of those possessions went on to a shot / a goal (each once)."""
    if not len(g):
        return {"breaks": 0, "possessions": 0, "shot": 0, "goal": 0}
    lv = g.groupby("possession")["level"].max()
    return {"breaks": len(g), "possessions": len(lv), "shot": int((lv >= 2).sum()), "goal": int((lv >= 4).sum())}


def where(res, out: Path) -> Path:
    m, br = res.m, res.breaks
    fig = _page("Where did the defence break, and what followed?",
                "Our half, goal on the left. Zones: breaks received there (red = most, yellow = average, green = fewest). One "
                "possession can break our lines several times: its breaks are joined by a dotted line and numbered. Solid red line: "
                "the ball's path in a possession that scored, to the finish (ball).",
                "Under each pitch: breaks, the possessions they belong to, and the shots and goals conceded in the match (each "
                "possession once, with or without a break); the zone counts are breaks. A line "
                "= the deepest (back) or second (middle) band of our outfield players at that moment (estimated geometric groups). "
                "Zones: the box, from the box to 35 m, beyond 35 m (further up: drawn at the edge); box width and the two wings.")
    xmax = 8.0
    counts = {d: zone_counts(m, br[br["def_home"] == d] if len(br) else br) for d in (True, False)}
    allv = np.concatenate([counts[d][0].ravel() for d in (True, False)]).astype(float)
    for k, d in enumerate((True, False)):
        ax = fig.add_axes([0.035 + 0.485 * k, 0.21, 0.445, 0.60])
        pitch(ax, m.L, m.W, xmax=xmax)
        n, s_, gl = counts[d]
        cl = ryg(n.ravel(), "low", centre=float(allv.mean()), lo=float(allv.min()), hi=float(allv.max()))
        for i in range(3):
            x0 = -m.L / 2 + ZONE_X[i]
            x1 = min(-m.L / 2 + ZONE_X[i + 1], xmax)
            for j in range(3):
                y0, y1 = max(ZONE_Y[j], -m.W / 2), min(ZONE_Y[j + 1], m.W / 2)
                ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, color=cl[3 * i + j], alpha=0.40, lw=0, zorder=0))
                ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="white", lw=2, zorder=1))
                ax.text((x0 + x1) / 2, y1 - 1.8, f"{n[i, j]}", ha="center", va="top", fontsize=14, weight="bold", color=INK, zorder=2)
                if n[i, j]:
                    ax.text((x0 + x1) / 2, y1 - 6.6, f"{s_[i, j]} shot · {gl[i, j]} goal", ha="center", va="top", fontsize=7.6,
                            color=INK, zorder=2)
        g = br[br["def_home"] == d].sort_values("t1") if len(br) else br
        ga = res.goal_attribution
        goal_pos = set()
        for r in ga[ga["attributed"].astype(bool) & (ga["scoring"] == m.team(not d))].itertuples() if len(ga) else []:
            goal_pos.add(r.episode)                          # the goal's sequence: the ball's path, solid, to the finish
            ep = res.possessions[res.possessions["possession"] == r.episode]
            if ep.empty:
                continue
            i0, i_g = m.idx(int(ep["frame_start"].iloc[0])), m.idx(int(r.frame_id))
            if i0 < 0 or i_g < 0:
                continue
            idx = np.arange(i0, i_g + 1, max(1, int(config.FPS / 5)))
            sgn = np.array([m.sign(d, int(i)) for i in idx])
            xs, ys = m.bx[idx] * sgn, m.by[idx] * sgn
            ok = np.isfinite(xs) & np.isfinite(ys)
            ax.plot(xs[ok], ys[ok], color="#a50026", lw=2.2, alpha=0.9, zorder=3, solid_capstyle="round", clip_on=True)
            fin = ok & (xs > -m.L / 2)                       # the finish: the last point on the pitch
            if fin.any():
                ball_icon(ax, xs[fin][-1], ys[fin][-1], 170)
                ax.text(xs[fin][-1] + 1.6, ys[fin][-1] - 2.4 - 2.6 * (len(goal_pos) - 1), f"goal {r.clock}", fontsize=7.5,
                        weight="bold", color="#a50026", zorder=8,
                        bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.8))
        for pos, seq in (g.groupby("possession") if len(g) else []):
            pts = []
            for r in seq.itertuples():
                _, _, bx1, by1 = m.norm(d, int(r.t1))
                if np.isfinite(bx1):
                    pts.append((min(bx1, xmax), by1, r))
            if not pts:
                continue
            lev = int(seq["level"].max())
            if len(pts) > 1 and pos not in goal_pos:
                ax.plot([p_[0] for p_ in pts], [p_[1] for p_ in pts], color=INK2, lw=1, ls=":", zorder=3)
            for q, (x, y, r) in enumerate(pts):
                ax.scatter(x, y, s=50, marker="o" if r.line_no == 2 else "^", color=LEVEL_COLOR[lev], edgecolor=INK,
                           linewidth=0.7, zorder=4)
                if len(pts) > 1:
                    ax.text(x + 1.1, y + 1.1, f"{q + 1}", fontsize=7, color=INK, zorder=6)
        c = chain_counts(g)
        e_ = res.possessions[res.possessions["def_home"] == d] if len(res.possessions) else res.possessions
        if len(e_):                                          # shots and goals of every possession, with a break or not
            c["shot"], c["goal"] = int((e_["got_level"] >= 3).sum()), int((e_["got_level"] >= 5).sum())
        ax.set_title(f"{m.team(d)} defending", loc="center", fontsize=12.5, weight="bold", color=INK)
        fx = fig.add_axes([0.035 + 0.485 * k, 0.135, 0.445, 0.05])
        steps = [(f"{c['breaks']} breaks", "#e0e0e0"), (f"{c['possessions']} possessions", "#d9ef8b"),
                 (f"{c['shot']} shot{'s' if c['shot'] != 1 else ''} conceded", "#fdae61"),
                 (f"{c['goal']} goal{'s' if c['goal'] != 1 else ''} conceded", "#a50026")]
        for q, (t_, cc) in enumerate(steps):
            fx.add_patch(plt.Rectangle((q, 0.1), 0.94, 0.8, color=cc, lw=0))
            fx.text(q + 0.47, 0.5, t_, ha="center", va="center", fontsize=8.2, color=text_on(cc), weight="bold")
            if q < 3:
                fx.text(q + 0.97, 0.5, "›", ha="center", va="center", fontsize=11, color=INK2)
        fx.set_xlim(0, 4)
        fx.set_ylim(0, 1)
        fx.axis("off")
    handles = [Line2D([], [], marker="o", ls="", color=LEVEL_COLOR[k], markeredgecolor=INK, markersize=8, label=f"possession: {LEVEL_NAME[k]}")
               for k in (1, 2, 3, 4)] + [Line2D([], [], color="#a50026", lw=2.2, label="goal: ball path"), ball_handle("finish")]
    handles += [Line2D([], [], marker="o", ls="", color="#bbb", markersize=7, label="middle line"),
                Line2D([], [], marker="^", ls="", color="#bbb", markersize=7, label="back line")]
    fig.legend(handles=handles, loc="lower center", ncol=8, frameon=False, bbox_to_anchor=(0.5, 0.075), fontsize=8.2,
               columnspacing=1.0, handletextpad=0.4)
    return _save(fig, out, "2_where_it_broke")


def _factor_rows(br) -> list:
    """[(process, [keys evaluated somewhere, individual -> unit -> team])] in the order information, decision, execution."""
    out = []
    for p in PROCESSES:
        ks = [k for t in TIERS for k in KEYS if PROCESS[k] == p and LEVEL[k] == t
              and len(br) and br[k + "_state"].isin(["present", "absent"]).any()]
        if ks:
            out.append((p, ks))
    return out


def causes(res, out: Path) -> Path:
    m, br = res.m, res.breaks
    rows = _factor_rows(br)
    fig = _page("What was observed at the breaks: information, decision, execution?",
                "Each factor: the share of the breaks where it could be judged at which it was present (red = most frequent, "
                "yellow = average, green = least), and how many of those breaks went on to a shot and to a goal conceded.",
                f"Pressing distance R = {res.press['value']:.1f} m, measured on this match (9 of 10 pressing actions start closer). "
                "Judged: data available and the question arose (e.g. 'beaten one against one' only on a run with the ball). Player / "
                "unit / team: who the factor is about. Factors never judgeable on this match (e.g. body pose on a match without it) "
                "are left out.")
    pct = {}
    for d in (True, False):
        g = br[br["def_home"] == d] if len(br) else br
        for _, ks in rows:
            for k in ks:
                ev = int(g[k + "_state"].isin(["present", "absent"]).sum()) if len(g) else 0
                pct[(d, k)] = (100 * int(g[k].sum()) / ev if ev else np.nan, int(g[k].sum()) if len(g) else 0, ev,
                               int((g[k].astype(bool) & (g["level"] >= 2)).sum()) if len(g) else 0,
                               int((g[k].astype(bool) & (g["level"] >= 4)).sum()) if len(g) else 0)
    vals = np.array([v[0] for v in pct.values()], float)
    # y positions: a header line per process, then its factors
    ys, labels, y = [], [], 0.0
    for p, ks in rows:
        ys.append(("h", p, y))
        y -= 1
        for k in ks:
            ys.append(("f", k, y))
            y -= 1
        y -= 0.4
    for k_, d in enumerate((True, False)):
        ax = fig.add_axes([0.31 + 0.355 * k_, 0.12, 0.25, 0.70])
        keys = [(k, yy) for t, k, yy in ys if t == "f"]
        v = np.array([pct[(d, k)][0] for k, _ in keys], float)
        cols = ryg(v, "low", centre=float(np.nanmean(vals)) if np.isfinite(vals).any() else None,
                   lo=float(np.nanmin(vals)) if np.isfinite(vals).any() else None,
                   hi=float(np.nanmax(vals)) if np.isfinite(vals).any() else None)
        for (k, yy), val, col in zip(keys, v, cols):
            ax.barh(yy, 100, color="#f3f3f3", height=0.66, zorder=0)
            _, n, ev, sh, gl = pct[(d, k)]
            if ev:
                ax.barh(yy, val, color=col, height=0.66, zorder=1)
                ax.text(102, yy, f"{val:.0f} %  {n} of {ev} · {sh} shot · {gl} goal", va="center", fontsize=8.2, color=INK)
            else:
                ax.text(2, yy, "not judged", va="center", fontsize=8.2, color=INK2)
        for t, p, yy in ys:
            if t == "h":
                ax.axhline(yy - 0.45, color=GRID, lw=0.8)
        ax.set_xlim(0, 160)
        ax.set_ylim(y + 0.2, 0.8)
        ax.axis("off")
        ax.set_title(f"{m.team(d)} defending ({len(br[br['def_home'] == d]) if len(br) else 0} breaks)", loc="center", fontsize=12,
                     weight="bold", color=INK)
        if k_ == 0:                                           # the labels, once, left of the first panel
            for t, k, yy in ys:
                if t == "h":
                    ax.text(-4, yy, PROCESS_TEXT[k], ha="right", va="center", fontsize=9.5, weight="bold",
                            color=PROCESS_COLOR[k])
                else:
                    ax.text(-4, yy, f"{LABEL[k]}  ·  {TIER_TEXT[LEVEL[k]]}", ha="right", va="center", fontsize=9, color=INK)
    return _save(fig, out, "3_factors")


def process_cells(br, d) -> dict:
    """(tier, process) -> (breaks with a factor of that cell present, of them to a shot, to a goal, breaks where one could be
    judged, the factors judged at least once, the factors never judgeable)."""
    from analytics_cup.causes import KEYS as K
    g = br[br["def_home"] == d] if len(br) else br
    out = {}
    for i, t in enumerate(TIERS):
        for j, p in enumerate(PROCESSES):
            ks = [k for k in K if LEVEL[k] == t and PROCESS[k] == p]
            if not len(g):
                out[(i, j)] = (0, 0, 0, 0, [], ks)
                continue
            st = g[[k + "_state" for k in ks]].isin(["present", "absent"])
            hit = g[ks].astype(bool).any(axis=1)
            ev = st.any(axis=1)
            used = [k for k in ks if st[k + "_state"].any()]
            out[(i, j)] = (int(hit.sum()), int((hit & (g["level"] >= 2)).sum()), int((hit & (g["level"] >= 4)).sum()), int(ev.sum()),
                           used, [k for k in ks if k not in used])
    return out


def process(res, out: Path) -> Path:
    m, br = res.m, res.breaks
    cells = {d: process_cells(br, d) for d in (True, False)}
    never = sorted({LABEL[k] for d in cells for c in cells[d].values() for k in c[5]}
                   - {LABEL[k] for d in cells for c in cells[d].values() for k in c[4]})
    pose = "with body pose" if m.head is not None else "no body pose, so the head and chest factors are not available"
    fig = _page("Information, decision or execution: one player, a unit or the team?",
                "A break counts once in a cell when at least one factor of that kind (list below) was present, out of the breaks "
                "where one could be judged; then how many went on to a shot and a goal conceded. 0 = judged, never observed.",
                "Player: information = blind side (+ head away, head not turned for 3 s: pose); decision = did not go with his man; "
                "execution = too late, beaten 1 v 1 (+ man behind his chest: pose). Unit: information = receiver on the blind side of "
                "the whole line; decision = nobody pressed, no single marker, no cover, lines apart; execution = runner kept onside, "
                "back line not dropping. Team: information = no head turned to the receiver (pose); decision = outnumbered; "
                f"execution = block did not shift. This match: {pose}."
                + (f" Never judgeable here: {', '.join(never)}." if never else ""))
    shares = np.array([100 * c[0] / c[3] if c[3] else np.nan for d in cells for c in cells[d].values()], float)
    fin = np.isfinite(shares)
    for k, d in enumerate((True, False)):
        ax = fig.add_axes([0.12 + 0.47 * k, 0.21, 0.34, 0.57])
        for (i, j), (b, s_, gl, e, used, _) in cells[d].items():
            v = 100 * b / e if e else np.nan
            col = ryg([v], "low", centre=float(np.nanmean(shares)) if fin.any() else None,
                      lo=float(np.nanmin(shares)) if fin.any() else None, hi=float(np.nanmax(shares)) if fin.any() else None)[0]
            ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, color=col, ec="white", lw=3))
            if not e:
                txt, fs = "not judged", 10
            elif not b:
                txt, fs = f"0 of {e}\nnever observed", 10.5
            else:
                txt, fs = f"{b} of {e}  ({v:.0f} %)\n{s_} shot · {gl} goal", 10.5
            ax.text(j, i, txt, ha="center", va="center", fontsize=fs, color=text_on(col) if e else INK2)
        ax.set_xlim(-0.5, 2.5)
        ax.set_ylim(2.5, -0.5)
        ax.set_xticks(range(3), [p.capitalize() for p in PROCESSES], fontsize=11)
        ax.set_yticks(range(3), ["One player", "A unit", "The team"], fontsize=11)
        ax.tick_params(length=0)
        for s2 in ax.spines.values():
            s2.set_visible(False)
        c = chain_counts(br[br["def_home"] == d] if len(br) else br)
        ax.set_title(f"{m.team(d)} defending: {c['breaks']} breaks · {c['shot']} to a shot · {c['goal']} to a goal",
                     loc="center", fontsize=11.5, weight="bold", color=INK)
    return _save(fig, out, "4_process")


def players(res, out: Path, top: int = 9) -> Path:
    m, t = res.m, res.players
    fig = _page("Which defenders won the ball, and which were involved in the breaks?",
                "Left of the line, green: episodes he ended by winning the ball. Right: the breaks he was involved in, as the marker of "
                "the receiver (his information, decision and execution factors) or as the nearest defender when nobody pressed the "
                "ball. Involved is not guilty: a break has several authors. In brackets: his listed position.",
                "Marker: the defender nearest to the receiver when the pass was played (a run with the ball: the nearest defender "
                "goal-side of it). Inconclusive: nearest at the pass, but not the receiver's nearest defender for more than half of "
                "the 3 s before it. To a shot / goal: how many of his breaks went on to one.")
    cats = [("information", "information"), ("decision", "decision"), ("execution", "execution"), ("inconclusive", "inconclusive"),
            ("nearest_no_pressure", "nearest, nobody pressed"), ("marker_no_factor", "marker, no factor")]
    colors = [PROCESS_COLOR["information"], PROCESS_COLOR["decision"], PROCESS_COLOR["execution"], "#c9c9c9", "#8c8c8c", "#e6e6e6"]
    for k, d in enumerate((True, False)):
        ax = fig.add_axes([0.14 + 0.48 * k, 0.14, 0.27, 0.66])
        g = t[t["team"] == m.team(d)] if len(t) else t
        if len(g):
            g = g.assign(o=g["involved"] + g["won_ball"]).sort_values(["o", "involved"], ascending=False).head(top)
        if g.empty:
            ax.axis("off")
            ax.set_title(f"{m.team(d)} defending: no defender to show", loc="center", fontsize=12, weight="bold")
            continue
        y = np.arange(len(g))[::-1]
        won, wp = g["won_ball"].to_numpy(float), g["won_after_press"].to_numpy(float)
        ax.barh(y, -won, color=WON_COLOR, height=0.62)
        left = np.zeros(len(g))
        for (c, _), col in zip(cats, colors):
            v = g[c].to_numpy(float)
            ax.barh(y, v, left=left, color=col, height=0.62, edgecolor="white", linewidth=1)
            left += v
        span = max(left.max(), won.max(), 1)
        for yy, r, l, w, p in zip(y, g.itertuples(), left, won, wp):
            if r.involved:
                ax.text(l + span * 0.03, yy, f"{r.involved} involved · {r.to_shot} to a shot"
                        + (f" · {r.goals} goal{'s' if r.goals > 1 else ''}" if r.goals else ""), va="center", fontsize=8.3, color=INK)
            if w:
                ax.text(-w - span * 0.03, yy, f"{int(w)} won" + (f"\n{int(p)} after a press" if p else ""), va="center", ha="right",
                        fontsize=8.3, color=INK)
        ax.axvline(0, color=INK2, lw=0.8)
        labels = [f"{p} ({pos})" if isinstance(pos, str) and pos and f"({pos})" not in str(p) else str(p)
                  for p, pos in zip(g["player"], g["position"] if "position" in g else [""] * len(g))]
        ax.set_yticks(y, labels, fontsize=9.3)
        ax.set_xlim(-span * 1.75, span * 2.6)
        _hbar_axes(ax)
        ax.set_title(f"{m.team(d)} defending", loc="center", fontsize=12, weight="bold", color=INK)
    handles = [Patch(color=WON_COLOR, label="ball won")]
    handles += [Patch(color=c, label=l) for (_, l), c in zip(cats, colors)]
    fig.legend(handles=handles, loc="lower center", ncol=7, frameon=False, bbox_to_anchor=(0.5, 0.065), fontsize=9.5)
    return _save(fig, out, "5_players")


def _frame(ax, m, d, i, br_row, label, window, names: bool = True):
    """One frame of a break: defenders, attackers, ball, our back and middle line, the receiver and his marker (with the
    direction of the marker's head when the body pose has it)."""
    from analytics_cup.causes import _head
    pitch(ax, m.L, m.W)
    X, Y, bx, by = m.norm(d, i)
    dm, am = m.side(d), m.side(not d)
    ax.scatter(X[dm], Y[dm], s=70, color=DEF_COLOR, edgecolor="white", zorder=3)
    ax.scatter(X[am], Y[am], s=70, color=ATT_COLOR, edgecolor="white", zorder=3)
    s_ = m.sign(d, i)
    from analytics_cup.sight import pose_usable
    pose_ok = m.head is not None and pose_usable(m, "moment")[0]
    if pose_ok:                                              # where every defender's head pointed (body pose)
        for c in np.flatnonzero(dm & np.isfinite(X)):
            h = m.head[i, c]
            if np.isfinite(h):
                h = h + (0.0 if s_ == 1 else np.pi)
                ax.plot([X[c], X[c] + 3.5 * np.cos(h)], [Y[c], Y[c] + 3.5 * np.sin(h)], color=DEF_COLOR, lw=1.2, zorder=2)
    for pid, ec, dy, va in ((br_row["receiver"], ATT_COLOR, 2.6, "bottom"), (br_row["marker"], DEF_COLOR, -2.6, "top")):
        if pd_notna(pid) and pid in set(m.pids):
            c = m.col(pid)
            ax.scatter(X[c], Y[c], s=300, facecolor="none", edgecolor=ec, linewidth=2, zorder=4)
            if names:
                ax.text(X[c], Y[c] + dy, name(m, pid), ha="center", va=va, fontsize=8, color=INK, zorder=5,
                        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8))
            if ec == DEF_COLOR:
                h = _head(m, c, i, s_) if pose_ok else np.nan
                if np.isfinite(h):                           # the half-plane his head pointed to (180 deg) and his chest
                    deg = np.degrees(h)
                    ax.add_patch(Wedge((X[c], Y[c]), 10, deg - 90, deg + 90, color=DEF_COLOR, alpha=0.10, zorder=1))
                if m.body is not None and pose_ok:
                    from analytics_cup.sight import BODY_S, circ_mean
                    b = circ_mean(m.body[max(0, i - int(BODY_S * config.FPS)):i + 1, c])
                    if np.isfinite(b):
                        b = b + (0.0 if s_ == 1 else np.pi)
                        ax.annotate("", (X[c] + 5 * np.cos(b), Y[c] + 5 * np.sin(b)), (X[c], Y[c]),
                                    arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.6), zorder=5)
    ax.scatter(bx, by, s=55, color="white", edgecolor=INK, linewidth=1.8, zorder=6)
    ln = breakdown.lines(m, d, i)
    if ln is not None:
        for key, ls in (("back", "--"), ("middle", ":")):
            x = ln[key] - m.L / 2
            ax.plot([x, x], [-m.W / 2, m.W / 2], color=DEF_COLOR, lw=1.2, ls=ls, alpha=0.8)
    ax.set_xlim(*window[0])
    ax.set_ylim(*window[1])
    ax.set_title(label, loc="center", fontsize=10, color=INK)


def pd_notna(v) -> bool:
    return v is not None and not (isinstance(v, float) and np.isnan(v))


def _three_frames(fig, m, r, bottom: float, height: float) -> None:
    """Information (1 s before the pass), decision (the pass) and action (the reception) of one break, side by side."""
    d = bool(r["def_home"])
    i0, i1 = int(r["t0"]), int(r["t1"])
    ib = max(0, i0 - int(config.FPS))
    if m.period[ib] != m.period[i0]:
        ib = i0
    _, _, bx1, by1 = m.norm(d, i1)
    yc = float(np.clip(by1 if np.isfinite(by1) else 0.0, -m.W / 2 + 22, m.W / 2 - 22))
    window = ((-m.L / 2 - 2, -m.L / 2 + 62), (yc - 23, yc + 23))
    for j, (i, lab) in enumerate(((ib, "Information: 1 s before the pass"), (i0, "Decision: the pass"), (i1, "Execution: the reception"))):
        ax = fig.add_axes([0.03 + 0.325 * j, bottom, 0.30, height])
        _frame(ax, m, d, i, r, lab, window)


def check_picture(res, r, path: Path, title: str) -> Path:
    """One break to check on video: three frames and the factors the code found."""
    m = res.m
    fig = plt.figure(figsize=(W_IN, 4.6), dpi=110, facecolor="white")
    fig.text(0.03, 0.95, title, fontsize=12, weight="bold", color=INK, va="top")
    fig.text(0.03, 0.88, "Code found: " + (causes_of(r) or "none of the measured factors") + f"   ·   receiver {name(m, r['receiver'])}"
             + (f", marker {name(m, r['marker'])}" if pd_notna(r["marker"]) else ""), fontsize=9.5, color=INK2, va="top")
    _three_frames(fig, m, r, 0.04, 0.72)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110, facecolor="white")
    plt.close(fig)
    return path


def _minutes(v: float) -> str:
    return f"{v:.0f} min" if v >= 10 else f"{v:.1f} min"


def block_height(res, out: Path) -> Path | None:
    m, t = res.m, res.blocks
    if t is None or t.empty or m.phases is None:
        return None
    fig = _page("Which way of defending let the opponent through most often?",
                "Every break of our middle or back line, by the block we were in when the ball was played (SkillCorner phases of "
                "play): how many, how many of them went on to a shot conceded (and what share) and to a goal conceded.",
                "Back line: the median distance of our back line from its goal line in that block, measured on the tracking (a check "
                "of the label: a high block should sit higher). Minutes: time spent in that block while the opponent had the ball. "
                "Transition: defending transition or quick break, the ball just lost.")
    from analytics_cup.blocks import ORDER
    top = max(float(t["breaks"].max()) if len(t) else 1, 1)
    for k, d in enumerate((True, False)):
        ax = fig.add_axes([0.11 + 0.47 * k, 0.17, 0.15, 0.62])
        g = t[(t["def_home"] == d) & ((t["minutes"].fillna(0) > 0) | (t["breaks"] > 0))].copy()
        g["o"] = g["block"].map({b: i for i, b in enumerate(ORDER)})
        g = g.sort_values("o")
        y = np.arange(len(g))[::-1]
        b_, s_, gl = (g["breaks"].to_numpy(int), g["to_shot"].to_numpy(int), g["goals"].to_numpy(int))
        ax.barh(y, b_ - s_, color=LEVEL_COLOR[1], height=0.6, edgecolor="white")
        ax.barh(y, s_ - gl, left=b_ - s_, color=LEVEL_COLOR[3], height=0.6, edgecolor="white")
        ax.barh(y, gl, left=b_ - gl, color=LEVEL_COLOR[4], height=0.6, edgecolor="white")
        for yy, r in zip(y, g.itertuples()):
            share = f" ({100 * r.to_shot / r.breaks:.0f} %)" if r.breaks else ""
            bl = f" · back line {r.back_line_m:.0f} m" if np.isfinite(r.back_line_m) else ""
            ax.text(r.breaks + top * 0.03, yy, f"{r.breaks} break{'' if r.breaks == 1 else 's'} · {r.to_shot} to a shot{share} · "
                    f"{r.goals} to a goal\n{_minutes(r.minutes)} in this block{bl}", va="center", fontsize=8.4, color=INK)
        ax.set_yticks(y, list(g["block"]), fontsize=10.5)
        ax.set_xlim(0, top * 1.04)
        ax.set_ylim(-0.6, max(len(g), 1) - 0.4)
        _hbar_axes(ax)
        ax.axvline(0, color=INK2, lw=0.8)
        ax.set_title(f"{m.team(d)} defending: {int(b_.sum())} breaks · {int(s_.sum())} to a shot · {int(gl.sum())} to a goal",
                     loc="center", fontsize=11.5, weight="bold", color=INK, x=1.25)
    fig.legend(handles=[Patch(color=LEVEL_COLOR[1], label="break, no shot"), Patch(color=LEVEL_COLOR[3], label="to a shot conceded"),
                        Patch(color=LEVEL_COLOR[4], label="to a goal conceded")],
               loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.075), fontsize=9.5)
    return _save(fig, out, "7_block_height")


def body_pose(res, out: Path) -> Path | None:
    """Where the defenders' heads pointed: how often each turned his head away from the ball, and how long the marker's head had
    not turned to his man."""
    m, t, br = res.m, res.scanning, res.breaks
    if m.head is None or (t.empty and (br.empty or not br["check_known"].any())):
        return None
    fig = _page("Where did the defenders' heads point?",
                "Left: while the opponent had the ball, how often each defender turned his head away from the ball (a proxy of "
                "scanning). Right: at every pass that broke a line, how long since the marker's head last pointed within 90 deg of "
                "his man. Head direction is not proof of what a player saw (experimental).",
                "From SkillCorner's body pose (experimental): the head direction runs from the ears to the nose. A head turn away = "
                "the ball more than 90 deg from the head direction for at least 0.2 s. Never = not once in the 3 s before the pass. "
                "Colours on the right: what the possession produced after the break.")
    team_color = {m.team(True): "#0072B2", m.team(False): "#E69F00"}
    ax = fig.add_axes([0.14, 0.13, 0.30, 0.65])
    if len(t):
        g = t.sort_values("head_turns_per_min", ascending=True)
        y = np.arange(len(g))
        ax.barh(y, g["head_turns_per_min"], color=[team_color[x] for x in g["team"]], height=0.65)
        for yy, r in zip(y, g.itertuples()):
            ax.text(r.head_turns_per_min + 0.05, yy, f"head to ball {r.head_to_ball_pct:.0f} %", va="center", fontsize=7.5, color=INK2)
        ax.set_yticks(y, list(g["player"]), fontsize=7.8)
        ax.set_xlim(0, float(g["head_turns_per_min"].max()) * 1.6 + 0.1)
        ax.set_xlabel("head turns away from the ball per minute", color=INK2)
        ax.legend(handles=[Patch(color=c, label=k) for k, c in team_color.items()], loc="lower right", frameon=False, fontsize=9)
    ax.set_title("Head turns away from the ball, per minute", loc="center", fontsize=12, weight="bold", color=INK)
    bx = fig.add_axes([0.56, 0.22, 0.40, 0.50])
    g = br[(br["kind"] == "pass") & br["check_known"]] if len(br) else br
    rng = np.random.default_rng(0)
    for k, d in enumerate((True, False)):
        gg = g[g["def_home"] == d]
        x = np.minimum(gg["seconds_since_seen"].to_numpy(float), 3.6)
        bx.scatter(x, k + rng.uniform(-0.18, 0.18, len(gg)), s=70, color=[LEVEL_COLOR[int(v)] for v in gg["level"]],
                   edgecolor="white", linewidth=1, zorder=3)
        never = int(gg["not_checked"].sum())
        bx.text(3.95, k, f"{never} of {len(gg)} never", va="center", fontsize=9, color=INK)
    bx.axvline(3.25, color=GRID, lw=1)
    bx.set_xticks([0, 1, 2, 3, 3.6], ["0 s", "1 s", "2 s", "3 s", "never"])
    bx.set_yticks([0, 1], [f"{m.team(True)} defending", f"{m.team(False)} defending"], fontsize=10)
    bx.set_ylim(-0.6, 1.6)
    bx.set_xlim(-0.2, 4.7)
    bx.set_xlabel("time since the marker's head last pointed to his man (within 90 deg), at the pass", color=INK2)
    bx.set_title("When had the marker's head last turned to his man?", loc="center", fontsize=12, weight="bold", color=INK)
    bx.legend(handles=[Patch(color=LEVEL_COLOR[k], label=LEVEL_NAME[k]) for k in (1, 2, 3, 4)], loc="upper center",
              bbox_to_anchor=(0.45, -0.22), ncol=4, frameon=False, fontsize=9)
    return _save(fig, out, "8_body_pose")


def information_pages(res, out: Path) -> list:
    """One page per team (pose matches): for every defender and 5-minute bin, the share of the time his head pointed towards the
    ball and the nearest attacker at once, on the absolute 0-100 % scale; beside it, his match values."""
    from analytics_cup.sight import MIN_BIN_FRAMES, bin_label
    m, t = res.m, res.information
    if t is None or t.empty:
        return []
    paths = []
    from matplotlib.colors import TwoSlopeNorm
    for d in (True, False):
        g = t[t["team"] == m.team(d)]
        if g.empty:
            continue
        order = g.groupby("player_id")["height_m"].median().sort_values().index.tolist()      # deepest first
        bins = sorted(g["bin"].unique())
        M = np.full((len(order), len(bins)), np.nan)
        for r in g.itertuples():
            if r.frames >= MIN_BIN_FRAMES:
                M[order.index(r.player_id), bins.index(r.bin)] = 100 * r.head_to_both
        w = g.assign(w=g["frames"])
        tot = w.groupby("player_id").apply(lambda x: pd.Series({c: np.average(x[c].fillna(0), weights=x["w"]) if x["w"].sum() else np.nan
                                                                for c in ("head_to_ball", "head_to_man", "head_to_both",
                                                                          "ball_in_front", "man_in_front")}))
        tot = tot.loc[order] * 100
        sc = res.scanning.set_index("player_id")["head_turns_per_min"] if len(res.scanning) else pd.Series(dtype=float)
        fig = _page(f"Where did {m.team(d)}'s defenders turn their heads, 5 minutes at a time?",
                    "Left: every defender, 5 minutes at a time, while the opponent had the ball: how often his head pointed to the ball "
                    "and the nearest attacker at once (%; green = highest, yellow = average, red = lowest). Right: his match values, "
                    "each column on its own scale. A head direction is a proxy, not proof of what he saw (experimental).",
                    "From SkillCorner's body pose. Head to X: X within 90 deg of where his head points. In front of his chest: within "
                    "90 deg of the direction his chest faces. Nearest attacker: the attacking outfield player closest to him at that "
                    "moment. Blank: under 3 s of known head in that bin (off the pitch, or no skeleton). Deepest players at the top. Grey dotted lines: goals conceded.")
        ax = fig.add_axes([0.15, 0.12, 0.46, 0.64])
        fin = np.isfinite(M)
        lo_, hi_, c_ = (float(M[fin].min()), float(M[fin].max()), float(M[fin].mean())) if fin.any() else (0, 100, 50)
        norm = TwoSlopeNorm(vcenter=c_, vmin=min(lo_, c_ - 1e-6), vmax=max(hi_, c_ + 1e-6))
        ax.imshow(np.ma.masked_invalid(M), cmap=RYG, norm=norm, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                if np.isfinite(M[i, j]):
                    ax.text(j, i, f"{M[i, j]:.0f}", ha="center", va="center", fontsize=7.5, color=text_on(RYG(norm(M[i, j]))))
        from analytics_cup.sight import _bin, BIN_S
        gls = m.goals if m.goals is not None else pd.DataFrame()
        for gg in gls.itertuples() if len(gls) else []:                # goals conceded by this team: grey dotted lines
            if bool(gg.is_home) == d:
                continue
            i_ = m.idx(int(gg.frame_id))
            if i_ < 0:
                continue
            b_ = _bin(m.period[i_], m.game_s[i_])
            if b_ not in bins:
                continue
            frac = float(np.clip((m.game_s[i_] - b_ * BIN_S) / BIN_S, 0.02, 0.98))
            x_ = bins.index(b_) - 0.5 + frac
            ax.axvline(x_, color="#7a7a7a", lw=1.2, ls=(0, (2, 3)), zorder=5)
            ax.text(x_, -0.45, f"goal {gg.clock}", ha="center", va="top", fontsize=7.2, color=INK2, zorder=6,
                    bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.85))
        names = [name(m, p) for p in order]
        ax.set_yticks(range(len(order)), names, fontsize=8.5)
        ax.set_xticks(range(len(bins)), [bin_label(b) for b in bins], fontsize=7.5, rotation=45, ha="right")
        ax.tick_params(length=0)
        for s_ in ax.spines.values():
            s_.set_visible(False)
        ax.set_title("Head towards the ball and the nearest attacker at once (%)", loc="center", fontsize=11, weight="bold", color=INK)
        cols = [("head_to_ball", "head to\nball"), ("head_to_man", "head to\nattacker"), ("head_to_both", "both"),
                ("ball_in_front", "ball in front\nof chest"), ("man_in_front", "attacker in\nfront of chest")]
        bx = fig.add_axes([0.64, 0.12, 0.21, 0.64])
        T = tot[[c for c, _ in cols]].to_numpy(float)
        for j in range(T.shape[1]):                          # each column on its own scale: red lowest, green highest
            colj = ryg(T[:, j], "high")
            for i in range(T.shape[0]):
                bx.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, color=colj[i], ec="white", lw=1))
                if np.isfinite(T[i, j]):
                    bx.text(j, i, f"{T[i, j]:.0f}", ha="center", va="center", fontsize=8, color=text_on(colj[i]))
        bx.set_xlim(-0.5, T.shape[1] - 0.5)
        bx.set_ylim(T.shape[0] - 0.5, -0.5)
        bx.set_xticks(range(len(cols)), [lab for _, lab in cols], fontsize=7.5)
        bx.xaxis.tick_top()
        bx.set_yticks([])
        bx.tick_params(length=0)
        for s_ in bx.spines.values():
            s_.set_visible(False)
        for i, p in enumerate(order):
            if p in sc.index:
                bx.text(len(cols) - 0.35, i, f"{sc[p]:.1f} head turns/min", va="center", fontsize=8, color=INK2)
        bx.set_title("Match (%)", loc="center", fontsize=11, weight="bold", color=INK, pad=30)
        paths.append(_save(fig, out, f"9_information_{m.team(d)}"))
    return paths


GOOD, BAD, WORSE, NEUTRAL, LIGHT = GREEN, "#fdae61", RED, "#d9ef8b", "#DADADA"
SPELL_COLOR = {"ball won": GOOD, "kept, no line broken": NEUTRAL, "line broken": BAD, "shot": WORSE, "out / stoppage": LIGHT,
               "end of half": "#EEEEEE"}


def _stack(ax, y, parts: list, total: int, label: str) -> None:
    """One 100 % bar: parts = [(name, count, colour)], counts written on the bar when there is room."""
    left = 0.0
    for name, n, col in parts:
        if not n:
            continue
        w = n / total
        ax.barh(y, w, left=left, color=col, height=0.6, edgecolor="white", linewidth=1.5)
        if w >= 0.08:
            ax.text(left + w / 2, y, f"{n}\n{100 * w:.0f} %", ha="center", va="center", fontsize=8.2,
                    color="white" if col in (GOOD, WORSE) else INK)
        left += w
    ax.text(-0.02, y, label, ha="right", va="center", fontsize=9.5, color=INK)


def pressure(res, out: Path) -> Path | None:
    """Defensive success: pressure on the ball carrier, what came next, and the cover of the presser."""
    from analytics_cup.sequences import SPELL_OUTCOMES
    m, cp = res.m, res.pressure
    if cp is None or cp.empty or not cp["pressure"].isin(["present", "absent"]).any():
        return None
    R = res.press["value"]
    fig = _page("Did we press the ball carrier, and what came next?",
                f"Every spell of an opponent with the ball: pressed when one of our outfield players came within R = {R:.1f} m of "
                "him (the distance within which 9 of 10 of our pressing actions start, measured on this match). Then what the "
                "opponent did next, pressed and not pressed, and whether the presser had a teammate goal-side within R (cover).",
                "Not evaluated: spells in a defensive set piece, or with a player not located (absence of pressure or cover needs "
                "every defender located). What came next is an association, not an effect: the spells that were pressed differ "
                "from the others in other ways too. Line broken: a pass from him or his run got past our estimated middle or back "
                "line.")
    for k, d in enumerate((True, False)):
        ax = fig.add_axes([0.20 + 0.47 * k, 0.15, 0.30, 0.62])
        g = cp[cp["def_home"] == d]
        ev = g[g["pressure"].isin(["present", "absent"])]
        pr, npr = ev[ev["pressure"] == "present"], ev[ev["pressure"] == "absent"]
        ax.set_xlim(0, 1)
        ax.set_ylim(-0.6, 3.6)
        ax.axis("off")
        if len(ev):
            _stack(ax, 3, [("pressed", len(pr), GOOD), ("not pressed", len(npr), LIGHT)], len(ev),
                   f"spells with the ball\n({len(ev)} evaluated)")
        for y, x, lab in ((2, pr, "after a pressed\nspell"), (1, npr, "after a spell\nnot pressed")):
            if len(x):
                _stack(ax, y, [(o, int((x["outcome"] == o).sum()), SPELL_COLOR[o]) for o in SPELL_OUTCOMES], len(x), lab)
        if len(pr):
            cov = [("cover", int((pr["cover"] == "cover_present").sum()), GOOD),
                   ("no cover", int((pr["cover"] == "cover_absent").sum()), BAD),
                   ("not available", int((pr["cover"] == "cover_not_available").sum()), LIGHT)]
            _stack(ax, 0, cov, len(pr), "cover of\nthe presser")
        left_out = len(g) - len(ev)
        ax.set_title(f"{m.team(d)} defending" + (f" ({left_out} spells not evaluated)" if left_out else ""), loc="center",
                     fontsize=12, weight="bold", color=INK)
    handles = [Patch(color=GOOD, label="pressed / ball won / cover"), Patch(color=NEUTRAL, label="kept, no line broken"),
               Patch(color=BAD, label="line broken / no cover"), Patch(color=WORSE, label="shot"),
               Patch(color=LIGHT, label="not pressed / out / not available")]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 0.075), fontsize=9)
    return _save(fig, out, "11_pressure")




def goal_mouth(res, out: Path) -> Path | None:
    from matplotlib.colors import TwoSlopeNorm
    from analytics_cup.goalmouth import CENTRES, EDGES, HALF
    gm = res.goalmouth
    if not len(gm["summary"]):
        return None
    m = res.m
    rng = f"{gm['range_m']:.0f} m from the goal centre" if np.isfinite(gm["range_m"]) else "not measured"
    fig = _page("How much of the goal was exposed, and where did the shots go?",
                f"Seen from the ball while the opponent had it within shooting range ({rng}): the share of the time each part of "
                "the goal was exposed, i.e. hidden by none of our players, keeper included (red = most exposed, green = best "
                "covered). Below the goal: every shot, where it was aimed and how much of the goal was exposed at that moment.",
                f"A player hides the part of the goal behind a disc of the contact radius ({gm['radius']['value']:.2f} m, measured: half "
                "the distance two outfield players hardly get below). Height is ignored. The goal as the shooter sees it. Aim: the "
                "direction of the ball in its first 0.3 s. Thirds: left and right as the shooter sees them.")
    sh, prof = gm["shots"], gm["profile"]
    allv = prof["open_pct"].to_numpy(float) if len(prof) else np.array([np.nan])
    fin = np.isfinite(allv)
    c_ = float(allv[fin].mean()) if fin.any() else 50.0
    norm = TwoSlopeNorm(vcenter=c_, vmin=min(float(allv[fin].min()) if fin.any() else 0, c_ - 1e-6),
                        vmax=max(float(allv[fin].max()) if fin.any() else 100, c_ + 1e-6))
    col = lambda v: NA_COLOR if not np.isfinite(v) else RYG(1 - norm(v))  # noqa: E731 - exposed = bad
    thirds = [(-HALF, -HALF / 3, "left third"), (-HALF / 3, HALF / 3, "centre"), (HALF / 3, HALF, "right third")]
    for k, d in enumerate((True, False)):
        ax = fig.add_axes([0.04 + 0.48 * k, 0.36, 0.44, 0.50])
        p = prof[prof["def_home"] == d] if len(prof) else prof
        sm = gm["summary"][gm["summary"]["def_home"] == d].iloc[0]
        vals = p["open_pct"].to_numpy(float) if len(p) else np.full(len(CENTRES), np.nan)
        for (y0, y1), v in zip(zip(EDGES[:-1], EDGES[1:]), vals):
            ax.add_patch(plt.Rectangle((y0, 0), y1 - y0, 2.44, color=col(v), lw=0))
        for a, b, lab in thirds:
            sel = (CENTRES >= a) & (CENTRES <= b)
            v = float(np.nanmean(vals[sel])) if np.isfinite(vals[sel]).any() else np.nan
            if np.isfinite(v):
                ax.text((a + b) / 2, 1.22, f"{v:.0f} %", ha="center", va="center", fontsize=15, weight="bold",
                        color=text_on(col(v)))
                ax.text((a + b) / 2, 0.62, f"{lab}\nexposed", ha="center", va="center", fontsize=7.8, color=text_on(col(v)))
            ax.plot([b, b], [0, 2.44], color="white", lw=1, ls=":") if b < HALF else None
        ax.plot([-HALF, -HALF, HALF, HALF], [0, 2.44, 2.44, 0], color=INK, lw=4, solid_capstyle="round")
        ax.axhline(0, color="#9aa0a6", lw=1)
        g = sh[sh["def_home"] == d] if len(sh) else sh
        g = g[np.isfinite(g["aim_y_m"].astype(float))] if len(g) else g
        last, gl_rows = {}, {}                               # row -> the last y drawn on it, so that close marks do not overlap
        gs = g.sort_values("aim_y_m") if len(g) else g
        for r in gs.itertuples() if len(gs) else []:         # goals first, on their own rows
            if r.goal:
                y = float(np.clip(r.aim_y_m, -HALF - 1.6, HALF + 1.6))
                gl_rows[r.Index] = next(k_ for k_ in range(10) if y - last.get(k_, -np.inf) > 1.8)
                last[gl_rows[r.Index]] = y
        ng = max(gl_rows.values()) + 1 if gl_rows else 0
        for r in gs.itertuples() if len(gs) else []:
            y = float(np.clip(r.aim_y_m, -HALF - 1.6, HALF + 1.6))
            if r.goal:
                row = gl_rows[r.Index]
            else:
                row = next((k_ for k_ in range(ng, ng + 3) if y - last.get(k_, -np.inf) > 0.75), ng + 2)
                last[row] = y
            yy = -0.42 - 0.58 * row
            if r.goal:                                       # a goal: highlighted where it went in, and below with its clock
                yin = float(np.clip(r.aim_y_m, -HALF + 0.3, HALF - 0.3))
                ax.plot([y, yin], [yy + 0.15, 0.35], color="#a50026", lw=1.4, ls="--", zorder=4)
                ax.add_patch(plt.Circle((yin, 0.35), 0.33, color="#a50026", alpha=0.25, zorder=5))
                ball_icon(ax, yin, 0.35, 170, zorder=8)
                ball_icon(ax, y, yy, 190)
                ax.text(y, yy - 0.2, f"GOAL {r.clock} · {r.exposed_pct:.0f} %", ha="center", va="top", fontsize=7.6, weight="bold",
                        color="#a50026", zorder=9)
                continue
            else:
                lev = 3 if r.on_target else 2
                ax.scatter(y, yy, marker="^", s=95, color=LEVEL_COLOR[lev], edgecolor=INK, linewidth=0.7, zorder=3)
            ax.text(y, yy - 0.2, f"{r.exposed_pct:.0f} %", ha="center", va="top", fontsize=7.6, color=INK)
        ax.set_xlim(-HALF - 1.9, HALF + 1.9)
        ax.set_ylim(-2.9, 2.75)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(f"{m.team(d)} defending", loc="center", fontsize=12, weight="bold", color=INK)
        if np.isfinite(sm["hidden_with_keeper_pct"]):
            txt = (f"In shooting range for {sm['minutes_in_range']:.1f} min: on average {100 - sm['hidden_with_keeper_pct']:.0f} % of "
                   f"the goal exposed ({100 - sm['hidden_outfield_pct']:.0f} % without the keeper).")
        else:
            txt = "Shooting range not measured (fewer than 10 shots in the match): only the shots are shown."
        if sm["shots"]:
            txt += (f"\nAt the {int(sm['shots'])} shot{'s' if sm['shots'] != 1 else ''}: {100 - sm['hidden_with_keeper_at_shots_pct']:.0f} % "
                    f"exposed on average; {int(g['aimed_at_open_part'].sum()) if len(g) else 0} aimed at an exposed part.")
        fig.text(0.26 + 0.48 * k, 0.33, "\n".join(sum((textwrap.wrap(t_, 88) for t_ in txt.split("\n")), [])), fontsize=9.5,
                 color=INK, va="top", ha="center", multialignment="center")
    sm_ = plt.cm.ScalarMappable(cmap=RYG.reversed(), norm=norm)
    cax = fig.add_axes([0.10, 0.15, 0.34, 0.02])
    cb = fig.colorbar(sm_, cax=cax, orientation="horizontal")
    cb.set_label(f"share of the time this part of the goal was exposed (%); yellow = the average, {c_:.0f} %", fontsize=9, color=INK2)
    cb.outline.set_visible(False)
    fig.legend(handles=[Line2D([], [], marker="^", ls="", color=LEVEL_COLOR[k_], markeredgecolor=INK, markersize=9, label=lab)
                        for k_, lab in ((2, "shot off target"), (3, "shot on target"))] + [ball_handle("goal")],
               loc="lower right", frameon=False, ncol=3, bbox_to_anchor=(0.93, 0.135), fontsize=9)
    return _save(fig, out, "10_goal_mouth")


# ------------------------------------------------------------------------------------------------------ the block, as a GIF
BLOCK_WINDOW_MIN = 5.0          # each picture: the median positions over the last 5 minutes of play ...
BLOCK_STEP_MIN = 1.0            # ... one picture per minute of play
BLOCK_MIN_SHARE = 0.3           # a player is drawn when located in this share of the window's frames (substitutes come and go)
GIF_MS = 450


def block_frames(m, pp=None, every: int = 5) -> list:
    """The block of each team in rolling windows: [{minute, clock, teams: {d: {cols, x, y, back, middle, front, length, width,
    frames}}}], positions in the defending frame of that team, while the opponent had the ball."""
    t = m.game_s / 60.0
    att_home = m.poss_home
    if pp is not None and len(pp):                       # with events, the possessions decide who had the ball
        att_home = np.full(len(m.frames), np.nan)
        for a, b, h in zip(pp["i_start"], pp["i_end"], pp["is_home"]):
            att_home[int(a):int(b) + 1] = float(bool(h))
    idx = np.arange(0, len(m.frames), every)
    out = []
    if not len(idx):
        return out
    start, stop = float(np.nanmin(t)) + BLOCK_WINDOW_MIN, float(np.nanmax(t))
    for end in np.arange(start, stop + 1e-9, BLOCK_STEP_MIN):
        sel = idx[(t[idx] > end - BLOCK_WINDOW_MIN) & (t[idx] <= end)]
        if not len(sel):
            continue
        i_last = int(sel[-1])
        teams = {}
        for d in (True, False):
            mine = sel[att_home[sel] == float(not d)]
            if len(mine) < 10:
                continue
            sgn = np.array([m.sign(d, int(i)) for i in mine], float)[:, None]
            X, Y = m.X[mine] * sgn, m.Y[mine] * sgn
            cols = np.flatnonzero(m.outfield(d))
            share = np.isfinite(X[:, cols]).mean(0)
            cols = cols[share >= BLOCK_MIN_SHARE]
            if len(cols) < 5:
                continue
            x, y = np.nanmedian(X[:, cols], 0), np.nanmedian(Y[:, cols], 0)
            h = x + m.L / 2
            lab = breakdown.bands(h)
            lines = {nm: float(h[lab == k].mean()) if (lab == k).any() else np.nan for k, nm in enumerate(("back", "middle", "front"))}
            teams[d] = {"cols": cols, "x": x, "y": y, "length": float(h.max() - h.min()), "width": float(y.max() - y.min()),
                        "frames": len(mine), **lines}
        if teams:
            out.append({"minute": float(end), "clock": m.clock(i_last), "teams": teams})
    return out


def convex_hull(pts: np.ndarray) -> np.ndarray:
    """Vertices of the convex hull of 2-D points (monotone chain), counter-clockwise."""
    P = sorted(map(tuple, pts))
    if len(P) < 3:
        return np.array(P)
    cross = lambda o, a, b: (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])  # noqa: E731
    lo, up = [], []
    for q in P:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], q) <= 0:
            lo.pop()
        lo.append(q)
    for q in reversed(P):
        while len(up) >= 2 and cross(up[-2], up[-1], q) <= 0:
            up.pop()
        up.append(q)
    return np.array(lo[:-1] + up[:-1])


def _hull(ax, x, y, color):
    ok = np.isfinite(x) & np.isfinite(y)
    h = convex_hull(np.c_[x[ok], y[ok]])
    if len(h) < 3:
        return
    ax.add_patch(plt.Polygon(h, closed=True, color=color, alpha=0.13, lw=0, zorder=1))
    ax.add_patch(plt.Polygon(h, closed=True, fill=False, ec=color, lw=1.2, alpha=0.6, zorder=1))


def block_gif(res, out: Path) -> Path | None:
    """6_block_evolution.gif: how each team's defensive block moved through the match. Every picture is the median position of
    every outfield player over the last BLOCK_WINDOW_MIN minutes while the opponent had the ball; one picture per minute. Lines
    (back, middle, front: the estimated geometric groups of those positions), length and width of the block, the goals and the
    breaks of the window on a time line."""
    from PIL import Image
    m, br = res.m, res.breaks
    frames = block_frames(m, res.player_possessions)
    if len(frames) < 2:
        return None
    out.mkdir(parents=True, exist_ok=True)
    tmin, tmax = frames[0]["minute"] - BLOCK_WINDOW_MIN, frames[-1]["minute"]
    goals = m.goals if m.goals is not None else pd.DataFrame()
    bt = {d: (m.game_s[br[br["def_home"] == d]["t1"].astype(int).to_numpy()] / 60 if len(br) else np.array([]),
              br[br["def_home"] == d]["level"].to_numpy() if len(br) else np.array([])) for d in (True, False)}
    # the scale of the numbers: red = the lowest back line / the longest block of the match, per team, on the same scale
    hb = np.array([f["teams"][d]["back"] for f in frames for d in f["teams"]], float)
    ln = np.array([f["teams"][d]["length"] for f in frames for d in f["teams"]], float)
    images = []
    for f in frames:
        fig = plt.figure(figsize=(W_IN, H_IN), dpi=DPI, facecolor="white")   # v1.7.1: the size of every other page
        fig.text(0.5, 0.96, "How did the defensive block move through the match?", fontsize=17, weight="bold", color=INK, va="top",
                 ha="center")
        fig.text(0.5, 0.905, "\n".join(textwrap.wrap(
            f"Median positions of the outfield players over the {BLOCK_WINDOW_MIN:.0f} minutes up to {f['clock']}, while the "
            "opponent had the ball. Our goal on the left. Lines: the estimated back, middle and front groups. Boxes: red = the "
            "deepest back line / longest block of the match, yellow = the average, green = the highest / most compact.", 150)),
                 fontsize=10, color=INK2, va="top", ha="center", multialignment="center")
        for k, d in enumerate((True, False)):
            ax = fig.add_axes([0.035 + 0.485 * k, 0.25, 0.445, 0.56])
            pitch(ax, m.L, m.W)                              # v1.7: the whole pitch, a high block stays in the frame
            colr = DEF_COLOR if d else ATT_COLOR
            tm = f["teams"].get(d)
            ax.set_title(f"{m.team(d)} defending", loc="center", fontsize=12.5, weight="bold", color=INK)
            if tm is None:
                ax.text(-m.L / 4, 0, "the opponent hardly had the ball", ha="center", color=INK2)
                continue
            _hull(ax, tm["x"], tm["y"], colr)
            for key, ls in (("back", "-"), ("middle", "--"), ("front", ":")):
                if np.isfinite(tm[key]):
                    x = tm[key] - m.L / 2
                    ax.plot([x, x], [-m.W / 2, m.W / 2], color=colr, lw=1.3, ls=ls, alpha=0.8, zorder=2)
            ax.scatter(tm["x"], tm["y"], s=150, color=colr, edgecolor="white", lw=1.5, zorder=4)
            for c, x, y in zip(tm["cols"], tm["x"], tm["y"]):
                num = m.roster.at[m.pids[c], "number"]
                if pd.notna(num):
                    ax.text(x, y, f"{int(num)}", ha="center", va="center", fontsize=7.5, color="white", weight="bold", zorder=5)
            gb = grade([tm["back"]], "high", centre=float(np.nanmean(hb)), lo=float(np.nanmin(hb)), hi=float(np.nanmax(hb)))[0]
            gl = grade([tm["length"]], "low", centre=float(np.nanmean(ln)), lo=float(np.nanmin(ln)), hi=float(np.nanmax(ln)))[0]
            for j, (lab, v, g_) in enumerate((("back line from goal", tm["back"], gb), ("block length", tm["length"], gl),
                                               ("block width", tm["width"], np.nan))):
                cc = RYG(g_) if np.isfinite(g_) else "#f0f0f0"
                fig.text(0.09 + 0.485 * k + 0.13 * j, 0.19, f"{v:.0f} m", fontsize=14, weight="bold", color=text_on(cc),
                         bbox=dict(boxstyle="round,pad=0.3", fc=cc, ec="none"))
                fig.text(0.09 + 0.485 * k + 0.13 * j, 0.155, lab, fontsize=8.5, color=INK2)
        # the time line: the window, the goals, the breaks of each team
        tx = fig.add_axes([0.06, 0.05, 0.88, 0.06])
        tx.axvspan(f["minute"] - BLOCK_WINDOW_MIN, f["minute"], color="#dfe7f2", zorder=0)
        for row, d in ((1, True), (0, False)):
            tt, lv = bt[d]
            if len(tt):
                tx.scatter(tt, np.full(len(tt), row), s=22, c=[LEVEL_COLOR[int(v)] for v in lv], edgecolor=INK, lw=0.4, zorder=3)
            tx.text(tmin - 0.6, row, f"{m.team(d)} breaks", ha="right", va="center", fontsize=8, color=INK2)
        for g in goals.itertuples() if len(goals) else []:
            ball_icon(tx, g.game_min, 0.5, 90, zorder=6)
        tx.axvline(f["minute"], color=INK, lw=1.2)
        tx.set_xlim(tmin - 0.5, tmax + 0.5)
        tx.set_ylim(-0.6, 1.6)
        tx.set_yticks([])
        tx.set_xticks(np.arange(0, tmax + 1, 15))
        tx.tick_params(labelsize=8)
        for s_ in ("left", "top", "right"):
            tx.spines[s_].set_visible(False)
        fig.text(0.94, 0.12, "minute of play  ·  ball = goal  ·  dots = breaks (colour: what followed)", ha="right", fontsize=8,
                 color=INK2)
        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())[..., :3]
        images.append(Image.fromarray(buf.copy()))
        plt.close(fig)
    p = out / "6_block_evolution.gif"
    pal = images[len(images) // 2].quantize(colors=128, method=Image.Quantize.MEDIANCUT)
    q = [im.quantize(palette=pal, dither=Image.Dither.NONE) for im in images]
    q[0].save(p, save_all=True, append_images=q[1:], duration=GIF_MS, loop=0, optimize=False)
    return p


# ------------------------------------------------------------------------------------------- information, decision, execution
OPTION_ORDER = [("0", "stay"), ("A", "press the ball"), ("B", "go with his man"), ("C", "cover the presser"), ("D", "drop towards goal")]
OPTION_COL = {"0": "stay", "A": "press", "B": "man", "C": "cover", "D": "drop"}


def _team_frame(ax, m, d, i, window, title, marker=None, receiver=None, names=True):
    """The whole team at frame i: defenders (blue, with head directions on the body-pose matches), attackers (orange), ball,
    estimated back and middle lines; the marker and the receiver circled."""
    _frame(ax, m, d, i, {"receiver": receiver, "marker": marker}, title, window, names)


PAGE_KIND = {"goal": "Goal conceded: where did it go wrong?", "good": "Good decision", "danger": "Dangerous break"}


def pick_moments(ev: pd.DataFrame, n: int = 3) -> pd.DataFrame:
    """The n passes to show: the goals conceded first (the last evaluated break before each goal, at most n - 1 when a good
    decision exists), then the best good decision (he chose the best option, no shot followed, the largest gain over staying),
    then the most dangerous of the rest. Adds `page` = goal / good / danger."""
    if ev.empty:
        return ev.assign(page=[])
    best_val = ev[[f"danger_{c}" for c in ("stay", "press", "man", "cover", "drop")]].min(axis=1)
    ev = ev.assign(gain=ev["danger_stay"] - best_val)
    good = ev[ev["chosen_is_best"].astype(bool) & (ev["level"] < 2) & (ev["chosen"] != "0")].sort_values("gain", ascending=False)
    goals = ev[ev["level"] >= 4].sort_values("t1").groupby("possession").tail(1)
    take = goals.head(n - 1 if len(good) else n).assign(page="goal")
    if len(good) and len(take) < n:
        take = pd.concat([take, good.head(1).assign(page="good")])
    rest = ev[~ev.index.isin(take.index)].sort_values(["level", "t1"], ascending=[False, True])
    take = pd.concat([take, rest.head(n - len(take)).assign(page="danger")])
    return take.head(n)


def decision_pages(res, out: Path, n: int = 3) -> list:
    """For the most dangerous passes that broke a line, the whole team on the pitch in three steps: information (1 s before the
    pass: what the marker had around him, his field of view), decision (the pass: where each option would have taken him and
    the danger it leaves, EXPERIMENTAL model) and execution (the reception: where he really was, the goal exposed at the shot)."""
    from analytics_cup import decision as dec
    m, br, dz = res.m, res.breaks, res.decisions
    if dz is None or dz.empty or not (dz["state"] == "evaluated").any():
        return []
    ev = dz[dz["state"] == "evaluated"].merge(br[["level", "t0", "t1", "receiver", "outcome", "line", "possession", "kind"]],
                                               left_on="break", right_index=True)
    ev = ev.assign(brk=ev["break"])
    ev = pick_moments(ev, n)
    vmax = dec.max_speed(m)
    R = res.press["value"]
    shots = res.goalmouth["shots"] if len(res.goalmouth["shots"]) else pd.DataFrame()
    paths = []
    for rank, r in enumerate(ev.itertuples(), start=1):
        d, i0, i1 = bool(r.def_home), int(r.t0), int(r.t1)
        ib = max(0, i0 - int(config.FPS)) if m.period[max(0, i0 - int(config.FPS))] == m.period[i0] else i0
        c, rec = m.col(r.marker), m.col(r.receiver)
        _, _, bx1, by1 = m.norm(d, i1)
        X0, Y0, _, _ = m.norm(d, i0)
        yc = float(np.clip(by1 if np.isfinite(by1) else 0.0, -m.W / 2 + 22, m.W / 2 - 22))
        window = ((-m.L / 2 - 2, -m.L / 2 + 60), (yc - 23, yc + 23))
        fig = _page(f"{PAGE_KIND[r.page]} · {r.clock} · {r.defending} defending · {name_pos(m, r.marker)}",
                    f"{str(r.outcome).capitalize()} after a {r.kind} that broke the {r.line}. The whole team in three steps. "
                    "Information: 1 s before the pass. Decision: the pass, with where each option would have taken him and the danger "
                    "it leaves (EXPERIMENTAL model). Execution: the reception, where he really was.",
                    "Blue: defenders (lines: head, pose matches); orange: attackers; white: ball. Circled: receiver, marker; shaded: "
                    "90 deg either side of his head. A press, B his man, C cover, D drop, coloured by the danger they leave. "
                    "Dashed: estimated back line; dotted: middle line. Danger = the share of the goal-weighted space between the ball "
                    "and our goal the attackers would reach first (pitch control x goal angle); it leans towards dropping.")
        for j, (i, lab) in enumerate(((ib, "1. Information: 1 s before the pass"), (i0, "2. Decision: the pass"),
                                      (i1, "3. Execution: the reception"))):
            ax = fig.add_axes([0.02 + 0.33 * j, 0.34, 0.31, 0.49])
            _team_frame(ax, m, d, i, window, lab, marker=r.marker, receiver=r.receiver, names=j != 1)
            if j == 1 and np.isfinite(vmax):                 # the options: where he could be at the reception, coloured by danger
                tau = max((m.frames[i1] - m.frames[i0]) / config.FPS, 1 / config.FPS)
                p0 = np.array([X0[c], Y0[c]])
                tg = dec.targets(m, d, c, rec, i0, R)
                ks = [k for k, _ in OPTION_ORDER if k in tg and np.isfinite(getattr(r, f"danger_{OPTION_COL[k]}"))]
                dv = [getattr(r, f"danger_{OPTION_COL[k]}") for k in ks]
                cols = ryg(dv, "low")
                placed = []
                for k, cc in zip(ks, cols):
                    if k == "0":
                        continue
                    q = dec._moved(p0, tg[k], vmax * tau)
                    ax.annotate("", q, p0, arrowprops=dict(arrowstyle="-|>", color=cc, lw=2.4, shrinkA=0, shrinkB=0), zorder=7)
                    ax.scatter(*q, s=90, color=cc, edgecolor=INK, lw=0.8, zorder=8)
                    off = 2.4 + 2.6 * sum(np.hypot(*(q - p_)) < 2.5 for p_ in placed)
                    placed.append(q)
                    ax.text(q[0], q[1] + off, k, ha="center", va="bottom", fontsize=8, weight="bold", color=INK, zorder=9,
                            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec=cc, lw=1))
            if j == 2:                                       # where the chosen option would have put him, and where he was
                tg = dec.targets(m, d, c, rec, i0, R)
                if r.chosen in tg and np.isfinite(vmax):
                    tau = max((m.frames[i1] - m.frames[i0]) / config.FPS, 1 / config.FPS)
                    q = dec._moved(np.array([X0[c], Y0[c]]), tg[r.chosen], vmax * tau)
                    ax.scatter(*q, s=260, facecolor="none", edgecolor=INK, lw=1.6, ls="--", zorder=8)
                    ax.text(0.0, -0.04, "dashed circle: where the chosen option would have put him at full speed", transform=ax.transAxes,
                            fontsize=7.5, color=INK2, va="top")
        # the options as bars, and the execution in numbers
        cx = fig.add_axes([0.17, 0.10, 0.27, 0.16])
        labs, vals = [], []
        for k, lab in OPTION_ORDER:
            v = getattr(r, f"danger_{OPTION_COL[k]}")
            if np.isfinite(v):
                tag = " (best)" if k == r.best else ""
                tag += " (chosen)" if k == r.chosen else ""
                labs.append(f"{k if k != '0' else '-'}  {lab}{tag}")
                vals.append(100 * v)
        y = np.arange(len(vals))[::-1]
        cx.barh(y, vals, color=ryg(vals, "low"), height=0.7, edgecolor=[INK if "(chosen)" in l_ else "white" for l_ in labs],
                linewidth=1.2)
        lo, hi = min(vals), max(vals)
        cx.set_xlim(lo - max(0.3, (hi - lo) * 0.6), hi + max(0.3, (hi - lo) * 0.35))
        for yy, v in zip(y, vals):
            cx.text(v, yy, f" {v:.1f}", va="center", fontsize=8, color=INK)
        cx.set_yticks(y, labs, fontsize=8.3)
        cx.set_xticks([])
        for s_ in ("bottom", "left"):
            cx.spines[s_].set_visible(False)
        cx.tick_params(axis="y", length=0)
        cx.set_title("Decision: danger after each option (points; green = lowest)", loc="center", fontsize=10, weight="bold", color=INK)
        de = r.decision_efficiency
        txt = [f"Decision efficiency: {'not computed (no option changed the danger)' if not np.isfinite(de) else f'{100 * de:.0f} %'}",
               f"Execution: real position {100 * r.execution_loss:+.1f} points v the chosen option at full speed"]
        if pd.notna(r.group_best_player):
            txt.append(f"Line: {name_pos(m, r.group_best_player)} could have lowered it most ({100 * r.group_best_gain:.1f} points)")
        if r.page == "goal":                                 # what was observed at this break (the factors present)
            txt.insert(0, "Observed: " + (causes_of(br.loc[r.brk]) or "none of the measured factors"))
        shs = shots[shots["episode"] == r.possession] if len(shots) and "episode" in shots else pd.DataFrame()
        if len(shs):
            s0 = shs.iloc[0]
            txt.append(f"{'Goal' if bool(s0['goal']) else 'Shot'} ({s0['clock']}): {s0['exposed_pct']:.0f} % of the goal exposed; "
                       f"nearest to the shot line {name_pos(m, s0['nearest_to_shot_line'])} ({s0['nearest_to_shot_line_m']:.1f} m)")
        fig.text(0.50, 0.285, "What went wrong, and how it was carried out" if r.page == "goal" else "Execution", fontsize=10,
                 weight="bold", color=INK, va="top")
        fig.text(0.50, 0.26, "\n".join(textwrap.fill(t_, 100) for t_ in txt), fontsize=8.3, color=INK, va="top", linespacing=1.3)
        paths.append(_save(fig, out, f"12_decision_{rank}"))
    return paths


def draw_all(res, out: Path) -> list:
    out = Path(out)
    return [p for p in (funnel(res, out), where(res, out), causes(res, out), process(res, out), players(res, out),
                        block_gif(res, out), block_height(res, out), body_pose(res, out)) if p is not None] \
        + information_pages(res, out) + [p for p in (goal_mouth(res, out), pressure(res, out)) if p is not None] \
        + decision_pages(res, out)
