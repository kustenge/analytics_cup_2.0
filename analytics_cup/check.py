"""Checking the factors by eye: a sheet of breaks to judge on video, the agreement between the code and the reviewer, and the
confirmed failures (a potential failure the reviewer confirmed becomes confirmed_failure in findings.csv and in the report).

  python3 main.py --match 1925299 --check 25
      writes outputs/1925299/check/check_sheet.csv and one picture per break (check_01.png ...): the breaks that went on to a
      shot first, the most dangerous first, then a random draw of the others (fixed seed). For every factor the sheet has
      `code_<factor>` (1 = the code found it, 0 = not) and an empty `you_<factor>`.

  Fill in the `you_` columns you can judge on video (1 = yes, 0 = no; da / nu, yes / no, x also work). Leave the others empty.

  python3 main.py --score outputs/1925299/check/check_sheet.csv
      per factor: breaks judged, agreement, how many of the code's yes you confirmed (precision), how many of your yes the code
      found (recall) and Cohen's kappa; written next to the sheet as check_score.csv.

  The next run of the match reads the filled sheet: a factor the code found and you marked 1 is confirmed, one you marked 0 is
  rejected (kept, marked). A filled sheet is never overwritten: a new --check writes check_sheet_new.csv instead.

  A validation of a factor needs enough judged breaks: agreement, precision and kappa on a handful of cells say little. Until a
  factor has been judged on a sample (25 breaks per match is a start), it is a measured indicator, not a validated one.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from analytics_cup.causes import EXPECT, KEYS, LABEL, LEVEL, PROCESS, STATUS
from analytics_cup.levels import name

YES = {"1", "1.0", "y", "yes", "da", "x", "true", "t", "ok"}
NO = {"0", "0.0", "n", "no", "nu", "false", "f", "-"}


def pick(br: pd.DataFrame, n: int, seed: int = 0) -> pd.DataFrame:
    """The breaks to check: those that went on to a shot (most dangerous first), then a random draw of the others."""
    shot = br[br["level"] >= 2].sort_values(["level", "t1"], ascending=[False, True])
    rest = br[br["level"] < 2]
    k = max(0, n - len(shot))
    rest = rest.sample(min(k, len(rest)), random_state=seed).sort_values("t1") if k else rest.iloc[:0]
    return pd.concat([shot.head(n), rest])


def sheet(res, n: int = 25, seed: int = 0) -> pd.DataFrame:
    m = res.m
    b = pick(res.breaks, n, seed)
    rows = []
    for j, (_, r) in enumerate(b.iterrows(), start=1):
        row = {"id": j, "match": m.match_id, "clock": r["clock"], "period": int(r["period"]),
               "frame_pass": int(m.frames[int(r["t0"])]), "frame_reception": int(m.frames[int(r["t1"])]),
               "defending": r["defending"], "attacking": m.team(bool(r["att_home"])), "kind": r["kind"], "line": r["line"],
               "outcome": r["outcome"], "receiver": name(m, r["receiver"]), "marker": name(m, r["marker"]),
               "picture": f"check_{j:02d}.png"}
        for k in KEYS:                                        # only evaluated factors get a 1 / 0: blank = not evaluated
            stt = r.get(k + "_state", "present" if r[k] else "absent")
            row[f"code_{k}"] = 1 if stt == "present" else 0 if stt == "absent" else ""
            row[f"you_{k}"] = ""
        row["notes"] = ""
        rows.append(row)
    return pd.DataFrame(rows)


def write(res, out_dir: Path, n: int = 25, seed: int = 0) -> Path:
    """The sheet, a legend of the factors and one picture per break, into out_dir/check."""
    from analytics_cup import charts
    d = Path(out_dir) / "check"
    d.mkdir(parents=True, exist_ok=True)
    s = sheet(res, n, seed)
    target = d / "check_sheet.csv"
    if target.exists() and confirmations(target, any_cell=True):
        target = d / "check_sheet_new.csv"                    # never overwrite a sheet someone has filled in
    s.to_csv(target, index=False)
    pd.DataFrame([{"column": f"code_{k} / you_{k}", "factor": LABEL[k], "level": LEVEL[k], "process": PROCESS[k],
                   "status": STATUS[k], "expectation": EXPECT.get(k, "")} for k in KEYS]).to_csv(d / "factors_legend.csv", index=False)
    b = pick(res.breaks, n, seed)
    for j, (_, r) in enumerate(b.iterrows(), start=1):
        charts.check_picture(res, r, d / f"check_{j:02d}.png", title=f"{j}. {r['clock']} · {r['defending']} defending · "
                             f"{r['outcome']} after a break of the {r['line']} ({r['kind']})")
    return target


def _yes_no(v):
    t = str(v).strip().lower()
    if t in YES:
        return 1
    if t in NO:
        return 0
    return np.nan


def read(path) -> pd.DataFrame:
    """The filled sheet (a comma or a semicolon as separator, as Excel saves it in Romanian or English)."""
    return pd.read_csv(path, sep=None, engine="python", dtype=str, keep_default_na=False)


def confirmations(path, any_cell: bool = False) -> dict:
    """{(frame of the pass, factor key): "confirmed" / "rejected"} from a filled sheet (empty when there is none).
    any_cell=True: also count a judged cell where the code said no (to know whether the sheet was filled at all)."""
    path = Path(path)
    if not path.exists():
        return {}
    try:
        s = read(path)
    except Exception:                                          # noqa: BLE001 - a broken sheet must not stop the analysis
        return {}
    if "frame_pass" not in s:
        return {}
    out = {}
    for _, r in s.iterrows():
        try:
            fp = int(float(r["frame_pass"]))
        except ValueError:
            continue
        for k in KEYS:
            if f"you_{k}" not in s or f"code_{k}" not in s:
                continue
            you, code = _yes_no(r[f"you_{k}"]), _yes_no(r[f"code_{k}"])
            if code == 1 and you == 1:
                out[(fp, k)] = "confirmed"
            elif code == 1 and you == 0:
                out[(fp, k)] = "rejected"
            elif any_cell and you in (0, 1):
                out[(fp, k)] = "judged"
    return out


def score(path) -> pd.DataFrame:
    s = read(path)
    rows = []
    for k in KEYS:
        if f"you_{k}" not in s or f"code_{k}" not in s:
            continue
        you, code = s[f"you_{k}"].map(_yes_no), s[f"code_{k}"].map(_yes_no)
        ok = you.notna() & code.notna()
        y, c = you[ok].astype(int), code[ok].astype(int)
        n = int(ok.sum())
        if n == 0:
            continue
        agree = float((y == c).mean())
        pe = (y.mean() * c.mean()) + ((1 - y.mean()) * (1 - c.mean()))
        kappa = (agree - pe) / (1 - pe) if pe < 1 else np.nan
        rows.append({"factor": LABEL[k], "judged": n, "agreement": agree,
                     "code_yes": int(c.sum()), "confirmed": int(((c == 1) & (y == 1)).sum()),
                     "precision": float(((c == 1) & (y == 1)).sum() / c.sum()) if c.sum() else np.nan,
                     "you_yes": int(y.sum()), "found": int(((c == 1) & (y == 1)).sum()),
                     "recall": float(((c == 1) & (y == 1)).sum() / y.sum()) if y.sum() else np.nan, "kappa": kappa})
    t = pd.DataFrame(rows)
    if len(t):
        t.to_csv(Path(path).with_name("check_score.csv"), index=False)
    return t


def print_score(t: pd.DataFrame) -> None:
    if t.empty:
        print("no judged cell: fill in the you_ columns (1 / 0) of the factors you checked on video")
        return
    pd.set_option("display.width", 200)
    show = t.copy()
    for c in ("agreement", "precision", "recall"):
        show[c] = (100 * show[c]).round(0).map(lambda v: "" if np.isnan(v) else f"{v:.0f} %")
    show["kappa"] = show["kappa"].round(2)
    print(show[["factor", "judged", "agreement", "precision", "recall", "kappa"]].to_string(index=False))
    total = (t["agreement"] * t["judged"]).sum() / t["judged"].sum()
    print(f"\noverall agreement: {100 * total:.0f} % of {int(t['judged'].sum())} judged cells")

