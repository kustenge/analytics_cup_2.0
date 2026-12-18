# Defensive episodes: what a defence stopped, where it broke, and why

*PySport Analytics Cup 2.0 · SkillCorner open data · Mihnea Gabriel Cristea*

Every opponent possession is a **defensive episode**, seen from the defending team:

1. **What did the opponent get?** Progress past our estimated middle or back line, our box, a shot, a shot on target, a goal,
   kept as separate fields.
2. **Where did the defence break?** The moment the ball got past one of those lines.
3. **What was observed there?** *Information*, *decision*, *execution*, read from positions and movements (not minds), for one
   player, a unit (a line, a presser and his cover) or the team.

Outcomes favourable to the defence (ball recovered, progression prevented, no box or shot, won after our pressing) are counted
apart; none proves good defending.

<!-- AUTHOR: Figure 1 goes here: outputs/1925299/charts/1_episodes.png (how every opponent possession ended), or, after --all,
outputs/all_matches/charts/pooled_factors.png (which factors go with the breaks that became shots). -->

## Method

**Episodes.** Consecutive SkillCorner player possessions of one team. *On target* is derived: aimed inside the posts, reached by
our keeper. A goal is credited to the scoring team's last possession unless the defenders had the ball in between (a
deflection does not count).

**Estimated lines and breaks.** At every frame our outfield players split, by distance from their goal line, into the three
tightest bands (exact natural breaks): geometric groups, not the coach's lines (their agreement with the listed positions is
reported). A break is a pass, a run or a regain that puts the ball past the estimated middle or back line.

**Factors**, read on the frames of the pass and the reception. The only distance, *R*, is measured on the match: 9 of 10
SkillCorner pressing actions start within it. At each break a factor is *present*, *absent*, *not_available* (data missing) or
*not_applicable* (e.g. "beaten one against one" on a pass); only the first two are counted. Absence needs every relevant player
located. A present factor has a status:

- *vulnerability* (V): a space the opponent could use;
- *potential failure* (PF): an explicit expectation not met (written in the output);
- *confirmed failure*: a potential failure confirmed on video;
- *inconclusive*: no defender owned the receiver (his nearest for over half the 3 s before the pass), so nobody is named.

- *Information:* **blind side**, ball and man over 90° apart as the marker (nearest defender to the receiver) stands (V);
  **receiver on the blind side of his whole line** (unit, V).
- *Decision:* **did not go with his man**, within *R* at the pass, man free at the reception (PF); **nobody pressed the ball**,
  **no single marker**, **pressed without cover**, **lines further apart than usual** (unit, V); **outnumbered behind the ball**
  (team, V).
- *Execution:* **too late**, **beaten one against one** (PF); **runner kept onside**, **back line not dropping** while unpressed
  (unit, PF); **block did not shift** with a switch of play of 10 m or more (team, PF).
- *Body pose:* **head turned away from his man**, **man behind his chest**, **no head turned to the receiver**, **head not
  turned to him for 3 s**.

**Confidence:** *high* when every position used was camera-seen and every distance clear of *R*'s 90 % interval.

**Phases** (SkillCorner): Organized Defence and Defensive Transition implemented; set pieces and restarts partial.

**Defensive success.** For every opponent spell with the ball: was the carrier pressed (a defender within *R*), how long, what
came next (ball won, line broken), and did the presser have **cover** (a teammate goal-side within *R*)?

**Body pose** (only matches 1925299 and 1996435; experimental): head and chest direction, turning, stance; a proxy, not what a
player saw. Its sync with the tracking is checked: *validated*, *warning*, *not_checked* or *invalid* (not used).

**Information, decision, execution** (pages 12, most dangerous passes, whole team): the team 1 s before the pass; at the pass,
where each option (press, follow his man, cover, drop) would take the marker and the danger it leaves (pitch control × goal
angle, experimental, biased towards dropping); at the reception, his real position and the goal exposed at the shot.

**What follows from what.** A factor at a break that led to a shot is a *plausible contribution*. Shot rates with and without a
factor are compared only with 10 evaluated breaks on each side; an *observed association* needs the 90 % interval of the
difference to exclude zero. Nothing here is a causal effect.

**Validation:** `--check 25` (breaks to judge on video), `--score` (agreement, kappa); judged factors become confirmed or
rejected.

**Also:** breaks per 10 minutes per block; the block through the match (GIF); replays (`--replay 5`). Graded colours: red =
worst, yellow = average, green = best.

Fixed: 180° field of view, 3 s windows, 1 s run look-back, 2 m keeper reach.

## Results

<!-- AUTHOR: after running match 1925299 (Brisbane Roar v Perth Glory, 0-1), write 3-4 sentences from report.md: the episodes of each team (ball recovered,
progression prevented), the most frequent potential failure before a shot, one moment to watch, the --score agreement.
Figure 2 goes here: outputs/1925299/charts/12_decision_1.png (information, decision, execution), or 3_factors.png. -->

## Run it

Python 3.10+. Create an environment, then run (Windows: `py -m venv .venv`, `.venv\Scripts\activate`):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 main.py                          # every open-data match, then pooled
python3 main.py --match 1925299          # one match (body pose: 1925299, 1996435)
python3 main.py --match 1925299 --check 25 --replay 5
python3 main.py --score outputs/1925299/check/check_sheet.csv
python3 main.py --tracking-only          # no events, no phases
```

Data is downloaded on first use into `data/raw` (body pose: about 600 MB per match; `--no-pose` skips it). No data is in this
repository.

Output: `outputs/<match>/` (`report.md`, `diagnostics.md`, `tables/`, `charts/`, `replays/`) and `outputs/all_matches/`.

## Limitations

- One match gives a few dozen breaks per team: findings are moments to check on video.
- Tracking and pose show behaviour, not perception, intent or the coach's plan.
- Without events there are no shots and no *R*: those parts are `not_available`.
- The decision model is not validated: compare it with the video first.

MIT licence.
