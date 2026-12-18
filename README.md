# Where and why a defence breaks

**PySport Analytics Cup 2.0 · SkillCorner open data · Mihnea Gabriel Cristea**

> Every opponent possession is a *defensive episode*. For each one: how far the opponent got, where our lines broke, and what
> was observed there, in the order a defender lives it: **information → decision → execution**.

| Question | Read from | Pages |
|---|---|---|
| How far did the opponent get? | possessions, shots, goals | defensive funnel |
| Where did the defence break? | estimated lines, tracking | where it broke, block height, block GIF |
| What could the defenders know? | positions, body pose | factors, process, head directions |
| What did they choose? | pressing distance, options | factors, decisions |
| How did they carry it out? | movements, goal mouth | factors, goal mouth, pressing |

![Figure 1](figures/figure_1.png)

*Figure 1. Where the opponent received the ball past our lines. A possession's breaks are joined and numbered; under each
pitch: breaks, possessions, shots and goals conceded, each possession counted once.*

## Method

**Defensive funnel.** Consecutive SkillCorner player possessions of one team. Each possession counts once, at the furthest step
it reached: past our middle or back line, box, shot, on target, goal. *On target* means aimed inside the posts and reached by
our keeper. A goal goes to the scoring team's last possession unless the defenders had the ball in between; a deflection does
not count. Favourable outcomes (ball recovered, progression prevented, won after pressing) are counted apart and prove nothing
alone.

**Estimated lines and breaks.** At every frame our outfield players split into the three tightest bands by distance from
their goal line. These are geometric groups, not the coach's lines; their agreement with listed positions is reported. A
*break* is a pass, a run or a regain past the middle or back line.

**Factors**, read at the pass and the reception. The only distance, *R*, is measured per match: 9 of 10 SkillCorner pressing
actions start within it. Each factor is *present*, *absent*, *not_available* or *not_applicable*; only the first two are
counted. A present factor is a *vulnerability* (a usable space) or a *potential failure* (an explicit expectation not met),
*confirmed* only on video.

- *Information:* **blind side**, ball and man over 90° apart as the marker stands; **receiver on the blind side of the whole
  line**; with pose, **head away**, **head not turned for 3 s**, **no head turned to the receiver**.
- *Decision:* **did not go with his man**, **nobody pressed**, **no single marker**, **pressed without cover**, **lines further
  apart than usual**, **outnumbered behind the ball**.
- *Execution:* **too late**, **beaten one against one**, **runner kept onside**, **back line not dropping**, **block did not
  shift** with a switch of play; with pose, **man behind his chest**.

Each factor is about one player, a unit or the team. Without body pose the grid still has a factor for every process: those
cells are judged on positions only.

**Decision** (experimental, figure 2). At the pass, each option of the marker is evaluated: stay, press, follow his man,
cover, drop. The danger is the goal-weighted space between ball and goal the attackers would reach first (pitch control ×
goal angle). Shown: goals conceded first, then a good decision, then the most dangerous break.

**Body pose** (only matches **1925299** and **1996435**, experimental): head, chest, turning. Synchronisation with the
tracking is checked; a head direction is a proxy, not what a player saw.

**Evidence.** A factor before a shot is a *plausible contribution*. Shot rates with and without it are compared only with 10
judged breaks on each side, with a 90 % interval; nothing is causal. `--check 25` writes breaks to judge on video, and
`--score` measures agreement.

**Colours.** Graded values go red (worst) → yellow (average) → green (best), with the number always written.

## Results

<!-- AUTHOR: after `python3 main.py --match 1925299 --figures` (Brisbane Roar v Perth Glory, 0-1), write 3-4 sentences from
outputs/1925299/report.md: the funnel of each team, where the defence broke most, the factor most frequent before the goal,
one moment to watch. -->

![Figure 2](figures/figure_2.png)

*Figure 2. Information, decision, execution at a goal conceded: the whole team 1 s before the pass, the marker's options and
the danger each leaves, his real position at the reception and the goal left exposed.*

## Run it

Python 3.10+. Create an environment, then run (Windows: `py -m venv .venv`, `.venv\Scripts\activate`):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 main.py                              # every open-data match, then pooled
python3 main.py --match 1925299 --figures    # one match, and the two README figures
python3 main.py --match 1925299 --check 25 --replay 5
python3 main.py --tracking-only              # no events, no phases
```

Data downloads on first use into `data/raw` (pose: about 600 MB per match; `--no-pose` skips it). No data is in this
repository. Output: `outputs/<match>/` (`report.md`, `diagnostics.md`, `tables/`, `charts/`) and `outputs/all_matches/`.

## Limitations

- A match gives a few dozen breaks per team: findings are moments to check on video.
- Tracking and pose show behaviour, not perception, intent or the coach's plan.
- Without events there are no shots and no *R*.
- The decision model is not validated.

MIT licence.
