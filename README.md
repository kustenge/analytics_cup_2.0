# Where and why a defence breaks

**PySport Analytics Cup 2.0 · SkillCorner open data · Mihnea Gabriel Cristea**

## Abstract

A goal conceded is usually explained by its last mistake. This project looks at every moment the opponent got past our lines
and asks two questions:

1. **Where** did the defence break, and what followed?
2. **What was observed there**, in the order a defender lives it?
   - *information*: what he could know;
   - *decision*: what he chose;
   - *execution*: how he did it.

Shown on Brisbane Roar v Perth Glory (1925299, 0-1); this README gives the method and evidence behind the pitch.

## Method, step by step

1. **Episodes.** Each run of one team's player possessions is a defensive episode for the other team. It is counted once, at
   its furthest step: past a line, box, shot, on target, goal.
   - A goal goes to the scoring team's last possession, unless the defenders held the ball for more than 2 s in between.
   - Finishes missing from the events are added from the tracking, such as Williams' first-time finish at 68:23.
2. **Estimated lines.** At every frame our outfield players are cut into the three tightest bands by depth.
   - Geometric groups, not the coach's lines (listed defenders sit in the deepest band 90 % of the time).
3. **Breaks.** A pass received, a carry or a regain past our middle or back line.
   - One possession can break several lines, so shots and goals are counted once per possession.
4. **Factors**, read at the pass and the reception, for one player, a unit or the team.
   - The only distance used, the pressing distance *R*, is measured on each match: 9 of 10 pressing actions start within it.
     Here R = 13.1 m (90 % interval 11.9–14.1).
5. **States.** Every factor is *present*, *absent*, *not_available* or *not_applicable*.
   - Only the first two count, so missing data is never a zero.

## Where it broke

![Where it broke](outputs/1925299/charts/2_where_it_broke.png)

*Figure 1. Breaks received per zone (red = most) and what followed; the solid red line is the move that scored.*

**How much.**

- *Brisbane*: 86 breaks in 54 possessions, 11 shots and 1 goal conceded.
- *Perth*: 127 breaks in 62 possessions, 15 shots and no goal.

Most breaks were of the middle line: 65 of 86 for Brisbane and 96 of 127 for Perth.

**Where.**

- For both teams the most frequent zone is central and beyond 35 m (22 and 24 breaks). Few of these led to a shot.
- The difference is closer to goal. Perth let **38 of 127** breaks (30 %) be received inside its box, against **16 of 86**
  (19 %) for Brisbane.
- In Perth's central box zone, 15 of 17 breaks belonged to a possession that ended in a shot.

**The goal.** The goal's possession broke Brisbane's middle line centrally at 68:15, after a switch of play. It then broke
the back line with a pass to Risdon, whose cross Williams finished. At the finish, 79 % of the goal was exposed.

## Factors

![Factors](outputs/1925299/charts/3_factors.png)

*Figure 2. Share of judged breaks with each factor present (red = most frequent), and shots and goals that followed.*

**Information.** *His man on his blind side* (ball and man more than 90° apart) is the most frequent individual factor:
43 % of Brisbane's breaks and 48 % of Perth's. Body pose was not used here, so the head and chest factors are left out.

**Decision.**

- *Lines further apart than usual* is present in half the judged breaks for both teams (52 %, 51 %), and it was present at
  the goal.
- *Nobody pressed the ball* and *did not go with his man* were judged 46–106 times and never observed: real zeros.

**Execution.**

- *Block did not shift with the ball* is the most frequent factor for both teams: 63 % (12 of 19) for Brisbane, including the
  goal, and 62 % (26 of 42, 13 to a shot) for Perth. Expected: after a 10 m switch, the block's centre follows ≥ 25 % within 1 s.
- Perth's defenders were *beaten one against one* in 16 of 26 runs with the ball.

## Reading the evidence

- A factor before a shot or a goal is a *plausible contribution*, never a cause.
- Shot rates with and without a factor are compared only with at least 10 judged breaks on each side. Each rate gets a
  Wilson 90 % interval and the difference a Newcombe interval.
- No factor reached an association with shots. The closest is the block not shifting for Perth: 50 % v 25 % of breaks led to
  a shot, with an interval of −1 to 45 points.
- The findings are moments to check on video. `--check 25` exports them as a sheet, and `--score` measures the agreement
  (Cohen's kappa).

## How to run it

Python 3.10+:

```bash
python3 -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python3 main.py --match 1925299        # this match: the figures above
python3 main.py                        # every open-data match, then pooled
```

Useful options:

- `--check 25` exports breaks to judge on video.
- `--replay 5` writes replays of the most dangerous breaks.
- `--no-pose` skips the body pose (about 600 MB per match; available for 1925299 and 1996435).

Data is downloaded on first use and is not in the repository. Each match writes `outputs/<match>/` with `report.md`,
`diagnostics.md`, `tables/` and `charts/`.

## Limitations

- **Sample size.** One match gives tens of breaks per team.
- **Behaviour only.** Tracking shows behaviour, not perception, intent or the coach's plan.
- **Thresholds.** The factor thresholds (in `analytics_cup/config.py`) are choices.
