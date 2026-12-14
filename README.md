# highline: should a team push its defensive line up when the ball carrier is free?

> A high line is a bet on the ball carrier: it pays if he is pressed, it costs if he is free.

I am Julie Landrevie, a football video and data analyst. This is my entry to the SkillCorner x PySport Analytics Cup 2.0.

## What I did

Same coach, same high line. At the Bernabéu (Real Madrid 0-4 Barcelona, 2024) it trapped Real Madrid offside twelve times; at Bruges (Club Brugge 3-3 Barcelona, 2025) it was caught in behind. These two matches are only an illustration; every result below uses the SkillCorner dataset. On the 20 A-League 2024/25 tracking matches, I measured what a higher line brings (shots created) and what it costs (shots conceded) in each situation, with its uncertainty, and turned it into an open tool a staff can read.

## Why this problem

As a player and a video analyst, I see teams that play high, with centre-backs or goalkeepers pushing everyone up. I am a technical player: I play for the decisive pass, the pass that breaks the line, and for runs into space. That is usually easier against a high block than a low one, because a high line leaves space to play in and run into. That is why I wanted to study high blocks: to see what they can bring to their team, or cost it, and to show a staff what that bet is worth in each situation, with its uncertainty. Existing defensive work measures pressure, synchrony, phases of play or broadcast-position reliability; mine prices a higher line by ball-carrier situation.

## How I approached and solved it

**We do not always see the defenders.** This is broadcast tracking: the camera follows the ball. All ten outfield players are detected in only 14 % of moments, and the others are extrapolated. I simulated the error of each position, so every defensive line carries its own uncertainty (median 0.9 m). The line is the mean of the four deepest outfield defenders.

**A fair comparison.** A line is only comparable when the block is settled. I keep moments where the block has been formed for at least 5 s and the ball is at least 35 m from the defended goal line. Cost is an opponent shot within 15 s; gain is a shot by the team within 15 s. The net balance is gain minus cost, in probability points for a line one standard deviation (about 7.8 m) higher than usual for that ball position. I only report situations with at least 400 moments, and bootstrap by match so moments from one game are never counted as independent.

**Result.**

![Figure 1: net balance of a higher line, free versus pressed ball carrier](docs/figure_1_en.png)

| Situation | Net balance of a higher line | Status |
|---|---|---|
| Carrier pressed | +1.43 | established |
| Carrier free | −0.90 | tendency |
| Ball in opponent half | +2.79 | established |
| Free − pressed carrier | **−2.34** [−3.34 ; −1.42] | established (both halves, 9 variants) |

A higher line pays when the carrier is pressed and costs when he is free. The free-pressed gap is the robust result: it holds in both halves of the data and across nine variants of my own choices (thresholds, block age). The free-carrier cost alone is a tendency, not a proof: its interval only just excludes 0 and includes it in 4 of the 9 variants. At equal situation, neither score nor minute has an established effect.

**What is not established.** This is association, not causation. There are 20 matches, 3 to 4 per team. There is no ground truth for "good positioning", and my position-error model is partly circular. If I keep only moments where the four deepest defenders are all observed (26 % of settled-block moments), the effect is not established: the finding rests on extrapolated positions, and I show it. Restricted to moments the data provider labels as organised defence, the net balance is no longer distinguishable from zero (+1.02 becomes −0.20): the result mostly holds for phases of active pressure. Separating free from pressed barely improves out-of-sample prediction. Body Pose (2 matches) is exploratory. No staff has validated the tool.

## Implications and open source

**For a staff.** The decision tool takes the situation (pressure on the carrier, ball zone, score, minute, the team's usual line) and returns the net balance of going higher, its interval, which way the bet leans (going up pays, costs, or cannot tell) and how solid the evidence is (established, tendency, not established). It also compares counter-pressing with recovering after a loss. It does not say what to do; it says what the bet is worth and how sure we are.

**Run it.** Python 3.11. The repository holds no provider data; the code downloads the open data (about 470 MB, plus 1.2 GB of Body Pose).

```
pip install -r requirements.txt
pip install -e .
python reproduce.py --mode fast
python -m pytest -q
```

Fast mode: about 90 s, 1.1 GB. Full run: `python reproduce.py --mode full --check`. The tool opens from `out/decision_tool.html`.

**Open source and your own data.** `highline/api.py` offers `line_decision(...)`, `observe_line(...)` and `fit_habit(...)`: give it your own tracking (any provider), a team's usual line and a situation, and get the same table and answer. See `docs/API.md`.

**Next steps (untested: 20 matches, 2 with Body Pose).** With a club's own matches, physical load and more Body Pose, the same method could: (1) give team- and opponent-specific answers; (2) test whether the effect differs by team; (3) prepare a match from an opponent's expected situations; (4) extend to other levers (line width, pressing triggers).

## Declarations

MIT licence. Libraries are listed in `requirements.txt`. Dataset only: SkillCorner A-League 2024/25. I used an AI assistant for coding help and proofreading; the question, choices, checks and wording are mine.
