# highline: should a team push its defensive line up when the ball carrier is free?

> A high line is a bet on the ball carrier: it pays if he is pressed, it costs if he is free.

I am Julie Landrevie, a football video and data analyst. This is my entry to the SkillCorner x PySport Analytics Cup 2.0.

## What I did

Imagine the 80th minute: you lead 1-0 and the opposing centre-back has the ball with nobody closing him down. Do you push the line up to squeeze the pitch, or drop and protect the space behind? On the 20 A-League 2024/25 tracking matches, I measured what a higher line brings (shots created) and what it costs (shots conceded) in each situation, with its uncertainty, and turned it into an open tool a staff can read.

## Why this problem

Pushing the line up wins ground and shortens the pitch. It also exposes the space behind the defence. That bet is not worth the same when the carrier is pressed (he has to play quickly, often backwards) as when he is free (he has time to look for the long ball). Coaches decide this in seconds, and analysts usually answer with an average. I wanted an answer situation by situation, with its uncertainty.

## How I approached and solved it

**We do not always see the defenders.** This is broadcast tracking: the camera follows the ball. All ten outfield players are detected in only 14 % of moments, and the others are extrapolated. Instead of ignoring that, I simulated the error of each position, so every defensive line carries its own uncertainty (median 0.9 m). The line is the mean of the four deepest outfield defenders.

**A fair comparison.** A line is only comparable when the block is settled. I keep moments where the block has been formed for at least 5 s and the ball is at least 35 m from the defended goal line. Cost is an opponent shot within 15 s; gain is a shot by the team within 15 s. The net balance is gain minus cost, in probability points for a line one standard deviation (about 7.8 m) higher than usual for that ball position. For each situation (ball carrier free or pressed, zone of the ball, score, minute) I only report a cell if it holds at least 400 moments, and I bootstrap by match so that two moments from the same game are never counted as independent.

**Result.**

![Figure 1: net balance of a higher line, free versus pressed ball carrier](docs/figure_1_en.png)

| Ball carrier | Net balance of a higher line | Status |
|---|---|---|
| Pressed | +1.43 | established |
| Free | −0.90 | tendency |
| Free − pressed | **−2.34** [−3.34 ; −1.42] | established (both halves, 9 variants) |

A higher line pays when the carrier is pressed and costs when he is free. The free-pressed gap is the robust result: it holds in both halves of the data and across nine variants of my own choices (thresholds, block age, cell size). The free-carrier cost alone is a tendency, not a proof: its interval only just excludes 0 and includes it in 4 of the 9 variants. At equal situation, neither score nor minute has an established effect.

**What is not established.** This is association, not causation. There are 20 matches, 3 to 4 per team. There is no ground truth for "good positioning", and my position-error model is partly circular. If I keep only moments where the four deepest defenders are all observed (26 % of settled-block moments), the effect is not established: the finding rests on extrapolated positions, and I show it. Restricted to moments the data provider labels as organised defence, the net balance is no longer distinguishable from zero (+1.02 becomes −0.20): the result mostly holds for phases of active pressure. Separating free from pressed barely improves out-of-sample prediction; the argument is the difference of effect, not a better forecast. Body Pose (2 matches) is exploratory. No staff has validated the tool.

## Implications and open source

**For a staff.** The decision tool takes the situation (pressure on the carrier, ball zone, score, minute, the team's usual line) and returns the net balance of going higher, its interval, which way the bet leans (going up pays, costs, or cannot tell) and how solid the evidence is (established, tendency, not established). It does not tell you what to do; it tells you how much the bet is worth and how sure we are. It is shown in the video.

**Run it.** Python 3.11. The repository contains no provider data; the code downloads the open data: about 470 MB of tracking and physical data, plus about 1.2 GB of Body Pose from Hugging Face (about 1.7 GB in total).

```
pip install -r requirements.txt
pip install -e .
python reproduce.py --mode fast
python -m pytest -q
```

Fast mode takes about 90 s and 1.1 GB of memory. Full run: `python reproduce.py --mode full --check`. The tool opens from `out/outil_decision.html`; the 3D scene is made with `python -m highline.render3d --out out/moment3d`.

**Open source and your own data.** `highline/api.py` offers `line_decision(...)`, `observe_line(...)` and `fit_habit(...)`: give it your own tracking (any provider), a team's usual line and a situation, and get the same table and answer. See `docs/API.md`. With club data, the missing pieces are known: more matches per team, the opponent and the system, physical load, and Body Pose beyond two games.

## Declarations

MIT licence. Open-source libraries are listed in `requirements.txt`. Dataset only: SkillCorner A-League 2024/25. I used an AI assistant for coding help and proofreading; the question, choices, checks and wording are mine.
