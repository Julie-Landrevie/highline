"""Hand-built synthetic match: known positions, so the expected result is known in advance (no SkillCorner data)."""
import numpy as np
import pandas as pd

PITCH_HALF = 52.5
DEF_DIST = [10.0, 12.0, 14.0, 16.0, 25.0, 30.0, 35.0, 40.0, 45.0, 50.0]   # distance to the goal line of the 10 outfield players of team 1 (the defending team)


def make_match(n=700, ball_dist=60.0, gap=None, f0=0):
    """Team 1 defends the goal at x = -52.5 (goalkeeper at -50); team 2 attacks towards -x and keeps the ball for the whole match.

    gap = (column, start, end): this player is not observed (extrapolated) between these frames."""
    ids = list(range(1, 23))                       # 1..11 team 1 (1 = goalkeeper), 12..22 team 2 (12 = goalkeeper)
    team = np.array([1] * 11 + [2] * 11)
    grp = np.array(["GK"] + ["D"] * 10 + ["GK"] + ["M"] * 10)
    X = np.zeros((n, 22))
    Y = np.zeros((n, 22))
    X[:, 0], Y[:, 0] = -50.0, 0.0
    for k, dd in enumerate(DEF_DIST):
        X[:, 1 + k] = -PITCH_HALF + dd
        Y[:, 1 + k] = -27 + 6 * k
    bx = -PITCH_HALF + ball_dist
    X[:, 11], Y[:, 11] = 50.0, 0.0
    for k in range(10):
        X[:, 12 + k] = bx + 3 * ((k % 3) - 1)
        Y[:, 12 + k] = -20 + 4 * k
    D = np.ones((n, 22))
    if gap:
        col, a, b = gap
        D[a:b, col] = 0.0
    return dict(f0=f0, n=n, cols=ids, cidx={p: i for i, p in enumerate(ids)}, X=X, Y=Y, D=D, BX=np.full(n, bx), BY=np.zeros(n),
                PER=np.ones(n, dtype=int), team=team, grp=grp, half_len=PITCH_HALF)


def make_events(shot_end=250):
    """Team 2 has possession for the whole match; the last possession ends with a shot at frame `shot_end`."""
    base = dict(event_type="player_possession", team_id=2, overall_pressure_start="low_pressure", possession_epv_for_start=0.03, organised_defense=True,
                team_score=0, opponent_team_score=0, minute_start=10.0, team_in_possession_phase_type="build_up", last_defensive_line_height_start=13.0, lead_to_shot=False)
    rows = [dict(base, frame_start=0, frame_end=199, end_type="pass"), dict(base, frame_start=200, frame_end=shot_end, end_type="shot", lead_to_shot=True)]
    return pd.DataFrame(rows)


def patch(monkeypatch, T, ev, mid=1):
    from highline import data as dat
    monkeypatch.setattr(dat, "load_match", lambda m: T)
    monkeypatch.setattr(dat, "load_events", lambda m: ev)
    monkeypatch.setattr(dat, "set_goal_reference", dat.set_goal_reference)
    dat.set_goal_reference("line")
