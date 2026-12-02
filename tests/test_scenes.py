"""Hand-built scenes: the answer is known before running the code."""
import numpy as np
import pandas as pd
import pytest

from highline import data as dat
from highline import frames as fr

from synth import DEF_DIST, make_events, make_match, patch


def test_exact_line_and_observation(monkeypatch):
    patch(monkeypatch, make_match(), make_events())
    t = fr.match_table(1)
    assert set(t.team) == {1}                                  # team 2 has the ball: only team 1 defends
    assert np.allclose(t.line, np.mean(sorted(DEF_DIST)[:4]))   # (10 + 12 + 14 + 16) / 4 = 13 m from the goal line
    assert np.allclose(t.ball_x, 60.0)
    assert (t.n_det == 10).all() and (t.n_det_back4 == 4).all()
    assert t.line_sd.max() < 0.2                                # all observed: uncertainty of the order of sigma(0) / 2


def test_extrapolated_player_increases_uncertainty(monkeypatch):
    patch(monkeypatch, make_match(gap=(1, 90, 260)), make_events())      # the deepest defender (10 m) is not observed for 17 s
    t = fr.match_table(1)
    mid = t[(t.t >= 120) & (t.t <= 200)]
    assert (mid.n_det == 9).all() and (mid.n_det_back4 == 3).all()
    assert mid.line_sd.min() > 1.0                              # sigma(17 s) ~ 5 m on 1 of the 4 players: about 1.3 m on the mean
    assert np.allclose(mid.line, 13.0)                          # the supplied position is kept


def test_shot_label_within_15_seconds(monkeypatch):
    patch(monkeypatch, make_match(), make_events(shot_end=250))
    t = fr.match_table(1)
    # opponent shot (team 2 shoots, team 1 concedes) at frame 250: true for 100 <= t <= 249
    assert (t[t.t <= 240].shot15 == 1).all() and (t[t.t >= 260].shot15 == 0).all()


def test_full_build_context(monkeypatch, tmp_path):
    patch(monkeypatch, make_match(), make_events())
    df = fr.build([1], cache=tmp_path / "f.csv", verbose=False)
    assert df.own15.sum() == 0                                  # team 1 never shoots
    assert (df.free == 1).all()                                 # low_pressure: free carrier
    assert np.allclose(df.epv0, 0.03) and (df.org0 == 1).all()
    assert (df.score_diff == 0).all()
    again = fr.build([1], cache=tmp_path / "f.csv", verbose=False)    # re-read from the cache
    assert len(again) == len(df)


def test_old_cache_rebuilt(monkeypatch, tmp_path):
    patch(monkeypatch, make_match(), make_events())
    df = fr.build([1], cache=tmp_path / "f.csv", verbose=False)
    df.drop(columns=["epv0", "org0"]).to_csv(tmp_path / "old.csv", index=False)       # cache of an earlier version
    new = fr.build([1], cache=tmp_path / "old.csv", verbose=False)
    assert "epv0" in new.columns


def test_goal_reference(monkeypatch):
    T = make_match()
    T["X"][:, 0] = -34.0                                        # median goalkeeper at -34 m: 18.5 m off the goal line
    monkeypatch.setattr(dat, "load_match", lambda m: T)
    g_line, g_gk = dat.own_goal_sign(T, "line"), dat.own_goal_sign(T, "gk_median")
    assert g_line[(1, 1)] == -52.5 and abs(g_gk[(1, 1)] + 34.0) < 1e-9
    assert g_line[(1, 2)] == 52.5                               # team 2: goalkeeper at +50, goal defended at +52.5
    with pytest.raises(ValueError):
        dat.set_goal_reference("autre")
