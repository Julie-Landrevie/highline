"""Credibility checks: on synthetic data where the true effect is known."""
import numpy as np
import pandas as pd

from highline import checks
from highline import decision as dec
from highline import frames as fr
from highline.report import Report


def synthetic_frames(effect_cost=0.0, effect_gain=0.0, n_match=20, per_team=400, seed=0):
    """Moments table for decision.prepare: residual line height acts (or not) on shots with a known effect (probability points per SD)."""
    rng = np.random.default_rng(seed)
    rows = []
    for m in range(n_match):
        for team in (1, 2):
            bx = rng.uniform(36, 90, per_team)
            ay = rng.uniform(0, 30, per_team)
            line = 0.45 * bx + rng.normal(0, 3, per_team)
            rows.append(pd.DataFrame(dict(match_id=m, team=team, t=np.arange(per_team) * 20, ball_x=bx, ball_ay=ay, line=line, age=rng.uniform(5, 30, per_team),
                                          free=rng.integers(0, 2, per_team).astype(float), score_diff=rng.integers(-1, 2, per_team).astype(float), minute=rng.uniform(1, 90, per_team),
                                          epv0=rng.uniform(0.0, 0.1, per_team), org0=1.0)))
    df = pd.concat(rows, ignore_index=True)
    res = fr.residual_line(df, True)
    z = (res / res.std()).fillna(0)
    df["shot15"] = (rng.random(len(df)) < 0.05 + effect_cost / 100 * z).astype(int)
    df["own15"] = (rng.random(len(df)) < 0.05 + effect_gain / 100 * z).astype(int)
    df["score_state"] = pd.cut(df.score_diff, [-np.inf, -0.5, 0.5, np.inf], labels=["trailing", "level", "leading"])
    df["min_bin"] = pd.cut(df.minute, [-1, 30, 60, 500], labels=["0-30", "30-60", "60+"])
    return df


def test_known_effect_recovered():
    d = dec.prepare(synthetic_frames(effect_cost=2.0, effect_gain=1.0))
    cl = dec.cells(d, nb=30, rng=np.random.default_rng(1))
    allc = next(c for c in cl if c["key"] == ("all",) * 4)
    assert abs(allc["point"][0] - 2.0) < 0.6 and abs(allc["point"][1] - 1.0) < 0.6      # cost and gain per SD, in points


def test_placebo_without_effect_calibrated():
    d = dec.prepare(synthetic_frames(0.0, 0.0, seed=3))
    rep = Report(quiet=True)
    out = checks.placebo_bootstrap(d, rep, nperm=20, nb=30, seed=5)
    assert max(out["fp"]) <= 0.3                                # 5% expected; margin for only 20 draws


def test_placebo_detects_a_real_effect():
    d = dec.prepare(synthetic_frames(effect_cost=3.0, effect_gain=0.0, seed=4))
    rep = Report(quiet=True)
    out = checks.placebo_effect(d, rep, nperm=40, seed=2)
    assert out["real"][0] > 1.5 and out["circular shift"]["p"][0] < 0.1     # the real effect is in the tail of the placebo


def test_circular_shift_keeps_values():
    v = np.arange(100.0)
    blocks = [np.arange(0, 50), np.arange(50, 100)]
    out = checks.shift_within(v, blocks, np.random.default_rng(0))
    assert sorted(out[:50]) == list(range(50)) and sorted(out[50:]) == list(range(50, 100)) and not np.array_equal(out, v)
    out2 = checks.permute_within(v, blocks, np.random.default_rng(0))
    assert sorted(out2) == sorted(v)


def test_expected_false_positives():
    d = dec.prepare(synthetic_frames(1.0, 0.5, seed=6))
    cl = dec.cells(d, nb=40, rng=np.random.default_rng(1))
    rep = Report(quiet=True)
    m = checks.multiplicity(cl, dec.diff_tests(cl), rep)
    assert m["tested"] >= 3 * len(cl) - 3 and abs(m["expected"] - 0.05 * (m["tested"] + m["nd"])) < 1e-9 and m["significant"] <= m["tested"]


def test_context_check_stable_without_confounding():
    d = dec.prepare(synthetic_frames(effect_cost=2.0, effect_gain=1.0, seed=7))
    rep = Report(quiet=True)
    out = checks.context_control(d, rep, nb=30)
    assert out["verdict"] in ("STABLE", "REVIEW") and "overall" in out["strata"]
    assert out["strata"]["overall"]["ok"]                      # EPV is drawn at random: it must not change the net balance


def test_placebo_model_runs():
    d = dec.prepare(synthetic_frames(1.5, 0.0, seed=8), strict=True)
    out = checks.placebo_model(d, Report(quiet=True), nperm=3)
    assert set(out) == {"opp15", "own15"} and 0 < out["opp15"]["p"] <= 1


def test_c7_no_bias_when_observation_is_random():
    f = synthetic_frames(effect_cost=2.0, effect_gain=1.0, seed=9)
    rng = np.random.default_rng(1)
    f["n_det_back4"] = rng.choice([2, 3, 4], len(f))
    f["n_det"] = rng.choice([7, 8, 9, 10], len(f))
    d = dec.prepare(f)
    out = checks.line_observation(d, Report(quiet=True), nb=40)
    assert abs(out["bias"]["gap"]) < 1.0 and len(out["bias"]["p_obs_by_line_tercile"]) == 3
    assert "overall" in out["coverage"]


def test_c7_detects_a_known_bias():
    f = synthetic_frames(seed=10)
    rng = np.random.default_rng(2)
    obs = rng.random(len(f)) < 0.4
    f["n_det_back4"] = np.where(obs, 4, 3)
    f["n_det"] = 9
    f.loc[~obs, "line"] -= 3.0                                   # unobserved moments have an estimated line 3 m lower, at equal ball position
    d = dec.prepare(f)
    out = checks.line_observation(d, Report(quiet=True), nb=40)
    assert 2.0 < out["bias"]["gap"] < 4.0
