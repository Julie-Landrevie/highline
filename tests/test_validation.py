"""T1: the out-of-sample test detects a known heterogeneity and does not see it when it does not exist."""
import numpy as np
import pandas as pd

from highline import validation as V


def _synth(hetero, n_matches=16, per=700, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for m in range(n_matches):
        k = per
        f = rng.normal(size=k)
        free = rng.integers(0, 2, k).astype(float)
        adv = rng.integers(0, 2, k).astype(float)
        base = {c: rng.normal(size=k) for c in V.CTRL}
        slope = np.where(free == 1, -0.05 * hetero, 0.05 * hetero)
        net = rng.normal(scale=0.2, size=k) + slope * f
        rows.append(pd.DataFrame(dict(match_id=m, f_res=f, free=free, adv=adv, net15=net, opp15=(rng.random(k) < 0.03).astype(float),
                                      own15=(rng.random(k) < 0.05).astype(float), **base)))
    d = pd.concat(rows, ignore_index=True)
    d["x_free"], d["x_adv"] = d.f_res * d.free, d.f_res * d.adv
    return d


def test_detects_a_known_heterogeneity():
    r = V.situation_vs_rule(_synth(1.0), nb=200, nperm=10)
    assert r["verdict"] == "GO" and r["gain"] > 0 and r["ci"][0] > 0


def test_sees_nothing_when_there_is_nothing():
    r = V.situation_vs_rule(_synth(0.0), nb=200, nperm=10)
    assert r["verdict"] in ("NO-GO", "REVIEW") and r["ci"][0] <= 0


def test_controls_are_those_of_the_decision_table():
    from highline import decision
    assert V.CTRL == decision.CTRL
