"""T2: the sensitivity analysis recovers known signs and the verdict follows its written rule."""
import numpy as np
import pandas as pd

from highline import sensitivity as S


def _synth(seed=0, n_matches=16, per=900):
    rng = np.random.default_rng(seed)
    rows = []
    for m in range(n_matches):
        f = rng.normal(size=per)
        free = rng.integers(0, 2, per)
        opp = (rng.random(per) < 0.03 + 0.012 * f * (free == 1)).astype(float)       # going up costs when the carrier is free
        own = (rng.random(per) < 0.014 + 0.012 * f * (free == 0)).astype(float)      # going up pays when he is pressed
        rows.append(pd.DataFrame(dict(match_id=m, f_res=f, free=free, opp15=opp, own15=own,
                                      **{c: rng.normal(size=per) for c in ("f_bx", "f_bx2", "f_ay", "f_dg", "f_dg2", "f_age")})))
    return pd.concat(rows, ignore_index=True)


def _avec_pression_inconnue(seed=3):
    d = _synth(seed)
    rng = np.random.default_rng(seed)
    d.loc[rng.random(len(d)) < 0.1, "free"] = np.nan          # moments without a pressure level: neither free nor pressed
    d["ball_x"] = rng.uniform(36, 69, len(d))
    d["score_state"], d["min_bin"], d["half"] = "level", "0-30", (d.match_id % 2).values
    return d


def test_numbers_are_those_of_the_decision_table():
    """The sensitivity baseline must be exactly the row "carrier: free / pressed / overall" of the decision table."""
    from highline import decision as dec
    d = _avec_pression_inconnue()
    cells = {c["key"]: c for c in dec.cells(d, nb=2, min_n=400)}
    r = S.evaluate(d, nb=5)
    for name, key in (("overall", ("all",) * 4), ("free", ("free", "all", "all", "all")), ("pressed", ("pressed", "all", "all", "all"))):
        assert abs(r[name][0] - dec.summarize(cells[key])["net"]) < 1e-9, name


def test_recovers_known_signs():
    r = S.evaluate(_synth(), nb=100)
    assert r["free"][0] < 0 < r["pressed"][0] and r["free - pressed"][0] < 0
    assert r["free - pressed"][2] < 0                      # the CI excludes 0


def test_leaving_out_a_match_does_not_change_the_sign_here():
    lo, hi, flips = S.leave_one_match_out(_synth())
    assert hi < 0 and flips == 0


def test_verdict_follows_the_rule():
    def res(e, l, p, dl, lo, hi):
        return dict(overall=(e, 0, 0), free=(l, 0, 0), pressed=(p, 0, 0), **{"free - pressed": (dl, lo, hi)})
    base = res(1, -1, 1.4, -2.3, -3, -1)
    ok = {"a": res(0.8, -0.6, 1.1, -1.7, -2.9, -0.4)}
    wide = {"a": res(0.8, -0.6, 1.1, -1.7, -3.5, 0.2)}
    flip = {"a": res(0.8, 0.2, 1.1, -0.9, -3.5, 0.2)}
    assert S.verdict(base, ok)[0] == "ROBUST"
    assert S.verdict(base, wide)[0] == "REVIEW"
    assert S.verdict(base, flip)[0] == "FRAGILE" and S.verdict(base, ok, lomo_flips=2)[0] == "FRAGILE"
