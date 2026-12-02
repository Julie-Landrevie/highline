"""T1: does the verdict by situation do better, out of sample, than a single line-height rule?

RULE WRITTEN AND COMMITTED BEFORE ANY RESULT (see also docs/PROTOCOL.json, "validation").

Why. The video says "a staff chooses its block height from averages". The heterogeneity of the effect (free versus pressed carrier)
is already estimated and replicated by halves of matches; this test asks something else: does separating free and pressed improve prediction on
matches never seen, compared with a single slope?

Unit: defensive moment of `decision.prepare(df, strict=True)` (settled block, ball >= 35 m from its goal). Main outcome: net15 = own shot
minus opponent shot within 15 s, linear model (same estimator as the cells of the decision table).
Models (same ball-position controls, same main effects `free` and `adv`):
  G  : one slope of residual line height (f_res);
  S1 : G + f_res x free  (the slope depends on the carrier);
  S2 : S1 + f_res x adv   (the slope also depends on the zone; secondary).
Validation: one match is left out at a time (one fold per match). Measure: relative reduction of the squared error, 100 x (SSE_G - SSE_S1) / SSE_G
(positive = S1 does better), 95% CI by bootstrap over MATCHES (not over moments: several moments of the same possession look alike).
Verdict (main, S1 against G):
  GO     if the lower bound of the CI is > 0;
  REVIEW if the reduction is > 0 but the CI contains 0;
  NO-GO  if the reduction is <= 0.
Information, no verdict: S2 against G; log loss (logistic regression) of opponent shot and own shot, S1 against G;
permutation test (the carrier is drawn at random among the moments of the same match; we count the share of draws that do at least as well).
The models are not adjusted after seeing the result. Known limit: the standardised variables (zs) use the mean and SD of
the whole sample, without the outcomes (negligible leakage).
"""
import numpy as np

from .decision import CTRL

BASE = CTRL + ["free", "adv"]
FEATS = dict(G=["f_res"] + BASE, S1=["f_res"] + BASE + ["x_free"], S2=["f_res"] + BASE + ["x_free", "x_adv"])
NB_DEFAULT, NPERM_DEFAULT, SEED = 2000, 200, 4242


def _X(d, feats):
    return np.column_stack([np.ones(len(d))] + [d[c].values.astype(float) for c in feats])


def _fit_logit(X, y, iters=25, ridge=1e-6):
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(X @ b, -30, 30)))
        W = p * (1 - p)
        H = (X * W[:, None]).T @ X + ridge * np.eye(X.shape[1])
        step = np.linalg.solve(H, X.T @ (y - p) - ridge * b)
        b = b + step
        if np.abs(step).max() < 1e-8:
            break
    return b


def _lomo(X, y, ids, kind="ols"):
    """One fold per match: returns (matches, n, total loss of the match). OLS: sum of squares; logit: sum of log loss."""
    ms = np.unique(ids)
    n, loss = [], []
    for m in ms:
        te = ids == m
        if kind == "ols":
            b = np.linalg.lstsq(X[~te], y[~te], rcond=None)[0]
            loss.append(float(((y[te] - X[te] @ b) ** 2).sum()))
        else:
            b = _fit_logit(X[~te], y[~te])
            p = np.clip(1 / (1 + np.exp(-np.clip(X[te] @ b, -30, 30))), 1e-9, 1 - 1e-9)
            loss.append(float(-(y[te] * np.log(p) + (1 - y[te]) * np.log(1 - p)).sum()))
        n.append(int(te.sum()))
    return ms, np.array(n), np.array(loss)


def _rel_gain(lg, ls):
    return 100 * (lg.sum() - ls.sum()) / lg.sum()


def _boot(lg, ls, nb, rng):
    k = len(lg)
    out = np.empty(nb)
    for i in range(nb):
        ix = rng.integers(0, k, k)
        out[i] = _rel_gain(lg[ix], ls[ix])
    return np.percentile(out, [2.5, 97.5])


def _verdict(point, lo):
    return "GO" if lo > 0 else ("REVIEW" if point > 0 else "NO-GO")


def situation_vs_rule(d, rep=None, nb=NB_DEFAULT, nperm=NPERM_DEFAULT, seed=SEED):
    """d: output of decision.prepare(df, strict=True). Returns dict(verdict, gain, ci, ...); writes the detail to rep if given."""
    say = rep.say if rep is not None else (lambda s: None)
    rng = np.random.default_rng(seed)
    d = d.reset_index(drop=True)
    ids = d.match_id.values
    y = d.net15.values.astype(float)
    say("T1: DOES THE VERDICT BY SITUATION DO BETTER THAN A SINGLE RULE, OUT OF SAMPLE? (one match left out at a time)")
    say(f"{len(d)} moments, {len(np.unique(ids))} matches; main outcome: net15 (own shot minus opponent shot, 15 s), squared error.")
    _, n, lg = _lomo(_X(d, FEATS["G"]), y, ids)
    _, _, l1 = _lomo(_X(d, FEATS["S1"]), y, ids)
    _, _, l2 = _lomo(_X(d, FEATS["S2"]), y, ids)
    g1, g2 = _rel_gain(lg, l1), _rel_gain(lg, l2)
    c1, c2 = _boot(lg, l1, nb, rng), _boot(lg, l2, nb, rng)
    v = _verdict(g1, c1[0])
    say(f"  S1 (slope by carrier) against G (one slope): error reduction {g1:+.3f}% [{c1[0]:+.3f}; {c1[1]:+.3f}]")
    say(f"  S2 (carrier and zone) against G, information: {g2:+.3f}% [{c2[0]:+.3f}; {c2[1]:+.3f}]")
    sec = {}
    for tgt in ("opp15", "own15"):
        yy = d[tgt].values.astype(float)
        _, _, a = _lomo(_X(d, FEATS["G"]), yy, ids, "logit")
        _, _, b = _lomo(_X(d, FEATS["S1"]), yy, ids, "logit")
        gg, cc = _rel_gain(a, b), _boot(a, b, nb, rng)
        sec[tgt] = (gg, tuple(cc))
        say(f"  log loss, {tgt}, S1 against G, information: {gg:+.3f}% [{cc[0]:+.3f}; {cc[1]:+.3f}]")
    perm = []
    for _ in range(nperm):
        dp = d.copy()
        dp["free"] = d.groupby("match_id")["free"].transform(lambda s: rng.permutation(s.values))
        dp["x_free"] = dp.f_res * dp.free
        d2 = d.copy()
        d2["x_free"] = dp["x_free"]
        _, _, lp = _lomo(_X(d2, FEATS["S1"]), y, ids)
        perm.append(_rel_gain(lg, lp))
    p = (1 + sum(x >= g1 for x in perm)) / (1 + len(perm)) if perm else float("nan")
    say(f"  carrier permutation within each match ({nperm} draws), information: p = {p:.3f} (share of draws at least as good)")
    txt = {"GO": "separating free and pressed improves out-of-sample prediction.",
           "REVIEW": "the separation goes the right way out of sample but is not established with these matches.",
           "NO-GO": "the separation does not improve out-of-sample prediction: do not claim that the verdict by situation does better than the average."}[v]
    say(f"VERDICT T1: {v}   ({txt})")
    return dict(verdict=v, gain=float(g1), ci=(float(c1[0]), float(c1[1])), s2=(float(g2), (float(c2[0]), float(c2[1]))), secondary=sec, perm_p=float(p), n=int(n.sum()))
