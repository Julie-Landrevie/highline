"""High-line decision table: cost (shots conceded), gain (own shots) and net balance, by situation.

Unit: moment where team T defends, settled block (opponent in possession for >= 5 s), ball >= 35 m from its own goal.
Effects per SD of RESIDUAL line height (line minus its habit for the same ball position), in probability points.
net(w) = gain - w x cost; w* = gain / cost = weight of a conceded shot beyond which keeping the line deep is preferable."""
import itertools

import numpy as np
import pandas as pd

from . import config as cfg
from . import frames as fr
from .stats import auc, half_label, logit, ols_cl, pct, zs

ZONE_LABELS = {"midfield": "midfield (35-70 m)", "opponent": "opponent half (> 70 m)"}
DIM_ORDER = ["carrier", "zone", "score", "minute"]
LEVELS = {"carrier": ["free", "pressed"], "zone": ["midfield", "opponent"], "score": ["trailing", "level", "leading"], "minute": ["0-30", "30-60", "60+"]}
PAIRS = [(("score", "trailing"), ("score", "leading")), (("minute", "0-30"), ("minute", "60+")),
         (("carrier", "free"), ("carrier", "pressed")), (("zone", "midfield"), ("zone", "opponent"))]


def prepare(df, strict=False, min_age=5, min_ball_x=35):
    """Population of the decision table. strict=True requires known score, minute and carrier (interaction tests and model)."""
    tab = df.copy().reset_index(drop=True)
    tab["opp15"] = tab["shot15"]
    tab["res"] = fr.residual_line(tab, True)
    need = ["res", "ball_x", "ball_ay"] + (["score_diff", "minute", "free"] if strict else [])
    d = tab.dropna(subset=need)
    d = d[(d.age >= min_age) & (d.ball_x >= min_ball_x)].copy().reset_index(drop=True)     # defaults = settled-block definition; changed only by the sensitivity test
    d["net15"] = d.own15 - d.opp15
    d["f_res"] = zs(d.res)
    d["f_bx"], d["f_bx2"], d["f_ay"] = zs(d.ball_x), zs(d.ball_x ** 2), zs(d.ball_ay)
    dg = np.hypot(d.ball_x, d.ball_ay)
    d["f_dg"], d["f_dg2"] = zs(dg), zs(dg ** 2)
    d["half"] = half_label(d.match_id.values)
    d["score_c"] = d.score_diff.clip(-2, 2)
    d["f_min"] = zs(d.minute)
    d["f_age"] = zs(d.age.clip(upper=30))
    d["free"] = d.free.astype(float)
    d["adv"] = (d.ball_x >= 70).astype(float)
    for a in ("free", "adv", "score_c", "f_min"):
        d["x_" + a] = d.f_res * d[a]
    return d


CTRL = ["f_bx", "f_bx2", "f_ay", "f_dg", "f_dg2"]


def _masks(d):
    m = {("carrier", "free"): (d.free == 1).values, ("carrier", "pressed"): (d.free == 0).values,
         ("zone", "midfield"): ((d.ball_x >= 35) & (d.ball_x < 70)).values, ("zone", "opponent"): (d.ball_x >= 70).values}
    for s in LEVELS["score"]:
        m[("score", s)] = (d.score_state.astype(str) == s).values
    for s in LEVELS["minute"]:
        m[("minute", s)] = (d.min_bin.astype(str) == s).values
    return m


def cells(d, nb=300, rng=None, min_n=cfg.MIN_CELL):
    """All situations (crossing of carrier, zone, score, minute; 'all' = no filter) with at least min_n moments, with bootstrap by match."""
    rng = rng or np.random.default_rng(204)
    M = _masks(d)
    A = np.column_stack([np.ones(len(d)), d[["f_res"] + CTRL].values])
    Yg = np.column_stack([d.opp15.values.astype(float), d.own15.values.astype(float)])
    ids, half = d.match_id.values, d.half.values
    idx_by = {m: np.where(ids == m)[0] for m in np.unique(ids)}
    out = []
    for combo in itertools.product(*[["all"] + LEVELS[k] for k in DIM_ORDER]):
        mask = np.ones(len(d), bool)
        for k, lab in zip(DIM_ORDER, combo):
            if lab != "all":
                mask &= M[(k, lab)]
        if mask.sum() >= min_n:
            out.append(dict(key=combo, mask=mask, n=int(mask.sum())))

    def coefs(ix):
        if len(ix) < 50:
            return np.array([np.nan, np.nan])
        return 100 * np.linalg.lstsq(A[ix], Yg[ix], rcond=None)[0][1]     # [cost, gain] in points per SD

    for c in out:
        ix = np.where(c["mask"])[0]
        c["point"] = coefs(ix)
        c["halves"] = [coefs(np.where(c["mask"] & (half == h))[0]) for h in (0, 1)]
        c["draws"] = np.full((nb, 2), np.nan)
    ms = list(idx_by)
    for b in range(nb):
        ix = np.concatenate([idx_by[m] for m in rng.choice(ms, len(ms))])
        for c in out:
            c["draws"][b] = coefs(ix[c["mask"][ix]])
    return out


def summarize(cell, w=1.0):
    """Cost, gain, net(w) with 95% CI bootstrap, w* and reading label."""
    cost, gain = cell["point"]
    dr = cell["draws"]
    lo_c, hi_c = pct(dr[:, 0])
    lo_g, hi_g = pct(dr[:, 1])
    net = gain - w * cost
    lo, hi = pct(dr[:, 1] - w * dr[:, 0])
    tag = "going up PAYS" if lo > 0 else ("going up COSTS" if hi < 0 else "cannot tell")
    wstar = gain / cost if (cost > 0 and gain > 0) else np.nan
    return dict(cost=cost, cost_ci=(lo_c, hi_c), gain=gain, gain_ci=(lo_g, hi_g), net=net, net_ci=(lo, hi), wstar=wstar, tag=tag)


def cells_payload(cell_list, thin=100, seed=1):
    """Serializable cells (point cost / gain per SD and thinned bootstrap draws): for the HTML tool and for highline.api."""
    rng = np.random.default_rng(seed)
    out = []
    for c in cell_list:
        dr = c["draws"][~np.isnan(c["draws"]).any(axis=1)]
        if len(dr) > thin:
            dr = dr[rng.choice(len(dr), thin, replace=False)]
        out.append(dict(key=list(c["key"]), n=c["n"], cost=round(float(c["point"][0]), 3), gain=round(float(c["point"][1]), 3),
                        draws=[[round(float(a), 3), round(float(b), 3)] for a, b in dr]))
    return out


def export_cells(cell_list, sd_line, path, goal_reference="line", thin=100):
    """Writes the decision table as JSON (readable by highline.api.load_table). No raw data."""
    import json
    payload = dict(version=1, dims=LEVELS, goal_reference=goal_reference, sd_line=round(float(sd_line), 3), min_cell=cfg.MIN_CELL,
                   unit="shot-probability points within 15 s per SD of residual line height", cells=cells_payload(cell_list, thin))
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, separators=(",", ":"))
    return path


def label(key):
    parts = [f"{k} : {v}" for k, v in zip(DIM_ORDER, key) if v != "all"]
    return " / ".join(parts) if parts else "overall"


def one_dim(cell_list):
    """Cells with at most one filtered dimension (overall + margins)."""
    return [c for c in cell_list if sum(v != "all" for v in c["key"]) <= 1]


def diff_tests(cell_list):
    """Difference in net(w=1) between extreme strata of each dimension: bootstrap CI and sign by half. Returns a list of dicts."""
    idx = {c["key"]: c for c in cell_list}

    def key1(dim, lab):
        return tuple(lab if k == dim else "all" for k in DIM_ORDER)
    res = []
    for (d1, l1), (d2, l2) in PAIRS:
        c1, c2 = idx.get(key1(d1, l1)), idx.get(key1(d2, l2))
        if c1 is None or c2 is None:
            res.append(dict(dim=d1, a=l1, b=l2, ok=None))
            continue
        dv = (c1["draws"][:, 1] - c1["draws"][:, 0]) - (c2["draws"][:, 1] - c2["draws"][:, 0])
        pt = (c1["point"][1] - c1["point"][0]) - (c2["point"][1] - c2["point"][0])
        lo, hi = pct(dv)
        hs = [(c1["halves"][h][1] - c1["halves"][h][0]) - (c2["halves"][h][1] - c2["halves"][h][0]) for h in (0, 1)]
        ok = bool((lo > 0 or hi < 0) and np.isfinite(hs).all() and np.sign(hs[0]) == np.sign(hs[1]) == np.sign(pt))
        res.append(dict(dim=d1, a=l1, b=l2, diff=pt, ci=(lo, hi), halves=hs, ok=ok))
    return res


def verdict(cell_list, diffs):
    est = [x["dim"] for x in diffs if x.get("ok")]
    anyt = any(summarize(c)["tag"] != "cannot tell" for c in one_dim(cell_list) if c["key"] != ("all",) * 4)
    return ("GO" if est else ("REVIEW" if anyt else "NO-GO")), est


def report_table(cell_list, diffs, rep):
    rep.say("By situation (effect of a block 1 SD higher, probability points [95% CI bootstrap by match]); net(w) = gain - w x cost;")
    rep.say("w* = weight of a conceded shot (relative to a created shot) beyond which keeping the line deep is preferable (if cost > 0 and gain > 0).")
    rep.say(f"{'situation':>34s} {'n':>6s} | {'cost':>20s} {'gain':>20s} | {'net w=1':>20s} {'net w=2':>20s} | {'w*':>5s} | reading (w=1 / w=2)")
    for c in one_dim(cell_list):
        s1, s2 = summarize(c, 1.0), summarize(c, 2.0)
        w = f"{s1['wstar']:5.1f}" if np.isfinite(s1["wstar"]) else "   - "
        rep.say(f"{label(c['key']):>34s} {c['n']:6d} | {s1['cost']:+5.2f} [{s1['cost_ci'][0]:+.2f};{s1['cost_ci'][1]:+.2f}] {s1['gain']:+5.2f} [{s1['gain_ci'][0]:+.2f};{s1['gain_ci'][1]:+.2f}] | "
                f"{s1['net']:+5.2f} [{s1['net_ci'][0]:+.2f};{s1['net_ci'][1]:+.2f}] {s2['net']:+5.2f} [{s2['net_ci'][0]:+.2f};{s2['net_ci'][1]:+.2f}] | {w} | {s1['tag']} / {s2['tag']}")
    rep.say("\nDifference in net(w=1) between extreme strata (95% CI bootstrap by match) and sign in the two halves of matches:")
    for x in diffs:
        if x.get("ok") is None:
            rep.say(f"   {x['dim']}: {x['a']} vs {x['b']}: stratum too small, not evaluated")
        else:
            rep.say(f"   {x['dim']}: {x['a']} minus {x['b']}: {x['diff']:+.2f} [{x['ci'][0]:+.2f};{x['ci'][1]:+.2f}]; halves {x['halves'][0]:+.2f} / {x['halves'][1]:+.2f} -> {'ESTABLISHED' if x['ok'] else 'not established'}")
    v, est = verdict(cell_list, diffs)
    rep.say(f"\nVERDICT DECISION TABLE: {v}   (dimensions with an established difference: {', '.join(est) if est else 'none'})")
    rep.say("Reading: the net balance is NOT an optimum; it says which way the balance leans in each situation. Association, 20 matches.")
    return v


# ------------------------------------------------------------------ interactions score / minute
def interaction_test(d, rep):
    """Do score and minute change the net balance at equal carrier and zone? (net15 ~ f_res + controls + interactions)."""
    rep.say("N: DO SCORE AND TIME CHANGE THE NET BALANCE OF THE HIGH LINE AT EQUAL SITUATION?")
    ctrl = CTRL + ["free", "adv", "score_c", "f_min", "f_age"]
    feats = ["f_res"] + ctrl + ["x_free", "x_adv", "x_score_c", "x_f_min"]
    rep.say(f"{len(d)} moments, {d.match_id.nunique()} matches. 1 goal of score difference = 1 unit; 1 SD of minute = {d.minute.std():.0f} min; 1 SD of line = {d.res.std():.1f} m.")

    def coefs(s, y):
        names, b, se = ols_cl(s[y].values, s[feats], s.match_id.values)
        return {n: (100 * x, 100 * (x - 1.96 * e), 100 * (x + 1.96 * e)) for n, x, e in zip(names, b, se)}
    rep.say(f"{'outcome':>10s} {'variable':>12s} {'overall':>24s} {'half 0':>9s} {'half 1':>9s}")
    res = {}
    for y in ("net15", "opp15", "own15"):
        full = coefs(d, y)
        h = [coefs(d[d.half == k], y) for k in (0, 1)]
        for v in ("f_res", "x_free", "x_adv", "x_score_c", "x_f_min"):
            e = full[v]
            rep.say(f"{y:>10s} {v:>12s} {e[0]:+7.2f} [{e[1]:+.2f};{e[2]:+.2f}] {h[0][v][0]:+9.2f} {h[1][v][0]:+9.2f}")
        res[y] = (full, h)
    full, h = res["net15"]
    ok = {}
    for v in ("x_score_c", "x_f_min"):
        e = full[v]
        ok[v] = (e[1] > 0 or e[2] < 0, np.sign(h[0][v][0]) == np.sign(h[1][v][0]) == np.sign(e[0]))
    est = [v for v in ok if ok[v][0] and ok[v][1]]
    one = [v for v in ok if ok[v][0]]
    verdict_ = "GO" if est else ("REVIEW" if one else "NO-GO")
    rep.say(f"VERDICT INTERACTIONS: {verdict_}   (net15: score {full['x_score_c'][0]:+.2f} [{full['x_score_c'][1]:+.2f};{full['x_score_c'][2]:+.2f}]; "
            f"minute {full['x_f_min'][0]:+.2f} [{full['x_f_min'][1]:+.2f};{full['x_f_min'][2]:+.2f}])")
    rep.say("Reading: score_c = lead of T (positive = T leads). x_score_c < 0 = worse net balance when T leads; x_f_min > 0 = better late in the match. "
            "A NO-GO does not establish the absence of an effect: 20 matches.")
    return verdict_, full


# ------------------------------------------------------------------ modele valide hors echantillon
def _oof(d, feats, y, folds):
    p = np.full(len(d), np.nan)
    for f in folds:
        te = d.match_id.isin(f).values
        names, b, _ = logit(d.loc[~te, y].values, d.loc[~te, feats], d.loc[~te, "match_id"].values)
        Xt = np.column_stack([np.ones(te.sum())] + [d.loc[te, c].values for c in feats])
        p[te] = 1 / (1 + np.exp(-np.clip(Xt @ b, -30, 30)))
    return p


def model_validation(d, rep, nb=300, rng=None):
    """The situation, then line height, then its interactions: out-of-sample AUC (5 blocks of matches), bootstrap CI of the differences."""
    rng = rng or np.random.default_rng(305)
    rep.say("M: DOES A MODEL OF THE SITUATION PREDICT BETTER WITH LINE HEIGHT AND ITS INTERACTIONS? (out of sample, 5 blocks of matches)")
    s0 = ["f_bx", "f_bx2", "f_ay", "f_dg", "f_dg2", "free", "score_c", "f_min", "f_age"]
    s1 = s0 + ["f_res"]
    s2 = s1 + ["x_free", "x_adv", "x_score_c", "x_f_min", "adv"]
    ids = d.match_id.unique()
    folds = np.array_split(rng.permutation(ids), min(5, len(ids)))
    ms = list(ids)
    idx_by = {m: np.where(d.match_id.values == m)[0] for m in ms}
    out = {}
    rep.say(f"{'cible':>6s} {'modele':>22s} {'AUC':>7s} | {'dAUC S1-S0 [IC95 %]':>24s} {'dAUC S2-S1 [IC95 %]':>24s}")
    for y in ("opp15", "own15"):
        P = {k: _oof(d, f, y, folds) for k, f in (("S0", s0), ("S1", s1), ("S2", s2))}
        yy = d[y].values
        d01, d12 = [], []
        for _ in range(nb):
            ix = np.concatenate([idx_by[m] for m in rng.choice(ms, len(ms))])
            a = {k: auc(yy[ix], P[k][ix]) for k in P}
            d01.append(a["S1"] - a["S0"])
            d12.append(a["S2"] - a["S1"])
        a = {k: auc(yy, P[k]) for k in P}
        c01, c12 = pct(d01), pct(d12)
        for k, lab in (("S0", "situation only"), ("S1", "+ line height"), ("S2", "+ interactions")):
            tail = f"| {a['S1'] - a['S0']:+.4f} [{c01[0]:+.4f};{c01[1]:+.4f}]" if k == "S1" else (
                f"| {'':>24s} {a['S2'] - a['S1']:+.4f} [{c12[0]:+.4f};{c12[1]:+.4f}]" if k == "S2" else "")
            rep.say(f"{y:>6s} {lab:>22s} {a[k]:7.4f} {tail}")
        out[y] = (a["S1"] - a["S0"], c01, a["S2"] - a["S1"], c12)
    first = any(v[0] >= 0.005 and v[1][0] > 0 for v in out.values())
    both = any(v[0] >= 0.005 and v[1][0] > 0 and v[2] >= 0.005 and v[3][0] > 0 for v in out.values())
    v = "GO" if both else ("REVIEW" if first else "NO-GO")
    rep.say(f"VERDICT MODEL: {v}   (line height adds to the situation: {first}; the interactions add: {both})")
    rep.say("Reading: a small AUC gain is normal for rare events (2% of shots); the model serves to check that the structure of the net balance is not a sample artefact.")
    return v
