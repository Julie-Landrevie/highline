"""T2: does the high-line verdict hold when one assumption changes?

RULE WRITTEN AND COMMITTED BEFORE ANY RESULT (see docs/PROTOCOL.json, "sensitivity").

Tracked quantities (net w = 1, probability points per SD of residual line height): overall, free carrier, pressed carrier,
and the free - pressed difference. Base = definition of the decision table (settled block >= 5 s, ball >= 35 m, ball-position controls).
Variants (one assumption at a time):
  age of the settled block: 3 s, 8 s, 12 s;
  minimum distance of the ball from its goal: 40 m, 45 m (stricter than 35 m);
  position controls: minimal (ball only), without distance to goal, plus block age;
  one match removed (20 variants; point estimate only).
Verdict rule:
  ROBUST if, in all variants, the sign of the four quantities is that of the base AND the 95% CI (bootstrap by match) of the free - pressed difference excludes 0;
  REVIEW if the signs are kept everywhere but the CI of the difference contains 0 in at least one variant;
  FRAGILE if a sign changes in at least one variant (we say which).
Also reported, without a verdict: the weight w* of a conceded shot (gain / cost) beyond which keeping the line deep is preferable, and the net balance for w = 0.5; 1; 2; 3.
Not covered here: the definition of "free" / "pressed" (the provider's pressure level) and the scale of the position errors, fixed upstream in frames.py.
The "points per SD" change slightly from one variant to the next: the SD is that of the retained moments.
"""
import numpy as np

from . import decision as dec

NB_DEFAULT, SEED = 500, 515
AGES, BALLS = (3, 8, 12), (40, 45)
CTRL_VARIANTS = {"minimal controls (ball)": ["f_bx", "f_bx2"], "no distance to goal": ["f_bx", "f_bx2", "f_ay"], "controls + block age": dec.CTRL + ["f_age"]}
QUANT = ("overall", "free", "pressed", "free - pressed")


def _net(c):
    return c[1] - c[0]


def evaluate(d, ctrl=None, nb=NB_DEFAULT, seed=SEED):
    """Net balance (w = 1) for overall, free carrier, pressed carrier and the free - pressed difference: estimate and 95% CI bootstrap by match."""
    ctrl = dec.CTRL if ctrl is None else ctrl
    rng = np.random.default_rng(seed)
    A = np.column_stack([np.ones(len(d)), d[["f_res"] + ctrl].values])
    Y = np.column_stack([d.opp15.values.astype(float), d.own15.values.astype(float)])
    masks = {"overall": np.ones(len(d), bool), "free": (d.free == 1).values, "pressed": (d.free == 0).values}     # unknown pressure (NaN): neither free nor pressed, as in the decision table
    ids = d.match_id.values
    idx_by = {m: np.where(ids == m)[0] for m in np.unique(ids)}

    def net(ix):
        if len(ix) < 50:
            return np.nan
        return _net(100 * np.linalg.lstsq(A[ix], Y[ix], rcond=None)[0][1])
    pt = {k: net(np.where(m)[0]) for k, m in masks.items()}
    pt["free - pressed"] = pt["free"] - pt["pressed"]
    ms = list(idx_by)
    dr = {k: np.empty(nb) for k in QUANT}
    for b in range(nb):
        ix = np.concatenate([idx_by[m] for m in rng.choice(ms, len(ms))])
        for k, m in masks.items():
            dr[k][b] = net(ix[m[ix]])
        dr["free - pressed"][b] = dr["free"][b] - dr["pressed"][b]
    return {k: (float(pt[k]), *[float(x) for x in np.nanpercentile(dr[k], [2.5, 97.5])]) for k in QUANT}


def leave_one_match_out(d, ctrl=None):
    """Free - pressed difference (point) when one match is removed: returns (min, max, number of matches that change the sign)."""
    ctrl = dec.CTRL if ctrl is None else ctrl
    base = np.sign(_diff_point(d, ctrl))
    vals = [_diff_point(d[d.match_id != m], ctrl) for m in d.match_id.unique()]
    return min(vals), max(vals), int(sum(np.sign(v) != base for v in vals))


def _diff_point(d, ctrl):
    A = np.column_stack([np.ones(len(d)), d[["f_res"] + ctrl].values])
    Y = np.column_stack([d.opp15.values.astype(float), d.own15.values.astype(float)])
    n = lambda m: _net(100 * np.linalg.lstsq(A[m], Y[m], rcond=None)[0][1])
    return n((d.free == 1).values) - n((d.free == 0).values)


def verdict(base, variants, lomo_flips=0):
    """base and variants (dict name -> result of evaluate). Returns (verdict, list of variants that change a sign)."""
    sg = {k: np.sign(base[k][0]) for k in QUANT}
    flips = [n for n, r in variants.items() if any(np.sign(r[k][0]) != sg[k] for k in QUANT)]
    if lomo_flips:
        flips.append(f"one match removed ({lomo_flips} matches change the sign)")
    if flips:
        return "FRAGILE", flips
    ci0 = [n for n, r in list(variants.items()) + [("base", base)] if r["free - pressed"][1] <= 0 <= r["free - pressed"][2]]
    return ("REVIEW", ci0) if ci0 else ("ROBUST", [])


def run(df, rep, nb=NB_DEFAULT, seed=SEED):
    say = rep.say
    say("T2: WHERE DOES THE VERDICT FLIP WHEN AN ASSUMPTION CHANGES? (net w = 1, points per SD of residual line; 95% CI bootstrap by match)")
    variants, sizes = {}, {}
    d0 = dec.prepare(df, strict=False)
    base = evaluate(d0, nb=nb, seed=seed)
    sizes["base"] = len(d0)
    for a in AGES:
        d = dec.prepare(df, strict=False, min_age=a)
        variants[f"block age >= {a} s"], sizes[f"block age >= {a} s"] = evaluate(d, nb=nb, seed=seed), len(d)
    for x in BALLS:
        d = dec.prepare(df, strict=False, min_ball_x=x)
        variants[f"ball >= {x} m"], sizes[f"ball >= {x} m"] = evaluate(d, nb=nb, seed=seed), len(d)
    for name, ctrl in CTRL_VARIANTS.items():
        variants[name], sizes[name] = evaluate(d0, ctrl=ctrl, nb=nb, seed=seed), len(d0)
    lo, hi, flips = leave_one_match_out(d0)
    say(f"{'variant':>30s} {'n':>6s} | {'overall':>20s} {'free':>20s} {'pressed':>20s} {'free - pressed':>22s}")
    for name, r in [("base", base)] + list(variants.items()):
        f = lambda k: f"{r[k][0]:+5.2f} [{r[k][1]:+.2f};{r[k][2]:+.2f}]"
        say(f"{name:>30s} {sizes[name]:6d} | {f('overall'):>20s} {f('free'):>20s} {f('pressed'):>20s} {f('free - pressed'):>22s}")
    say(f"{'one match removed (20)':>30s} {len(d0):6d} | free - pressed difference: from {lo:+.2f} to {hi:+.2f}; matches that change the sign: {flips}")
    A = np.column_stack([np.ones(len(d0)), d0[["f_res"] + dec.CTRL].values])
    Y = np.column_stack([d0.opp15.values.astype(float), d0.own15.values.astype(float)])
    say("Weight of a conceded shot (w): net balance of the base for w = 0.5; 1; 2; 3 and w* (gain / cost; '-' if cost or gain is not positive)")
    for name, m in (("overall", np.ones(len(d0), bool)), ("free", (d0.free == 1).values), ("pressed", (d0.free == 0).values)):
        cost, gain = 100 * np.linalg.lstsq(A[m], Y[m], rcond=None)[0][1]
        ws = f"{gain / cost:.1f}" if cost > 0 and gain > 0 else "-"
        say(f"{name:>14s} : " + " ; ".join(f"w={w}: {gain - w * cost:+.2f}" for w in (0.5, 1, 2, 3)) + f" ; w* = {ws}")
    v, why = verdict(base, variants, flips)
    say(f"VERDICT SENSITIVITY: {v}" + (f"   ({'; '.join(why)})" if why else ""))
    say("Reading: ROBUST = no sign changes and the free - pressed difference stays distinct from 0; REVIEW = signs kept but wide interval in some variants; "
        "FRAGILE = a sign changes: to be stated in the limits with the responsible variant.")
    return dict(verdict=v, base=base, variants=variants, lomo=(lo, hi, flips), why=why)
