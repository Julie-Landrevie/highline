"""Credibility checks: do the numbers in the decision table measure what they claim to measure?

Rules fixed BEFORE looking at the results (GO / REVIEW / NO-GO); analyses marked (post hoc) are not part of the initial hypotheses.

C1  Tracking / event alignment. For each engagement on the ball carrier, the distance between the two players read from the tracking is compared with
    the one given by the event file (`interplayer_distance_start`). GO if the median gap is <= 0.10 m and >= 95% of the gaps
    are <= 0.5 m; REVIEW if >= 90% are <= 0.5 m; NO-GO otherwise. Offsets from -3 to +3 frames are tested: the best must be 0.
C2  Shot label. Each possession that ends with a shot (`end_type == "shot"`) must be marked `lead_to_shot` by the provider.
    GO if agreement is >= 98%.
C3  Goal reference (post hoc, discovered while doing C1/C2). Our line height is compared with the provider's `last_defensive_line_height_start`
    (distance from the goal line of the deepest outfield defender). GO if the median gap is <= 1 m with the "goal line" reference.
C4  Placebo. Within each team-match, the residual line height is circularly shifted: it no longer has any link with the shots. We apply the
    SAME intervals as the decision table (bootstrap by match). GO if, over the three outcomes (opponent shot, own shot, net balance), at most 10% of the
    intervals exclude 0 (nominal rate 5%). A match-clustered analytic interval and a simple permutation are reported as extras, as well as the
    AUC gain of the model against that of a placebo line.
C5  Expected false positives. Number of intervals in the decision table, number that exclude 0, number expected by chance (5%): information, no verdict.
C6  Provider context (post hoc). Does the net balance of the high line survive control for the provider's possession value (`possession_epv_for_start`)?
    STABLE if, for overall, free carrier and pressed carrier, the sign of the net balance is unchanged and the change is <= max(0.3 point; 30% of the base net balance).
    (SkillCorner's xloss exists only on engagements, so not on every moment: the possession EPV is the context available everywhere.)

C7  Line observation (post hoc, inspired by the "with / without camera" comparison of `backline`, nowayfootball). Three readings:
    (a) coverage: share of moments where the 4 deepest defenders (estimated positions included to rank them) are all detected, by line-height band;
    (b) selection: at equal ball position (5 m cells x 2 lateral bands), gap in line height between moments where all 4 are detected and the others; bootstrap by match.
        Information, no verdict: the gap mostly reflects what the camera sees (observed share by line tercile), not a demonstrated estimation error;
    (c) robustness: the net balance of the high line, recomputed on only the moments where the 4 deepest are detected. STABLE if the sign is unchanged for overall,
        free carrier and pressed carrier (fewer moments: wider intervals, to be read as such).

All analyses are reported whatever the result.
"""
import numpy as np
import pandas as pd

from . import config as cfg
from . import data as dat
from . import decision as dec
from scipy.stats import t as student_t

from .stats import auc, pct, zs

FP_MAX = 0.10
ALPHA = 0.05
OFFSETS = (-3, -2, -1, 0, 1, 2, 3)


# ---------------------------------------------------------------------------------------------------------------- C1, C2, C3
_SCAN = {}


def _scan(mid):
    """A single tracking read per match for C1 (engagements) and C3 (provider line); result kept in memory."""
    if mid in _SCAN:
        return _SCAN[mid]
    T = dat.load_match(mid)
    ev = dat.load_events(mid)
    X, Y, D = T["X"], T["Y"], T["D"]
    eng = []
    e = ev[ev.event_type == "on_ball_engagement"].dropna(subset=["frame_start", "player_id", "player_in_possession_id", "interplayer_distance_start"])
    for r in e.itertuples():
        a, b = T["cidx"].get(int(r.player_id)), T["cidx"].get(int(r.player_in_possession_id))
        if a is None or b is None:
            continue
        f = int(r.frame_start) - T["f0"]
        rec = dict(match_id=mid, reported=float(r.interplayer_distance_start), seen=bool(D[f, a] == 1 and D[f, b] == 1) if 0 <= f < T["n"] else False)
        for k in OFFSETS:
            g = f + k
            ok = 0 <= g < T["n"] and np.isfinite([X[g, a], Y[g, a], X[g, b], Y[g, b]]).all()
            rec[f"m{k}"] = float(np.hypot(X[g, a] - X[g, b], Y[g, a] - Y[g, b])) if ok else np.nan
        eng.append(rec)
    p = ev[ev.event_type == "player_possession"].dropna(subset=["frame_start", "last_defensive_line_height_start", "team_id"])
    g_line, g_gk = dat.own_goal_sign(T, "line"), dat.own_goal_sign(T, "gk_median")
    offs = [abs(g_line[k]) - abs(g_gk[k]) for k in g_line if np.isfinite(g_line[k]) and np.isfinite(g_gk[k])]
    lines = []
    for r in p.itertuples():
        f = int(r.frame_start) - T["f0"]
        if not 0 <= f < T["n"] or T["PER"][f] == 0:
            continue
        for tm in np.unique(T["team"]):
            if tm == r.team_id:
                continue
            c = np.where((T["team"] == tm) & (T["grp"] != "GK") & np.isfinite(X[f]))[0]
            gl, gg = g_line.get((T["PER"][f], tm)), g_gk.get((T["PER"][f], tm))
            if len(c) < 8 or gl is None or not np.isfinite(gl) or not np.isfinite(gg):
                continue
            sgn = 1.0 if gl < 0 else -1.0
            deep_line = np.sort(sgn * (X[f, c] - gl))
            deep_gk = np.sort(sgn * (X[f, c] - gg))
            lines.append(dict(h=float(r.last_defensive_line_height_start), line=deep_line[0], gk=deep_gk[0], l4=deep_line[:4].mean()))
    _SCAN[mid] = (eng, lines, offs)
    return _SCAN[mid]


def alignment(ids, rep):
    """C1: do the tracking and the event file describe the same instant?"""
    rep.say("C1: TRACKING / EVENT ALIGNMENT (carrier-presser distance read from the tracking against `interplayer_distance_start`)")
    rows = []
    for mid in ids:
        rows += _scan(mid)[0]
    df = pd.DataFrame(rows)
    if df.empty:
        rep.say("   not evaluated (no usable engagement)")
        return dict(verdict="n/a")
    err = {k: (df[f"m{k}"] - df.reported).abs() for k in OFFSETS}
    e0 = err[0].dropna()
    med, w05, o2 = float(e0.median()), float((e0 <= 0.5).mean()), float((e0 > 2).mean())
    best = min(OFFSETS, key=lambda k: err[k].median())
    rep.say(f"{len(e0)} engagements in {df.match_id.nunique()} matches; median gap {med:.3f} m; {100 * w05:.1f}% under 0.5 m; {100 * o2:.1f}% over 2 m")
    for lab, mask in (("two players observed", df.seen), ("at least one extrapolated", ~df.seen)):
        s = err[0][mask].dropna()
        if len(s):
            rep.say(f"   {lab:<26s} n = {len(s):5d}; median gap {s.median():.3f} m; {100 * (s <= 0.5).mean():.1f}% under 0.5 m")
    rep.say("   median gap by offset (frames): " + "; ".join(f"{k:+d}: {err[k].median():.3f}" for k in OFFSETS) + f"   -> best offset: {best:+d}")
    v = "GO" if (med <= 0.10 and w05 >= 0.95 and best == 0) else ("REVIEW" if w05 >= 0.90 and best == 0 else "NO-GO")
    rep.say(f"VERDICT C1: {v}")
    return dict(verdict=v, n=int(len(e0)), median=med, within05=w05, best=best)


def label_check(ids, rep):
    """C2: are our shots (possession ending `shot`) the ones the provider links to a shot?"""
    rep.say("C2: SHOT LABEL (possessions ending with a shot, against the provider's `lead_to_shot`)")
    n_shot = n_flag = n_lead = 0
    for mid in ids:
        ev = dat.load_events(mid)
        p = ev[ev.event_type == "player_possession"]
        s = p[p.end_type == "shot"]
        n_shot += len(s)
        n_flag += int((s.get("lead_to_shot").map({True: 1, False: 0, "True": 1, "False": 0}).fillna(0) == 1).sum()) if "lead_to_shot" in p else 0
        n_lead += int((p.get("lead_to_shot").map({True: 1, False: 0, "True": 1, "False": 0}).fillna(0) == 1).sum()) if "lead_to_shot" in p else 0
    if n_shot == 0:
        rep.say("   not evaluated (no shot)")
        return dict(verdict="n/a")
    share = n_flag / n_shot
    rep.say(f"{n_shot} possessions ending with a shot in {len(ids)} matches; {100 * share:.1f}% marked `lead_to_shot` by the provider; "
            f"{n_lead} possessions marked in total (the passes that precede a shot are too: each shot is counted only once on our side)")
    v = "GO" if share >= 0.98 else ("REVIEW" if share >= 0.9 else "NO-GO")
    rep.say(f"VERDICT C2: {v}")
    return dict(verdict=v, n=n_shot, share=share)


def line_convention(ids, rep):
    """C3 (post hoc): our line height against `last_defensive_line_height_start`, with both goal references."""
    rep.say("C3 (post hoc): GOAL REFERENCE AND LINE HEIGHT (deepest outfield defender, against the provider's `last_defensive_line_height_start`)")
    rows, offs = [], []
    for mid in ids:
        _, lines, o = _scan(mid)
        rows += lines
        offs += o
    df = pd.DataFrame(rows)
    if df.empty:
        rep.say("   not evaluated")
        return dict(verdict="n/a")
    d_line, d_gk = (df.h - df.line).abs(), (df.h - df.gk).abs()
    r4 = float(np.corrcoef(df.h, df.l4)[0, 1])
    rep.say(f"{len(df)} possessions; gap to the provider's deepest defender: 'goal line' reference: median {d_line.median():.2f} m, p90 {d_line.quantile(.9):.2f} m; "
            f"'median goalkeeper position' reference (first version): median {d_gk.median():.2f} m, p90 {d_gk.quantile(.9):.2f} m")
    rep.say(f"   correlation between our mean of the 4 deepest and the provider's height: {r4:.3f}; "
            f"mean gap between the goal line and the median goalkeeper position: {np.mean(offs):.1f} m (from {np.min(offs):.1f} to {np.max(offs):.1f} m over {len(offs)} team-periods)")
    v = "GO" if d_line.median() <= 1.0 else "NO-GO"
    rep.say(f"VERDICT C3: {v}   (a reference shifted by {np.mean(offs):.0f} m would move the '35 m' and '70 m' zone thresholds by as much; the default reference is the goal line)")
    return dict(verdict=v, median_line=float(d_line.median()), median_gk=float(d_gk.median()), offset_mean=float(np.mean(offs)), corr4=r4)


# ---------------------------------------------------------------------------------------------------------------- C4
def _cluster_se(A, Y, starts):
    """Least squares; robust match-clustered standard error of the coefficient of column 1 of A, for each column of Y."""
    inv = np.linalg.inv(A.T @ A + 1e-9 * np.eye(A.shape[1]))
    B = inv @ (A.T @ Y)
    E = Y - A @ B
    se = np.empty(Y.shape[1])
    for k in range(Y.shape[1]):
        S = np.add.reduceat(A * E[:, k][:, None], starts, axis=0)
        se[k] = np.sqrt(abs((inv @ (S.T @ S) @ inv)[1, 1]))
    return B[1], se


def shift_within(values, blocks, rng):
    """Random circular shift of `values` within each block (keeps the distribution and the autocorrelation, breaks the link with the shots)."""
    out = np.asarray(values, float).copy()
    for ix in blocks:
        if len(ix) >= 8:
            out[ix] = np.roll(values[ix], int(rng.integers(len(ix) // 4, max(len(ix) // 4 + 1, 3 * len(ix) // 4))))
    return out


def permute_within(values, blocks, rng):
    out = np.asarray(values, float).copy()
    for ix in blocks:
        out[ix] = values[rng.permutation(ix)]
    return out


def placebo_effect(d, rep, nperm=200, seed=7):
    """C4: does a line height with no link to the shots produce 'significant' effects? (false-positive rate of match-clustered intervals)."""
    rep.say("C4: PLACEBO (residual line height shifted or permuted within each match; no real link with the shots)")
    dd = d.sort_values(["match_id", "team"], kind="stable").reset_index(drop=True)
    names = ["opponent shot (cost)", "own shot (gain)", "net balance (gain - cost)"]
    A = np.column_stack([np.ones(len(dd)), dd.f_res.values] + [dd[c].values for c in dec.CTRL])
    Y = np.column_stack([dd.opp15, dd.own15, dd.net15]).astype(float)
    mid = dd.match_id.values
    starts = np.r_[0, np.flatnonzero(mid[1:] != mid[:-1]) + 1]
    b, se = _cluster_se(A, Y, starts)
    real, real_t = 100 * b, b / se
    team_blocks = list(dd.groupby(["match_id", "team"]).indices.values())
    match_blocks = list(dd.groupby("match_id").indices.values())
    rng = np.random.default_rng(seed)
    res = {}
    crit = float(student_t.ppf(0.975, max(1, dd.match_id.nunique() - 1)))
    rep.say(f"{len(dd)} moments, {dd.match_id.nunique()} matches, {nperm} draws per scheme; real effect (points per SD): "
            + " ; ".join(f"{n} {v:+.2f} (t = {t:+.1f})" for n, v, t in zip(names, real, real_t)))
    rep.say(f"Match-clustered analytic interval, Student critical value at {dd.match_id.nunique() - 1} df = {crit:.2f} (1.96 would underestimate the uncertainty with few matches).")
    rep.say(f"{'scheme':>22s} {'outcome':>24s} {'mean placebo effect':>20s} {'[2.5; 97.5] %':>18s} {'intervals excluding 0':>24s} {'p (placebo >= real)':>20s}")
    for lab, fn, blocks in (("circular shift", shift_within, team_blocks), ("permutation", permute_within, match_blocks)):
        eff, tt = np.empty((nperm, 3)), np.empty((nperm, 3))
        for i in range(nperm):
            A2 = A.copy()
            A2[:, 1] = fn(dd.f_res.values, blocks, rng)
            bb, ss = _cluster_se(A2, Y, starts)
            eff[i], tt[i] = 100 * bb, bb / ss
        fp = (np.abs(tt) > crit).mean(axis=0)
        pv = (1 + (np.abs(eff) >= np.abs(real)).sum(axis=0)) / (1 + nperm)
        for k, n in enumerate(names):
            lo, hi = np.percentile(eff[:, k], [2.5, 97.5])
            rep.say(f"{lab:>22s} {n:>24s} {eff[:, k].mean():+20.2f} {lo:+8.2f};{hi:+7.2f} {100 * fp[k]:>22.1f} % {pv[k]:>20.3f}")
        res[lab] = dict(fp=fp.tolist(), p=pv.tolist())
    return dict(real=real.tolist(), **res)


def placebo_bootstrap(d, rep, nperm=60, nb=100, seed=13):
    """C4: the SAME intervals as the decision table (bootstrap by match, percentiles) applied to a placebo line: what rate excludes 0?"""
    rep.say("C4 (table intervals): MATCH BOOTSTRAP INTERVALS ON A PLACEBO LINE (circular shift within each team-match)")
    dd = d.reset_index(drop=True)
    A = np.column_stack([np.ones(len(dd)), dd.f_res.values] + [dd[c].values for c in dec.CTRL])
    Y = np.column_stack([dd.opp15.values, dd.own15.values]).astype(float)
    by_match = {m: np.where(dd.match_id.values == m)[0] for m in dd.match_id.unique()}
    ms = list(by_match)
    blocks = list(dd.groupby(["match_id", "team"]).indices.values())
    rng = np.random.default_rng(seed)
    names = ["opponent shot (cost)", "own shot (gain)", "net balance (gain - cost)"]
    hits = np.zeros(3)
    for _ in range(nperm):
        A[:, 1] = shift_within(dd.f_res.values, blocks, rng)
        dr = []
        for _ in range(nb):
            ix = np.concatenate([by_match[m] for m in rng.choice(ms, len(ms))])
            dr.append(100 * np.linalg.lstsq(A[ix], Y[ix], rcond=None)[0][1])
        dr = np.asarray(dr)
        for k, col in enumerate((dr[:, 0], dr[:, 1], dr[:, 1] - dr[:, 0])):
            lo, hi = np.percentile(col, [2.5, 97.5])
            hits[k] += lo > 0 or hi < 0
    fp = hits / nperm
    rep.say(f"{nperm} placebo lines x {nb} bootstrap draws per match ({len(ms)} matches): share of intervals that exclude 0 (5% expected): "
            + " ; ".join(f"{n} {100 * f:.1f} %" for n, f in zip(names, fp)))
    v = "GO" if (fp <= FP_MAX).all() else "REVIEW"
    rep.say(f"VERDICT C4 (intervals): {v}   (GO if at most {100 * FP_MAX:.0f}% for the 3 outcomes; a match bootstrap on few matches is unstable, read with caution)")
    return dict(verdict=v, fp=fp.tolist())


def placebo_model(ds, rep, nperm=30, seed=11):
    """C4 (model): does the AUC gain brought by line height exceed that of a placebo line?"""
    rep.say("C4 (model): AUC GAIN OF LINE HEIGHT AGAINST A PLACEBO LINE (same match blocks as model M)")
    s0 = ["f_bx", "f_bx2", "f_ay", "f_dg", "f_dg2", "free", "score_c", "f_min", "f_age"]
    s1 = s0 + ["f_res"]
    ds = ds.reset_index(drop=True)
    rng = np.random.default_rng(seed)
    ids = ds.match_id.unique()
    folds = np.array_split(rng.permutation(ids), min(5, len(ids)))
    blocks = list(ds.groupby(["match_id", "team"]).indices.values())
    out = {}
    rep.say(f"{'cible':>6s} {'gain reel':>10s} {'placebo moyen':>14s} {'placebo p95':>12s} {'p (placebo >= reel)':>20s}")
    for y in ("opp15", "own15"):
        yy = ds[y].values
        base = auc(yy, dec._oof(ds, s0, y, folds))
        real = auc(yy, dec._oof(ds, s1, y, folds)) - base
        pl = []
        for _ in range(nperm):
            sh = ds.copy()
            sh["f_res"] = shift_within(ds.f_res.values, blocks, rng)
            pl.append(auc(yy, dec._oof(sh, s1, y, folds)) - base)
        pl = np.asarray(pl)
        p = (1 + (pl >= real).sum()) / (1 + nperm)
        rep.say(f"{y:>6s} {real:+10.4f} {pl.mean():+14.4f} {np.percentile(pl, 95):+12.4f} {p:>20.3f}")
        out[y] = dict(real=float(real), placebo_mean=float(pl.mean()), p=float(p))
    rep.say("Reading: a real AUC gain in the tail of the placebo (small p) is information; otherwise it may come from model capacity.")
    return out


# ---------------------------------------------------------------------------------------------------------------- C5
def multiplicity(cell_list, diffs, rep):
    """C5: how many intervals were looked at, and how many would exclude 0 by chance?"""
    tested = sig = 0
    for c in cell_list:
        s = dec.summarize(c, 1.0)
        for lo, hi in (s["cost_ci"], s["gain_ci"], s["net_ci"]):
            if np.isfinite(lo):
                tested += 1
                sig += int(lo > 0 or hi < 0)
    nd = sum(1 for x in diffs if x.get("ok") is not None)
    exp = ALPHA * (tested + nd)
    rep.say(f"C5: EXPECTED FALSE POSITIVES. {tested} intervals (cost, gain, net balance of {len(cell_list)} situations) and {nd} differences between strata were examined; "
            f"{sig} intervals exclude 0; with no real effect at all, about {exp:.0f} would do so by chance (indicative: situations overlap, "
            f"the intervals are not independent). The README conclusions rest on the differences between strata and the replication by halves, not on each interval.")
    return dict(tested=tested, nd=nd, significant=sig, expected=exp)


# ---------------------------------------------------------------------------------------------------------------- C6
def _effects(d, mask, cols, nb, rng, by_match):
    A = np.column_stack([np.ones(len(d)), d.f_res.values] + [d[c].values for c in cols])
    Y = np.column_stack([d.opp15.values, d.own15.values]).astype(float)

    def coefs(ix):
        if len(ix) < 50:
            return np.array([np.nan, np.nan])
        return 100 * np.linalg.lstsq(A[ix], Y[ix], rcond=None)[0][1]
    point = coefs(np.where(mask)[0])
    ms = list(by_match)
    draws = np.array([coefs((lambda ix: ix[mask[ix]])(np.concatenate([by_match[m] for m in rng.choice(ms, len(ms))]))) for _ in range(nb)])
    return point, draws


def context_control(d, rep, nb=300, seed=21):
    """C6 (post hoc): does the net balance survive control for the provider's possession value?"""
    rep.say("C6 (post hoc): PROVIDER CONTEXT (possession value `possession_epv_for_start` added to the controls)")
    if "epv0" not in d or d.epv0.notna().sum() < 400:
        rep.say("   not evaluated (column missing or too few values)")
        return dict(verdict="n/a")
    d = d.copy().reset_index(drop=True)
    d["f_epv"] = zs(d.epv0.fillna(d.epv0.median()))
    rng = np.random.default_rng(seed)
    by_match = {m: np.where(d.match_id.values == m)[0] for m in d.match_id.unique()}
    strata = {"overall": np.ones(len(d), bool), "free carrier": (d.free == 1).values, "pressed carrier": (d.free == 0).values}
    variants = (("base", dec.CTRL, None), ("+ EPV", dec.CTRL + ["f_epv"], None))
    if "org0" in d and d.org0.notna().sum() >= 400:
        org = (d.org0 == 1).values
        rep.say(f"Agreement with the provider's notion of organised defence: {100 * d.org0.mean():.0f}% of our 'settled block' moments are marked `organised_defense` ({int(d.org0.notna().sum())} values).")
    else:
        org = None
    rep.say(f"{'situation':>16s} {'variant':>12s} {'n':>6s} | {'cost':>20s} {'gain':>20s} {'net w=1':>22s}")
    res, stable = {}, True
    for sname, smask in strata.items():
        net, ci = {}, {}
        for vname, cols, _ in variants + ((("organised only", dec.CTRL, org),) if org is not None else ()):
            m = smask & (org if vname == "organised only" else True)
            if m.sum() < cfg.MIN_CELL:
                continue
            pt, dr = _effects(d, m, cols, nb, rng, by_match)
            lc, hc = pct(dr[:, 0])
            lg, hg = pct(dr[:, 1])
            ln, hn = pct(dr[:, 1] - dr[:, 0])
            rep.say(f"{sname:>16s} {vname:>12s} {int(m.sum()):6d} | {pt[0]:+5.2f} [{lc:+.2f};{hc:+.2f}] {pt[1]:+5.2f} [{lg:+.2f};{hg:+.2f}] {pt[1] - pt[0]:+6.2f} [{ln:+.2f};{hn:+.2f}]")
            net[vname], ci[vname] = pt[1] - pt[0], (ln, hn)
        if "base" in net and "+ EPV" in net:
            b0, b1 = net["base"], net["+ EPV"]
            ok = bool(np.sign(b0) == np.sign(b1) and abs(b1 - b0) <= max(0.3, 0.3 * abs(b0)))
            stable &= ok
            res[sname] = dict(base=b0, epv=b1, ok=ok)
            if "organised only" in net:
                res[sname].update(org=net["organised only"], org_ci=ci["organised only"], base_ci=ci["base"])
    v = "STABLE" if stable and res else "REVIEW"
    rep.say(f"VERDICT C6: {v}   (sign of the net balance unchanged and change <= max(0.3 point; 30%) for overall, free carrier and pressed carrier, possession value added)")
    weak = [k for k, r in res.items() if "org" in r and (np.sign(r["org"]) != np.sign(r["base"]) or not (r["org_ci"][0] > 0 or r["org_ci"][1] < 0))]
    if weak:
        rep.say("WARNING (post hoc, outside the verdict rule): restricted to the moments the provider judges to be organised defence, the net balance loses its interval excluding 0 or changes sign for: "
                + ", ".join(f"{k} ({res[k]['base']:+.2f} -> {res[k]['org']:+.2f})" for k in weak)
                + ". The result mostly holds for phases of active pressure; to be stated in the limits.")
    return dict(verdict=v, strata=res, weak_when_organised=weak)


def line_observation(d, rep, nb=300, seed=31):
    """C7 (post hoc): is line height biased when defenders are not observed, and does the net balance hold on observed moments?"""
    rep.say("C7 (post hoc): OBSERVATION OF THE 4 DEEPEST DEFENDERS (detected by the camera) AND LINE HEIGHT")
    if "n_det_back4" not in d or d.n_det_back4.notna().sum() < 400:
        rep.say("   not evaluated (column `n_det_back4` missing)")
        return dict(verdict="n/a")
    d = d.copy().reset_index(drop=True)
    seen = (d.n_det_back4 == 4).values
    bands = [("line < 25 m", d.line < 25), ("line 25-40 m", (d.line >= 25) & (d.line < 40)), ("line >= 40 m", d.line >= 40), ("overall", d.line.notna())]
    rep.say(f"(a) coverage, 'settled block' moments ({len(d)} moments, {d.match_id.nunique()} matches):")
    cov = {}
    for name, m in bands:
        m = m.values
        if m.sum() == 0:
            continue
        cov[name] = dict(n=int(m.sum()), back4=float(seen[m].mean()), all10=float((d.n_det.values[m] >= 10).mean()))
        rep.say(f"   {name:>14s}: n = {cov[name]['n']:6d}; 4 deepest all detected: {100 * cov[name]['back4']:5.1f}%; 10 outfield players detected: {100 * cov[name]['all10']:5.1f}%")
    cell = (np.floor(d.ball_x.values / 5).astype(int) * 2 + (d.ball_ay.values >= 11)).astype(int)

    def gap(ix):
        g, w = [], []
        for c in np.unique(cell[ix]):
            k = ix[cell[ix] == c]
            a, b = k[seen[k]], k[~seen[k]]
            if len(a) >= 30 and len(b) >= 30:
                g.append(d.line.values[a].mean() - d.line.values[b].mean())
                w.append(len(a))
        return np.average(g, weights=w) if w else np.nan
    rng = np.random.default_rng(seed)
    by_match = {m: np.where(d.match_id.values == m)[0] for m in d.match_id.unique()}
    ms = list(by_match)
    allix = np.arange(len(d))
    pt = gap(allix)
    draws = np.array([gap(np.concatenate([by_match[m] for m in rng.choice(ms, len(ms))])) for _ in range(nb)])
    lo, hi = np.nanpercentile(draws, [2.5, 97.5])
    rep.say(f"(b) at equal ball position, line height (all detected) minus (at least one estimated): {pt:+.2f} m [{lo:+.2f}; {hi:+.2f}] (bootstrap by match; > 0: the line is higher when all 4 are observed)")
    rk = pd.Series(d.line.values).groupby(cell).rank(pct=True).values
    terc = np.digitize(rk, [1 / 3, 2 / 3])
    p_obs = [float(seen[terc == k].mean()) if (terc == k).any() else np.nan for k in range(3)]
    rep.say(f"    Reading: this is SELECTION by the camera, not a demonstrated estimation error. At equal ball position, the share of moments where the 4 deepest are observed is "
            f"{100 * p_obs[0]:.0f}% / {100 * p_obs[1]:.0f}% / {100 * p_obs[2]:.0f}% for a low / medium / high line: observing means mostly seeing lines close to the ball, hence higher ones. "
            "Positions in the gaps are anchored at both ends: their error cannot be measured directly (see docs/rapport_full.txt, reliability).")
    rep.say("(c) net balance of the high line (points per SD, w = 1), all moments then moments where the 4 deepest are detected:")
    strata = {"overall": np.ones(len(d), bool), "free carrier": (d.free == 1).values, "pressed carrier": (d.free == 0).values}
    res, stable = {}, True
    for sname, smask in strata.items():
        row = {}
        for vname, m in (("all", smask), ("observed", smask & seen)):
            if m.sum() < cfg.MIN_CELL:
                continue
            p, dr = _effects(d, m, dec.CTRL, nb, rng, by_match)
            ln, hn = pct(dr[:, 1] - dr[:, 0])
            row[vname] = (p[1] - p[0], ln, hn, int(m.sum()))
            rep.say(f"   {sname:>16s} {vname:>9s} n = {int(m.sum()):6d} : {p[1] - p[0]:+5.2f} [{ln:+.2f} ; {hn:+.2f}]")
        if "all" in row and "observed" in row:
            stable &= bool(np.sign(row["all"][0]) == np.sign(row["observed"][0]))
            res[sname] = row
    v = "STABLE" if stable and res else "REVIEW"
    rep.say(f"VERDICT C7 (robustness): {v}   (sign of the net balance unchanged on observed moments for overall, free carrier and pressed carrier)")
    return dict(verdict=v, bias=dict(gap=float(pt), ci=(float(lo), float(hi)), p_obs_by_line_tercile=p_obs), coverage=cov, strata=res)


# ---------------------------------------------------------------------------------------------------------------- orchestrateur
def run(ids, d, ds, cell_list, diffs, rep, nb=300, nperm=200, nperm_model=30, nperm_boot=60, nb_boot=100):
    """All the checks; returns a dict of verdicts for the README table."""
    rep.say("CREDIBILITY CHECKS (rules in the header of highline/checks.py)")
    out = {}
    for name, fn in (("C1", lambda: alignment(ids, rep)), ("C2", lambda: label_check(ids, rep)), ("C3", lambda: line_convention(ids, rep)),
                     ("C4", lambda: dict(placebo_bootstrap(d, rep, nperm=nperm_boot, nb=nb_boot), analytic=placebo_effect(d, rep, nperm=nperm))), ("C4m", lambda: placebo_model(ds, rep, nperm=nperm_model)),
                     ("C5", lambda: multiplicity(cell_list, diffs, rep)), ("C6", lambda: context_control(d, rep, nb=nb)), ("C7", lambda: line_observation(d, rep, nb=nb))):
        try:
            out[name] = fn()
        except Exception as ex:                                  # a check must never make the rest fail
            rep.say(f"   {name} not evaluated ({type(ex).__name__}: {ex})")
            out[name] = dict(verdict="n/a")
        rep.say("")
    return out
