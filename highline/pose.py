"""Body Pose (2 matches): OPTIONAL and EXPLORATORY layer. Requires `pip install highline[pose]` (huggingface_hub) and ~600 MB per match.

Hypotheses registered in advance (see docs/BODYPOSE_HYPOTHESES.md): H1 more players near the ball facing their own goal, more opponent shots;
H2 more nearby opponents facing forward, more opponent shots. With 2 matches, the test cannot settle it: the minimum detectable effect is reported.

Three measures are kept separate (as in the discipline of the paper "He raised his hand"): the POSE (observed, with its p90 error per joint), the torso ORIENTATION
(interpreted: direction perpendicular to the shoulder line, not a gaze) and the IDENTITY (the player of the pose is the tracking player by `player_id`). A player without a valid pose is
excluded, never imputed. The error threshold (20 cm, p90 per joint) is the original one; `sensitivity` shows what changes at 10 and 30 cm (post hoc)."""
import json
import math
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as cfg
from . import data as dat
from .stats import ols_cl, zs

POSE_STEP = 5
MAX_ERR_TORSO_CM, MAX_ERR_HEAD_CM = 20.0, 30.0
SHOULDER_WIDTH = (0.20, 0.60)
HEAD_VEC_MIN = 0.03
_DIR = Path("./hp_data")


def set_dir(path):
    global _DIR
    _DIR = Path(path)
    _DIR.mkdir(parents=True, exist_ok=True)


def available():
    try:
        import huggingface_hub  # noqa: F401
        return True
    except ImportError:
        return any(_DIR.glob("*_pose_vectors_v2.pkl"))


def _lookup(j):
    return {k.lower(): v for k, v in j.items() if isinstance(v, dict) and v.get("xyz") is not None}


def _pt(d, name, max_err=None):
    """(x, y) of a joint; None if missing or, if max_err is given, if its p90 error (cm) exceeds it."""
    v = d.get(name)
    if v is None:
        return None
    if max_err is not None and v.get("p90_mae_cm") is not None and v["p90_mae_cm"] > max_err:
        return None
    return v["xyz"][0], v["xyz"][1]


def _err(d, *names):
    """Largest p90 error (cm) among the joints; 0 if the file does not give it."""
    e = [d[n].get("p90_mae_cm") for n in names if d.get(n) is not None and d[n].get("p90_mae_cm") is not None]
    return float(max(e)) if e else 0.0


def _mean(pts):
    pts = [p for p in pts if p is not None]
    if not pts:
        return None
    return (sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts))


def pose_row(p):
    """Vectors (pitch plane) of a player: shoulders L-R, hips L-R, ears -> nose, with the p90 error (cm) of the joints used (e_sh, e_hip, e_hd).
    No error filter here: it is applied afterwards (pose_features, parameter max_err_cm), which allows testing other thresholds without re-reading the files."""
    j = p.get("joints")
    if not j:
        return None
    d = _lookup(j)
    out = {"px": p.get("x"), "py": p.get("y")}
    ls, rs = _pt(d, "lshoulder"), _pt(d, "rshoulder")
    if ls and rs:
        vx, vy = ls[0] - rs[0], ls[1] - rs[1]
        if SHOULDER_WIDTH[0] <= math.hypot(vx, vy) <= SHOULDER_WIDTH[1]:
            out.update(sh_x=vx, sh_y=vy, e_sh=_err(d, "lshoulder", "rshoulder"))
    lh, rh = _pt(d, "lhip"), _pt(d, "rhip")
    if lh and rh:
        vx, vy = lh[0] - rh[0], lh[1] - rh[1]
        if 0.10 <= math.hypot(vx, vy) <= 0.50:
            out.update(hip_x=vx, hip_y=vy, e_hip=_err(d, "lhip", "rhip"))
    front = _mean([_pt(d, "nose"), _pt(d, "leye"), _pt(d, "reye")])
    back = _mean([_pt(d, "lear"), _pt(d, "rear")])
    if front and back:
        vx, vy = front[0] - back[0], front[1] - back[1]
        if math.hypot(vx, vy) >= HEAD_VEC_MIN:
            out.update(hd_x=vx, hd_y=vy, e_hd=_err(d, "nose", "leye", "reye", "lear", "rear"))
    return out if len(out) > 2 else None


def read_pose(mid):
    cache = _DIR / f"{mid}_pose_vectors_v2.pkl"        # v2: p90 errors kept (the threshold is applied later)
    if cache.exists():
        return pd.read_pickle(cache)
    from huggingface_hub import hf_hub_download
    print(f"[{mid}] Body Pose : telechargement / cache HF (~600 Mo)...", flush=True)
    zp = hf_hub_download(repo_id=cfg.HF_REPO_ID, filename=f"raw/{mid}.jsonl.zip", repo_type="dataset")
    frame_re = re.compile(rb'^\{\s*"frame"\s*:\s*(\d+)')
    rows = []
    with zipfile.ZipFile(zp) as z:
        inner = [n for n in z.namelist() if n.endswith(".jsonl")][0]
        with z.open(inner) as fh:
            for raw in fh:
                m = frame_re.match(raw)
                if not m or int(m.group(1)) % POSE_STEP != 0:
                    continue
                rec = json.loads(raw)
                for p in rec.get("player_data", []):
                    r = pose_row(p)
                    if r is not None:
                        r.update(pose_frame=rec["frame"], player_id=p["player_id"])
                        rows.append(r)
    df = pd.DataFrame(rows)
    df["T"] = (df.pose_frame * 2 // 5).astype(int)          # matching tracking frame (pose at 25 Hz)
    df.to_pickle(cache)
    return df


def pose_features(d, pose_dir=None, max_err_cm=MAX_ERR_TORSO_CM):
    """For each moment (columns match_id, frame, sgn, team, opp): share of the 3 players of `opp` closest to the ball facing their own goal (a_turned)
    and share of the 3 players of `team` closest facing forward (b_forward). `sgn` = attacking direction of `team`.
    A pose whose p90 shoulder error exceeds `max_err_cm` is discarded. a_n / b_n = players with a valid pose among a_tot / b_tot (the 3 closest)."""
    if pose_dir:
        set_dir(pose_dir)
    res = []
    for mid in cfg.POSE_MATCHES:
        sub = d[d.match_id == mid]
        if sub.empty:
            continue
        T = dat.load_match(mid)
        V = read_pose(mid)
        V = V[V.player_id.isin(T["cidx"]) & V.sh_x.notna() & (V.e_sh.fillna(0.0) <= max_err_cm)].copy()
        V["ci"] = V.player_id.map(T["cidx"])
        V["fi"] = V["T"] - T["f0"]
        X, Y = T["X"], T["Y"]
        ok = (V.fi.values >= 3) & (V.fi.values < T["n"] - 3)
        V = V[ok].copy()
        fi, ci = V.fi.values, V.ci.values
        vx, vy = (X[fi + 3, ci] - X[fi - 3, ci]) / 0.6, (Y[fi + 3, ci] - Y[fi - 3, ci]) / 0.6
        sp = np.hypot(vx, vy)
        # "forward" direction = perpendicular to the shoulder line; direction checked against the running direction (>= 3 m/s)
        fx, fy = V.sh_y.values, -V.sh_x.values
        yaw = np.arctan2(fy, fx)
        diff = np.abs(np.degrees((yaw - np.arctan2(vy, vx) + np.pi) % (2 * np.pi) - np.pi))
        if (sp >= 3).sum() > 30 and np.nanmedian(diff[sp >= 3]) > 120:
            yaw = yaw + np.pi
        V["yaw"] = yaw
        by_fi = {k: g for k, g in V.groupby("fi")}
        for r in sub.itertuples():
            fw = 0.0 if r.sgn > 0 else np.pi
            near = {}
            for side, tm in (("B", r.team), ("A", r.opp)):
                cs = np.where((T["team"] == tm) & (T["grp"] != "GK") & np.isfinite(X[int(r.frame)]))[0]
                dist = np.hypot(X[int(r.frame), cs] - T["BX"][int(r.frame)], Y[int(r.frame), cs] - T["BY"][int(r.frame)])
                near[side] = cs[np.argsort(dist)][:3]
            shares = {}
            for side in ("B", "A"):
                vals = []
                for c in near[side]:
                    best = None
                    for dfi in (0, 1, -1, 2, -2, 3, -3):
                        g = by_fi.get(int(r.frame) + dfi)
                        if g is not None:
                            m = g[g.ci == c]
                            if len(m):
                                best = float(m.yaw.iloc[0])
                                break
                    if best is not None:
                        vals.append(abs(np.degrees((best - fw + np.pi) % (2 * np.pi) - np.pi)) <= 60)
                shares[side] = (np.mean(vals) if len(vals) >= 2 else np.nan, len(vals))
            res.append(dict(match_id=mid, frame=int(r.frame), b_forward=shares["B"][0], b_n=shares["B"][1], a_turned=shares["A"][0], a_n=shares["A"][1],
                            a_tot=len(near["A"]), b_tot=len(near["B"])))
    return pd.DataFrame(res)


def _estimate(d, pose_dir=None, max_err_cm=MAX_ERR_TORSO_CM):
    """Computes (without printing anything) the effects of H1 / H2 for a pose-error threshold; returns None if there is no moment."""
    ds = d[d.match_id.isin(cfg.POSE_MATCHES)].copy()
    recs = []
    for mid, g in ds.groupby("match_id"):
        T = dat.load_match(mid)
        gx = dat.own_goal_sign(T)
        teams = [int(t) for t in pd.unique(T["team"])]
        for r in g.itertuples():
            gg = gx.get((r.per, r.team))
            if gg is None or not np.isfinite(gg):
                continue
            other = [t for t in teams if t != r.team]
            if other:
                recs.append(dict(match_id=mid, frame=int(r.t), sgn=-(1.0 if gg < 0 else -1.0), team=int(other[0]), opp=int(r.team)))
    pf = pose_features(pd.DataFrame(recs), pose_dir, max_err_cm)
    if pf.empty:
        return None
    cover = float((pf.a_n.sum() + pf.b_n.sum()) / max(1, pf.a_tot.sum() + pf.b_tot.sum()))
    m = ds.assign(frame=ds.t.astype(int)).merge(pf, on=["match_id", "frame"], how="inner")
    m = m[(m.a_n >= 2) & (m.b_n >= 2)].copy()
    m["f_turn"], m["f_fwd"] = zs(m.a_turned), zs(m.b_forward)
    m["blk"] = m.match_id.astype(str) + "_" + (m.frame // 1500).astype(str)
    ctrl = ["f_res", "f_bx", "f_bx2", "f_ay", "free"]
    sig, rows = False, []
    for y in ("opp15", "own15"):
        for v in ("f_turn", "f_fwd"):
            names, b, se = ols_cl(m[y].values, m[[v] + ctrl], m.blk.values)
            i = names.index(v)
            per = []
            for mid in cfg.POSE_MATCHES:
                s_ = m[m.match_id == mid]
                n2, b2, _ = ols_cl(s_[y].values, s_[[v] + ctrl], s_.blk.values)
                per.append(100 * b2[n2.index(v)])
            lo, hi = 100 * (b[i] - 1.96 * se[i]), 100 * (b[i] + 1.96 * se[i])
            sig |= bool((lo > 0 or hi < 0) and np.sign(per[0]) == np.sign(per[1]))
            rows.append(dict(y=y, var=v[2:], eff=100 * b[i], lo=lo, hi=hi, mde=100 * 2.8 * se[i], per=per))
    return dict(rows=rows, n=len(m), shots=int(m.opp15.sum()), own_shots=int(m.own15.sum()), sig=sig, cover=cover, n_all=int(len(pf)), max_err=max_err_cm)


def analyse(d, rep, pose_dir=None):
    """Effect of the two pose variables on the opponent shot / own shot in the settled block, with the minimum detectable effect (2.8 x standard error)."""
    rep.say("BODY POSE (2 matches; exploratory)")
    if not available():
        rep.say("   not evaluated (huggingface_hub missing and no pose cache). Install with: pip install -e .[pose]")
        return None
    try:
        est = _estimate(d, pose_dir)
        if est is None:
            rep.say("   no moment with pose")
            return None
        rep.say(f"Valid pose (p90 shoulder error <= {est['max_err']:g} cm) for {100 * est['cover']:.0f}% of the 3 players closest to the ball; the others are excluded, never imputed.")
        rep.say(f"{est['n']} moments with >= 2 players of T and >= 2 opponents with a valid torso (out of {est['n_all']}); opponent shots within 15 s: {est['shots']}; shots by T: {est['own_shots']}")
        rep.say(f"{'outcome':>8s} {'variable':>8s} {'effect (points per SD)':>34s} {'minimum detectable effect':>26s} {'match 1925299':>14s} {'match 1996435':>14s}")
        for r in est["rows"]:
            rep.say(f"{r['y']:>8s} {r['var']:>8s} {r['eff']:+8.2f} [{r['lo']:+.2f};{r['hi']:+.2f}] {'':>8s} {r['mde']:>24.2f} {r['per'][0]:+14.2f} {r['per'][1]:+14.2f}")
        rep.say(f"POSE VERDICT: {'pose useful' if est['sig'] else 'exploratory (do not present as a result)'}")
        rep.say("Reading: the minimum detectable effect is the smallest difference that 2 matches can reveal; if it is of the same order as the effect of the line (1 to 2 points), the test cannot conclude anything.")
        sens = sensitivity(d, rep, pose_dir)
        return dict(rows=est["rows"], n=est["n"], shots=est["shots"], cover=est["cover"], sensitivity=sens, verdict="useful" if est["sig"] else "exploratory")
    except Exception as ex:                                               # the pose must never make the rest fail
        rep.say(f"   pose not evaluated ({type(ex).__name__}: {ex})")
        return None


def sensitivity(d, rep, pose_dir=None, thresholds=(10.0, 20.0, 30.0)):
    """(post hoc) The same H1 / H2 tests at other pose-error thresholds: coverage, moments, effects, minimum detectable effect."""
    rep.say("\nSENSITIVITY TO THE POSE QUALITY THRESHOLD (post hoc; the registered threshold is 20 cm)")
    rep.say(f"{'threshold':>7s} {'valid pose':>12s} {'moments':>8s} {'opp. shots':>9s} | {'H1 nearby facing own goal: effect [CI]':>34s} {'min. eff.':>10s} | {'H2 opponents facing forward: effect [CI]':>34s} {'min. eff.':>10s}")
    out = []
    for th in thresholds:
        try:
            e = _estimate(d, pose_dir, th)
        except Exception as ex:
            rep.say(f"{th:6.0f}  not evaluated ({type(ex).__name__})")
            continue
        if e is None:
            rep.say(f"{th:6.0f}  no moment")
            continue
        r1 = next(r for r in e["rows"] if r["y"] == "opp15" and r["var"] == "turn")
        r2 = next(r for r in e["rows"] if r["y"] == "opp15" and r["var"] == "fwd")
        rep.say(f"{th:5.0f} cm {100 * e['cover']:11.0f} % {e['n']:8d} {e['shots']:9d} | {r1['eff']:+8.2f} [{r1['lo']:+.2f};{r1['hi']:+.2f}] {r1['mde']:>16.2f} | {r2['eff']:+8.2f} [{r2['lo']:+.2f};{r2['hi']:+.2f}] {r2['mde']:>16.2f}")
        out.append(dict(max_err=th, cover=e["cover"], n=e["n"], shots=e["shots"], h1=r1, h2=r2))
    rep.say("Reading: a stricter threshold keeps fewer players and fewer moments (larger minimum detectable effect); the 'exploratory' conclusion does not depend on the threshold if no interval excludes 0.")
    return out
