"""A real moment, to SEE: positions of the 22 players and the ball over a few seconds, with what the camera actually observed.

Used for two things: the "one moment" view of the HTML tool (tool.build) and the 3D rendering (render3d.py). Nothing is invented: the positions are the provider's;
the uncertainty discs are those of the reliability layer (90% radius according to the time since the last observation). No player identity is kept.

Output coordinates: x = distance to the goal line of the defending team (m), y = offset from the pitch axis (m), the defending team defends the goal at x = 0."""
import numpy as np

from . import config as cfg
from . import data as dat
from . import frames as fr
from . import reliability as rel


def select(df, prefer_pose=True, min_res_sd=1.0, max_line_sd=3.0, max_line_m=55.0):
    """Picks an illustrative moment deterministically: settled block, ball >= 35 m, free carrier, line higher than usual (>= 1 SD),
    5 to 8 outfield players observed including at most 3 of the 4 deepest, ball between 50 and 80 m from its goal, line between 30 and 55 m (pressing in the opposing box is excluded); among them, the highest line. Returns (match_id, team, frame) or None."""
    d = df.copy()
    d["res"] = fr.residual_line(d, True)
    z = d.res / d.res.std()
    ok = (d.age >= 5) & (d.ball_x >= 35) & (d.free == 1) & (z >= min_res_sd) & d.n_det.between(5, 8) & (d.n_det_back4 <= 3) & (d.line_sd <= max_line_sd) & d.line.between(30, max_line_m) & d.ball_x.between(50, 80)
    c = d[ok]
    if prefer_pose and len(c[c.match_id.isin(cfg.POSE_MATCHES)]):
        c = c[c.match_id.isin(cfg.POSE_MATCHES)]
    if c.empty:
        return None
    r = c.loc[c.res.idxmax()]
    return int(r.match_id), int(r.team), int(r.t)


def extract(match_id, team, t, back=30, fwd=30, step=2):
    """Window [t - back, t + fwd] frames (10 Hz), one frame in `step`: positions, observed or not, 90% uncertainty radius (m), line and its uncertainty."""
    T = dat.load_match(match_id)
    per = int(T["PER"][t])
    g = dat.own_goal_sign(T).get((per, team))
    sgn = 1.0 if g < 0 else -1.0
    idx = [f for f in range(t - back, t + fwd + 1, step) if 0 <= f < T["n"] and T["PER"][f] == per]
    cols = [j for j in range(len(T["cols"])) if np.isfinite(T["X"][idx, j]).any()]
    G = rel.gap_lengths(T["D"][:, cols])
    players = []
    for k, j in enumerate(cols):
        x = sgn * (T["X"][idx, j] - g)
        y = sgn * T["Y"][idx, j]
        players.append(dict(side="d" if T["team"][j] == team else "a", gk=int(T["grp"][j] == "GK"),
                            x=[None if not np.isfinite(v) else round(float(v), 2) for v in x], y=[None if not np.isfinite(v) else round(float(v), 2) for v in y],
                            det=[int(T["D"][f, j] == 1) for f in idx], r=[round(float(rel.radius90(G[f, k])), 2) for f in idx]))
    ball = dict(x=[None if not np.isfinite(T["BX"][f]) else round(float(sgn * (T["BX"][f] - g)), 2) for f in idx],
                y=[None if not np.isfinite(T["BY"][f]) else round(float(sgn * T["BY"][f]), 2) for f in idx])
    line, sd = [], []
    deff = [p for p in players if p["side"] == "d" and not p["gk"]]
    for i, f in enumerate(idx):
        d_ = np.array([p["x"][i] for p in deff if p["x"][i] is not None])
        sg = np.array([rel.sigma_of(0) if p["det"][i] else p["r"][i] / cfg.R90 for p in deff if p["x"][i] is not None])
        if len(d_) < 4:
            line.append(None)
            sd.append(None)
            continue
        line.append(round(float(np.sort(d_)[:4].mean()), 2))
        sims = d_[None, :] + np.random.default_rng(i).normal(size=(100, len(d_))) * sg[None, :]
        sd.append(round(float(np.sort(sims, axis=1)[:, :4].mean(axis=1).std()), 2))
    return dict(meta=dict(match_id=int(match_id), frame=int(t), fps=10 // step, n=len(idx), pitch=[2 * T.get("half_len", 52.5), 68.0], reference=dat.goal_reference()),
                players=players, ball=ball, line=line, sd=sd)
