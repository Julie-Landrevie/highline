"""3D rendering of a real moment (still image, GIF, MP4): what the camera sees, what it does not see, and the line that follows.

    python -m highline.render3d --out out/moment3d              # picks a moment (moment.select) and writes .png, .gif and .mp4 if ffmpeg is present
    python -m highline.render3d --match 1996435 --team 869 --frame 10440 --lang en --style plain

Reading: defenders in teal, attackers in grey, white ball. A defender the camera does not see at that instant is a RUST DISC: the position is estimated,
the disc is the 90% radius of the probable error (reliability layer). The black wall is the line height (4 deepest outfield defenders), the rust band its uncertainty.
The positions are the provider's (SkillCorner, A-League 2024/25); none is invented; between two frames (5 Hz) they are interpolated for smoothness.

Styles: `linkedin` = 1200 x 1200 square, cream background, title, signature (DM Serif Display and Lato fonts downloaded if possible, OFL licence; otherwise default fonts, with a warning);
`plain` = same scene without title or signature (for the competition video).

Look (`--look`): `brand` (default) = pitch in the cream tones of the brand guide; `realistic` = green pitch, white lines. The reading colours of the brand guide (teal, grey, rust) are kept in `brand`; in `realistic`, defenders are blue and the ring light blue, because teal blends into the grass.
Players are volumes (legs, torso, head) with a ground shadow; the ball is a sphere with pentagons that rolls with its movement (enlarged x2.5); an undetected player is translucent. The goals are drawn at regulation size (7.32 m x 2.44 m).
Player height is a single template (1.8 m): the tracking only gives (x, y)."""
import argparse
import json
import os
import shutil
import urllib.request
from pathlib import Path

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation
from matplotlib import font_manager as fm
from matplotlib.colors import to_rgb
from matplotlib.patches import FancyBboxPatch
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection

C = dict(bg="#f6f1e7", ink="#1c1917", ink2="#57534e", muted="#8a8580", grid="#e4dccd", teal="#0d8f84", rust="#cc4a12", compare="#c9c0b1", card="#fbf8f2")
FONT_DIR = os.path.expanduser("~/.fonts_jl")
_FILES = {"title": "dmserifdisplay/DMSerifDisplay-Regular.ttf", "body": "lato/Lato-Regular.ttf", "bold": "lato/Lato-Bold.ttf", "black": "lato/Lato-Black.ttf"}

TXT = {
    "en": dict(title="The high line we measure rests on\nplayers the camera cannot see",
               sub=("The line is the mean of the 4 deepest defenders. Green ring: observed by the camera; rust disc: estimated position, the disc is the probable error at 90%.{fact}"),
               fact=" All 10 outfield defenders are observed in only {a}% of moments (20 A-League matches).",
               obs="4 deepest observed: {k} of 4", unc="line uncertainty: ± {s} m", line="line",
               src="Source: SkillCorner Open Data, A-League 2024/25\n(broadcast tracking). Code: github.com/Julie-Landrevie/highline"),
}


def _fonts():
    """DM Serif Display + Lato (OFL, Google Fonts). Returns (dict of FontProperties, warning or None)."""
    out, warn = {}, None
    for k, rel in _FILES.items():
        try:
            os.makedirs(FONT_DIR, exist_ok=True)
            path = os.path.join(FONT_DIR, os.path.basename(rel))
            if not os.path.exists(path):
                if os.environ.get("HIGHLINE_DOWNLOAD_FONTS") != "1":      # no download by default: local fonts or system fonts
                    raise FileNotFoundError(path)
                urllib.request.urlretrieve("https://raw.githubusercontent.com/google/fonts/main/ofl/" + rel, path)   # option, free fonts (OFL) for the layout of the visuals
            out[k] = fm.FontProperties(fname=path)
        except Exception:
            out[k] = fm.FontProperties(family="serif" if k == "title" else "sans-serif", weight="bold" if k in ("bold", "black") else "normal")
            warn = "DM Serif Display / Lato fonts missing: default fonts used (HIGHLINE_DOWNLOAD_FONTS=1 to download them)"
    return out, warn


def _interp(a, k):
    """Linear interpolation of a list (None = missing) at k times the frequency."""
    a = np.array([np.nan if v is None else v for v in a], float)
    n = len(a)
    xs = np.linspace(0, n - 1, (n - 1) * k + 1)
    out = np.interp(xs, np.arange(n), a)
    miss = np.isnan(a)
    if miss.any():                                       # a missing point stays missing around it
        near = np.interp(xs, np.arange(n), miss.astype(float)) > 0
        out[near] = np.nan
    return out


def _disc(cx, cy, r, z=0.02, n=40):
    t = np.linspace(0, 2 * np.pi, n)
    return np.column_stack([cx + r * np.cos(t), cy + r * np.sin(t), np.full(n, z)])


def _near(a, k, dtype=float):
    """Value of the nearest frame (no interpolation: a player is observed or not)."""
    n = len(a)
    idx = np.rint(np.linspace(0, n - 1, (n - 1) * k + 1)).astype(int)
    return np.array([np.nan if a[i] is None else a[i] for i in idx], dtype=dtype)


def prepare(m, k=3):
    """Interpolated series (k times more frames) for each player, the ball, the line and its uncertainty.

    Display frame: x' = L - x and y' = - y (half-turn of the pitch). The goal defended by the green team (x = 0 in the data) is therefore at the BACK of the image, the camera is
    behind the attackers. The 4 deepest (closest to their goal, rank computed in the original frame at each image) are marked: they, and only they,
    carry a ring (observed) or an uncertainty disc (estimated)."""
    L = float(m["meta"]["pitch"][0])
    P = []
    for p in m["players"]:
        P.append(dict(side=p["side"], gk=p["gk"], depth=_interp(p["x"], k), x=L - _interp(p["x"], k), y=-_interp(p["y"], k),
                      det=_near(p["det"], k) >= 0.5, r=_near(p["r"], k)))
    for q in P:
        if q["gk"]:
            q["x"] = np.minimum(q["x"], L - 0.6)
            q["y"] = np.clip(q["y"], -33.0, 33.0)
    n = (m["meta"]["n"] - 1) * k + 1
    for q in P:
        q["deep4"] = np.zeros(n, bool)
    cand = [q for q in P if q["side"] == "d" and not q["gk"]]
    for i in range(n):
        ok = [q for q in cand if np.isfinite(q["depth"][i])]
        if len(ok) >= 4:
            for q in sorted(ok, key=lambda q: q["depth"][i])[:4]:
                q["deep4"][i] = True
    bx = L - _interp(m["ball"]["x"], k)
    by_ = -_interp(m["ball"]["y"], k)
    step = np.hypot(np.diff(bx, prepend=bx[0]), np.diff(by_, prepend=by_[0]))
    bpath = np.cumsum(np.nan_to_num(step))                                      # path travelled by the ball (to make it roll)
    xs = np.concatenate([q["x"][np.isfinite(q["x"])] for q in P if not q["gk"]] + [bx[np.isfinite(bx)]])
    xlo = float(max(0.0, np.floor(xs.min()) - 8.0)) if len(xs) else 22.0          # framing: keep 8 m behind the player or ball closest to the camera
    return dict(players=P, bx=bx, by=-_interp(m["ball"]["y"], k), line=L - _interp(m["line"], k), sd=_interp(m["sd"], k), n=n, fps=m["meta"]["fps"] * k, L=L, xlo=xlo, bpath=bpath)


LOOKS = {
    "brand": dict(rust="#cc4a12", grass=("#efe8d8", "#e9e0cc"), surround="#e4dccd", line="#c9c0b1", goal="#57534e", net="#8a8580", att="#8a8580", dfd="#0d8f84", ring="#0d8f84", ball="#fdfcf8", shadow=0.20, bg=C["bg"], tx1=C["ink"], tx2=C["rust"], gk="#0a5c55"),
    "realistic": dict(rust="#f2682a", grass=("#5c8a53", "#548049"), surround="#476d40", line="#f3f0e6", goal="#f3f0e6", net="#e6e2d6", att="#e6e2d8", dfd="#2f6fdc", ring="#9fd0ff", ball="#ffffff", shadow=0.30, bg="#17211e", tx1="#f3f0e6", tx2="#f2682a", gk="#f2c230"),
}
_LIGHT = np.array([-0.45, -0.35, 0.82])
_LIGHT = _LIGHT / np.linalg.norm(_LIGHT)
SCALE = 1.25                                               # template enlarged by 25% to stay readable at this distance
# Camera angles: "top" (overview, as before), "broadcast" (low and wide, close to a broadcast camera), "corner" (oblique, from one side).
VIEWS = {
    "top": dict(elev=28.0, azim=(165.0, 195.0), focal=0.45, zmul=1.0),
    "broadcast": dict(elev=13.0, azim=(172.0, 188.0), focal=0.60, zmul=1.5),
    "corner": dict(elev=17.0, azim=(130.0, 148.0), focal=0.50, zmul=0.9),
}
HEIGHT = dict(legs=0.88 * SCALE, torso=1.52 * SCALE, head=1.69 * SCALE)   # single template: the tracking only gives (x, y)


def _shade(rgb, normal, alpha=1.0, amb=0.60, gain=0.55):
    n = np.asarray(normal, float)
    n = n / (np.linalg.norm(n) or 1.0)
    f = amb + gain * max(0.0, float(n @ _LIGHT))
    return tuple(min(1.0, c * f) for c in rgb) + (alpha,)


def _mix(rgb, other, t):
    return tuple(a * (1 - t) + b * t for a, b in zip(rgb, other))


def _frustum(x, y, z0, z1, r0, r1, rgb, alpha, n=8):
    t = np.linspace(0, 2 * np.pi, n + 1)
    polys, cols = [], []
    for k in range(n):
        a0, a1 = t[k], t[k + 1]
        polys.append([[x + r0 * np.cos(a0), y + r0 * np.sin(a0), z0], [x + r0 * np.cos(a1), y + r0 * np.sin(a1), z0],
                      [x + r1 * np.cos(a1), y + r1 * np.sin(a1), z1], [x + r1 * np.cos(a0), y + r1 * np.sin(a0), z1]])
        am = (a0 + a1) / 2
        cols.append(_shade(rgb, [np.cos(am), np.sin(am), 0.15], alpha))
    polys.append([[x + r1 * np.cos(a), y + r1 * np.sin(a), z1] for a in t[:-1]])
    cols.append(_shade(rgb, [0, 0, 1.0], alpha))
    return polys, cols


def _sphere(x, y, z, r, rgb, alpha, nlat=4, nlon=8):
    lat, lon = np.linspace(-np.pi / 2, np.pi / 2, nlat + 1), np.linspace(0, 2 * np.pi, nlon + 1)
    polys, cols = [], []
    for i in range(nlat):
        for j in range(nlon):
            P = np.array([[x + r * np.cos(a) * np.cos(b), y + r * np.cos(a) * np.sin(b), z + r * np.sin(a)]
                          for a, b in ((lat[i], lon[j]), (lat[i], lon[j + 1]), (lat[i + 1], lon[j + 1]), (lat[i + 1], lon[j]))])
            polys.append(P.tolist())
            cols.append(_shade(rgb, P.mean(axis=0) - np.array([x, y, z]), alpha))
    return polys, cols


def _body(x, y, rgb, alpha):
    """Player = legs + torso (truncated cones) + head: a single object to keep the drawing order."""
    legs, cl = _frustum(x, y, 0.0, HEIGHT["legs"], 0.17 * SCALE, 0.21 * SCALE, _mix(rgb, (0, 0, 0), 0.25), alpha)
    torso, ct = _frustum(x, y, HEIGHT["legs"], HEIGHT["torso"], 0.27 * SCALE, 0.24 * SCALE, rgb, alpha)
    head, ch = _sphere(x, y, HEIGHT["head"], 0.14 * SCALE, _mix(rgb, (1, 1, 1), 0.45), alpha)
    return legs + torso + head, cl + ct + ch


BALL_R = 0.11 * 2.5                                           # regulation radius (0.11 m) x 2.5 to stay readable
_PHI = (1 + 5 ** 0.5) / 2
_ICO = np.array([(0, s1, s2 * _PHI) for s1 in (-1, 1) for s2 in (-1, 1)] + [(s1, s2 * _PHI, 0) for s1 in (-1, 1) for s2 in (-1, 1)]
                + [(s2 * _PHI, 0, s1) for s1 in (-1, 1) for s2 in (-1, 1)], float)
_ICO /= np.linalg.norm(_ICO, axis=1)[:, None]                  # 12 directions: the 12 black pentagons of a ball


def _rot(axis, ang):
    a = np.asarray(axis, float)
    n = np.linalg.norm(a)
    if n < 1e-9:
        return np.eye(3)
    a = a / n
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * (K @ K)


def _ball(cx, cy, r, R, white, dark, nlat=8, nlon=14):
    """Ball: lit sphere, dark pentagons; R = rotation (the ball rolls: the pattern turns with the distance travelled)."""
    lat, lon = np.linspace(-np.pi / 2, np.pi / 2, nlat + 1), np.linspace(0, 2 * np.pi, nlon + 1)
    polys, cols = [], []
    for i in range(nlat):
        for j in range(nlon):
            P = np.array([[cx + r * np.cos(a) * np.cos(b), cy + r * np.cos(a) * np.sin(b), r + r * np.sin(a)]
                          for a, b in ((lat[i], lon[j]), (lat[i], lon[j + 1]), (lat[i + 1], lon[j + 1]), (lat[i + 1], lon[j]))])
            nrm = P.mean(axis=0) - np.array([cx, cy, r])
            nrm = nrm / np.linalg.norm(nrm)
            patch = float((_ICO @ (R.T @ nrm)).max()) > 0.90
            polys.append(P.tolist())
            cols.append(_shade(to_rgb(dark if patch else white), nrm, 1.0, amb=0.72, gain=0.40))
    return polys, cols


def _ellipse(cx, cy, rx, ry, z=0.012, n=24):
    t = np.linspace(0, 2 * np.pi, n)
    return np.column_stack([cx + rx * np.cos(t), cy + ry * np.sin(t), np.full(n, z)])


def _pitch(ax, xmin, xmax, L=105.0, W=68.0, look="brand"):
    cfg_ = LOOKS[look]
    hw = W / 2
    ax.add_collection3d(Poly3DCollection([[[xmin, -hw - 3, -0.02], [xmax, -hw - 3, -0.02], [xmax, hw + 3, -0.02], [xmin, hw + 3, -0.02]]], facecolor=cfg_["surround"], edgecolor="none", zorder=0))
    nstr, step = 18, L / 18                                  # mowing stripes
    stripes, cols = [], []
    for k in range(nstr):
        a, b = L - (k + 1) * step, L - k * step
        if b <= xmin:
            continue
        a = max(a, xmin)
        stripes.append([[a, -hw, 0], [b, -hw, 0], [b, hw, 0], [a, hw, 0]])
        cols.append(cfg_["grass"][k % 2])
    ax.add_collection3d(Poly3DCollection(stripes, facecolors=cols, edgecolors=cols, linewidths=0.3, zorder=0.5))
    kw = dict(color=cfg_["line"], lw=1.5, zorder=1)
    ax.plot([xmin, L], [-hw, -hw], [0, 0], **kw)
    ax.plot([xmin, L], [hw, hw], [0, 0], **kw)
    ax.plot([L, L], [-hw, hw], [0, 0], **kw)
    ax.plot([L / 2, L / 2], [-hw, hw], [0, 0], **kw)
    t = np.linspace(0, 2 * np.pi, 80)
    ax.plot(L / 2 + 9.15 * np.cos(t), 9.15 * np.sin(t), np.zeros(80), **kw)
    for d, w in ((16.5, 20.16), (5.5, 9.16)):
        ax.plot([L - d, L - d, L], [-w, w, w], [0, 0, 0], **kw)
        ax.plot([L, L - d], [-w, -w], [0, 0], **kw)
    ax.plot([L - 11], [0], [0], marker="o", ms=3, color=cfg_["line"], zorder=1)          # penalty spot
    a = np.arccos(5.5 / 9.15)
    ta = np.linspace(np.pi - a, np.pi + a, 30)                                              # arc of the box
    ax.plot(L - 11 + 9.15 * np.cos(ta), 9.15 * np.sin(ta), np.zeros(30), **kw)
    # regulation goal: 7.32 m x 2.44 m, 2 m deep net
    g, h, dp = 3.66, 2.44, 2.0
    posts = [[(L, -g, 0), (L, -g, h)], [(L, g, 0), (L, g, h)], [(L, -g, h), (L, g, h)]]
    ax.add_collection3d(Line3DCollection(posts, colors=cfg_["goal"], linewidths=2.6, zorder=1.6))
    net = []
    for yy in np.linspace(-g, g, 15):
        net.append([(L + dp, yy, 0), (L + dp, yy, h)])
    for zz in np.linspace(0, h, 7):
        net.append([(L + dp, -g, zz), (L + dp, g, zz)])
    for sgn in (-1, 1):
        for zz in np.linspace(0, h, 5):
            net.append([(L, sgn * g, zz), (L + dp, sgn * g, zz)])
    for yy in np.linspace(-g, g, 9):
        net.append([(L, yy, h), (L + dp, yy, h)])
    net += [[(L, -g, h), (L + dp, -g, h)], [(L, g, h), (L + dp, g, h)]]
    ax.add_collection3d(Line3DCollection(net, colors=cfg_["net"], linewidths=0.5, alpha=0.55, zorder=1.4))


def draw(ax, fig, S, i, T, readout, xlim=(None, None), zoom=1.3, look="brand", view="top", gk_disc=False):
    cfg_ = LOOKS[look]
    V = VIEWS[view]
    elev, azim = V["elev"], V["azim"]
    zoom = zoom * V["zmul"]
    xlim = (xlim[0] if xlim[0] is not None else S["xlo"], xlim[1] if xlim[1] is not None else S["L"] + 3.5)
    ax.cla()
    ax.computed_zorder = False                      # the drawing order is explicit (ground, lines, discs, wall, players, ball)
    ax.set_axis_off()
    ax.patch.set_alpha(0)
    ax.set_xlim(*xlim)
    ax.set_ylim(-38, 38)
    ax.set_zlim(0, 12)
    ax.set_box_aspect((xlim[1] - xlim[0], 76, 14), zoom=zoom)
    ax.view_init(elev=elev, azim=azim[0] + (azim[1] - azim[0]) * i / max(1, S["n"] - 1))
    _pitch(ax, xlim[0], xlim[1], L=S["L"], look=look)
    # uncertainty of the line, then the wall of the line
    L, sd = S["line"][i], S["sd"][i]
    if np.isfinite(L):
        s = sd if np.isfinite(sd) else 0.0
        ax.add_collection3d(Poly3DCollection([[[L - s, -34, 0.03], [L + s, -34, 0.03], [L + s, 34, 0.03], [L - s, 34, 0.03]]], facecolor=cfg_["rust"], edgecolor="none", alpha=0.34, zorder=2))
        ax.add_collection3d(Poly3DCollection([[[L, -34, 0], [L, 34, 0], [L, 34, 3.2], [L, -34, 3.2]]], facecolor=C["ink"], edgecolor=C["ink"], alpha=0.10, linewidth=1.0, zorder=4))
    # players (from the back to the front)
    for p in sorted(S["players"], key=lambda q: -q["x"][i] if np.isfinite(q["x"][i]) else 0):
        x, y = p["x"][i], p["y"][i]
        if not (np.isfinite(x) and np.isfinite(y)) or x < xlim[0]:
            continue
        rgb = to_rgb(cfg_["gk"] if p["gk"] else (cfg_["att"] if p["side"] == "a" else cfg_["dfd"]))
        seen = bool(p["det"][i])
        deep = bool(p["deep4"][i])
        if (deep or (p["gk"] and gk_disc)) and not seen and np.isfinite(p["r"][i]):          # the goalkeeper is not part of the line: no disc by default
            rr, ru = to_rgb(cfg_["rust"]), max(p["r"][i], 0.4)
            if deep:
                ax.add_collection3d(Poly3DCollection([_disc(x, y, ru)], facecolor=cfg_["rust"], edgecolor=cfg_["rust"], alpha=0.30, linewidth=1.4, linestyle="--", zorder=3))
            else:                                                         # goalkeeper: outline only, so that the large disc does not dominate the scene
                ax.add_collection3d(Poly3DCollection([_disc(x, y, ru)], facecolors=[rr + (0.05,)], edgecolors=[rr + (0.75,)], linewidth=1.4, linestyle="--", zorder=3))
        if deep and seen:
            ring = _disc(x, y, 1.5, z=0.04)
            ax.plot(ring[:, 0], ring[:, 1], ring[:, 2], color=cfg_["ring"], lw=2.4, alpha=0.95, zorder=3)
        al = 1.0 if seen else 0.42                                   # not detected: translucent (estimated position)
        ax.add_collection3d(Poly3DCollection([_ellipse(x + 0.45, y + 0.30, 0.62, 0.36)], facecolor="black", edgecolor="none", alpha=cfg_["shadow"] * (1.0 if seen else 0.5), zorder=3.5))
        polys, cols = _body(x, y, rgb, al)
        ax.add_collection3d(Poly3DCollection(polys, facecolors=cols, edgecolors=cols, linewidths=0.25, zorder=5))
    if np.isfinite(S["bx"][i]) and S["bx"][i] >= xlim[0]:
        j0 = max(0, i - 8)
        ax.plot(np.maximum(S["bx"][j0:i + 1], xlim[0]), S["by"][j0:i + 1], np.full(i + 1 - j0, 0.05), color=C["ink"], lw=1.2, alpha=0.40, zorder=6)
        ax.add_collection3d(Poly3DCollection([_ellipse(S["bx"][i] + 0.10, S["by"][i] + 0.07, BALL_R * 1.15, BALL_R * 0.8)], facecolor="black", edgecolor="none", alpha=cfg_["shadow"] * 1.3, zorder=6.2))
        ax.add_collection3d(Poly3DCollection([_ellipse(S["bx"][i], S["by"][i], BALL_R * 0.95, BALL_R * 0.85, z=0.02)], facecolor="black", edgecolor="none", alpha=min(0.75, cfg_["shadow"] * 2.6), zorder=6.4))
        jb = max(0, i - 3)
        dx, dy = S["bx"][i] - S["bx"][jb], S["by"][i] - S["by"][jb]
        R = _rot((-dy, dx, 0.0), S["bpath"][i] / BALL_R) if np.hypot(dx, dy) > 1e-6 else np.eye(3)
        polys, cols = _ball(S["bx"][i], S["by"][i], BALL_R, R, cfg_["ball"], "#1c1917")
        ax.add_collection3d(Poly3DCollection(polys, facecolors=cols, edgecolors=cols, linewidths=0.2, zorder=7))
    obs4 = _observed_of_deepest(S, i)
    readout[0].set_text(T["obs"].format(k=obs4) if obs4 is not None else "")
    readout[1].set_text(T["unc"].format(s=f"{sd:.1f}") if np.isfinite(sd) else "")


def _observed_of_deepest(S, i):
    d = [bool(p["det"][i]) for p in S["players"] if p["deep4"][i]]
    return sum(d) if len(d) == 4 else None


def render(m, out_base, lang="en", style="linkedin", k=3, fact_all10=None, gif=True, mp4=True, size=1200, still_at=0.5, look="brand", fmt="square", view="top", gk_disc=False):
    """Writes out_base.png (still image), .gif and .mp4 (if ffmpeg is available). Returns the list of files."""
    S = prepare(m, k)
    T = TXT[lang]
    linkedin = style == "linkedin"
    F, warn = _fonts() if linkedin else ({}, None)
    if warn:
        print("ATTENTION :", warn)
    dpi = 120
    video = (fmt == "video") and not linkedin                  # 16:9 (1920 x 1080) for the competition video
    fig = plt.figure(figsize=((size * 1.6 if video else size) / dpi, (size * 0.9 if video else size) / dpi), dpi=dpi)
    cfg = LOOKS[look]
    bgc = C["bg"] if linkedin else cfg["bg"]
    tx1 = C["ink"] if linkedin else cfg["tx1"]
    tx2 = C["rust"] if linkedin else cfg["tx2"]
    fig.patch.set_facecolor(bgc)
    # matplotlib imposes a SQUARE 3D frame and cuts what overflows: so the frame is given a square as wide as the image
    # (it overflows the figure in height), otherwise the pitch is truncated on the left and right.
    side = 1.6 / 0.9 if video else 1.0                         # side of the square, in figure heights
    cy = 0.48 if linkedin else (0.60 if video else 0.56)        # vertical centre of the pitch in the image
    ax = fig.add_axes([0.0, cy - side / 2, 1.0, side], projection="3d")
    zoom = 1.15 if linkedin else (1.0 if video else 1.25)
    ax.set_proj_type("persp", focal_length=VIEWS[view]["focal"])
    fp = lambda key, **kw: dict(fontproperties=F[key], **kw) if F else dict(**kw)
    if linkedin:
        fig.text(0.07, 0.93, T["title"], va="top", color=C["ink"], linespacing=1.1, **(dict(fontproperties=F["title"], fontsize=31) if F else dict(fontsize=28, family="serif")))
        fact = T["fact"].format(a=f"{100 * fact_all10:.0f}") if fact_all10 is not None else ""
        sub = T["sub"].format(fact=fact)
        import textwrap
        fig.text(0.07, 0.795, "\n".join(textwrap.wrap(sub, 84)), va="top", color=C["ink2"], linespacing=1.4, **(dict(fontproperties=F["body"], fontsize=15) if F else dict(fontsize=14)))
        fig.text(0.07, 0.035, T["src"], color=C["ink2"], linespacing=1.4, **(dict(fontproperties=F["body"], fontsize=11) if F else dict(fontsize=10)))
        fig.patches.append(FancyBboxPatch((0.855, 0.035), 0.06, 0.05, boxstyle="round,pad=0,rounding_size=0.008", transform=fig.transFigure, fc="none", ec=C["teal"], lw=2.2, figure=fig))
        fig.text(0.885, 0.059, "JL", ha="center", va="center", color=C["teal"], **(dict(fontproperties=F["bold"], fontsize=18) if F else dict(fontsize=16, weight="bold")))
        fig.text(0.845, 0.068, "Julie Landrevie", ha="right", va="center", color=C["ink"], **(dict(fontproperties=F["bold"], fontsize=13) if F else dict(fontsize=12, weight="bold")))
        fig.text(0.845, 0.045, "Data & performance football", ha="right", va="center", color=C["ink2"], **(dict(fontproperties=F["body"], fontsize=11) if F else dict(fontsize=10)))
    ry = 0.135 if linkedin else 0.93
    r1 = fig.text(0.07, ry, "", color=tx1, **(dict(fontproperties=F["black"], fontsize=15) if F else dict(fontsize=14, weight="bold")))
    r2 = fig.text(0.07, ry - 0.032 if linkedin else ry - 0.04, "", color=tx2, **(dict(fontproperties=F["bold"], fontsize=15) if F else dict(fontsize=14, weight="bold")))
    out = []
    ist = int(round((S["n"] - 1) * still_at))
    draw(ax, fig, S, ist, T, (r1, r2), zoom=zoom, look=look, view=view, gk_disc=gk_disc)
    fig.savefig(f"{out_base}.png", facecolor=bgc)
    out.append(f"{out_base}.png")
    can_mp4 = mp4 and animation.writers.is_available("ffmpeg")
    if mp4 and not can_mp4:
        print("ffmpeg missing: MP4 not produced (GIF only). Install ffmpeg for the MP4.")
    if can_mp4 or gif:
        anim = animation.FuncAnimation(fig, lambda i: draw(ax, fig, S, i, T, (r1, r2), zoom=zoom, look=look, view=view, gk_disc=gk_disc), frames=S["n"], interval=1000 / S["fps"])
        if can_mp4:
            anim.save(f"{out_base}.mp4", writer=animation.FFMpegWriter(fps=S["fps"], codec="libx264", extra_args=["-pix_fmt", "yuv420p"]), dpi=dpi, savefig_kwargs=dict(facecolor=bgc))
            out.append(f"{out_base}.mp4")
        if gif:
            anim.save(f"{out_base}.gif", writer=animation.PillowWriter(fps=S["fps"]), dpi=60, savefig_kwargs=dict(facecolor=bgc))
            out.append(f"{out_base}.gif")
    plt.close(fig)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="out/moment3d", help="prefix of the files produced")
    ap.add_argument("--lang", choices=["en"], default="en")
    ap.add_argument("--style", choices=["linkedin", "plain"], default="linkedin")
    ap.add_argument("--look", choices=["brand", "realistic"], default="brand", help="scene look: cream pitch (brand) or green (realistic)")
    ap.add_argument("--view", choices=sorted(VIEWS), default="top", help="camera angle: top (overview), broadcast (low, close to a broadcast camera), corner (oblique)")
    ap.add_argument("--gk-disc", action="store_true", help="draw the uncertainty disc of the undetected goalkeeper (hidden by default: the goalkeeper is not part of the line)")
    ap.add_argument("--format", choices=["square", "video"], default="square", help="video = 1920 x 1080 (style plain seulement)")
    ap.add_argument("--moment-json", help="moment already extracted (out/moment.json); otherwise it is chosen from the data")
    ap.add_argument("--match", type=int)
    ap.add_argument("--team", type=int)
    ap.add_argument("--frame", type=int)
    ap.add_argument("--data-dir", default="./data")
    ap.add_argument("--cache-dir", default="./cache")
    ap.add_argument("--fact-all10", type=float, help="share of moments with the 10 players observed (0 to 1), written in the subtitle")
    ap.add_argument("--no-gif", action="store_true")
    ap.add_argument("--no-mp4", action="store_true")
    a = ap.parse_args(argv)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    if a.moment_json:
        m = json.loads(Path(a.moment_json).read_text(encoding="utf-8"))
    else:
        from . import config as cfg, data as dat, frames as fr, moment
        dat.set_dir(a.data_dir)
        if a.match and a.team and a.frame:
            sel = (a.match, a.team, a.frame)
        else:
            df = fr.build(cfg.ALL_MATCHES if not os.environ.get("HIGHLINE_FAST") else cfg.FAST_MATCHES, cache=Path(a.cache_dir) / f"frames_{dat.goal_reference()}.csv")
            sel = moment.select(df)
            if sel is None:
                raise SystemExit("no moment meets the criteria; specify --match --team --frame")
        m = moment.extract(*sel)
    for f in render(m, a.out, a.lang, a.style, fact_all10=a.fact_all10, gif=not a.no_gif, mp4=not a.no_mp4, look=a.look, fmt=a.format, view=a.view, gk_disc=a.gk_disc):
        print("ecrit :", f)


if __name__ == "__main__":
    main()
