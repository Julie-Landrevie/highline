"""Public API, moment extraction, 3D render, HTML view of a moment, pose (from synthetic scenes)."""
import json

import numpy as np
import pandas as pd
import pytest

from highline import api, moment, pose, render3d, tool
from highline import data as dat
from highline import decision as dec

from synth import make_match, make_events, patch


def fake_table(cost=1.0, gain=0.5, sd=8.0, n=900):
    rng = np.random.default_rng(0)
    return dict(sd_line=sd, min_cell=400, cells=[dict(key=["free", "midfield", "all", "all"], n=n, cost=cost, gain=gain,
                                                      draws=[[cost + rng.normal() * 0.2, gain + rng.normal() * 0.1] for _ in range(100)])])


def test_observe_line_uncertainty_and_reliability():
    d = [18, 20, 22, 25, 30, 34, 38, 41, 45, 50]
    o = api.observe_line(d)
    assert o["line_m"] == pytest.approx(21.25) and o["reliability"] == "high" and o["deepest4_observed"] == 4
    o2 = api.observe_line(d, gap_s=[10, 10, 10, 10, 0, 0, 0, 0, 0, 0])
    assert o2["sd_m"] > 1.5 and o2["reliability"] == "low" and o2["deepest4_observed"] == 0
    with pytest.raises(ValueError):
        api.observe_line(d[:5])


def test_decide_scale_and_sign():
    t = fake_table(cost=2.0, gain=0.5)                          # net per SD = -1.5 (going up costs)
    r = api.decide(t, "free", "midfield", residual_m=8.0)        # exactly one SD
    assert r["net"] == pytest.approx(-1.5) and r["tag"] == "higher_costs" and r["w_star"] == pytest.approx(0.25)
    r2 = api.decide(t, "free", "midfield", residual_m=-8.0)      # line lower than usual: the sign flips
    assert r2["net"] == pytest.approx(1.5) and r2["tag"] == "lower_pays"
    with pytest.raises(ValueError):
        api.decide(t, "pressed", "midfield")


def test_line_decision_message_and_warnings():
    t = fake_table(cost=1.0, gain=1.2)
    d = [18, 20, 22, 25, 30, 34, 38, 41, 45, 50]
    r = api.line_decision(t, d, habitual_line_m=19.0, ball_x=55.0, carrier="free", gap_s=[0, 0, 12, 12, 0, 0, 0, 0, 0, 0])
    assert "going up" in r["message"] or "cannot tell" in r["message"]
    assert any("uncertainty" in w or "sign" in w for w in r["warnings"]) or r["observation"]["reliability"] != "low"
    en = api.line_decision(t, d, 19.0, 55.0, "free", lang="en")
    assert "Line at" in en["message"]
    with pytest.raises(ValueError):
        api.line_decision(t, d, 19.0, ball_x=20.0)               # out of scope


def test_fit_habit():
    rng = np.random.default_rng(1)
    bx = rng.uniform(35, 90, 500)
    line = 0.5 * bx + 2 + rng.normal(0, 0.3, 500)
    f = api.fit_habit(line, bx)
    assert f(60.0) == pytest.approx(0.5 * 60 + 2, abs=0.3)


def test_table_export_and_loading(tmp_path):
    cells = [dict(key=("free", "midfield", "all", "all"), n=500, point=np.array([1.0, 0.4]), draws=np.random.default_rng(0).normal(size=(120, 2)), mask=None, halves=[None, None])]
    p = dec.export_cells(cells, 7.6, tmp_path / "t.json")
    t = api.load_table(p)
    assert t["sd_line"] == 7.6 and len(t["cells"][0]["draws"]) == 100 and t["goal_reference"] == "line"


def test_moment_extraction(monkeypatch):
    patch(monkeypatch, make_match(gap=(1, 90, 260)), make_events())
    m = moment.extract(1, 1, 150, back=30, fwd=30, step=2)
    assert m["meta"]["n"] == 31 and len(m["players"]) == 22
    assert all(abs(v - 13.0) < 1e-6 for v in m["line"] if v is not None)
    deepest = next(p for p in m["players"] if p["side"] == "d" and not p["gk"] and abs(p["x"][0] - 10.0) < 1e-6)
    assert sum(deepest["det"]) == 0 and min(deepest["r"]) > 5                      # not observed: disc of more than 5 m
    assert min(sd for sd in m["sd"]) > 1.0
    assert json.dumps(m)                                                           # serialisable


def test_render_3d_still(monkeypatch, tmp_path):
    patch(monkeypatch, make_match(gap=(1, 90, 260)), make_events())
    m = moment.extract(1, 1, 150)
    out = render3d.render(m, str(tmp_path / "m"), lang="en", style="plain", gif=False, mp4=False)
    assert out and (tmp_path / "m.png").stat().st_size > 5000


def test_html_tool_with_moment(monkeypatch, tmp_path):
    patch(monkeypatch, make_match(), make_events())
    m = moment.extract(1, 1, 150)
    cells = [dict(key=("all",) * 4, n=500, point=np.array([1.0, 0.4]), draws=np.random.default_rng(0).normal(size=(50, 2)))]
    p = tool.build(cells, [], None, None, dict(all10=0.14, all4=0.36, sd_med=0.9, sd_p90=2.4, n=100), None, tmp_path / "o.html", sd_line=7.6, moment=m)
    html = open(p, encoding="utf-8").read()
    assert 'id="mvbox"' in html and '"moment":{' in html and "drawMoment" in html


def test_pose_quality_threshold(monkeypatch):
    """Synthetic pose scene: the three closest defenders, only one under the 20 cm threshold, all under the 30 cm threshold."""
    mid = 1925299
    T = make_match()
    T["BX"][:] = -52.5 + 25.0                                   # ball 25 m from goal, level with the 25 m line
    T["X"][:, 5] = -52.5 + 25.0                                 # defender in column 5: on the ball
    T["X"][:, 4] = -52.5 + 25.0
    T["Y"][:, 4], T["Y"][:, 5], T["Y"][:, 6] = 1.0, 2.0, 3.0
    T["X"][:, 6] = -52.5 + 25.0
    monkeypatch.setattr(dat, "load_match", lambda m: T)
    dat.set_goal_reference("line")
    rows = []
    for col, err in ((4, 5.0), (5, 25.0), (6, 25.0)):
        for f in range(100, 400, 2):
            vx, vy = 0.0, -0.4                                  # yaw pi: shoulders oriented to face -x (towards their own goal)
            rows.append(dict(player_id=T["cols"][col], sh_x=vx, sh_y=vy, e_sh=err, T=f, pose_frame=f * 5 // 2))
    V = pd.DataFrame(rows)
    monkeypatch.setattr(pose, "read_pose", lambda m: V)
    d = pd.DataFrame([dict(match_id=mid, frame=200, sgn=-1.0, team=2, opp=1)])
    strict = pose.pose_features(d, max_err_cm=20.0)
    loose = pose.pose_features(d, max_err_cm=30.0)
    assert strict.a_n.iloc[0] == 1 and loose.a_n.iloc[0] == 3 and loose.a_tot.iloc[0] == 3
    assert loose.a_turned.iloc[0] == 1.0                        # the 3 defenders face their own goal
