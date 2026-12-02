"""English texts of the figure and the table. The HTML tool has its own dictionary (tool.py)."""

DIMN = {
    "en": {"carrier": "carrier", "zone": "zone", "score": "score", "minute": "minute",
           "free": "free", "pressed": "pressed", "midfield": "midfield", "opponent": "opponent half",
           "trailing": "trailing", "level": "level", "leading": "leading", "all": "all", "overall": "overall", "0-30": "0-30", "30-60": "30-60", "60+": "60+", "recovery zone": "recovery zone", "team score": "team score", "moment": "time", "line height": "line height", "deep": "deep", "middle": "middle", "high": "high", "low line": "low line", "high line": "high line"},
}

FIG = {
    "en": dict(w1="conceded shot = 1 created shot", w2="conceded shot = 2 created shots",
               x0="net effect of a line 1 SD higher (probability points) [95% CI]\n> 0: going up pays; < 0: going up costs",
               t0="Higher line: gain minus cost, by situation",
               x1="D = ln OR(counter-press) - ln OR(recovery run), box entry [95% CI]\n< 0: counter-press better; > 0: recovery better; grey: unclear",
               t1="Counter-press or recover? (per SD)"),
}

TAB = {
    "en": dict(head=["Result", "Value [95% CI]", "Status"],
               rel="Position reliability", rel_v="all 10 players observed in {a:.0f}% of moments; 4 deepest observed in {b:.0f}%; median line uncertainty {m:.1f} m",
               free="High line, free carrier (net, points per SD)", pressed="High line, pressed carrier", adv="High line, ball in opponent half",
               inter="Score and minute, same situation", inter_v="interactions: {s} (score), {m} (minute)",
               lev="Counter-press vs recovery run, one player swapped (box-entry OR)", lev_s="inconclusive (two different functions)",
               phys="Physical cost: sprint during recovery after a loss (% points per SD of line)",
               model="Out-of-sample predictive model", model_v="verdict {v}",
               chk="Checks (alignment, placebo, provider context)", chk_v="alignment: {a:.0f}% of gaps < 0.5 m; placebo: at most {p:.0f}% of intervals excluding 0 (5% expected); provider possession value: {c}", verif="to verify",
               pose="Body Pose (2 matches)", pose_v="{n} opponent shots; minimum detectable effect {m} points", pose_no="not evaluated in this run",
               established="established", sugg="tendency", nc="inconclusive", expl="exploratory", meas="established (measured)",
               fast="> Fast mode (4 matches): smoke test only, results not representative."),
}


def label(key, dim_order, lang):
    n = DIMN[lang]
    parts = [f"{n[k]} : {n[v]}" for k, v in zip(dim_order, key) if v != "all"]
    return " / ".join(parts) if parts else n["overall"]
