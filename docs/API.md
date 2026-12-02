# Public API

Read a line height with its uncertainty, then the situation's net balance, without the raw data: you only need `out/decision_cells.json`, written by `python reproduce.py`.

```python
from highline.api import load_table, line_decision

table = load_table("out/decision_cells.json")
r = line_decision(
    table,
    dist_to_goal=[18, 20, 22, 25, 30, 34, 38, 41, 45, 50],   # 10 outfield players, metres from their own goal line
    gap_s=[0, 0, 12, 0, 0, 0, 0, 0, 0, 0],                    # seconds since last observed (0 = observed); optional
    habitual_line_m=19.0,                                     # usual line height for this ball position (api.fit_habit)
    ball_x=55.0,                                              # metres from the defending team's goal line (>= 35)
    carrier="free",                                           # "free" or "pressed"
    w=1.0,                                                    # weight of a conceded shot, in created shots
)
print(r["message"])
```

Returned: `observation` (line, uncertainty, observed players, reliability level), `residual_m`, `decision` (gain, cost, net, 95 % interval, w*, tag), `p_sign` (share of plausible position draws that keep the sign of the gap to the usual height) and `warnings`.

**Conventions.** Metres; distance from the defending team's goal line; line height = mean of the 4 deepest outfield players. The numbers are an **association** observed in 20 A-League 2024/25 matches, not a causal recommendation.

Other functions: `observe_line` (line and uncertainty), `fit_habit` (usual line from a team's history), `decide` (one situation of the table).

3D render of a real moment: `python -m highline.render3d --out out/moment3d` (`--style plain`).

## Plug in your own data

1. **Line.** Pass `observe_line` or `line_decision` the 10 outfield players' distances (in m) to *their own* goal line, whatever the source (kloppy, databallpy, other). The line is the mean of the 4 deepest; `gap_s` gives how long ago each position was last observed (0 = observed).
2. **Usual line height.** `fit_habit` on a team's history, or your own value.
3. **Gap already known.** If you already have the gap to the usual height, `decide(table, ..., residual_m=...)` skips both steps.
4. **Pressure.** `carrier` only accepts `"free"` or `"pressed"`. The table was estimated with the provider's `overall_pressure_start` column: a different pressure definition changes what the cells mean, and the API does not re-estimate the table.
