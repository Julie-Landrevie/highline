"""The published protocol (docs/PROTOCOL.json) must stay identical to the code constants."""
import json, pathlib
from highline import config, checks, sensitivity, validation

_P = json.loads((pathlib.Path(__file__).parent.parent / "docs" / "PROTOCOL.json").read_text(encoding="utf-8"))
P = _P["constants"]


def test_protocol_constants_equal_code():
    assert P["step_frames"] == config.STEP
    assert P["horizon_frames"] == config.HORIZON
    assert P["hsr_ms"] == config.HSR_MS
    assert P["min_cell"] == config.MIN_CELL
    assert P["min_events"] == config.MIN_EVENTS
    assert P["r90_factor"] == config.R90
    assert P["gap_s"] == list(config.SIG_T)
    assert P["sigma_m"] == list(config.SIG_V)
    assert P["goal_reference"] == config.GOAL_REFERENCE
    assert P["fp_max"] == checks.FP_MAX


def test_validation_rule_equals_code():
    V = _P["validation"]
    assert (V["nb"], V["nperm"], V["seed"]) == (validation.NB_DEFAULT, validation.NPERM_DEFAULT, validation.SEED)


def test_sensitivity_rule_equals_code():
    S = _P["sensitivity"]
    assert (S["nb"], S["seed"]) == (sensitivity.NB_DEFAULT, sensitivity.SEED)
    assert S["variants"]["block_age_s"] == list(sensitivity.AGES) and S["variants"]["ball_distance_m"] == list(sensitivity.BALLS)
