"""The --check verification detects a difference and accepts an identical copy."""
from highline.pipeline import check_against


def _w(d, name, txt):
    d.mkdir(exist_ok=True)
    (d / name).write_text(txt, encoding="utf-8")


def test_check_accepts_same_numbers(tmp_path):
    _w(tmp_path / "a", "table_1_en.md", "| net | -0.90 [-1.81 ; -0.02] |")
    _w(tmp_path / "b", "table_1_en.md", "| net | -0.91 [-1.80 ; -0.02] |")
    ok, bad = check_against(tmp_path / "a", tmp_path / "b")
    assert ok and not bad


def test_check_detects_a_gap_and_a_missing_file(tmp_path):
    _w(tmp_path / "a", "table_1_en.md", "| net | -0.90 |")
    _w(tmp_path / "b", "table_1_en.md", "| net | +1.43 |")
    ok, bad = check_against(tmp_path / "a", tmp_path / "b")
    assert not ok and any("recomputed" in b for b in bad)
    ok, bad = check_against(tmp_path / "a", tmp_path / "b", names=("table_1_en.md", "other.md"))
    assert not ok and any("missing" in b for b in bad)
