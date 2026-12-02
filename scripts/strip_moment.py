"""Writes a copy of the HTML tool without the player positions (the version to publish).

The tool embeds, for illustration, a 6 s window of positions derived from the tracking (20 players + ball).
So as not to redistribute provider data in the repository, the version published in docs/ does not contain it:
the tool then shows "No illustrative moment in this run". The moment is still generated at run time
(python reproduce.py ... then out/outil_decision.html).

Usage: python scripts/strip_moment.py out/outil_decision.html docs/outil_decision.html
"""
import json
import sys
from pathlib import Path

PREFIX = "const DATA = "


def strip(src: Path, dst: Path) -> int:
    lines = src.read_text(encoding="utf-8").split("\n")
    hits = [i for i, l in enumerate(lines) if l.startswith(PREFIX)]
    if len(hits) != 1:
        raise SystemExit(f"expected: one line '{PREFIX}...', found {len(hits)}")
    i = hits[0]
    data = json.loads(lines[i][len(PREFIX):].rstrip().rstrip(";"))
    before = len(lines[i])
    data["moment"] = None
    lines[i] = PREFIX + json.dumps(data, ensure_ascii=False, separators=(",", ":")) + ";"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text("\n".join(lines), encoding="utf-8")
    return before - len(lines[i])


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    saved = strip(Path(sys.argv[1]), Path(sys.argv[2]))
    print(f"written {sys.argv[2]} (positions removed, {saved} characters fewer)")
