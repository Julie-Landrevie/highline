"""Ecrit une copie de l'outil HTML sans les positions de joueurs (version a publier).

L'outil embarque, pour illustration, une fenetre de 6 s de positions derivees du tracking (20 joueurs + balle).
Pour ne pas redistribuer de donnees du fournisseur dans le depot, la version publiee dans docs/ n'en contient pas :
l'outil affiche alors "Aucun moment illustratif dans cette execution". Le moment reste genere a l'execution
(python reproduce.py ... puis out/outil_decision.html).

Usage : python scripts/strip_moment.py out/outil_decision.html docs/outil_decision.html
"""
import json
import sys
from pathlib import Path

PREFIX = "const DATA = "


def strip(src: Path, dst: Path) -> int:
    lines = src.read_text(encoding="utf-8").split("\n")
    hits = [i for i, l in enumerate(lines) if l.startswith(PREFIX)]
    if len(hits) != 1:
        raise SystemExit(f"attendu : une ligne '{PREFIX}...', trouve {len(hits)}")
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
    print(f"ecrit {sys.argv[2]} (positions retirees, {saved} caracteres en moins)")
