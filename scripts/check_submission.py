"""Controle avant soumission (stdlib seulement). Usage : python scripts/check_submission.py
Verifie : mots et figures des README, LICENSE.md, python requis, fichiers de donnees suivis,
espaces reserves, liens video, trace du nom de l'assistant, historique git."""
import re, subprocess, sys
from pathlib import Path

LIM_MOTS, LIM_FIG = 1000, 2
READMES = ["README.md", "README_fr.md"]
REFS = re.compile(r"^#{1,6}\s*(references|références|sources|bibliograph)", re.I)
PLACEH = re.compile(r"\b(TBD|TODO|FIXME|XXX|à compléter|a completer|placeholder|lorem)\b", re.I)
ok_all = True

def sh(*a):
    return subprocess.run(a, capture_output=True, text=True).stdout

def rapport(ok, msg):
    global ok_all
    ok_all &= ok
    print(("OK   " if ok else "ALERTE ") + msg)

def stats(txt):
    mots, in_refs = 0, False
    for ligne in txt.splitlines():
        if REFS.match(ligne.strip()):
            in_refs = True
            continue
        if in_refs and re.match(r"^#{1,6}\s", ligne):
            in_refs = False
        if not in_refs:
            mots += len(ligne.split())
    imgs = len(re.findall(r"!\[[^\]]*\]\(|<img\b", txt))
    tabs, prev = 0, False
    for ligne in txt.splitlines():
        t = bool(re.match(r"^\s*\|.*\|\s*$", ligne))
        if t and not prev:
            tabs += 1
        prev = t
    return mots, imgs, tabs

for nom in READMES:
    p = Path(nom)
    if not p.exists():
        rapport(nom == "README_fr.md", f"{nom} absent")
        continue
    txt = p.read_text(encoding="utf-8")
    mots, imgs, tabs = stats(txt)
    rapport(mots <= LIM_MOTS - 30, f"{nom} : {mots} mots (limite {LIM_MOTS}, marge visee 30 ; titres, legendes et code inclus, references exclues)")
    rapport(imgs + tabs <= LIM_FIG, f"{nom} : {imgs} image(s)/GIF + {tabs} tableau(x) = {imgs + tabs} (limite {LIM_FIG})")
    vid = re.findall(r"https?://\S*(?:youtu\.?be|vimeo|\.mp4)\S*", txt, re.I)
    rapport(not vid, f"{nom} : aucun lien video ({vid[:2]})")
    liens = sorted(set(re.findall(r"https?://[^\s)>\]]+", txt)))
    print(f"     liens externes dans {nom} : {len(liens)} {liens[:6]}")

lic = Path("LICENSE.md")
rapport(lic.exists() and "MIT" in lic.read_text(errors="ignore")[:300], "LICENSE.md present et MIT")
py = Path("pyproject.toml")
if py.exists():
    m = re.search(r"requires-python\s*=\s*\"([^\"]+)\"", py.read_text())
    rapport(bool(m) and "3.11" in m.group(1), f"requires-python = {m.group(1) if m else 'absent'} (attendu >=3.11)")

suivis = sh("git", "ls-files").splitlines()
gros = [f for f in suivis if Path(f).is_file() and Path(f).stat().st_size > 1_000_000]
rapport(not gros, f"fichiers suivis de plus de 1 Mo : {gros}")
donnees = [f for f in suivis if re.search(r"\.(jsonl|parquet|npy|npz|pkl|h5|zip)$", f)]
rapport(not donnees, f"fichiers de donnees suivis : {donnees}")

trouves = []
for f in suivis:
    if f.endswith((".png", ".gif", ".mp4", ".ttf", ".woff2", ".jpg")) or f == "scripts/check_submission.py":
        continue
    try:
        for i, l in enumerate(Path(f).read_text(encoding="utf-8").splitlines(), 1):
            if PLACEH.search(l):
                trouves.append(f"{f}:{i}")
    except Exception:
        pass
rapport(not trouves, f"espaces reserves : {trouves[:10]}")

nom_ia = []
for f in suivis:
    if f.endswith((".png", ".gif", ".mp4", ".ttf", ".woff2", ".jpg", ".ipynb")):
        continue
    try:
        if re.search(r"cla" r"ude|anthro" r"pic", Path(f).read_text(encoding="utf-8"), re.I):
            nom_ia.append(f)
    except Exception:
        pass
rapport(not nom_ia, f"nom de l'assistant dans des fichiers suivis : {nom_ia}")
log = sh("git", "log", "--format=%an %ae %s%n%b")
rapport(not re.search(r"cla" r"ude|anthro" r"pic|co-authored-by", log, re.I), "historique git sans trace de l'assistant")
rapport(not sh("git", "status", "--porcelain").strip(), "arbre git propre (tout est commite)")
print("\nRESULTAT :", "tout est bon" if ok_all else "des alertes a traiter")
sys.exit(0 if ok_all else 1)
