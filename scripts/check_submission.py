"""Pre-submission check (stdlib only). Usage: python scripts/check_submission.py
Checks: README words and figures, LICENSE.md, required Python, tracked data files,
placeholders, video links, trace of the assistant's name, git history."""
import re, subprocess, sys
from pathlib import Path

LIM_WORDS, LIM_FIG = 1000, 2
READMES = ["README.md"]
REFS = re.compile(r"^#{1,6}\s*(references|sources|bibliograph)", re.I)
PLACEH = re.compile(r"\b(TBD|TODO|FIXME|XXX|to be completed|placeholder|lorem)\b", re.I)
ok_all = True

def sh(*a):
    return subprocess.run(a, capture_output=True, text=True).stdout

def report(ok, msg):
    global ok_all
    ok_all &= ok
    print(("OK    " if ok else "ALERT ") + msg)

def stats(txt):
    words, in_refs = 0, False
    for line in txt.splitlines():
        if REFS.match(line.strip()):
            in_refs = True
            continue
        if in_refs and re.match(r"^#{1,6}\s", line):
            in_refs = False
        if not in_refs:
            words += len(line.split())
    imgs = len(re.findall(r"!\[[^\]]*\]\(|<img\b", txt))
    tabs, prev = 0, False
    for line in txt.splitlines():
        t = bool(re.match(r"^\s*\|.*\|\s*$", line))
        if t and not prev:
            tabs += 1
        prev = t
    return words, imgs, tabs

for name in READMES:
    p = Path(name)
    if not p.exists():
        report(False, f"{name} missing")
        continue
    txt = p.read_text(encoding="utf-8")
    words, imgs, tabs = stats(txt)
    report(words <= LIM_WORDS - 30, f"{name}: {words} words (limit {LIM_WORDS}, target margin 30; titles, captions and code included, references excluded)")
    report(imgs + tabs <= LIM_FIG, f"{name}: {imgs} image(s)/GIF + {tabs} table(s) = {imgs + tabs} (limit {LIM_FIG})")
    vid = re.findall(r"https?://\S*(?:youtu\.?be|vimeo|\.mp4)\S*", txt, re.I)
    report(not vid, f"{name}: no video link ({vid[:2]})")
    links = sorted(set(re.findall(r"https?://[^\s)>\]]+", txt)))
    print(f"      external links in {name}: {len(links)} {links[:6]}")

lic = Path("LICENSE.md")
report(lic.exists() and "MIT" in lic.read_text(errors="ignore")[:300], "LICENSE.md present and MIT")
py = Path("pyproject.toml")
if py.exists():
    m = re.search(r"requires-python\s*=\s*\"([^\"]+)\"", py.read_text())
    report(bool(m) and "3.11" in m.group(1), f"requires-python = {m.group(1) if m else 'missing'} (expected >=3.11)")

tracked = sh("git", "ls-files").splitlines()
big = [f for f in tracked if Path(f).is_file() and Path(f).stat().st_size > 1_000_000]
report(not big, f"tracked files larger than 1 MB: {big}")
data = [f for f in tracked if re.search(r"\.(jsonl|parquet|npy|npz|pkl|h5|zip)$", f)]
report(not data, f"tracked data files: {data}")

found = []
for f in tracked:
    if f.endswith((".png", ".gif", ".mp4", ".ttf", ".woff2", ".jpg")) or f == "scripts/check_submission.py":
        continue
    try:
        for i, l in enumerate(Path(f).read_text(encoding="utf-8").splitlines(), 1):
            if PLACEH.search(l):
                found.append(f"{f}:{i}")
    except Exception:
        pass
report(not found, f"placeholders: {found[:10]}")

ai_name = []
for f in tracked:
    if f.endswith((".png", ".gif", ".mp4", ".ttf", ".woff2", ".jpg", ".ipynb")):
        continue
    try:
        if re.search(r"cla" r"ude|anthro" r"pic", Path(f).read_text(encoding="utf-8"), re.I):
            ai_name.append(f)
    except Exception:
        pass
report(not ai_name, f"assistant's name in tracked files: {ai_name}")
log = sh("git", "log", "--format=%an %ae %s%n%b")
report(not re.search(r"cla" r"ude|anthro" r"pic|co-authored-by", log, re.I), "git history without trace of the assistant")
report(not sh("git", "status", "--porcelain").strip(), "clean git tree (everything committed)")
print("\nRESULT:", "all good" if ok_all else "alerts to handle")
sys.exit(0 if ok_all else 1)
