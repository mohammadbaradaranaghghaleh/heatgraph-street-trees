"""Upload helpers for the journal's submission form (run inside manuscript/, after make_source_package.py).

    -> abstract.txt            plain-text abstract (the form asks for it as a separate file)
    -> manuscript_source.zip   the self-contained LaTeX source in submission_latex/, zipped flat
"""
import re
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
src = (HERE / "main.tex").read_text(encoding="utf-8")
a = re.search(r"\\begin\{abstract\}\s*(.*?)\s*\\end\{abstract\}", src, re.S).group(1)
for x, y in [("S\\~ao", "S\u00e3o"), ("--", "\u2013"), ("~\\degC", "\u00a0\u00b0C"), ("\\degC", "\u00b0C"), ("~", "\u00a0"),
             ("\\%", "%"), ("$-$", "\u2212")]:
    a = a.replace(x, y)
a = re.sub(r"\$(-)?([0-9.]+)\$", lambda m: ("\u2212" if m.group(1) else "") + m.group(2), a)
if "\\" in a or "$" in a:
    raise SystemExit("LaTeX left in abstract: " + a)
(HERE / "abstract.txt").write_text(a + "\n", encoding="utf-8")
print(len(a.split()), "words in abstract.txt")

out = HERE / "manuscript_source.zip"
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for f in sorted((HERE / "submission_latex").iterdir()):
        z.write(f, f.name)
print(out.name, round(out.stat().st_size / 1e6, 2), "MB:", ", ".join(zipfile.ZipFile(out).namelist()))
