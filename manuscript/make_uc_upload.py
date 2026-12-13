"""Upload folder for Urban Climate (single-anonymised review: the manuscript keeps the authors).

    ..\\.venv\\Scripts\\python.exe make_uc_upload.py      (run inside manuscript/, after flatten.py and the PDF builds)
    -> upload_urban_climate/   manuscript.pdf, source.zip (flat LaTeX + figures), highlights.txt,
                               cover_letter.pdf, supplementary.pdf, abstract.txt
It checks the journal limits (under 10,000 words without tables, figures and references; abstract <= 250 words;
1-7 keywords; 3-5 highlights of <= 85 characters) and that the flat source compiles on its own.
"""
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "upload_urban_climate"
TEX_BIN = Path.home() / "miniforge3" / "envs" / "tex" / "Library" / "bin"

flat = (HERE / "main_flat.tex").read_text(encoding="utf-8")
src = (HERE / "main.tex").read_text(encoding="utf-8")


def words(pdf):
    text = subprocess.run([str(TEX_BIN / "pdftotext.exe"), "-enc", "UTF-8", str(pdf), "-"], capture_output=True,
                          text=True, encoding="utf-8").stdout
    return len(re.findall(r"\S*[A-Za-z0-9]\S*", text))


# word count: compile the text without floats and references, then count the words of that PDF (title,
# abstract and declarations included, so the figure is on the high side)
nofloat = re.sub(r"\\begin\{(figure|table|landscape)\}.*?\\end\{\1\}", "", flat, flags=re.S)
nofloat = re.sub(r"\\bibliography\{references\}", "", nofloat)

if OUT.exists():
    shutil.rmtree(OUT)
OUT.mkdir()
with tempfile.TemporaryDirectory() as tmp:
    t = Path(tmp)
    shutil.copytree(HERE / "figures", t / "figures")
    shutil.copyfile(HERE / "references.bib", t / "references.bib")
    for name, body in (("count.tex", nofloat), ("manuscript.tex", flat.replace(r"\graphicspath{{figures/}}",
                                                                                 r"\graphicspath{{./}{figures/}}"))):
        (t / name).write_text(body, encoding="utf-8")
        r = subprocess.run([str(TEX_BIN / "tectonic.exe"), name, "--keep-intermediates"], cwd=t, capture_output=True,
                           text=True)
        if r.returncode:
            sys.exit(f"{name} does not build:\n{r.stderr[-2000:]}")
    n_words = words(t / "count.pdf")
    with zipfile.ZipFile(OUT / "source.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for f in ["manuscript.tex", "manuscript.bbl", "references.bib"]:
            z.write(t / f, f)
        for f in sorted((t / "figures").glob("F*.pdf")):
            if f.name in flat or f"{{{f.stem}" in flat:
                z.write(f, f.name)

n_abs = len((HERE / "abstract.txt").read_text(encoding="utf-8").split())
keywords = re.search(r"\\begin\{keyword\}(.*?)\\end\{keyword\}", src, re.S).group(1).split(r"\sep")
highlights = [h[2:] for h in (HERE / "highlights.txt").read_text(encoding="utf-8").splitlines() if h.startswith("- ")]
problems = [msg for bad, msg in [
    (n_words >= 10000, f"{n_words} words"), (n_abs > 250, f"abstract {n_abs} words"),
    (not 1 <= len(keywords) <= 7, f"{len(keywords)} keywords"),
    (not 3 <= len(highlights) <= 5 or any(len(h) > 85 for h in highlights), "highlights")] if bad]
for name, target in (("main.pdf", "manuscript.pdf"), ("highlights.txt", "highlights.txt"),
                     ("cover_letter.pdf", "cover_letter.pdf"), ("supplementary.pdf", "supplementary.pdf"),
                     ("abstract.txt", "abstract.txt")):
    shutil.copyfile(HERE / name, OUT / target)
print(f"words without tables, figures and references: {n_words} | abstract {n_abs} | keywords {len(keywords)} | "
      f"highlights {len(highlights)}")
if problems:
    sys.exit("over the journal limits: " + "; ".join(problems))
print("upload_urban_climate/:", ", ".join(sorted(p.name for p in OUT.iterdir())))

# figures as separate files, numbered as in the manuscript; then the Word declaration
order = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]*)\}", flat)
for i, f in enumerate(order, 1):
    shutil.copyfile(HERE / "figures" / (Path(f).stem + ".pdf"), OUT / f"Figure_{i}.pdf")
import make_coi  # noqa: E402,F401
