"""Self-contained LaTeX source of the anonymised manuscript for the journal's submission system.

    ..\\.venv\\Scripts\\python.exe make_source_package.py        (run inside manuscript/, after make_blind.py)
    -> submission_latex/manuscript.tex   manuscript_blind.tex with the tables inlined and figures found in
                                         the same folder (submission systems flatten folders)
       submission_latex/manuscript.bbl   pre-built bibliography (the system may also run BibTeX)
       submission_latex/references.bib, F1..F7 figures (PDF)
The package is compiled from its own folder with tectonic as a self-containment check; the script
fails if the build fails or any identifying text appears in the source or the PDF.
"""
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "submission_latex"
TECTONIC = Path.home() / "miniforge3" / "envs" / "tex" / "Library" / "bin" / "tectonic.exe"
PDFTOTEXT = TECTONIC.with_name("pdftotext.exe")
IDENT = ["baradaran", "mehrabi", "yazdani", "islamic azad", "tehran", "gmail", "github.com/moham"]

src = (HERE / "manuscript_blind.tex").read_text(encoding="utf-8")


def inline(m):
    p = m.group(1)
    p = p if p.endswith(".tex") else p + ".tex"
    return (HERE / p).read_text(encoding="utf-8").rstrip("\n")


tex = re.sub(r"\\input\{([^}]+)\}", inline, src)
tex = tex.replace(r"\graphicspath{{figures/}}", r"\graphicspath{{./}{figures/}}")
tex = re.sub(r"\A(%%[^\n]*\n)+", "%% Anonymised manuscript source for submission (tables inlined).\n", tex)
if "\\input{" in tex:
    sys.exit("an \\input is left in the source")

if OUT.exists():
    shutil.rmtree(OUT)
OUT.mkdir()
(OUT / "manuscript.tex").write_text(tex, encoding="utf-8")
shutil.copyfile(HERE / "references.bib", OUT / "references.bib")
for f in sorted((HERE / "figures").glob("F*.pdf")):
    shutil.copyfile(f, OUT / f.name)

# self-containment check: build from the package folder only
r = subprocess.run([str(TECTONIC), "manuscript.tex", "--keep-intermediates", "--keep-logs"], cwd=OUT,
                   capture_output=True, text=True)
if r.returncode != 0:
    sys.exit("build failed:\n" + r.stderr[-2000:])
log = (OUT / "manuscript.log").read_text(encoding="utf-8", errors="replace")
bad = [l for l in log.splitlines() if l.startswith(("Overfull", "Underfull", "! ")) or "undefined" in l]
for ext in ("aux", "log", "blg", "out", "xdv", "toc"):
    for f in OUT.glob(f"*.{ext}"):
        f.unlink()
pdf_text = subprocess.run([str(PDFTOTEXT), "-enc", "UTF-8", str(OUT / "manuscript.pdf"), "-"],
                          capture_output=True, text=True, encoding="utf-8").stdout.lower()
left = [s for s in IDENT if s in tex.lower() or s in pdf_text]
(OUT / "manuscript.pdf").unlink()          # the system builds its own PDF from the source
if bad:
    sys.exit("layout/reference warnings:\n" + "\n".join(bad[:10]))
if left:
    sys.exit(f"identifying text found: {left}")
files = sorted(p.name for p in OUT.iterdir())
print(f"submission_latex/: {len(files)} files, builds cleanly, no identifying text: {', '.join(files)}")
