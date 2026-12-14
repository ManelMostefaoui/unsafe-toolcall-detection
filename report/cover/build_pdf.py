"""Add the ESI-SBA cover page and a table of contents to the report PDF.

Usage:
    python report/cover/build_pdf.py <report_export.pdf> <output.pdf>

<report_export.pdf> is the PDF export of the report doc (A4). The script finds the page of
each heading in it with pdftotext, fills the table of contents, prints the cover and the
contents page with headless Chromium, and puts them in front of the report with qpdf.
The page numbers in the contents are the report's own page numbers (the "n / N" footers).
Needs: pdftotext, qpdf and a Chromium binary (set CHROME to override the default path).
"""
import html
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent

NAMES = ["Manel Mostefaoui"]
SUPERVISOR = ""

# (level, heading exactly as it appears in the report)
TOC = [
    (1, "Abstract"),
    (1, "1. Introduction"),
    (1, "2. Background and threat model"),
    (1, "3. Datasets"),
    (1, "4. Features part 1: hand-made"),
    (1, "5. Features part 2: text"),
    (1, "6. Experiments and results"),
    (2, "6.1 Protocol"),
    (2, "6.2 Main results"),
    (2, "6.3 The AgentHarm trap"),
    (2, "6.4 Cut-offs do not transfer"),
    (2, "6.5 Context ablation"),
    (2, "6.6 v2: selecting models by transfer (post-hoc)"),
    (2, "6.7 TraceSafe: no transfer"),
    (1, "7. Comparison with published guards"),
    (1, "8. Explainability"),
    (1, "9. Limitations"),
    (1, "10. Conclusion"),
    (1, "Reproducibility, contributions and references"),
]

CHROME = os.environ.get("CHROME", str(Path.home() / ".cache/ms-playwright/chromium_headless_shell-1254/"
                                       "chrome-headless-shell-linux64/chrome-headless-shell"))


def page_lines(pdf: Path) -> list[set[str]]:
    n = int(next(l.split()[-1] for l in subprocess.run(["pdfinfo", str(pdf)], capture_output=True, text=True,
                                                         check=True).stdout.splitlines() if l.startswith("Pages:")))
    out = []
    for p in range(1, n + 1):
        txt = subprocess.run(["pdftotext", "-f", str(p), "-l", str(p), str(pdf), "-"],
                             capture_output=True, text=True, check=True).stdout
        out.append({" ".join(l.split()) for l in txt.splitlines()})
    return out


def main(src: Path, dst: Path) -> None:
    pages = page_lines(src)
    rows, start = [], 0
    for level, head in TOC:
        hit = next((i for i in range(start, len(pages)) if head in pages[i]), None)
        if hit is None:
            sys.exit(f"heading not found in {src.name}: {head!r}")
        start = hit
        rows.append(f'<div class="row l{level}"><span class="t">{html.escape(head)}</span>'
                    f'<span class="dots"></span><span class="n">{hit + 1}</span></div>')

    page = (HERE / "cover_template.html").read_text(encoding="utf-8")
    page = (page.replace("{{NAMES}}", "<br>".join(f"<b>{html.escape(n)}</b>" for n in NAMES))
                .replace("{{SUPERVISOR}}", html.escape(SUPERVISOR))
                .replace("{{TOC_ROWS}}", "\n    ".join(rows)))

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        shutil.copy(HERE / "esi_sba_logo.png", tmp / "esi_sba_logo.png")
        (tmp / "front.html").write_text(page, encoding="utf-8")
        front = tmp / "front.pdf"
        subprocess.run([CHROME, "--no-sandbox", "--no-pdf-header-footer", "--virtual-time-budget=3000",
                        f"--print-to-pdf={front}", (tmp / "front.html").as_uri()],
                       check=True, capture_output=True)
        subprocess.run(["qpdf", "--empty", "--pages", str(front), str(src), "--", str(dst)], check=True)
    print(f"wrote {dst}: cover + contents + {len(pages)} report pages")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(Path(sys.argv[1]), Path(sys.argv[2]))
