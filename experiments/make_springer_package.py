"""Assemble a self-contained Springer Nature submission folder.

The manuscript sources are deliberately shared: abstract.tex, body.tex and
bibliography.tex are included by both the IEEE wrapper (hta_ieee.tex) and the
Springer one (hta_springer.tex), so the two versions cannot drift.  A journal
submission, however, has to be one flat directory that compiles on the
publisher's machine with no parent-directory references.  This script resolves
that: it copies the canonical sources into paper/springer_submission/, rewrites
the ../figures/ paths to local ones, and brings in the class, the bibliography
styles and only the figures actually used.

    python experiments/make_springer_package.py

Re-run it after any edit to the manuscript; the folder is a build product and is
safe to delete.
"""

from __future__ import annotations

import os
import re
import shutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAPER = os.path.join(ROOT, "paper")
FIGS = os.path.join(ROOT, "figures")
OUT = os.path.join(PAPER, "springer_submission")

# Wrapper -> main.tex, so the publisher's build finds an obvious entry point.
WRAPPER = "hta_springer.tex"
MAIN = "main.tex"


def rewrite(text: str) -> str:
    """Adapt the shared sources to this package.

    Two Springer-only changes.  Parent-directory figure paths are flattened so
    the folder builds on its own.  And the shared body writes "Fig.~\\ref{...}",
    which is the IEEE house style; this journal asks for "Figure 1", so the
    citations are spelled out here rather than in body.tex, which the IEEE
    build still shares.  Captions are handled separately, by \\figurename in
    the wrapper.
    """
    return text.replace("../figures/", "figures/").replace("Fig.~", "Figure~")


def uncommented(text: str) -> str:
    """Drop LaTeX comments before scanning for \\input and \\includegraphics.

    Without this the scan collects floats that are commented out -- notably the
    trust_separation figure, which body.tex keeps commented until the results
    carry per-round trust scores -- and the packager then reports a missing
    figure for something the build never asks for.
    """
    out = []
    for line in text.splitlines():
        cut = re.search(r"(?<!\\)%", line)
        out.append(line[:cut.start()] if cut else line)
    return "\n".join(out)


def copy_tex(src: str, dst: str) -> None:
    with open(src, encoding="utf-8") as fh:
        body = fh.read()
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with open(dst, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(rewrite(body))


def main() -> int:
    if not os.path.exists(os.path.join(PAPER, WRAPPER)):
        print(f"missing {WRAPPER}; nothing to package")
        return 1

    # Clear the contents rather than the directory itself.  On Windows a shell
    # or a LaTeX run whose working directory is inside this folder holds a
    # handle on the directory, and rmtree of the root then fails with WinError
    # 32 even though every file in it can be deleted.
    if os.path.isdir(OUT):
        for entry in os.listdir(OUT):
            path = os.path.join(OUT, entry)
            if os.path.isdir(path):
                shutil.rmtree(path, ignore_errors=True)
            else:
                try:
                    os.remove(path)
                except OSError:
                    pass
    os.makedirs(OUT, exist_ok=True)

    # ---- manuscript sources -------------------------------------------------
    copy_tex(os.path.join(PAPER, WRAPPER), os.path.join(OUT, MAIN))
    for name in ("abstract.tex", "body.tex", "bibliography.tex"):
        copy_tex(os.path.join(PAPER, name), os.path.join(OUT, name))

    # ---- tables referenced by the body -------------------------------------
    body = uncommented(
        open(os.path.join(PAPER, "body.tex"), encoding="utf-8").read())
    tables = sorted(set(re.findall(r"\\input\{tables/(\w+)\.tex\}", body)))
    for t in tables:
        copy_tex(os.path.join(PAPER, "tables", t + ".tex"),
                 os.path.join(OUT, "tables", t + ".tex"))

    # ---- class and bibliography styles -------------------------------------
    styles = [f for f in os.listdir(PAPER) if f.endswith((".cls", ".bst"))]
    for f in styles:
        shutil.copy2(os.path.join(PAPER, f), os.path.join(OUT, f))

    # ---- figures: only what the manuscript actually includes ----------------
    wrapper = uncommented(
        open(os.path.join(PAPER, WRAPPER), encoding="utf-8").read())
    src = body + wrapper
    pdfs = sorted(set(re.findall(
        r"\\includegraphics\[[^]]*\]\{([\w.]+?)(?:\.pdf)?\}", src)))

    os.makedirs(os.path.join(OUT, "figures"), exist_ok=True)
    missing = []
    for p in pdfs:
        s = os.path.join(FIGS, p if p.endswith(".pdf") else p + ".pdf")
        if os.path.exists(s):
            shutil.copy2(s, os.path.join(OUT, "figures", os.path.basename(s)))
        else:
            missing.append(s)
            print("  WARNING: figure not found:", s)

    # ---- a short note for whoever opens the folder --------------------------
    with open(os.path.join(OUT, "README.txt"), "w",
              encoding="utf-8", newline="\n") as fh:
        fh.write(
            "Springer Nature submission package\n"
            "==================================\n\n"
            "Hospital Trust Aggregation for Multi-Hospital Medical Imaging\n"
            "under Non-IID Data and Malicious Clients: A Benchmark and\n"
            "Empirical Assessment\n\n"
            "Build:\n"
            "    pdflatex main.tex   (run three times to resolve references)\n\n"
            "Contents:\n"
            "    main.tex            manuscript (sn-jnl class, sn-mathphys-num style)\n"
            "    abstract.tex        abstract\n"
            "    body.tex            Introduction through Conclusion\n"
            "    bibliography.tex    references\n"
            "    tables/             generated result tables\n"
            "    figures/            result and schematic figures (PDF)\n"
            "    sn-jnl.cls          Springer Nature class\n"
            "    sn-*.bst            Springer Nature bibliography styles\n\n"
            "This folder is generated by experiments/make_springer_package.py\n"
            "from the shared manuscript sources; edit those, not these copies.\n"
        )

    n = sum(len(f) for _, _, f in os.walk(OUT))
    print(f"wrote {os.path.relpath(OUT, ROOT)}: {n} files "
          f"({len(tables)} tables, {len(pdfs) - len(missing)} figures, "
          f"{len(styles)} styles)")
    if missing:
        print(f"  {len(missing)} figure(s) missing -- the package will not build")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
