"""Export the manuscript figures as numbered JPEGs for separate upload.

Springer asks for figure files in .jpeg/.tiff/.eps, uploaded in the order they
appear in the manuscript and labelled "Figure 1", "Figure 2" and so on.  The
numbering here is read from body.tex rather than written down, so it cannot
drift out of step with the manuscript when a figure is added or reordered.

Nothing is drawn onto the images: the journal asks that labels not obscure the
figure, so the number lives in the filename only.

The sources are vector PDFs, so this is a one-way downsample.  Keep the PDFs as
the masters and re-run this whenever a figure changes.
"""
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BODY = os.path.join(ROOT, "paper", "body.tex")
FIGS = os.path.join(ROOT, "figures")
# The upload set lives outside springer_submission/ on purpose: these files are
# for separate upload, and when they sat in the package's own figures/ folder
# they displaced the PDFs the manuscript actually builds from, so the submitted
# zip compiled with no figures at all.
OUT = os.path.join(ROOT, "paper", "upload", "figures")
DPI = 600


def uncommented(text):
    """Drop LaTeX comments so a commented-out float is not counted."""
    out = []
    for line in text.splitlines():
        cut = re.search(r"(?<!\\)%", line)
        out.append(line[:cut.start()] if cut else line)
    return "\n".join(out)


def main():
    body = uncommented(open(BODY, encoding="utf-8").read())
    names = re.findall(r"\\includegraphics\[[^\]]*\]\{([^}]+)\}", body)
    if not names:
        sys.exit("no includegraphics found in body.tex")

    os.makedirs(OUT, exist_ok=True)
    for old in os.listdir(OUT):
        if re.fullmatch(r"Figure \d+\.jpg", old):
            os.remove(os.path.join(OUT, old))

    written = 0
    for i, name in enumerate(names, 1):
        stem = os.path.splitext(os.path.basename(name))[0]
        src = os.path.join(FIGS, stem + ".pdf")
        if not os.path.exists(src):
            print("  WARNING: missing source for Figure %d: %s.pdf" % (i, stem))
            continue
        dst = os.path.join(OUT, "Figure %d" % i)
        subprocess.run(["pdftoppm", "-jpeg", "-jpegopt", "quality=95",
                        "-r", str(DPI), "-singlefile", src, dst], check=True)
        kb = os.path.getsize(dst + ".jpg") / 1024
        print("  Figure %2d.jpg  <- %-20s (%6.0f KB)" % (i, stem + ".pdf", kb))
        written += 1

    print("wrote %d JPEGs at %d dpi to %s"
          % (written, DPI, os.path.relpath(OUT, ROOT)))


if __name__ == "__main__":
    main()
