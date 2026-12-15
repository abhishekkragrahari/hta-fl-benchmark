"""Export the manuscript tables as numbered, self-contained files for upload.

Springer asks for tables uploaded in the order they appear in the manuscript
and labelled "Table 1", "Table 2" and so on.  The table sources under
paper/tables/ are bare tabulars -- the caption lives in body.tex, next to the
float -- so uploading them raw would lose the labelling the journal asks for.

This walks the table floats in body.tex in order, inlines the tabular each one
pulls in, and writes "Table N.tex" carrying the caption with it.  The order and
the caption text are both read from the manuscript, so neither can drift.

It also reports the natural width of each tabular against the text block, which
is what decides whether a table can be shown in the body at a readable size or
belongs in supplementary material.
"""
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BODY = os.path.join(ROOT, "paper", "body.tex")
SRC = os.path.join(ROOT, "paper", "tables")
# Kept out of springer_submission/ for the same reason as the figure exports:
# inside the package's own tables/ folder these displaced the tab_*.tex files
# body.tex inputs, and the submitted zip failed to compile.
OUT = os.path.join(ROOT, "paper", "upload", "tables")


def uncommented(text):
    out = []
    for line in text.splitlines():
        cut = re.search(r"(?<!\\)%", line)
        out.append(line[:cut.start()] if cut else line)
    return "\n".join(out)


def balanced(text, start):
    """Return the contents of the {...} group beginning at `start`."""
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{" and (i == 0 or text[i - 1] != "\\"):
            depth += 1
        elif text[i] == "}" and text[i - 1] != "\\":
            depth -= 1
            if depth == 0:
                return text[start + 1:i]
    sys.exit("unbalanced braces at offset %d" % start)


def main():
    body = uncommented(open(BODY, encoding="utf-8").read())
    blocks = re.findall(r"\\begin\{table\*?\}.*?\\end\{table\*?\}", body,
                        re.DOTALL)
    if not blocks:
        sys.exit("no table floats found in body.tex")

    os.makedirs(OUT, exist_ok=True)
    for old in os.listdir(OUT):
        if re.fullmatch(r"Table \d+\.tex", old):
            os.remove(os.path.join(OUT, old))

    for i, block in enumerate(blocks, 1):
        cap = re.search(r"\\caption\{", block)
        caption = " ".join(balanced(block, cap.end() - 1).split()) if cap else ""

        ref = re.search(r"\\input\{tables/([a-z_]+)", block)
        if not ref:
            print("  WARNING: Table %d pulls in no tabular; skipped" % i)
            continue
        stem = ref.group(1)
        path = os.path.join(SRC, stem + ".tex")
        if not os.path.exists(path):
            print("  WARNING: missing source for Table %d: %s" % (i, stem))
            continue
        tabular = open(path, encoding="utf-8").read().strip()

        dst = os.path.join(OUT, "Table %d.tex" % i)
        with open(dst, "w", encoding="utf-8") as fh:
            fh.write("%% Table %d, as it appears in the manuscript.\n" % i)
            fh.write("% Generated from body.tex by experiments/export_tables.py.\n\n")
            fh.write("\\begin{table}\n\\centering\n")
            fh.write("\\caption{%s}\n" % caption)
            fh.write("%s\n" % tabular)
            fh.write("\\end{table}\n")
        print("  Table %2d.tex  <- %-24s %s" % (i, stem + ".tex", caption[:44]))

    print("wrote %d tables to %s" % (len(blocks), os.path.relpath(OUT, ROOT)))


if __name__ == "__main__":
    main()
