"""Draw the paper's conceptual figures: architecture, threat model, method.

    python experiments/schematics.py

These carry no experimental numbers, so they can be drawn before the final runs
finish.  Each is written as PDF and PNG into figures/, with captions appended to
figures/captions_schematic.tex.

Design rules followed here: no decoration, greyscale-safe fills distinguished by
hatch as well as tone, and labels large enough to survive reduction to IEEE
column width.
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Dict, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

COL_W, PAGE_W = 3.4, 7.0          # IEEE single and double column, inches

LIGHT = "#e8eef6"                 # honest / ordinary
DARK = "#c9d6e8"                  # server / emphasis
BAD = "#f3d9da"                   # adversarial
NEUTRAL = "#f0f0f0"

FIGS: Dict[str, callable] = {}
CAPTIONS: Dict[str, str] = {}


def figure(name: str, caption: str):
    def deco(fn):
        FIGS[name] = fn
        CAPTIONS[name] = caption
        return fn
    return deco


def setup() -> None:
    plt.rcParams.update({
        "font.family": "serif", "font.size": 7.5, "figure.dpi": 200,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
    })


def canvas(w: float, h: float, xlim=(0, 100), ylim=(0, 100)):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, text, *, fc=LIGHT, hatch=None, fs=7.5, bold=False,
        ec="black", lw=0.8, rounding=2.0):
    """A labelled rounded box centred on (x, y)."""
    ax.add_patch(FancyBboxPatch(
        (x - w / 2, y - h / 2), w, h,
        boxstyle=f"round,pad=0,rounding_size={rounding}",
        facecolor=fc, edgecolor=ec, linewidth=lw, hatch=hatch, zorder=2))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, zorder=3,
            fontweight="bold" if bold else "normal", linespacing=1.35,
            # A hatched fill would otherwise cut straight through the label.
            bbox=dict(fc="white", ec="none", pad=0.6) if hatch else None)
    return x, y, w, h


def arrow(ax, p0: Tuple[float, float], p1: Tuple[float, float], *,
          label: Optional[str] = None, style: str = "-|>", ls: str = "-",
          rad: float = 0.0, lw: float = 0.9, fs: float = 6.8,
          loff: Tuple[float, float] = (0, 2.5), color: str = "black"):
    ax.add_patch(FancyArrowPatch(
        p0, p1, arrowstyle=style, linestyle=ls, linewidth=lw, color=color,
        mutation_scale=9, shrinkA=1, shrinkB=1,
        connectionstyle=f"arc3,rad={rad}", zorder=1))
    if label:
        ax.text((p0[0] + p1[0]) / 2 + loff[0], (p0[1] + p1[1]) / 2 + loff[1],
                label, ha="center", va="center", fontsize=fs, color=color,
                bbox=dict(fc="white", ec="none", pad=0.8), zorder=4)


def save(fig, name: str, out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out_dir, f"{name}.{ext}"))
    plt.close(fig)
    print("wrote", os.path.join(os.path.basename(out_dir), name + ".pdf"))


# ---------------------------------------------------------------------------
# Fig. 1  Multi-hospital federation
# ---------------------------------------------------------------------------
@figure("arch",
        "Cross-silo federated learning across a hospital consortium. Patient "
        "records never leave the institution that holds them; only parameter "
        "updates are exchanged, and the coordinating server returns a single "
        "global model each round.")
def fig_arch(out_dir):
    fig, ax = canvas(COL_W, 2.4)
    box(ax, 50, 89, 66, 14,
        "Coordinating server\nrobust aggregation $\\rightarrow$ $w^{(t+1)}$",
        fc=DARK, fs=7)
    xs = [12.5, 37.5, 62.5, 87.5]
    for i, x in enumerate(xs):
        box(ax, x, 34, 21, 15, f"Hospital {chr(65 + i)}\n$w_{{{i + 1}}}^{{(t)}}$", fs=7)
        box(ax, x, 10, 21, 11, "Patient\ndata", fc=NEUTRAL, fs=6.5)
        arrow(ax, (x, 15.5), (x, 26.5), lw=0.7)
        # Update up, global model down: offset laterally so the two directions
        # stay separable where they run alongside each other.
        arrow(ax, (x - 3.5, 41.5), (x - 3.5, 82), lw=0.9)
        arrow(ax, (x + 3.5, 82), (x + 3.5, 41.5), ls="--", lw=0.9)
    ax.text(50, 62, "$\\Delta_h^{(t)}$ up,  $w^{(t)}$ down", ha="center", va="center",
            fontsize=6.8, bbox=dict(fc="white", ec="none", pad=1.5))
    ax.text(50, 1, "raw records never leave the hospital that holds them",
            ha="center", va="center", fontsize=6.3, style="italic")
    save(fig, "arch", out_dir)


# ---------------------------------------------------------------------------
# Fig. 2  Threat model
# ---------------------------------------------------------------------------
@figure("threat",
        "Threat model. A minority of hospitals is compromised and may corrupt its "
        "own training labels, implant a trigger, or manipulate the update it "
        "reports. The adversary sees only what a participating hospital sees, and "
        "the server cannot inspect any hospital's data.")
def fig_threat(out_dir):
    fig, ax = canvas(COL_W, 3.2)
    box(ax, 50, 93, 54, 10, "Coordinating server\naggregation rule", fc=DARK, fs=7)

    # Five hospitals across the full width with a real gap between each.  The
    # earlier layout gave the two malicious boxes a half-width that made them
    # share an edge, and their hatched borders then read as one torn box.
    for x, lab in [(10, "H1"), (30, "H2"), (50, "H3")]:
        box(ax, x, 66, 17, 12, f"{lab}\nhonest", fc=LIGHT, fs=6.8)
        arrow(ax, (x, 72.5), (42, 87.5), lw=0.8, rad=0.08)
    for x, lab in [(70, "H4"), (90, "H5")]:
        box(ax, x, 66, 17, 12, f"{lab}\nmalicious", fc=BAD, hatch="///", fs=6.5)
        arrow(ax, (x, 72.5), (60, 87.5), lw=0.8, rad=-0.08, ls="--")

    # Left-aligned: a bulleted list set centred gives every bullet a different
    # left edge, which is what made this box the hardest thing in the figure to
    # read.  The heading is placed separately so it can stay centred.
    box(ax, 50, 36, 94, 32, "", fc=BAD)
    ax.text(50, 48, "Adversary capability", ha="center", va="center",
            fontsize=6.8, zorder=3)
    ax.text(7, 33,
            "$\\bullet$  relabel its own data (label flip)\n"
            "$\\bullet$  stamp a trigger pattern (backdoor)\n"
            "$\\bullet$  alter the update it reports\n"
            "        (sign flip, scaling, ALIE, IPM)\n"
            "$\\bullet$  collude with other compromised sites",
            ha="left", va="center", fontsize=6.2, zorder=3, linespacing=1.6)
    arrow(ax, (80, 52), (80, 60), lw=0.8)
    box(ax, 50, 9, 94, 12,
        "Objective: suppress one rare diagnosis\nwhile overall accuracy stays plausible",
        fc=NEUTRAL, fs=6.4)
    arrow(ax, (50, 22), (50, 15), lw=0.8)
    save(fig, "threat", out_dir)


# ---------------------------------------------------------------------------
# Fig. 3  Proposed framework
# ---------------------------------------------------------------------------
@figure("framework",
        "One round of the evaluated trust rule (HTA). Each hospital's update is "
        "scored by three signals, the scores are combined and smoothed into a "
        "reputation, and the reputation decides exclusion and weighting. "
        "Formulas are given in Section 4.")
def fig_framework(out_dir):
    """One communication round, simplified for revision 1 (R1 minor comment).

    Formulas and the per-hospital decision (former Fig. 4) moved to the text;
    the figure keeps only the stages and the order in which they run.
    """
    fig, ax = canvas(COL_W, 3.6)
    mid = 50
    box(ax, mid, 94, 90, 8, "hospitals train locally, send updates", fc=LIGHT, fs=7)
    arrow(ax, (mid, 90), (mid, 85), lw=0.9)
    sigs = [(17, "direction\nagreement"), (50, "magnitude\nplausibility"),
            (83, "root-cohort\nvalidation")]
    for x, s in sigs:
        box(ax, x, 77, 29, 11, s, fc=LIGHT, fs=6.8)
        arrow(ax, (mid, 85), (x, 82.5), lw=0.8, rad=0.0)
        arrow(ax, (x, 71.5), (mid, 64), lw=0.8, rad=0.0)
    box(ax, mid, 60, 80, 8, "combine into a trust score", fc=DARK, fs=7)
    arrow(ax, (mid, 56), (mid, 50), lw=0.9)
    box(ax, mid, 46, 80, 8, "reputation across rounds", fc=DARK, fs=7)
    arrow(ax, (mid, 42), (mid, 36), lw=0.9)
    box(ax, mid, 32, 80, 8, "low outlier and far below consensus?", fc=NEUTRAL, fs=7)
    arrow(ax, (25, 28), (20, 21), lw=0.9, label="yes", loff=(-6, 0), fs=6.5)
    arrow(ax, (75, 28), (78, 21), lw=0.9, label="no", loff=(6, 0), fs=6.5)
    box(ax, 18, 16, 30, 9, "exclude", fc=BAD, hatch="///", fs=7)
    box(ax, 72, 16, 48, 9, "weight by reputation,\nclip, aggregate", fc=LIGHT, fs=6.8)
    ax.set_ylim(8, 100)
    save(fig, "framework", out_dir)


# ---------------------------------------------------------------------------
# Fig. 4  Experimental workflow
# ---------------------------------------------------------------------------
@figure("workflow",
        "Experimental workflow. Every configuration is run under five random "
        "seeds that control the partition, the choice of compromised hospitals and "
        "the training stream alike, so the reported spread reflects all three.")
def fig_workflow(out_dir):
    fig, ax = canvas(PAGE_W, 1.7)
    steps = ["MedMNIST\ncohort", "Hospital\npartition\n(Dirichlet $\\alpha$)",
             "Select\nadversaries\n(fraction $\\rho$)", "Inject\nattack",
             "Federated\ntraining\n($T$ rounds)", "Aggregation\nrule",
             "Evaluate\nclinical,\nsecurity,\nfairness", "5 seeds\nmean,\n95\\% CI"]
    n = len(steps)
    w = 100 / n - 2.2
    for i, s in enumerate(steps):
        x = (i + 0.5) * (100 / n)
        fc = DARK if i in (5, 7) else (BAD if i in (2, 3) else LIGHT)
        box(ax, x, 50, w, 56, s, fc=fc, fs=5.9)
        if i:
            arrow(ax, (x - 100 / n + w / 2, 50), (x - w / 2, 50), lw=0.8)
    save(fig, "workflow", out_dir)


# ---------------------------------------------------------------------------
# Fig. 5  Trust decision flow
# ---------------------------------------------------------------------------
@figure("trustflow",
        "Per-round decision made for one hospital. Exclusion requires a hospital "
        "to be both a statistical outlier under a median/MAD test and materially "
        "below the consensus reputation; the second condition is what keeps an "
        "honest but atypical hospital in the federation when no attack is present.")
def fig_trustflow(out_dir):
    fig, ax = canvas(COL_W, 4.2)
    box(ax, 50, 95, 44, 7, "Update $\\Delta_h^{(t)}$ received", fc=NEUTRAL)
    box(ax, 50, 82, 60, 8, "compute $s_h$, $m_h$, $v_h$", fc=LIGHT)
    box(ax, 50, 69, 52, 8, "$\\tau_h = s_h^{a} m_h^{b} v_h^{c}$", fc=LIGHT)
    box(ax, 50, 56, 62, 9,
        "$T_h \\leftarrow \\beta T_h + (1-\\beta)\\tau_h$\nvariance-penalised", fc=LIGHT)
    box(ax, 48, 41, 62, 9,
        "warm-up round?\n($t \\leq t_0$: no exclusion yet)", fc=NEUTRAL, fs=6.8)
    box(ax, 48, 25, 64, 10,
        "$T_h < \\mathrm{med} - \\lambda\\,\\mathrm{MAD}$\n"
        "$\\mathbf{and}$  $T_h < \\kappa\\,\\mathrm{med}$ ?", fc=DARK, fs=6.8)
    box(ax, 16, 8, 28, 8, "exclude", fc=BAD, hatch="///", fs=7)
    box(ax, 62, 8, 42, 8, "keep, weight by $T_h n_h$", fc=LIGHT, fs=7)

    for y0, y1 in ((91.5, 86), (78, 73), (65, 60.5), (51.5, 45.5), (36.5, 30)):
        arrow(ax, (50, y0), (50, y1), lw=0.8)
    ax.text(52.5, 33.3, "no", fontsize=6.5, ha="left", va="center")
    arrow(ax, (31, 20), (20, 12), lw=0.8, label="yes", loff=(-5, 1.5))
    arrow(ax, (65, 20), (70, 12), lw=0.8, label="no", loff=(5, 1.5))
    # Warm-up bypass: during the first rounds nobody is excluded.
    arrow(ax, (80, 41), (94, 41), lw=0.8, style="-", label="yes", loff=(0, 3))
    arrow(ax, (94, 41), (94, 8), lw=0.8, style="-")
    arrow(ax, (94, 8), (83.5, 8), lw=0.8)
    save(fig, "trustflow", out_dir)


# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "figures"))
    ap.add_argument("--only", nargs="*", default=None, choices=list(FIGS))
    args = ap.parse_args()

    setup()
    for name in (args.only or list(FIGS)):
        FIGS[name](args.out_dir)

    cap = os.path.join(args.out_dir, "captions_schematic.tex")
    with open(cap, "w", encoding="utf-8", newline="\n") as fh:
        for name in FIGS:
            fh.write(f"%% figures/{name}.pdf\n"
                     f"\\caption{{{CAPTIONS[name]}}}\n"
                     f"\\label{{fig:{name}}}\n\n")
    print("wrote", os.path.relpath(cap, ROOT))


if __name__ == "__main__":
    main()
