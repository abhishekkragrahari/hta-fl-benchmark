"""Draw the paper's experimental figures from the result JSONs.

    python experiments/plot.py                  # everything available
    python experiments/plot.py --only curve_balacc ablation

Every figure is written as both PDF (for LaTeX) and PNG (for slides), and an
IEEE-style caption is collected in figures/captions.tex.  A figure whose data is
missing is skipped with a note rather than drawn from partial results.

House style: single-column IEEE width, and every series carries its own marker
and dash pattern so the figures survive greyscale printing.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Callable, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from experiments.analyze import (ATTACK_LABEL, METHOD_LABEL, METHOD_ORDER,  # noqa: E402
                                 load_runs)

COL_W = 3.4          # IEEE single column, inches
FIGS: Dict[str, Callable] = {}
CAPTIONS: Dict[str, str] = {}

# One visual identity per method, reused across every figure so a reader who has
# learned the legend once does not have to relearn it.
STYLE = {
    "fedavg":      dict(color="#4c72b0", marker="o", ls="-"),
    "fedprox":     dict(color="#55a868", marker="s", ls="--"),
    "median":      dict(color="#c44e52", marker="^", ls=":"),
    "trimmedmean": dict(color="#8172b2", marker="v", ls="-."),
    "krum":        dict(color="#937860", marker="D", ls=":"),
    "multikrum":   dict(color="#da8bc3", marker="P", ls="--"),
    "fltrust":     dict(color="#8c8c8c", marker="X", ls="-."),
    # Revision 1 baselines.
    "bulyan":      dict(color="#ccb974", marker="h", ls="--"),
    "rfa":         dict(color="#64b5cd", marker="<", ls=":"),
    "flame":       dict(color="#dd8452", marker=">", ls="-"),
    "deepsight":   dict(color="#2ca02c", marker="d", ls="-."),
    "hta":         dict(color="#000000", marker="*", ls="-"),
}
PLAIN_LABEL = {k: v.replace(r"\textbf{", "").replace("}", "")
               for k, v in METHOD_LABEL.items()}


def style(m: str) -> Dict:
    s = dict(STYLE.get(m, dict(marker="o", ls="-")))
    s.update(label=PLAIN_LABEL.get(m, m), markersize=5, linewidth=1.6 if m == "hta" else 1.1)
    return s


def figure(name: str, caption: str):
    def deco(fn):
        FIGS[name] = fn
        CAPTIONS[name] = caption
        return fn
    return deco


# Hatches for grouped bars.  Colour alone does not survive greyscale printing
# or a monochrome proof, and several of these figures are read side by side.
BAR_HATCH = ("", "///", "...", "xxx", "\\\\", "++")


def setup() -> None:
    plt.rcParams.update({
        "font.family": "serif", "font.size": 8, "axes.labelsize": 8,
        "axes.titlesize": 8, "legend.fontsize": 7, "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5, "axes.grid": True, "grid.alpha": 0.3,
        "grid.linewidth": 0.4, "axes.axisbelow": True, "figure.dpi": 160,
        "hatch.linewidth": 0.5,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    })


def save(fig, name: str, out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out_dir, f"{name}.{ext}"))
    plt.close(fig)
    print("wrote", os.path.join(os.path.basename(out_dir), name + ".pdf"))


# ---------------------------------------------------------------------------
# History access
# ---------------------------------------------------------------------------
def history_of(path: str) -> List[Dict]:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)["history"]


def curve(paths: List[str], metric: str):
    """Mean +- s.d. of a metric over seeds, on the rounds that were evaluated."""
    series = []
    for p in paths:
        pts = {e["round"]: e[metric] for e in history_of(p)
               if e.get(metric) is not None}
        if pts:
            series.append(pts)
    if not series:
        return None, None, None
    rounds = sorted(set.intersection(*(set(s) for s in series)))
    if not rounds:
        return None, None, None
    vals = np.array([[s[r] for r in rounds] for s in series], dtype=float)
    return np.array(rounds), vals.mean(axis=0), vals.std(axis=0, ddof=1) if len(series) > 1 \
        else np.zeros(len(rounds))


def band(ax, x, mean, sd, m: str) -> None:
    ax.plot(x, mean * 100, **style(m))
    if sd is not None and np.any(sd > 0):
        ax.fill_between(x, (mean - sd) * 100, (mean + sd) * 100,
                        color=STYLE.get(m, {}).get("color", "gray"), alpha=0.12, lw=0)


def legend(ax, ncol: int = 2, *, above: bool = False) -> None:
    """Draw the legend; `above` lifts it clear of the axes.

    A legend placed inside the axes covers whichever series is tallest, which on
    the bar figures is the one the reader most wants to read.
    """
    if above:
        ax.legend(ncol=ncol, frameon=False, handlelength=1.8, columnspacing=1.2,
                  loc="lower center", bbox_to_anchor=(0.5, 1.01),
                  borderaxespad=0.0)
        return
    ax.legend(ncol=ncol, frameon=False, handlelength=2.4, columnspacing=1.0,
              borderaxespad=0.2)


# ---------------------------------------------------------------------------
# 1-2. Convergence
# ---------------------------------------------------------------------------
def _convergence(df, metric: str, ylabel: str, attack: str, out_dir: str, name: str):
    d = df[(df.suite == "main") & (df.attack == attack)]
    if d.empty:
        print("skip", name, "- no main-suite runs")
        return
    fig, ax = plt.subplots(figsize=(COL_W, 2.3))
    drawn = 0
    for m in METHOD_ORDER:
        paths = d[d.method == m].path.tolist()
        x, mean, sd = curve(paths, metric)
        if x is None:
            continue
        band(ax, x, mean, sd, m)
        drawn += 1
    if not drawn:
        plt.close(fig)
        print("skip", name, "- metric absent from history")
        return
    ax.set_xlabel("Communication round")
    ax.set_ylabel(ylabel)
    legend(ax)
    save(fig, name, out_dir)


@figure("curve_balacc",
        "Balanced accuracy against communication round on DermaMNIST with ten "
        "hospitals, Dirichlet $\\alpha=0.5$ and 20\\% of hospitals running the "
        "label-flipping attack. Shaded bands give one standard deviation over seeds.")
def fig_curve_balacc(df, out_dir):
    _convergence(df, "balanced_accuracy", "Balanced accuracy (%)",
                 "labelflip", out_dir, "curve_balacc")


@figure("curve_f1",
        "Macro $F_1$ against communication round under the same setting as "
        "Fig.~\\ref{fig:curve_balacc}. Macro $F_1$ weights every diagnosis equally, "
        "so a collapse onto the dominant class is visible here even when overall "
        "accuracy is unchanged.")
def fig_curve_f1(df, out_dir):
    _convergence(df, "f1_macro", "Macro F1 (%)", "labelflip", out_dir, "curve_f1")


@figure("curve_clean",
        "Balanced accuracy against communication round with no adversary present. "
        "This is the price each robust rule charges for its protection: a rule that "
        "sits below FedAvg here is discarding useful honest updates.")
def fig_curve_clean(df, out_dir):
    _convergence(df, "balanced_accuracy", "Balanced accuracy (%)",
                 "none", out_dir, "curve_clean")


# ---------------------------------------------------------------------------
# 3-4, 6. Adversary fraction sweeps
# ---------------------------------------------------------------------------
def _ratio_frame(df) -> pd.DataFrame:
    """Assemble the adversary sweep: the dedicated suite, plus the 20% point from
    the main grid and the 0% point from its attack-free runs."""
    parts = [df[df.suite == "ratio"]]
    main = df[df.suite == "main"]
    parts.append(main[main.attack == "labelflip"])
    zero = main[main.attack == "none"].copy()
    zero["malicious_fraction"] = 0.0
    parts.append(zero)
    d = pd.concat(parts, ignore_index=True)
    return d[d.method.isin(SWEEP_METHODS)]


# Six of the twelve rules, so the sweep stays legible: the undefended baseline,
# the strongest selection-, median- and validation-based rules, the backdoor
# clustering defence, and HTA.
SWEEP_METHODS = ["fedavg", "multikrum", "rfa", "fltrust", "flame", "hta"]


def _sweep(df, metric: str, ylabel: str, out_dir: str, name: str,
           methods: Optional[List[str]] = None, drop_zero: bool = False):
    d = _ratio_frame(df)
    if drop_zero:
        d = d[d.malicious_fraction > 0]
    if d.empty or d[metric].isna().all():
        print("skip", name, "- no data")
        return
    fig, ax = plt.subplots(figsize=(COL_W, 2.3))
    for m in (methods or SWEEP_METHODS):
        g = d[d.method == m].groupby("malicious_fraction")[metric]
        if g.count().sum() == 0:
            continue
        mean, sd = g.mean(), g.std(ddof=1).fillna(0.0)
        # Whole hospitals out of ten (revision 1: v1.0's fractions rounded).
        ax.errorbar(np.round(mean.index * 10), mean.values * 100, yerr=sd.values * 100,
                    capsize=2, elinewidth=0.7, **style(m))
    ax.set_xlabel("Malicious hospitals (of 10)")
    ax.set_ylabel(ylabel)
    legend(ax)
    save(fig, name, out_dir)


@figure("ratio_balacc",
        "Balanced accuracy as the share of malicious hospitals grows, under the "
        "label-flipping attack. The 0\\% point is the attack-free run, so the slope "
        "of each curve is the cost that adversary fraction imposes on that rule.")
def fig_ratio_balacc(df, out_dir):
    _sweep(df, "balanced_accuracy", "Balanced accuracy (%)", out_dir, "ratio_balacc")


@figure("ratio_asr",
        "Attack success rate against the share of malicious hospitals. Lower is "
        "better; a rule whose curve rises steeply offers protection only in the "
        "regime where few hospitals are compromised.")
def fig_ratio_asr(df, out_dir):
    _sweep(df, "asr", "Attack success rate (%)", out_dir, "ratio_asr", drop_zero=True)


@figure("ratio_detection",
        "Fraction of malicious hospitals identified per round, averaged over "
        "training, for the rules that name individual hospitals. The false-positive "
        "rate accompanying these detections is reported in Table~\\ref{tab:detection}.")
def fig_ratio_detection(df, out_dir):
    _sweep(df, "detection_rate", "Detection rate (%)", out_dir, "ratio_detection",
           methods=["multikrum", "fltrust", "hta"], drop_zero=True)


# ---------------------------------------------------------------------------
# 5. Heterogeneity
# ---------------------------------------------------------------------------
HET_ORDER = [("iid", None, "IID"), ("noniid", 1.0, r"$\alpha$=1.0"),
             ("noniid", 0.5, r"$\alpha$=0.5"), ("noniid", 0.1, r"$\alpha$=0.1"),
             ("quantity", None, "Qty. skew")]


@figure("heterogeneity",
        "Balanced accuracy across heterogeneity regimes, from an identical case mix "
        "at every hospital (IID) to a severely skewed one ($\\alpha=0.1$) and a "
        "quantity-skewed split: (a) with no adversary, which isolates "
        "heterogeneity; (b) with two of ten hospitals flipping labels.")
def fig_heterogeneity(df, out_dir):
    d = pd.concat([df[df.suite == "heterogeneity"],
                   df[(df.suite == "main") & (df.attack.isin(["none", "labelflip"]))]],
                  ignore_index=True)
    if d.empty:
        print("skip heterogeneity - no data")
        return
    methods = ["fedavg", "multikrum", "rfa", "flame", "hta"]
    width = 0.8 / len(methods)
    fig, axes = plt.subplots(1, 2, figsize=(2 * COL_W, 2.4), sharey=True)
    # Revision 1: v1.0 drew only the label-flip arm and called it
    # heterogeneity alone; the attack-free arm is panel (a).
    for ax, (attack, title) in zip(axes, [("none", "(a) no adversary"),
                                          ("labelflip", "(b) 2 of 10 label-flipping")]):
        da = d[d.attack == attack]
        labels, xs = [], []
        for gi, (dist, alpha, lab) in enumerate(HET_ORDER):
            sel = da[da.distribution == dist]
            if alpha is not None:
                sel = sel[np.isclose(sel.dirichlet_alpha, alpha)]
            if sel.empty:
                continue
            xs.append(len(labels))
            labels.append(lab)
            for mi, m in enumerate(methods):
                v = sel[sel.method == m].balanced_accuracy.dropna()
                if v.empty:
                    continue
                off = (mi - (len(methods) - 1) / 2) * width
                ax.bar(xs[-1] + off, v.mean() * 100, width * 0.92,
                       yerr=(v.std(ddof=1) if len(v) > 1 else 0) * 100,
                       capsize=1.5, error_kw=dict(elinewidth=0.6),
                       color=STYLE[m]["color"],
                       hatch=BAR_HATCH[mi % len(BAR_HATCH)],
                       label=PLAIN_LABEL[m] if (gi == 0 and attack == "none") else None,
                       edgecolor="black", linewidth=0.4)
        ax.set_xticks(xs)
        ax.set_xticklabels(labels)
        ax.set_xlabel("Heterogeneity regime")
        ax.set_title(title, fontsize=8)
    axes[0].set_ylabel("Balanced accuracy (%)")
    legend(axes[0], ncol=5, above=True)
    save(fig, "heterogeneity", out_dir)


# ---------------------------------------------------------------------------
# 7. Trust separation
# ---------------------------------------------------------------------------
@figure("trust_separation",
        "Reputation assigned by the proposed rule to honest and to malicious "
        "hospitals over training, under label flipping with 20\\% adversaries. "
        "Separation between the two bands is what the rule depends on; where the "
        "bands overlap, exclusion cannot be both complete and free of false "
        "positives.")
def fig_trust_separation(df, out_dir):
    d = df[(df.suite == "main") & (df.attack == "labelflip") & (df.method == "hta")]
    if d.empty:
        print("skip trust_separation - no HTA runs")
        return
    honest, mal = {}, {}
    for p in d.path:
        with open(p, encoding="utf-8") as fh:
            r = json.load(fh)
        bad = set(r["malicious_hospitals"])
        for e in r["history"]:
            rep = e.get("scores", {}).get("reputation")
            if not rep:
                continue
            for h, v in rep.items():
                (mal if int(h) in bad else honest).setdefault(e["round"], []).append(v)
    if not honest:
        print("skip trust_separation - runs predate per-round score logging; rerun needed")
        return
    fig, ax = plt.subplots(figsize=(COL_W, 2.3))
    for data, lab, col, ls in ((honest, "Honest hospitals", "#4c72b0", "-"),
                               (mal, "Malicious hospitals", "#c44e52", "--")):
        if not data:
            continue
        x = np.array(sorted(data))
        mean = np.array([np.mean(data[r]) for r in x])
        sd = np.array([np.std(data[r]) for r in x])
        ax.plot(x, mean, color=col, ls=ls, lw=1.4, label=lab)
        ax.fill_between(x, mean - sd, mean + sd, color=col, alpha=0.15, lw=0)
    ax.set_xlabel("Communication round")
    ax.set_ylabel("Reputation $T_h$")
    legend(ax, ncol=1)
    save(fig, "trust_separation", out_dir)


# ---------------------------------------------------------------------------
# 8. Per-hospital fairness
# ---------------------------------------------------------------------------
@figure("per_hospital",
        "Accuracy of the final global model on each hospital's own case mix, under "
        "label flipping with 20\\% adversaries. A federation is only useful to a "
        "hospital that is served by the shared model, so the worst bar matters more "
        "than the mean.")
def fig_per_hospital(df, out_dir):
    d = df[(df.suite == "main") & (df.attack == "labelflip") &
           (df.method.isin(["fedavg", "multikrum", "hta"])) & (df.seed == 1)]
    if d.empty:
        print("skip per_hospital - no data")
        return
    fig, ax = plt.subplots(figsize=(COL_W, 2.3))
    methods = [m for m in ["fedavg", "multikrum", "hta"] if m in set(d.method)]
    width = 0.8 / len(methods)
    for mi, m in enumerate(methods):
        p = d[d.method == m].path.iloc[0]
        with open(p, encoding="utf-8") as fh:
            r = json.load(fh)
        acc = r.get("per_hospital_accuracy", {})
        if not acc:
            continue
        bad = set(r["malicious_hospitals"])
        hs = sorted(int(h) for h in acc)
        off = (mi - (len(methods) - 1) / 2) * width
        ax.bar([h + off for h in hs], [acc[str(h)] * 100 for h in hs], width * 0.92,
               color=STYLE[m]["color"], label=PLAIN_LABEL[m],
               hatch=BAR_HATCH[mi % len(BAR_HATCH)],
               edgecolor="black", linewidth=0.4)
        if mi == 0:
            for h in hs:
                if h in bad:
                    ax.axvspan(h - 0.45, h + 0.45, color="#c44e52", alpha=0.08, lw=0)
    ax.set_xlabel("Hospital (shaded: malicious)")
    ax.set_ylabel("Accuracy on own case mix (%)")
    legend(ax, ncol=4, above=True)
    save(fig, "per_hospital", out_dir)


# ---------------------------------------------------------------------------
# 9. Cost
# ---------------------------------------------------------------------------
@figure("cost",
        "Mean wall-clock time per communication round for each aggregation rule, "
        "on the ten-hospital DermaMNIST federation. All rules transmit the same "
        "number of parameters per round, so the difference is server-side "
        "computation alone.")
def fig_cost(df, out_dir):
    d = df[(df.suite == "main") & (df.round_time_s.notna())]
    if d.empty:
        print("skip cost - no data")
        return
    ms = [m for m in METHOD_ORDER if m in set(d.method)]
    means = [d[d.method == m].round_time_s.mean() for m in ms]
    sds = [d[d.method == m].round_time_s.std(ddof=1) for m in ms]
    fig, ax = plt.subplots(figsize=(COL_W, 2.2))
    ax.barh(range(len(ms)), means, xerr=sds, capsize=2,
            color=[STYLE[m]["color"] for m in ms], edgecolor="black", linewidth=0.3,
            error_kw=dict(elinewidth=0.6))
    ax.set_yticks(range(len(ms)))
    ax.set_yticklabels([PLAIN_LABEL[m] for m in ms])
    ax.invert_yaxis()
    ax.set_xlabel("Time per round (s)")
    save(fig, "cost", out_dir)


# ---------------------------------------------------------------------------
# 10. Ablation
# ---------------------------------------------------------------------------
ABL_LABEL = {"abl-nosim": "no similarity", "abl-nonorm": "no magnitude",
             "abl-noval": "no validation", "abl-noclip": "no clipping",
             "abl-noema": "no reputation memory"}


@figure("ablation",
        "Contribution of each trust signal, measured by removing it. Both a "
        "data-level attack (label flipping) and an update-level one (scaling) are "
        "shown, because a signal that is idle against one is decisive against the "
        "other.")
def fig_ablation(df, out_dir):
    d = df[df.suite == "ablation"]
    full = df[(df.suite == "main") & (df.method == "hta") &
              (df.attack.isin(["labelflip", "scaling"]))]
    if d.empty:
        print("skip ablation - no data")
        return
    attacks = [a for a in ["labelflip", "scaling"] if a in set(d.attack)]
    variants = ["full"] + [v for v in ABL_LABEL if v in set(d.tag)]
    fig, ax = plt.subplots(figsize=(COL_W, 2.4))
    width = 0.8 / len(attacks)
    for ai, a in enumerate(attacks):
        ys, es = [], []
        for v in variants:
            sel = full[full.attack == a] if v == "full" else \
                d[(d.tag == v) & (d.attack == a)]
            vals = sel.balanced_accuracy.dropna()
            ys.append(vals.mean() * 100 if len(vals) else np.nan)
            es.append((vals.std(ddof=1) if len(vals) > 1 else 0.0) * 100)
        off = (ai - (len(attacks) - 1) / 2) * width
        ax.bar(np.arange(len(variants)) + off, ys, width * 0.92, yerr=es, capsize=1.5,
               error_kw=dict(elinewidth=0.6), label=ATTACK_LABEL[a],
               hatch=BAR_HATCH[ai % len(BAR_HATCH)],
               edgecolor="black", linewidth=0.4)
    ax.set_xticks(range(len(variants)))
    ax.set_xticklabels(["full" if v == "full" else ABL_LABEL[v] for v in variants],
                       rotation=30, ha="right")
    ax.set_ylabel("Balanced accuracy (%)")
    legend(ax, ncol=2, above=True)
    save(fig, "ablation", out_dir)


# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-root", default=os.path.join(ROOT, "results"))
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "figures"))
    ap.add_argument("--only", nargs="*", default=None, choices=list(FIGS))
    args = ap.parse_args()

    setup()
    df = load_runs(args.results_root)
    if df.empty:
        print("no results under", args.results_root)
        return
    print(f"{len(df)} runs loaded")

    for name in (args.only or list(FIGS)):
        try:
            FIGS[name](df, args.out_dir)
        except Exception as exc:                      # a missing suite must not
            print(f"skip {name} - {type(exc).__name__}: {exc}")   # stop the rest

    cap = os.path.join(args.out_dir, "captions.tex")
    os.makedirs(args.out_dir, exist_ok=True)
    with open(cap, "w", encoding="utf-8", newline="\n") as fh:
        for name in FIGS:
            fh.write(f"%% figures/{name}.pdf\n"
                     f"\\caption{{{CAPTIONS[name]}}}\n"
                     f"\\label{{fig:{name}}}\n\n")
    print("wrote", os.path.relpath(cap, ROOT))


if __name__ == "__main__":
    main()
