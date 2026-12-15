"""Print, for each Results subsection, exactly the numbers that subsection needs.

    python experiments/findings.py                # everything available
    python experiments/findings.py --section B

The point is that no number in the manuscript should be transcribed by eye from
a LaTeX table.  Each block below corresponds to one subsection of §VI and states
the comparison in the form the prose has to make -- including, where the
proposed rule loses, saying so.  A section whose runs are missing prints what is
missing rather than a partial answer.
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from experiments.analyze import (ATTACK_LABEL, METHOD_ORDER, load_runs)  # noqa: E402

PLAIN = {"fedavg": "FedAvg", "fedprox": "FedProx", "median": "Coord. median",
         "trimmedmean": "Trimmed mean", "krum": "Krum", "multikrum": "Multi-Krum",
         "fltrust": "FLTrust", "hta": "HTA (proposed)"}
# Published centralized reference for the same cohort, for context only.
# Verified 2026-09-13 against Table 3 of MedMNIST v2 (Yang et al., Scientific
# Data 10:41, 2023), ResNet-18 at 28x28: DermaMNIST AUC 0.917 / ACC 0.735,
# PneumoniaMNIST AUC 0.944 / ACC 0.854.
CENTRALIZED = {"dermamnist": {"accuracy": 0.735, "roc_auc": 0.917},
               "pneumoniamnist": {"accuracy": 0.854, "roc_auc": 0.944}}


def ms(d: pd.DataFrame, col: str) -> Tuple[float, float, int]:
    v = d[col].dropna().to_numpy(dtype=float)
    if v.size == 0:
        return float("nan"), float("nan"), 0
    return v.mean(), (v.std(ddof=1) if v.size > 1 else 0.0), v.size


def pct(m: float, s: float) -> str:
    if np.isnan(m):
        return "--"
    return f"{m * 100:.1f} +/- {s * 100:.1f}"


def head(title: str) -> None:
    print("\n" + "=" * 74)
    print(title)
    print("=" * 74)


def rank(d: pd.DataFrame, col: str, higher_better: bool = True) -> List[Tuple]:
    """Methods ordered best-first on a metric, with mean, s.d. and n."""
    out = []
    for m in METHOD_ORDER:
        dm = d[d.method == m]
        if dm.empty:
            continue
        mean, sd, n = ms(dm, col)
        if not np.isnan(mean):
            out.append((m, mean, sd, n))
    return sorted(out, key=lambda r: -r[1] if higher_better else r[1])


def verdict(ranked: List[Tuple], target: str = "hta",
            higher_better: bool = True) -> str:
    """State plainly where the proposed rule stands, and whether it is separated
    from the next rule by more than the seed spread."""
    if not ranked:
        return "no data"
    names = [r[0] for r in ranked]
    if target not in names:
        return f"{target} absent"
    i = names.index(target)
    me = ranked[i]
    best = ranked[0]
    if i == 0:
        if len(ranked) == 1:
            return f"{PLAIN[target]} is the only rule present ({pct(me[1], me[2])})"
        nxt = ranked[1]
        gap = abs(me[1] - nxt[1]) * 100
        pooled = (me[2] + nxt[2]) * 100 / 2
        sep = "clear of" if gap > pooled else "INSIDE the seed spread of"
        return (f"BEST: {PLAIN[target]} {pct(me[1], me[2])} vs "
                f"{PLAIN[nxt[0]]} {pct(nxt[1], nxt[2])} "
                f"-- gap {gap:.1f} pts, {sep} the spread ({pooled:.1f})")
    gap = abs(best[1] - me[1]) * 100
    pooled = (me[2] + best[2]) * 100 / 2
    sep = "outside" if gap > pooled else "inside"
    return (f"LOSES: {PLAIN[target]} {pct(me[1], me[2])} is rank {i + 1}; "
            f"{PLAIN[best[0]]} leads with {pct(best[1], best[2])} "
            f"-- gap {gap:.1f} pts, {sep} the spread ({pooled:.1f})")


def table(d: pd.DataFrame, col: str, higher_better: bool = True) -> None:
    for m, mean, sd, n in rank(d, col, higher_better):
        print(f"    {PLAIN[m]:<18s} {pct(mean, sd):>14s}   (n={n})")


# ---------------------------------------------------------------------------
def sec_A(df) -> None:
    head("VI-A  Heterogeneity alone (RQ1)")
    d = pd.concat([df[df.suite == "heterogeneity"],
                   df[(df.suite == "main") & (df.attack == "labelflip")]],
                  ignore_index=True)
    if d.empty:
        print("  MISSING: heterogeneity suite")
        return
    regimes = [("iid", None, "IID"), ("noniid", 1.0, "alpha=1.0"),
               ("noniid", 0.5, "alpha=0.5"), ("noniid", 0.1, "alpha=0.1"),
               ("quantity", None, "quantity skew")]
    print("  Balanced accuracy by regime (all rules pooled, then FedAvg alone):")
    for dist, a, lab in regimes:
        sel = d[d.distribution == dist]
        if a is not None:
            sel = sel[np.isclose(sel.dirichlet_alpha, a)]
        if sel.empty:
            continue
        fa = sel[sel.method == "fedavg"]
        print(f"    {lab:<16s} all {pct(*ms(sel, 'balanced_accuracy')[:2]):>14s}"
              f"   FedAvg {pct(*ms(fa, 'balanced_accuracy')[:2]):>14s}")
    iid = d[d.distribution == "iid"]
    sev = d[(d.distribution == "noniid") & (np.isclose(d.dirichlet_alpha, 0.1))]
    if not iid.empty and not sev.empty:
        drop = (ms(iid, "balanced_accuracy")[0] - ms(sev, "balanced_accuracy")[0]) * 100
        print(f"\n  H1 (heterogeneity degrades FL): IID -> alpha=0.1 costs "
              f"{drop:.1f} points of balanced accuracy across all rules.")
        print(f"  H1 {'SUPPORTED' if drop > 0 else 'NOT SUPPORTED'}")


def sec_B(df) -> None:
    head("VI-B  Attacks and defences (RQ2, RQ3)")
    d = df[df.suite == "main"]
    if d.empty:
        print("  MISSING: main suite")
        return
    clean = d[d.attack == "none"]
    for a in ["none", "labelflip", "signflip", "scaling", "backdoor"]:
        da = d[d.attack == a]
        if da.empty:
            continue
        print(f"\n  --- {ATTACK_LABEL[a]} ---")
        print("  balanced accuracy:")
        table(da, "balanced_accuracy")
        print("  " + verdict(rank(da, "balanced_accuracy")))
        if a != "none":
            print("  attack success rate (lower better):")
            table(da, "asr", higher_better=False)
            print("  " + verdict(rank(da, "asr", False), higher_better=False))
    # H2: do adversaries hurt at all?
    if not clean.empty:
        atk = d[d.attack != "none"]
        gap = (ms(clean, "balanced_accuracy")[0] - ms(atk, "balanced_accuracy")[0]) * 100
        print(f"\n  H2 (adversaries degrade the model): clean minus attacked = "
              f"{gap:.1f} points.  H2 {'SUPPORTED' if gap > 0 else 'NOT SUPPORTED'}")
        fa = d[(d.method == "fedavg")]
        ht = d[(d.method == "hta")]
        g3 = (ms(ht[ht.attack != 'none'], "balanced_accuracy")[0]
              - ms(fa[fa.attack != 'none'], "balanced_accuracy")[0]) * 100
        print(f"  H3 (trust-aware beats FedAvg under attack): {g3:+.1f} points.  "
              f"H3 {'SUPPORTED' if g3 > 0 else 'NOT SUPPORTED'}")


def sec_C(df) -> None:
    head("VI-C  Cost of protection when no one attacks (RQ4)")
    d = df[(df.suite == "main") & (df.attack == "none")]
    if d.empty:
        print("  MISSING: attack-free runs")
        return
    print("  balanced accuracy, no adversary:")
    table(d, "balanced_accuracy")
    fa = ms(d[d.method == "fedavg"], "balanced_accuracy")
    print("\n  Cost relative to FedAvg (negative = the rule charges a premium):")
    for m, mean, sd, _ in rank(d, "balanced_accuracy"):
        if m != "fedavg":
            print(f"    {PLAIN[m]:<18s} {(mean - fa[0]) * 100:+6.1f} pts")
    ht = ms(d[d.method == "hta"], "balanced_accuracy")
    if not np.isnan(ht[0]):
        diff = (ht[0] - fa[0]) * 100
        print(f"\n  H4 (robustness without excessive clean-accuracy loss): "
              f"HTA vs FedAvg {diff:+.1f} pts.  "
              f"H4 {'SUPPORTED' if diff > -2.0 else 'NOT SUPPORTED'} "
              f"(threshold: no worse than 2 points)")
    # Context against the published centralized reference.
    ds = d.dataset.iloc[0]
    ref = CENTRALIZED.get(ds)
    if ref:
        acc = ms(d[d.method == "fedavg"], "accuracy")
        auc = ms(d[d.method == "fedavg"], "roc_auc")
        print(f"\n  Context -- centralized reference for {ds} "
              f"(MedMNIST v2 Table 3, ResNet-18 @28, verified):")
        print(f"    accuracy  federated {pct(acc[0], acc[1])}  vs centralized "
              f"{ref['accuracy'] * 100:.1f}")
        print(f"    ROC-AUC   federated {pct(auc[0], auc[1])}  vs centralized "
              f"{ref['roc_auc'] * 100:.1f}")


def sec_D(df) -> None:
    head("VI-D  Adversary fraction, scale and collusion (RQ5)")
    r = pd.concat([df[df.suite == "ratio"],
                   df[(df.suite == "main") & (df.attack == "labelflip")]],
                  ignore_index=True)
    if not r.empty:
        print("  Balanced accuracy by malicious fraction:")
        for f in sorted(r.malicious_fraction.unique()):
            sel = r[np.isclose(r.malicious_fraction, f)]
            ht = sel[sel.method == "hta"]
            print(f"    rho={f:.0%}  all {pct(*ms(sel, 'balanced_accuracy')[:2]):>14s}"
                  f"   HTA {pct(*ms(ht, 'balanced_accuracy')[:2]):>14s}")
        hi = r[r.malicious_fraction >= 0.3]
        if not hi.empty:
            print("\n  At 30% adversaries: " + verdict(rank(hi, "balanced_accuracy")))
            print("  H5 (competitive as the adversary fraction rises): see above.")
    s = df[df.suite == "scale"]
    if not s.empty:
        print("\n  Balanced accuracy by federation size:")
        for n in sorted(s.n_hospitals.unique()):
            sel = s[s.n_hospitals == n]
            print(f"    H={n:<3d} " + verdict(rank(sel, "balanced_accuracy")))
    a = df[df.suite == "advanced"]
    if not a.empty:
        for atk in sorted(a.attack.unique()):
            sel = a[a.attack == atk]
            print(f"\n  {ATTACK_LABEL.get(atk, atk)}:")
            table(sel, "balanced_accuracy")
            print("  " + verdict(rank(sel, "balanced_accuracy")))


def sec_E(df) -> None:
    head("VI-E  Detection quality")
    d = df[(df.suite == "main") & (df.attack != "none")]
    d = d[d.method.isin(["krum", "multikrum", "fltrust", "hta"])]
    if d.empty:
        print("  MISSING")
        return
    print("  Detection rate and false-positive rate must be read together:")
    for m in ["krum", "multikrum", "fltrust", "hta"]:
        dm = d[d.method == m]
        if dm.empty:
            continue
        dr, fp = ms(dm, "detection_rate"), ms(dm, "fpr")
        wt = ms(dm, "weight_on_malicious")
        print(f"    {PLAIN[m]:<18s} DR {pct(dr[0], dr[1]):>14s}   "
              f"FPR {pct(fp[0], fp[1]):>14s}   weight on adversary {pct(wt[0], wt[1]):>14s}")


def sec_F(df) -> None:
    head("VI-F  Fairness across hospitals")
    d = df[(df.suite == "main") & (df.attack == "labelflip")]
    if d.empty:
        print("  MISSING")
        return
    print("  Mean / worst-served hospital accuracy, and spread:")
    for m in METHOD_ORDER:
        dm = d[d.method == m]
        if dm.empty:
            continue
        mean, mn = ms(dm, "hosp_acc_mean"), ms(dm, "hosp_acc_min")
        print(f"    {PLAIN[m]:<18s} mean {pct(mean[0], mean[1]):>14s}   "
              f"worst {pct(mn[0], mn[1]):>14s}")
    print("\n  " + verdict(rank(d, "hosp_acc_min")) + "   [worst-served hospital]")


def sec_G(df) -> None:
    head("VI-G  Ablation")
    d = df[df.suite == "ablation"]
    if d.empty:
        print("  MISSING: ablation suite")
        return
    # Matched seeds, as analyze.py's table does.  The ablation runs two seeds
    # and the main grid three, so an unrestricted baseline compares a two-seed
    # variant against a three-seed full rule -- which reversed the sign of
    # three of the five arms and made removing a signal look like a gain.
    seeds = set(d.seed.unique())
    full = df[(df.suite == "main") & (df.method == "hta") & (df.seed.isin(seeds))]
    labels = {"abl-nosim": "no similarity", "abl-nonorm": "no magnitude",
              "abl-noval": "no validation", "abl-noclip": "no clipping",
              "abl-noema": "no reputation memory"}
    for atk in sorted(d.attack.unique()):
        print(f"\n  --- {ATTACK_LABEL.get(atk, atk)} ---")
        base = ms(full[full.attack == atk], "balanced_accuracy")
        print(f"    {'full rule':<24s} {pct(base[0], base[1]):>14s}")
        for tag, lab in labels.items():
            sel = d[(d.tag == tag) & (d.attack == atk)]
            if sel.empty:
                continue
            v = ms(sel, "balanced_accuracy")
            delta = (v[0] - base[0]) * 100 if not np.isnan(base[0]) else float("nan")
            flag = "  <- carries the result" if delta < -2 else (
                "  <- contributes nothing here" if abs(delta) < 1 else "")
            print(f"    {lab:<24s} {pct(v[0], v[1]):>14s}  ({delta:+5.1f}){flag}")


def sec_H(df) -> None:
    head("VI-H  Transfer to a second modality")
    d = df[df.suite == "pneumonia"]
    if d.empty:
        print("  MISSING: pneumonia suite")
        return
    for atk in sorted(d.attack.unique()):
        sel = d[d.attack == atk]
        print(f"\n  --- {ATTACK_LABEL.get(atk, atk)} ---")
        table(sel, "balanced_accuracy")
        print("  " + verdict(rank(sel, "balanced_accuracy")))


def sec_I(df) -> None:
    head("VI-I  Cost (RQ6)")
    d = df[df.suite == "main"]
    if d.empty:
        print("  MISSING")
        return
    print("  Mean seconds per round (all rules send the same parameters):")
    for m, mean, sd, _ in rank(d, "round_time_s", higher_better=False):
        print(f"    {PLAIN[m]:<18s} {mean:7.1f} +/- {sd:.1f} s")
    npar = d.n_params.dropna()
    if len(npar):
        print(f"\n  Parameters per update: {int(npar.iloc[0]):,}")


SECTIONS = {"A": sec_A, "B": sec_B, "C": sec_C, "D": sec_D,
            "E": sec_E, "F": sec_F, "G": sec_G, "H": sec_H, "I": sec_I}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-root", default=os.path.join(ROOT, "results"))
    ap.add_argument("--section", nargs="*", default=None, choices=list(SECTIONS))
    args = ap.parse_args()

    df = load_runs(args.results_root)
    if df.empty:
        print("no results under", args.results_root)
        return
    print(f"{len(df)} runs loaded")
    print(df.groupby("suite").size().to_string())
    for s in (args.section or list(SECTIONS)):
        SECTIONS[s](df)
    print("\n" + "=" * 74)
    print("Every number above carries its seed spread.  A difference smaller than"
          "\nthe spread is not a result -- write it as 'comparable', not as a win.")


if __name__ == "__main__":
    main()
