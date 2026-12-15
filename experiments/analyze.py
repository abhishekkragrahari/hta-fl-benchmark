"""Aggregate result JSONs into a tidy CSV and the paper's LaTeX tables.

    python experiments/analyze.py               # every suite under results/
    python experiments/analyze.py --suites main
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

METHOD_ORDER = ["fedavg", "fedprox", "median", "trimmedmean", "krum",
                "multikrum", "bulyan", "rfa", "fltrust", "flame", "deepsight", "hta"]
METHOD_LABEL = {
    "fedavg": "FedAvg",
    "fedprox": "FedProx",
    "median": "Coord. Median",
    "trimmedmean": "Trimmed Mean",
    "krum": "Krum",
    "multikrum": "Multi-Krum",
    "bulyan": "Bulyan",
    "rfa": "RFA",
    "fltrust": "FLTrust",
    "flame": "FLAME",
    "deepsight": "DeepSight",
    # Not "(proposed)": the revised paper treats HTA as an investigated rule,
    # not a recommended one (reviewer 1).
    "hta": "HTA",
}
ATTACK_ORDER = ["none", "labelflip", "signflip", "scaling", "backdoor", "alie", "ipm",
                "adaptive"]
ATTACK_LABEL = {
    "none": "No attack", "labelflip": "Label flip", "signflip": "Sign flip",
    "scaling": "Scaling", "backdoor": "Backdoor", "alie": "ALIE", "ipm": "IPM",
    "adaptive": "Adaptive",
}
# Rules that name individual hospitals, so detection quality is defined for them.
DETECTORS = ["krum", "multikrum", "bulyan", "fltrust", "flame", "deepsight", "hta"]

# Spread reported in every table: half-width of a 95% t-interval over seeds
# (reviewer 1).  "sd" restores v1.0's mean +- standard deviation.
SPREAD = "ci95"


def method_of(cfg: Dict) -> str:
    if cfg["aggregator"] == "fedavg" and cfg.get("prox_mu", 0) > 0:
        return "fedprox"
    return cfg["aggregator"]


def load_runs(results_root: str, suites: Optional[List[str]] = None) -> pd.DataFrame:
    rows = []
    for path in sorted(glob.glob(os.path.join(results_root, "*", "*.json"))):
        suite = os.path.basename(os.path.dirname(path))
        if suites and suite not in suites:
            continue
        with open(path, encoding="utf-8") as fh:
            r = json.load(fh)
        c = r["config"]
        m = r.get("mean_last3", {})
        f = r.get("final", {})
        det = r.get("detection", {})
        rows.append({
            "suite": suite, "run": r["run_name"], "method": method_of(c),
            "attack": c["attack"], "dataset": c["dataset"],
            "n_hospitals": c["n_hospitals"],
            "distribution": c["distribution"],
            "dirichlet_alpha": c["dirichlet_alpha"],
            "malicious_fraction": c["malicious_fraction"],
            "seed": c["seed"], "tag": c.get("tag", ""),
            # clinical
            "accuracy": m.get("accuracy"),
            "balanced_accuracy": m.get("balanced_accuracy"),
            "f1_macro": m.get("f1_macro"),
            "f1_weighted": m.get("f1_weighted"),
            "sensitivity": m.get("sensitivity_macro"),
            "specificity": m.get("specificity_macro"),
            "worst_class_recall": m.get("worst_class_recall"),
            "roc_auc": m.get("roc_auc"),
            "best_balanced_accuracy": r.get("best_balanced_accuracy"),
            # security
            "asr": m.get("asr"),
            "detection_rate": det.get("detection_rate"),
            "fpr": det.get("false_positive_rate"),
            "weight_on_malicious": r.get("weight_on_malicious_mean"),
            # fairness
            "hosp_acc_mean": f.get("hospital_acc_mean"),
            "hosp_acc_min": f.get("hospital_acc_min"),
            "hosp_acc_std": f.get("hospital_acc_std"),
            "hosp_acc_gap": f.get("hospital_acc_gap"),
            # cost
            "round_time_s": r.get("mean_round_time_s"),
            "wall_time_s": r.get("wall_time_s"),
            "n_params": r.get("n_params"),
            "size_min": r.get("partition", {}).get("size_min"),
            "size_max": r.get("partition", {}).get("size_max"),
            "classes_for_90pct": r.get("partition", {}).get("classes_for_90pct_mean"),
            "adversary_source_samples": r.get("adversary_source_samples"),
            "n_adversaries": len(r.get("malicious_hospitals", [])),
            "size_inflation": c.get("size_inflation", 1.0),
            "adaptive_period": c.get("adaptive_period", 1),
            "path": path,
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
def fmt(mean, std, pct: bool = True, nd: int = 1) -> str:
    if mean is None or (isinstance(mean, float) and np.isnan(mean)):
        return "--"
    scale = 100.0 if pct else 1.0
    return f"{mean * scale:.{nd}f}\\,$\\pm$\\,{std * scale:.{nd}f}"


def agg(df: pd.DataFrame, col: str):
    """Mean over seeds and the spread named by SPREAD."""
    if df.empty or col not in df or df[col].isna().all():
        return np.nan, np.nan
    v = df[col].dropna().to_numpy(dtype=float)
    if v.size < 2:
        return v.mean(), 0.0
    sd = v.std(ddof=1)
    if SPREAD == "sd":
        return v.mean(), sd
    from scipy import stats
    return v.mean(), float(stats.t.ppf(0.975, v.size - 1) * sd / np.sqrt(v.size))


def tabular(header: List[str], rows: List[List[str]], align: str) -> str:
    out = ["\\begin{tabular}{" + align + "}", "\\toprule",
           " & ".join(header) + " \\\\", "\\midrule"]
    out += [" & ".join(r) + " \\\\" for r in rows]
    out += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(out)


def write(path: str, body: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(body + "\n")
    print("wrote", os.path.relpath(path, ROOT))


# --------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------
def table_main(df, metric: str, out: str, nd: int = 1) -> None:
    d = df[(df.suite == "main")]
    if d.empty:
        return
    attacks = [a for a in ATTACK_ORDER if a in set(d.attack)]
    rows = []
    for m in METHOD_ORDER:
        dm = d[d.method == m]
        if dm.empty:
            continue
        rows.append([METHOD_LABEL[m]] +
                    [fmt(*agg(dm[dm.attack == a], metric), nd=nd) for a in attacks])
    write(out, tabular(["Aggregation rule"] + [ATTACK_LABEL[a] for a in attacks],
                       rows, "l" + "c" * len(attacks)))


def table_clinical(df, out: str) -> None:
    """Clinical metric panel for the clean and the targeted-attack setting."""
    d = df[df.suite == "main"]
    if d.empty:
        return
    cols = [("balanced_accuracy", "Bal.\\ acc."), ("f1_macro", "Macro $F_1$"),
            ("sensitivity", "Sens."), ("specificity", "Spec."),
            ("worst_class_recall", "Worst-class rec.")]
    rows = []
    for m in METHOD_ORDER:
        dm = d[(d.method == m) & (d.attack == "labelflip")]
        dc = d[(d.method == m) & (d.attack == "none")]
        if dm.empty and dc.empty:
            continue
        cells = [METHOD_LABEL[m]]
        for col, _ in cols:
            cells.append(fmt(*agg(dc, col)))
            cells.append(fmt(*agg(dm, col)))
        rows.append(cells)
    header = ["Rule"] + [f"\\multicolumn{{2}}{{c}}{{{lab}}}" for _, lab in cols]
    sub = [""] + ["clean", "attack"] * len(cols)
    write(out, tabular(header, [sub] + rows, "l" + "cc" * len(cols)))


def table_detection(df, out: str) -> None:
    d = df[(df.suite == "main") & (df.attack != "none") & (df.method.isin(DETECTORS))]
    if d.empty:
        return
    attacks = [a for a in ATTACK_ORDER if a != "none" and a in set(d.attack)]
    rows = []
    for m in DETECTORS:
        dm = d[d.method == m]
        if dm.empty:
            continue
        cells = [METHOD_LABEL[m]]
        for a in attacks:
            da = dm[dm.attack == a]
            cells.append(fmt(*agg(da, "detection_rate")))
            cells.append(fmt(*agg(da, "fpr")))
        rows.append(cells)
    header = ["Rule"] + [f"\\multicolumn{{2}}{{c}}{{{ATTACK_LABEL[a]}}}" for a in attacks]
    sub = [""] + ["DR", "FPR"] * len(attacks)
    write(out, tabular(header, [sub] + rows, "l" + "cc" * len(attacks)))


def table_weight(df, out: str) -> None:
    d = df[(df.suite == "main") & (df.attack != "none")]
    if d.empty:
        return
    attacks = [a for a in ATTACK_ORDER if a != "none" and a in set(d.attack)]
    rows = []
    for m in METHOD_ORDER:
        dm = d[d.method == m]
        if dm.empty:
            continue
        rows.append([METHOD_LABEL[m]] +
                    [fmt(*agg(dm[dm.attack == a], "weight_on_malicious")) for a in attacks])
    write(out, tabular(["Aggregation rule"] + [ATTACK_LABEL[a] for a in attacks],
                       rows, "l" + "c" * len(attacks)))


def table_fairness(df, out: str) -> None:
    """Does the federation serve its worst-off hospital, not just the average?"""
    d = df[df.suite == "main"]
    if d.empty:
        return
    rows = []
    for m in METHOD_ORDER:
        for a, lab in (("none", "clean"), ("labelflip", "attack")):
            dm = d[(d.method == m) & (d.attack == a)]
            if dm.empty:
                continue
            rows.append([METHOD_LABEL[m] if a == "none" else "", lab,
                         fmt(*agg(dm, "hosp_acc_mean")),
                         fmt(*agg(dm, "hosp_acc_min")),
                         fmt(*agg(dm, "hosp_acc_gap"))])
    write(out, tabular(["Rule", "Setting", "Mean", "Worst hospital", "Spread"],
                       rows, "llccc"))


def table_heterogeneity(df, out: str, attack: str = "labelflip") -> None:
    """Balanced accuracy across heterogeneity regimes, for one attack arm.

    attack='none' is heterogeneity alone; v1.0 reported only the label-flip
    arm under that name (reviewers 2 and 3).
    """
    d = df[(df.suite == "heterogeneity") & (df.attack == attack)]
    if d.empty:
        return
    mid = df[(df.suite == "main") & (df.attack == attack)]
    d = pd.concat([mid, d], ignore_index=True)

    def key(r):
        if r["distribution"] == "iid":
            return (0, "IID")
        if r["distribution"] == "quantity":
            return (4, "Quantity skew")
        a = r["dirichlet_alpha"]
        return ({1.0: 1, 0.5: 2, 0.1: 3}.get(a, 9), f"$\\alpha={a:g}$")

    d = d.copy()
    d["_ord"], d["_lab"] = zip(*d.apply(key, axis=1))
    cols = [lab for _, lab in sorted({(o, l) for o, l in zip(d._ord, d._lab)})]
    rows = []
    for m in METHOD_ORDER:
        dm = d[d.method == m]
        if dm.empty:
            continue
        rows.append([METHOD_LABEL[m]] +
                    [fmt(*agg(dm[dm._lab == c], "balanced_accuracy")) for c in cols])
    write(out, tabular(["Rule"] + cols, rows, "l" + "c" * len(cols)))


def table_ratio(df, out: str) -> None:
    d = df[df.suite == "ratio"]
    if d.empty:
        return
    mid = df[(df.suite == "main") & (df.attack == "labelflip")]
    d = pd.concat([mid, d], ignore_index=True)
    fracs = sorted(d.malicious_fraction.unique())
    rows = []
    for m in METHOD_ORDER:
        dm = d[d.method == m]
        if dm.empty:
            continue
        cells = [METHOD_LABEL[m]]
        for f in fracs:
            df_ = dm[dm.malicious_fraction == f]
            cells.append(fmt(*agg(df_, "balanced_accuracy")))
            cells.append(fmt(*agg(df_, "asr")))
        rows.append(cells)
    header = ["Rule"] + [f"\\multicolumn{{2}}{{c}}{{{int(f*100)}\\%}}" for f in fracs]
    sub = [""] + ["Bal.", "ASR"] * len(fracs)
    write(out, tabular(header, [sub] + rows, "l" + "cc" * len(fracs)))


def table_scale(df, out: str) -> None:
    d = df[df.suite == "scale"]
    if d.empty:
        return
    mid = df[(df.suite == "main") & (df.attack == "labelflip")]
    d = pd.concat([mid, d], ignore_index=True)
    sizes = sorted(d.n_hospitals.unique())
    rows = []
    for m in METHOD_ORDER:
        dm = d[d.method == m]
        if dm.empty:
            continue
        rows.append([METHOD_LABEL[m]] +
                    [fmt(*agg(dm[dm.n_hospitals == n], "balanced_accuracy")) for n in sizes])
    write(out, tabular(["Rule"] + [f"{n} hospitals" for n in sizes],
                       rows, "l" + "c" * len(sizes)))


def table_ablation(df, out: str) -> None:
    d = df[df.suite == "ablation"]
    if d.empty:
        return
    seeds = sorted(d.seed.unique())
    full = df[(df.suite == "main") & (df.method == "hta")
              & (df.attack.isin(set(d.attack))) & (df.seed.isin(seeds))].copy()
    full["tag"] = "abl-full"
    d = pd.concat([full, d], ignore_index=True)
    labels = {
        "abl-full": "HTA (full)",
        "abl-nosim": "w/o directional agreement",
        "abl-nonorm": "w/o magnitude plausibility",
        "abl-noval": "w/o root-set validation",
        "abl-noclip": "w/o norm clipping",
        "abl-noema": "w/o reputation memory",
        "abl-nonorm-noclip": "w/o magnitude and clipping",
        "abl-simrep": "agreement + reputation only",
    }
    attacks = [a for a in ATTACK_ORDER if a in set(d.attack)]
    rows = []
    for tag, lab in labels.items():
        dm = d[d.tag == tag]
        if dm.empty:
            continue
        cells = [lab]
        for a in attacks:
            da = dm[dm.attack == a]
            cells.append(fmt(*agg(da, "balanced_accuracy")))
            cells.append(fmt(*agg(da, "asr")))
        rows.append(cells)
    header = ["Variant"] + [f"\\multicolumn{{2}}{{c}}{{{ATTACK_LABEL[a]}}}" for a in attacks]
    sub = [""] + ["Bal.\\ acc.", "ASR"] * len(attacks)
    write(out, tabular(header, [sub] + rows, "l" + "cc" * len(attacks)))


def table_pneumonia(df, out: str) -> None:
    d = df[df.suite == "pneumonia"]
    if d.empty:
        return
    attacks = [a for a in ATTACK_ORDER if a in set(d.attack)]
    rows = []
    for m in METHOD_ORDER:
        dm = d[d.method == m]
        if dm.empty:
            continue
        cells = [METHOD_LABEL[m]]
        for a in attacks:
            da = dm[dm.attack == a]
            cells.append(fmt(*agg(da, "balanced_accuracy")))
            cells.append(fmt(*agg(da, "asr")))
        rows.append(cells)
    header = ["Rule"] + [f"\\multicolumn{{2}}{{c}}{{{ATTACK_LABEL[a]}}}" for a in attacks]
    sub = [""] + ["Bal.\\ acc.", "ASR"] * len(attacks)
    write(out, tabular(header, [sub] + rows, "l" + "cc" * len(attacks)))


def table_cost(df, out: str) -> None:
    d = df[(df.suite == "main")]
    if d.empty:
        return
    rows, base = [], None
    for m in METHOD_ORDER:
        dm = d[d.method == m]
        if dm.empty:
            continue
        t, ts = agg(dm, "round_time_s", )
        if m == "fedavg":
            base = t
        clean = dm[dm.attack == "none"]
        rows.append([
            METHOD_LABEL[m],
            f"{t:.1f}\\,$\\pm$\\,{ts:.1f}",
            f"{t / base:.2f}$\\times$" if base else "--",
            fmt(*agg(clean, "balanced_accuracy")),
        ])
    write(out, tabular(["Aggregation rule", "Round time (s)", "Overhead",
                        "Clean bal.\\ acc.\\ (\\%)"], rows, "lccc"))


def paired_tests(df: pd.DataFrame, suite: str = "main", ref: str = "hta",
                 metric: str = "balanced_accuracy") -> pd.DataFrame:
    """HTA minus each baseline, paired by seed, with Holm correction.

    Runs that share a seed share the partition, the adversaries and the data
    order, so the seed is the natural pairing unit.  With five seeds an exact
    Wilcoxon signed-rank test cannot reach p < 0.05 (its smallest two-sided p
    is 0.0625), so the paired t-test is primary and Wilcoxon is reported for
    completeness.  Holm's correction is applied across all baselines and
    attacks of the suite at once.
    """
    from scipy import stats

    d = df[df.suite == suite]
    out = []
    for a in [x for x in ATTACK_ORDER if x in set(d.attack)]:
        o = d[(d.method == ref) & (d.attack == a)].set_index("seed")[metric]
        for m in METHOD_ORDER:
            if m == ref:
                continue
            b = d[(d.method == m) & (d.attack == a)].set_index("seed")[metric]
            seeds = sorted(set(o.dropna().index) & set(b.dropna().index))
            if len(seeds) < 3:
                continue
            diff = (o.loc[seeds] - b.loc[seeds]).to_numpy(dtype=float)
            sd = diff.std(ddof=1)
            half = stats.t.ppf(0.975, len(diff) - 1) * sd / np.sqrt(len(diff))
            p_t = float(stats.ttest_1samp(diff, 0.0).pvalue) if sd > 0 else 1.0
            p_w = float(stats.wilcoxon(diff).pvalue) if np.any(diff != 0) else 1.0
            out.append({"attack": a, "baseline": m, "n": len(diff),
                        "diff": diff.mean(), "ci_lo": diff.mean() - half,
                        "ci_hi": diff.mean() + half, "p_t": p_t, "p_wilcoxon": p_w})
    res = pd.DataFrame(out)
    if res.empty:
        return res
    # Holm step-down over the whole family.
    order = np.argsort(res.p_t.to_numpy())
    k = len(order)
    adj, running = np.empty(k), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (k - rank) * res.p_t.iloc[i]))
        adj[i] = running
    res["p_holm"] = adj
    return res


def table_significance(df, out: str) -> None:
    """HTA minus each baseline: mean paired difference, 95% CI, Holm-marked."""
    res = paired_tests(df)
    if res.empty:
        return
    res.to_csv(os.path.splitext(out)[0] + ".csv", index=False)
    attacks = [a for a in ATTACK_ORDER if a in set(res.attack)]
    rows = []
    for m in METHOD_ORDER:
        r = res[res.baseline == m]
        if r.empty:
            continue
        cells = [METHOD_LABEL[m]]
        for a in attacks:
            x = r[r.attack == a]
            if x.empty:
                cells.append("--")
                continue
            x = x.iloc[0]
            mark = "$^{*}$" if x.p_holm < 0.05 else ""
            cells.append(f"{100 * x['diff']:+.1f} "
                         f"[{100 * x.ci_lo:+.1f}, {100 * x.ci_hi:+.1f}]{mark}")
        rows.append(cells)
    write(out, tabular(["Baseline"] + [ATTACK_LABEL[a] for a in attacks], rows,
                       "l" + "c" * len(attacks)))


def table_adaptive(df, out: str) -> None:
    """The attack built against HTA, its on-off variant, and n_h inflation."""
    d = df[df.suite == "adaptive"]
    if d.empty:
        return
    variants = [("", "Every round"), ("onoff", "On-off"), ("size5", "Inflated $n_h$")]
    rows = []
    for m in METHOD_ORDER:
        dm = d[d.method == m]
        if dm.empty:
            continue
        cells = [METHOD_LABEL[m]]
        for tag, _ in variants:
            dv = dm[dm.tag == tag]
            cells += [fmt(*agg(dv, "balanced_accuracy")), fmt(*agg(dv, "asr")),
                      fmt(*agg(dv, "weight_on_malicious"))]
        rows.append(cells)
    header = ["Rule"] + [f"\\multicolumn{{3}}{{c}}{{{lab}}}" for _, lab in variants]
    sub = [""] + ["Bal.", "ASR", "Wt.\\ adv."] * len(variants)
    write(out, tabular(header, [sub] + rows, "l" + "ccc" * len(variants)))


def table_centralized(df, out: str) -> None:
    """The same CNN trained centrally, against FedAvg and HTA with no attack."""
    rows = []
    cols = [("accuracy", "Acc."), ("balanced_accuracy", "Bal.\\ acc."),
            ("worst_class_recall", "Worst-class rec."), ("roc_auc", "ROC-AUC")]
    for ds in ["dermamnist", "pneumoniamnist"]:
        central = df[(df.suite == "centralized") & (df.dataset == ds)]
        if central.empty:
            continue
        name = {"dermamnist": "DermaMNIST", "pneumoniamnist": "PneumoniaMNIST"}[ds]
        fed_suite = "main" if ds == "dermamnist" else "pneumonia"
        sets = [("Centralized", central)]
        for m in ("fedavg", "hta"):
            sets.append((f"{METHOD_LABEL[m]} ($H=10$)",
                         df[(df.suite == fed_suite) & (df.method == m)
                            & (df.attack == "none")]))
        for lab, dd in sets:
            rows.append([name if lab == "Centralized" else "", lab] +
                        [fmt(*agg(dd, c)) for c, _ in cols])
    if rows:
        write(out, tabular(["Cohort", "Training"] + [l for _, l in cols], rows,
                           "ll" + "c" * len(cols)))


def table_root(df, out: str) -> None:
    """Class composition of the server's reference cohort, per dataset (R2.7)."""
    rows = []
    for ds in sorted(set(df.dataset)):
        paths = df[(df.dataset == ds) & (df.n_hospitals == 10)].path
        counts = []
        for p in paths:
            with open(p, encoding="utf-8") as fh:
                rc = json.load(fh).get("root_class_counts")
            if rc:
                counts.append(rc)
        if not counts:
            continue
        c = np.array(counts)
        cells = [f"{c[:, k].min()}--{c[:, k].max()}" for k in range(c.shape[1])]
        rows.append([ds, str(int(c.sum(axis=1)[0]))] + cells)
    if rows:
        width = max(len(r) for r in rows)
        rows = [r + ["--"] * (width - len(r)) for r in rows]
        write(out, tabular(["Cohort", "$|D_{\\mathrm{root}}|$"] +
                           [f"C{k}" for k in range(width - 2)], rows,
                           "lc" + "c" * (width - 2)))


def table_data(df, out: str) -> None:
    """Cohort and partition statistics, read off the runs themselves.

    Taking these from the result records rather than from the dataset
    documentation means the table cannot drift away from what was actually
    trained on.
    """
    rows = []
    for ds in sorted(set(df.dataset)):
        d = df[(df.dataset == ds) & (df.n_hospitals == 10) &
               (df.distribution == "noniid") & np.isclose(df.dirichlet_alpha, 0.5)]
        if d.empty:
            d = df[df.dataset == ds]
        one = d.iloc[0]
        with open(one["path"], encoding="utf-8") as fh:
            r = json.load(fh)
        p = r["partition"]
        sizes = p.get("hospital_sizes", [])
        rows.append([
            {"dermamnist": "DermaMNIST", "pneumoniamnist": "PneumoniaMNIST"}.get(ds, ds),
            str(int(sum(sizes))) if sizes else "--",
            str(len(r.get("confusion_matrix", [])) or "--"),
            f"{p['size_min']}--{p['size_max']}",
            f"{p['size_mean']:.0f}",
            f"{p['classes_present_mean']:.1f}",
            f"{p['classes_for_90pct_mean']:.1f}",
        ])
    write(out, tabular(
        ["Cohort", "Train", "Classes", "Per-hosp.\\ range", "Mean",
         "Cls./hosp.", "Cls.\\ for 90\\%"],
        rows, "lcccccc"))


# Hyperparameters worth stating in the paper, and where each lives in a config.
_HYPER = [
    ("Hospitals $H$", "n_hospitals", "{:d}"),
    ("Participation per round", "participation", "{:.0%}"),
    ("Communication rounds $T$", "rounds", "{:d}"),
    ("Local epochs $E$", "local_epochs", "{:d}"),
    ("Batch size", "batch_size", "{:d}"),
    ("Learning rate", "lr", "{:g}"),
    ("Momentum", "momentum", "{:g}"),
    ("Weight decay", "weight_decay", "{:g}"),
    ("LR schedule (cosine, final frac.)", "lr_final_frac", "{:g}"),
    ("Server learning rate $\\eta_s$", "server_lr", "{:g}"),
    ("Server momentum (FedAvgM)", "server_momentum", "{:g}"),
    ("Class-weighted local loss", "class_weighted_loss", "{!s}"),
    ("Input standardisation", "normalize", "{!s}"),
    ("Augmentation (train view only)", "augment", "{!s}"),
    # NOT prox_mu here: the representative run is an HTA run, whose prox_mu is 0,
    # which would print a second, meaningless "FedProx mu = 0" row.  The real
    # value is read from an actual FedProx run in table_hyper() below.
    ("Trimmed-mean trim ratio", "trim_ratio", "{:.0%}"),
    ("Reference cohort $|D_{\\mathrm{root}}|$", "server_val_size", "{:d}"),
]
_HYPER_TRUST = [
    ("Trust exponents $a, b, c$", ("w_similarity", "w_norm", "w_validation")),
    ("Reputation EMA $\\beta$", ("ema",)),
    ("Consistency penalty $\\gamma$", ("consistency_penalty",)),
    ("MAD multiplier $\\lambda$", ("mad_lambda",)),
    ("Relative floor $\\kappa$", ("rel_floor",)),
    ("Absolute floor $T_{\\min}$", ("trust_floor",)),
    ("Warm-up rounds $t_0$", ("warmup_rounds",)),
]


def table_hyper(df, out: str) -> None:
    """The default configuration, read from a representative run."""
    d = df[(df.suite == "main") & (df.method == "hta") & (df.attack == "labelflip")]
    if d.empty:
        d = df
    if d.empty:
        return
    with open(d.iloc[0]["path"], encoding="utf-8") as fh:
        cfg = json.load(fh)["config"]
    # A bare '%' from a percentage format would start a LaTeX comment.
    rows = [[label, fmtstr.format(cfg[key]).replace("%", "\\%")]
            for label, key, fmtstr in _HYPER if key in cfg]
    prox = df[df.method == "fedprox"]
    if not prox.empty:
        with open(prox.iloc[0]["path"], encoding="utf-8") as fh:
            rows.append(["FedProx $\\mu$", f"{json.load(fh)['config']['prox_mu']:g}"])
    t = cfg.get("trust", {})
    for label, keys in _HYPER_TRUST:
        vals = [t[k] for k in keys if k in t]
        if vals:
            rows.append([label, ", ".join(f"{v:g}" for v in vals)])
    rows.append(["Seeds", ", ".join(str(s) for s in sorted(set(df.seed)))])
    write(out, tabular(["Setting", "Value"], rows, "lc"))


def table_advanced(df, out: str) -> None:
    """The two collusion attacks built against robust rules."""
    d = df[df.suite == "advanced"]
    if d.empty:
        return
    attacks = [a for a in ATTACK_ORDER if a in set(d.attack)]
    rows = []
    for m in METHOD_ORDER:
        dm = d[d.method == m]
        if dm.empty:
            continue
        cells = [METHOD_LABEL[m]]
        for a in attacks:
            sel = dm[dm.attack == a]
            cells += [fmt(*agg(sel, "balanced_accuracy")),
                      fmt(*agg(sel, "weight_on_malicious"))]
        rows.append(cells)
    header = ["Rule"]
    for a in attacks:
        header += [f"{ATTACK_LABEL[a]}: bal.\\ acc.", "wt.\\ on adv."]
    write(out, tabular(header, rows, "l" + "c" * (2 * len(attacks))))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-root", default=os.path.join(ROOT, "results"))
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "paper", "tables"))
    ap.add_argument("--suites", nargs="*", default=None)
    args = ap.parse_args()

    df = load_runs(args.results_root, args.suites)
    if df.empty:
        print("no results under", args.results_root)
        return
    csv = os.path.join(args.results_root, "summary.csv")
    df.drop(columns=["path"]).to_csv(csv, index=False)
    print(f"{len(df)} runs -> {os.path.relpath(csv, ROOT)}")
    print(df.groupby(["suite"]).size().to_string())

    o = args.out_dir
    table_data(df, os.path.join(o, "tab_data.tex"))
    table_hyper(df, os.path.join(o, "tab_hyper.tex"))
    table_advanced(df, os.path.join(o, "tab_advanced.tex"))
    table_main(df, "balanced_accuracy", os.path.join(o, "tab_main_balacc.tex"))
    table_main(df, "accuracy", os.path.join(o, "tab_main_accuracy.tex"))
    table_main(df, "f1_macro", os.path.join(o, "tab_main_f1.tex"))
    table_main(df, "asr", os.path.join(o, "tab_main_asr.tex"))
    table_clinical(df, os.path.join(o, "tab_clinical.tex"))
    table_detection(df, os.path.join(o, "tab_detection.tex"))
    table_weight(df, os.path.join(o, "tab_weight.tex"))
    table_fairness(df, os.path.join(o, "tab_fairness.tex"))
    table_heterogeneity(df, os.path.join(o, "tab_heterogeneity.tex"))
    table_heterogeneity(df, os.path.join(o, "tab_heterogeneity_clean.tex"), attack="none")
    table_adaptive(df, os.path.join(o, "tab_adaptive.tex"))
    table_centralized(df, os.path.join(o, "tab_centralized.tex"))
    table_root(df, os.path.join(o, "tab_root.tex"))
    table_ratio(df, os.path.join(o, "tab_ratio.tex"))
    table_scale(df, os.path.join(o, "tab_scale.tex"))
    table_ablation(df, os.path.join(o, "tab_ablation.tex"))
    table_pneumonia(df, os.path.join(o, "tab_pneumonia.tex"))
    table_cost(df, os.path.join(o, "tab_cost.tex"))
    table_significance(df, os.path.join(o, "tab_significance.tex"))

    # A table whose suite has no runs yet gets a visible placeholder, so the
    # manuscript compiles while the grid is still running.
    for name in PAPER_TABLES:
        path = os.path.join(o, name + ".tex")
        if not os.path.exists(path):
            write(path, "\\tbd{%s: awaiting results}" % name.replace("_", "\\_"))


PAPER_TABLES = ["tab_data", "tab_hyper", "tab_root", "tab_advanced", "tab_adaptive",
                "tab_main_balacc", "tab_main_asr", "tab_significance", "tab_detection",
                "tab_fairness", "tab_heterogeneity", "tab_heterogeneity_clean",
                "tab_centralized", "tab_scale", "tab_ablation", "tab_pneumonia",
                "tab_cost", "tab_trust_separation"]


if __name__ == "__main__":
    main()
