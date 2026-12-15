"""Does HTA's reputation separate honest from malicious hospitals?

Reviewer 1 asked for Figure 11 to be quantified; reviewer 2 for the
distributions of m_h and of reputation across heterogeneity.  From the
per-round scores every HTA run logs:

  AUC   P(reputation of an honest hospital > that of a malicious one), per
        round after warm-up, averaged over rounds; 0.5 is chance;
  m_h   mean magnitude-plausibility score of honest and of malicious hospitals.

    python experiments/trust_analysis.py --results-root results_r1
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "experiments"))

from analyze import ATTACK_LABEL, fmt, tabular, write  # noqa: E402


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """P(pos > neg) + 0.5 P(pos == neg): the Mann-Whitney AUC."""
    gt = (pos[:, None] > neg[None, :]).mean()
    eq = (pos[:, None] == neg[None, :]).mean()
    return float(gt + 0.5 * eq)


def per_run(path: str):
    with open(path, encoding="utf-8") as fh:
        r = json.load(fh)
    c = r["config"]
    mal = set(r.get("malicious_hospitals", []))
    if c["aggregator"] != "hta" or not mal:
        return None
    warm = c.get("trust", {}).get("warmup_rounds", 1)
    aucs, m_hon, m_mal = [], [], []
    for e in r["history"]:
        sc = e.get("scores", {})
        rep, nrm = sc.get("reputation"), sc.get("norm_score")
        if not rep or e["round"] <= warm:
            continue
        rep = {int(h): v for h, v in rep.items()}
        hon = np.array([v for h, v in rep.items() if h not in mal])
        bad = np.array([v for h, v in rep.items() if h in mal])
        if len(hon) and len(bad):
            aucs.append(auc(hon, bad))
        if nrm:
            nrm = {int(h): v for h, v in nrm.items()}
            m_hon += [v for h, v in nrm.items() if h not in mal]
            m_mal += [v for h, v in nrm.items() if h in mal]
    dist = "iid" if c["distribution"] == "iid" else (
        "quantity" if c["distribution"] == "quantity" else f"a={c['dirichlet_alpha']:g}")
    return {"suite": os.path.basename(os.path.dirname(path)), "attack": c["attack"],
            "tag": c.get("tag", ""), "dist": dist, "seed": c["seed"],
            "auc": np.mean(aucs) if aucs else np.nan,
            "auc_last": aucs[-1] if aucs else np.nan,
            "m_honest": np.mean(m_hon) if m_hon else np.nan,
            "m_malicious": np.mean(m_mal) if m_mal else np.nan}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-root", default=os.path.join(ROOT, "results_r1"))
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "paper", "tables"))
    args = ap.parse_args()
    rows = [x for p in sorted(glob.glob(os.path.join(args.results_root, "*", "*.json")))
            if (x := per_run(p))]
    df = pd.DataFrame(rows)
    if df.empty:
        print("no HTA runs with adversaries")
        return
    df.to_csv(os.path.join(args.results_root, "trust_separation.csv"), index=False)

    full = df[(df.tag.isin(["", "het"]))]
    out = []
    order = ["iid", "a=1", "a=0.5", "a=0.1", "quantity"]
    for (attack, dist), g in sorted(full.groupby(["attack", "dist"]),
                                    key=lambda kv: (kv[0][0], order.index(kv[0][1])
                                                    if kv[0][1] in order else 9)):
        out.append([ATTACK_LABEL.get(attack, attack), dist.replace("a=", "$\\alpha$="),
                    str(len(g)),
                    fmt(g.auc.mean(), g.auc.std(ddof=1) if len(g) > 1 else 0, pct=False, nd=2),
                    fmt(g.m_honest.mean(), g.m_honest.std(ddof=1) if len(g) > 1 else 0,
                        pct=False, nd=2),
                    fmt(g.m_malicious.mean(), g.m_malicious.std(ddof=1) if len(g) > 1 else 0,
                        pct=False, nd=2)])
    write(os.path.join(args.out_dir, "tab_trust_separation.tex"),
          tabular(["Attack", "Partition", "Runs", "Reputation AUC",
                   "$m_h$ honest", "$m_h$ malicious"], out, "llcccc"))
    print(full.groupby(["attack", "dist"])[["auc", "m_honest", "m_malicious"]]
          .mean().round(3).to_string())


if __name__ == "__main__":
    main()
