"""Compare the GPU grid against the superseded CPU runs, configuration by
configuration.

Local training moved to the GPU partway through the study.  `validate_device.py`
asked whether that was safe using one configuration at 12 rounds; this asks the
same question with the grid's own runs, at the full 60 rounds, across every
configuration the two devices happen to share -- which is better evidence, and
costs nothing extra, because those configurations had to be run on the GPU
anyway.

The comparison a device switch has to survive is not "are the numbers equal".
They cannot be: kernels differ, and 60 rounds of SGD amplify any perturbation,
as does a discrete exclusion test that a small difference can flip.  The
question is whether the device moves a metric by more than the seeds already do.
If it does not, the device is not a variable the conclusions depend on.

    python experiments/compare_devices.py

Reports, per metric: the paired device difference across shared configurations,
the within-device spread across seeds that the study already tolerates, and a
paired t-test over configuration means testing whether the device shifts the
metric systematically in one direction rather than scattering it.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from typing import Dict, List

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from analyze import load_runs  # noqa: E402

# The metrics the paper's claims rest on.
KEYS = ["balanced_accuracy", "accuracy", "f1_macro", "asr", "worst_class_recall"]

_SEED_SUFFIX = re.compile(r"_s\d+$")


def config_of(run: str) -> str:
    """A run name without its seed: the configuration the seeds are replicates of."""
    return _SEED_SUFFIX.sub("", run)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu-root", default=os.path.join(ROOT, "results_cpu_baseline"))
    ap.add_argument("--gpu-root", default=os.path.join(ROOT, "results_gpu"))
    ap.add_argument("--out", default=os.path.join(ROOT, "docs", "device_comparison.json"))
    args = ap.parse_args()

    cpu = load_runs(args.cpu_root)
    gpu = load_runs(args.gpu_root)
    if cpu.empty or gpu.empty:
        sys.exit(f"need runs under both roots; cpu={len(cpu)} gpu={len(gpu)}")

    shared = sorted(set(cpu["run"]) & set(gpu["run"]))
    if not shared:
        sys.exit("the two roots share no run names; nothing to compare")

    c = cpu[cpu["run"].isin(shared)].set_index("run").sort_index()
    g = gpu[gpu["run"].isin(shared)].set_index("run").sort_index()
    print(f"shared runs: {len(shared)}  "
          f"(cpu root has {len(cpu)}, gpu root has {len(gpu)})")
    print(f"configurations: {c.index.map(config_of).nunique()}\n")

    try:
        from scipy import stats
    except ImportError:
        stats = None
        print("scipy missing; reporting spreads without the paired test\n")

    report: Dict[str, Dict] = {"n_shared_runs": len(shared), "metrics": {}}
    lines: List[str] = []
    for k in KEYS:
        if k not in c or k not in g:
            continue
        pair = pd.DataFrame({"cpu": c[k], "gpu": g[k]}).dropna()
        if pair.empty:
            continue
        pair["cfg"] = pair.index.map(config_of)
        d = pair["gpu"] - pair["cpu"]

        # The scale the study already accepts: how much this metric moves
        # between seeds of one configuration, on one device.  Averaged over
        # configurations, and taken on the CPU runs so it is independent of the
        # device being judged.
        seed_sd = (pair.groupby("cfg")["cpu"].std(ddof=0)).mean()

        # Per configuration, so seeds are replicates rather than paired points:
        # a systematic device shift moves every configuration the same way,
        # while kernel noise scatters them around zero.
        per_cfg = pair.groupby("cfg")[["cpu", "gpu"]].mean()
        p = None
        if stats is not None and len(per_cfg) > 1:
            p = float(stats.ttest_rel(per_cfg["gpu"], per_cfg["cpu"]).pvalue)

        mean_abs = float(d.abs().mean())
        verdict = "OK" if mean_abs <= max(float(seed_sd), 1e-9) else "INVESTIGATE"
        report["metrics"][k] = {
            "n_pairs": int(len(pair)), "mean_signed_diff": float(d.mean()),
            "mean_abs_diff": mean_abs, "max_abs_diff": float(d.abs().max()),
            "mean_within_device_seed_sd": float(seed_sd),
            "paired_t_p_over_configs": p, "verdict": verdict,
        }
        lines.append(
            f"  {k:22s} n={len(pair):3d}  gpu-cpu mean={d.mean():+.4f}  "
            f"mean|d|={mean_abs:.4f}  max|d|={d.abs().max():.4f}  "
            f"seed sd={seed_sd:.4f}  "
            + (f"p={p:.3f}  " if p is not None else "") + verdict)

    print("--- device comparison " + "-" * 46)
    print("\n".join(lines))

    bad = [k for k, v in report["metrics"].items() if v["verdict"] != "OK"]
    report["overall"] = "OK" if not bad else "INVESTIGATE"
    print(f"\n  overall: {report['overall']}"
          + (f"   (over seed spread: {', '.join(bad)})" if bad else ""))
    print("\n  Read the t-test as the question that matters: a p well above 0.05"
          "\n  means the device scatters the metric rather than shifting it.")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    print(f"\n  written to {os.path.relpath(args.out, ROOT)}")


if __name__ == "__main__":
    main()
