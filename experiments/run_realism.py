"""Revision 1, reviewer 1 comment 8: a reduced grid with larger images and a
standard backbone.

PneumoniaMNIST at 64x64 (MedMNIST+), ResNet-18 with GroupNorm, 10 hospitals,
Dirichlet alpha = 0.5, 30 rounds (one ResNet-18 round at 64 px takes ~2 min on
the RTX 3050, so 60 rounds would double the ~24 h budget).  Four rules x two
settings x three seeds = 24 runs, one at a time: one run already holds the GPU
at ~99 %.  Resumable: a run whose JSON exists is skipped.

    python experiments/run_realism.py [--results-root results_r1]
"""
import argparse
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RULES = ["fedavg", "multikrum", "fltrust", "hta"]
SETTINGS = [("none", 0.0), ("labelflip", 0.2)]
SEEDS = [1, 2, 3]
TAG = "s64r18"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-root", default=os.path.join(ROOT, "results_r1"))
    ap.add_argument("--python", default=sys.executable)
    a = ap.parse_args()
    out = os.path.join(a.results_root, "realism")
    os.makedirs(out, exist_ok=True)
    jobs = [(r, at, m, s) for s in SEEDS for at, m in SETTINGS for r in RULES]
    t0 = time.time()
    for i, (rule, attack, mf, seed) in enumerate(jobs, 1):
        name = (f"pneumoniamnist_h10_dir0.5_{rule}_{attack}_m{int(round(mf * 100))}"
                f"_s{seed}_{TAG}.json")
        if os.path.exists(os.path.join(out, name)):
            print(f"[{i}/{len(jobs)}] skip {name}", flush=True)
            continue
        cmd = [a.python, os.path.join(ROOT, "experiments", "run_experiment.py"),
               "--dataset", "pneumoniamnist", "--img-size", "64", "--model", "resnet18",
               "--n-hospitals", "10", "--distribution", "noniid", "--dirichlet-alpha", "0.5",
               "--rounds", "30", "--local-epochs", "2", "--batch-size", "32", "--lr", "0.01",
               "--aggregator", rule, "--attack", attack, "--malicious-fraction", str(mf),
               "--seed", str(seed), "--device", "cuda", "--eval-every", "5", "--num-threads", "1", "--tag", TAG, "--out-dir", out]
        rc = subprocess.call(cmd, cwd=ROOT)
        el = (time.time() - t0) / 60
        print(f"[{i}/{len(jobs)}] {'ok' if rc == 0 else f'FAIL({rc})'} {name} "
              f"elapsed={el:.0f}m", flush=True)


if __name__ == "__main__":
    main()
