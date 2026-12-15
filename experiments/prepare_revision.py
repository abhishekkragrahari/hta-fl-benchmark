"""Seed results_r1/ with the v1.0 runs the revision did not change.

A v1.0 run is reused only if (a) its configuration is still in the revised grid
and (b) nothing the revision changed can touch it.  HTA runs are never reused:
the validation fix changes them.  v1.0's 5% "ratio" runs are dropped: they had
no adversary.  For the rest, the training path is unchanged, so a rerun on the
same device reproduces them bit for bit (checked by --verify).

Fields that v1.0 did not log -- per-hospital class counts, the root set's
class counts, the adversaries' source-class holdings, reported n_h -- are
deterministic functions of the seed and are recomputed here, and the
recomputed partition is checked against the one v1.0 recorded.

    python experiments/prepare_revision.py              # copy and backfill
    python experiments/prepare_revision.py --verify     # also re-run one per suite
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments"))

import numpy as np  # noqa: E402

import run_suite as R  # noqa: E402
from medfl.attacks import select_malicious  # noqa: E402
from medfl.data import (build_hospitals, load_dataset, partition_stats,  # noqa: E402
                        server_validation_split)

OLD, NEW = os.path.join(ROOT, "results_gpu"), os.path.join(ROOT, "results_r1")


def wanted() -> dict:
    out = {}
    for suite, fn in R.SUITES.items():
        for spec in fn():
            out[(suite, R.run_name_of(spec) + ".json")] = spec
    return out


def backfill(r: dict, bundles: dict) -> None:
    c = r["config"]
    b = bundles.setdefault(c["dataset"], load_dataset(
        c["dataset"], os.path.join(ROOT, "data"),
        normalize=c["normalize"], augment=c["augment"]))
    parts = build_hospitals(b, c["n_hospitals"], c["distribution"], c["dirichlet_alpha"],
                            c["seed"], c["train_subset"], c["quantity_beta"])
    stats = partition_stats(parts, b.train_labels, b.num_classes)
    if stats["hospital_sizes"] != r["partition"]["hospital_sizes"]:
        raise RuntimeError(f"partition mismatch in {r['run_name']}")
    mal = select_malicious(c["n_hospitals"], c["malicious_fraction"], c["seed"])
    if mal != r["malicious_hospitals"]:
        raise RuntimeError(f"adversary mismatch in {r['run_name']}")
    root, _ = server_validation_split(b, c["server_val_size"], c["seed"])
    r["partition"]["per_class"] = stats["per_class"]
    r["root_class_counts"] = np.bincount(
        b.test_labels[np.asarray(root.indices)], minlength=b.num_classes).tolist()
    r["adversary_source_samples"] = int(sum(
        stats["per_class"][h][c["source_class"]] for h in mal)) if mal else 0
    r["reported_sizes"] = {str(h): n for h, n in enumerate(stats["hospital_sizes"])}
    r["reused_from_v1"] = True


def verify(examples: list) -> bool:
    """Re-run one reused configuration per suite and compare bit for bit."""
    ok = True
    tmp = os.path.join(ROOT, "results_r1", "_verify")
    for suite, name, spec in examples:
        subprocess.run(R.spec_to_cmd(spec, tmp), check=True, capture_output=True, cwd=ROOT)
        with open(os.path.join(OLD, suite, name), encoding="utf-8") as fh:
            a = json.load(fh)
        with open(os.path.join(tmp, name), encoding="utf-8") as fh:
            b = json.load(fh)
        same = (a["mean_last3"] == b["mean_last3"]
                and [h["weights"] for h in a["history"]] == [h["weights"] for h in b["history"]])
        print(f"  {'IDENTICAL' if same else 'DIFFERENT'}  {suite}/{name}")
        ok &= same
    return ok


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()
    want, bundles, reused, examples = wanted(), {}, 0, {}
    for path in sorted(glob.glob(os.path.join(OLD, "*", "*.json"))):
        suite, name = os.path.basename(os.path.dirname(path)), os.path.basename(path)
        with open(path, encoding="utf-8") as fh:
            r = json.load(fh)
        if r["config"]["aggregator"] == "hta" or (suite, name) not in want:
            continue
        dst = os.path.join(NEW, suite, name)
        if not os.path.exists(dst):
            backfill(r, bundles)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            with open(dst, "w", encoding="utf-8") as fh:
                json.dump(r, fh)
        reused += 1
        examples.setdefault(suite, (suite, name, want[(suite, name)]))
    print(f"reused {reused} v1.0 runs into {os.path.relpath(NEW, ROOT)}; "
          f"{len(want) - reused} of {len(want)} remain to run")
    if args.verify:
        sys.exit(0 if verify(list(examples.values())) else 1)


if __name__ == "__main__":
    main()
