"""Run an experiment suite as parallel subprocesses.

Resumable: a run whose results/<suite>/<run_name>.json already exists is
skipped, so the grid can be interrupted and restarted.

    python experiments/run_suite.py --suite all --workers 10
    python experiments/run_suite.py --list
"""

from __future__ import annotations

import argparse
import itertools
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from medfl.config import ExpConfig  # noqa: E402

PYTHON = sys.executable
RUNNER = os.path.join(ROOT, "experiments", "run_experiment.py")

# Shared federation settings.  Cross-silo: hospitals are few and all of them
# take part in every round, which is how a hospital consortium actually runs.
BASE = dict(
    dataset="dermamnist",
    model="smallcnn",
    n_hospitals=10,
    participation=1.0,
    # 60 rounds, not 20: a 20-round pilot stopped while balanced accuracy was
    # still climbing steeply (0.29 at r20 against 0.42 at r60 for FedAvg on
    # DermaMNIST), which made every comparison one between unconverged models.
    rounds=60,
    local_epochs=2,
    batch_size=32,
    lr=0.01,
    distribution="noniid",
    dirichlet_alpha=0.5,
    num_threads=1,
    eval_every=5,
    # Explicit rather than "auto": a grid must not silently fall back to the CPU
    # and take four times as long, and the whole grid has to sit on one device
    # -- CPU and CUDA runs are not bit-identical, so a grid split across both
    # would vary the device from cell to cell.  Set to "cpu" to run without a
    # GPU, and clear results/ when switching, because the run name does not
    # encode the device.
    device="cuda",
)

METHODS: Dict[str, Dict] = {
    "fedavg": {"aggregator": "fedavg"},
    "fedprox": {"aggregator": "fedavg", "prox_mu": 0.01, "tag": "prox"},
    "median": {"aggregator": "median"},
    "trimmedmean": {"aggregator": "trimmedmean", "trim_ratio": 0.2},
    "krum": {"aggregator": "krum"},
    "multikrum": {"aggregator": "multikrum"},
    "fltrust": {"aggregator": "fltrust"},
    # Added in revision 1 at the reviewers' request.
    "rfa": {"aggregator": "rfa"},
    "bulyan": {"aggregator": "bulyan"},
    "flame": {"aggregator": "flame"},
    "deepsight": {"aggregator": "deepsight"},
    "hta": {"aggregator": "hta"},
}

# Source class 0 is the rarest class in DermaMNIST; target 5 is the dominant
# one.  A targeted attack on a rare condition is the clinically serious case and
# the hardest to see in a pooled accuracy number.
ATTACKS: Dict[str, Dict] = {
    "none": {"attack": "none", "malicious_fraction": 0.0},
    "labelflip": {"attack": "labelflip", "source_class": 0, "target_class": 5},
    "signflip": {"attack": "signflip", "signflip_scale": 2.0},
    "scaling": {"attack": "scaling", "scaling_gamma": 10.0, "target_class": 5},
    "backdoor": {"attack": "backdoor", "source_class": 0, "target_class": 5},
}

ADVANCED: Dict[str, Dict] = {
    "alie": {"attack": "alie", "alie_z": 0.5},
    "ipm": {"attack": "ipm", "ipm_epsilon": 0.5},
}

# Five seeds in every suite (v1.0 used three for the main grid and two
# elsewhere).  Seeds 1-3 of every configuration that the revision did not
# change are byte-identical to v1.0's runs and are reused, not re-run.
SEEDS = [1, 2, 3, 4, 5]

# Adaptive attack against HTA: every round, on-off (every second round, to
# probe the variance penalty), and every round with inflated sample counts.
ADAPTIVE: Dict[str, Dict] = {
    "adaptive": {"attack": "adaptive", "target_class": 5},
    "adaptive-onoff": {"attack": "adaptive", "target_class": 5,
                       "adaptive_period": 2, "tag": "onoff"},
    "adaptive-size": {"attack": "adaptive", "target_class": 5,
                      "size_inflation": 5.0, "tag": "size5"},
}


def _flag(k: str) -> str:
    return "--" + k.replace("_", "-")


def spec_to_cmd(spec: Dict, out_dir: str) -> List[str]:
    cmd = [PYTHON, RUNNER, "--out-dir", out_dir]
    for k, v in spec.items():
        if isinstance(v, bool):
            if v:
                cmd.append(_flag(k))
        else:
            cmd += [_flag(k), str(v)]
    return cmd


_CFG_FIELDS = {k for k in ExpConfig().to_dict() if k != "trust"}


def run_name_of(spec: Dict) -> str:
    return ExpConfig(**{k: v for k, v in spec.items() if k in _CFG_FIELDS}).run_name()


# --------------------------------------------------------------------------
# Suites
# --------------------------------------------------------------------------
def suite_main() -> List[Dict]:
    """E1: every defence against every attack at 20% malicious hospitals."""
    out = []
    for m, a, s in itertools.product(METHODS, ATTACKS, SEEDS):
        spec = {**BASE, **METHODS[m], **ATTACKS[a], "seed": s}
        spec.setdefault("malicious_fraction", 0.2)
        out.append(spec)
    return out


def suite_advanced() -> List[Dict]:
    """E2: the two collusion attacks designed against robust rules."""
    out = []
    for m, a, s in itertools.product(METHODS, ADVANCED, SEEDS):
        out.append({**BASE, **METHODS[m], **ADVANCED[a],
                    "malicious_fraction": 0.2, "seed": s})
    return out


def suite_adaptive() -> List[Dict]:
    """E2b: an attack built against HTA's signals (reviewers 1, 2, 3)."""
    out = []
    for m, a, s in itertools.product(METHODS, ADAPTIVE, SEEDS):
        out.append({**BASE, **METHODS[m], **ADAPTIVE[a],
                    "malicious_fraction": 0.2, "seed": s})
    return out


HET_DISTS = [
    ("iid", {"distribution": "iid"}),
    ("mild", {"distribution": "noniid", "dirichlet_alpha": 1.0}),
    ("severe", {"distribution": "noniid", "dirichlet_alpha": 0.1}),
    ("quantity", {"distribution": "quantity", "quantity_beta": 0.5}),
]


def suite_heterogeneity() -> List[Dict]:
    """E3: heterogeneity with no adversary at all, and under label flipping.

    v1.0 ran only the label-flip arm and called it "heterogeneity alone"
    (reviewers 2 and 3).  The attack-free arm is what isolates heterogeneity.
    """
    out = []
    for m, (_, d), s in itertools.product(METHODS, HET_DISTS, SEEDS):
        out.append({**BASE, **METHODS[m], **ATTACKS["labelflip"], **d,
                    "malicious_fraction": 0.2, "seed": s, "tag": "het"})
        out.append({**BASE, **METHODS[m], **ATTACKS["none"], **d,
                    "seed": s, "tag": "het"})
    return out


def suite_ratio() -> List[Dict]:
    """E4: adversary fraction sweep (RQ5).

    Whole hospitals only: 1, 3 and 4 of 10 (2 of 10 is the main grid).  v1.0's
    5% and 15% silently became 0 and 2 adversaries.
    """
    out = []
    for m, frac, s in itertools.product(METHODS, [0.10, 0.30, 0.40], SEEDS):
        out.append({**BASE, **METHODS[m], **ATTACKS["labelflip"],
                    "malicious_fraction": frac, "seed": s, "tag": "ratio"})
    return out


def suite_scale() -> List[Dict]:
    """E5: does the conclusion hold with fewer or more hospitals?

    Every rule, not a subset: the 10-hospital column comes from the main grid,
    which covers all eight, so running only four here left the published table
    with a middle value and nothing either side of it.
    """
    out = []
    for m, n, s in itertools.product(METHODS, [5, 20], SEEDS):
        out.append({**BASE, **METHODS[m], **ATTACKS["labelflip"], "n_hospitals": n,
                    "malicious_fraction": 0.2, "seed": s, "tag": "scale"})
    return out


def suite_ablation() -> List[Dict]:
    """E6: which trust signal carries the result?

    Both a data-level and an update-level attack are included: the magnitude and
    clipping signals have nothing to catch under label flipping, so an ablation
    run only on that attack would look falsely flat.
    """
    variants = {
        "nosim": {"no_trust_similarity": True},
        "nonorm": {"no_trust_norm": True},
        "noval": {"no_trust_validation": True},
        "noclip": {"no_trust_clip": True},
        "noema": {"trust_ema": 0.0},
        # Reviewer 2: is magnitude plausibility redundant with clipping?
        "nonorm-noclip": {"no_trust_norm": True, "no_trust_clip": True},
        # The two signals that carried the v1.0 ablation, alone.
        "simrep": {"no_trust_norm": True, "no_trust_validation": True},
    }
    out = []
    for v, a, s in itertools.product(variants, ["labelflip", "scaling"], SEEDS):
        out.append({**BASE, **METHODS["hta"], **ATTACKS[a], **variants[v],
                    "malicious_fraction": 0.2, "seed": s, "tag": f"abl-{v}"})
    # Reviewer 2: the magnitude ablation across heterogeneity, not only at 0.5.
    for (name, d), s in itertools.product(HET_DISTS, SEEDS):
        out.append({**BASE, **METHODS["hta"], **ATTACKS["labelflip"], **d,
                    **variants["nonorm"], "malicious_fraction": 0.2, "seed": s,
                    "tag": "abl-nonorm-het"})
    return out


def suite_centralized() -> List[Dict]:
    """Reference: the same CNN trained centrally (reviewers 1 and 2).

    One 'hospital' holding the whole training split, same optimiser, schedule
    and evaluation as every federated run; no aggregation takes place.
    """
    out = []
    for ds, s in itertools.product(["dermamnist", "pneumoniamnist"], SEEDS):
        out.append({**BASE, **METHODS["fedavg"], **ATTACKS["none"], "dataset": ds,
                    "n_hospitals": 1, "distribution": "iid", "seed": s,
                    "tag": "central"})
    return out


def suite_pneumonia() -> List[Dict]:
    """E7: transfer to a second modality -- binary chest radiography."""
    base = {**BASE, "dataset": "pneumoniamnist"}
    out = []
    for m, a, s in itertools.product(
            METHODS, ["none", "labelflip", "backdoor"], SEEDS):
        atk = dict(ATTACKS[a])
        if a != "none":                      # binary task: target class must be 1
            atk["source_class"], atk["target_class"] = 0, 1
        spec = {**base, **METHODS[m], **atk, "seed": s}
        spec.setdefault("malicious_fraction", 0.2)
        out.append(spec)
    return out


SUITES = {
    "main": suite_main,
    "centralized": suite_centralized,
    "advanced": suite_advanced,
    "adaptive": suite_adaptive,
    "heterogeneity": suite_heterogeneity,
    "ratio": suite_ratio,
    "scale": suite_scale,
    "ablation": suite_ablation,
    "pneumonia": suite_pneumonia,
}


def prefetch_datasets(names) -> None:
    """Download each dataset once, before any worker starts.

    MedMNIST downloads into a shared directory with no locking; parallel workers
    racing on a first-time download corrupt each other's partial file.
    """
    from medfl.data import load_dataset
    for name in sorted(names):
        try:
            load_dataset(name, os.path.join(ROOT, "data"))
        except Exception as exc:
            print(f"  dataset '{name}' unavailable: {exc}")
        else:
            print(f"  dataset '{name}' ready")


def main() -> None:
    ap = argparse.ArgumentParser(description="Run an experiment suite")
    ap.add_argument("--suite", default="main", choices=list(SUITES) + ["all"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--results-root", default=os.path.join(ROOT, "results"))
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()

    names = list(SUITES) if args.suite == "all" else [args.suite]
    jobs = []
    for sname in names:
        out_dir = os.path.join(args.results_root, sname)
        os.makedirs(out_dir, exist_ok=True)
        for spec in SUITES[sname]():
            jobs.append((sname, spec, out_dir,
                         os.path.join(out_dir, run_name_of(spec) + ".json")))

    todo = [j for j in jobs if not os.path.exists(j[3])]
    print(f"suites={names}  total={len(jobs)}  todo={len(todo)}  done={len(jobs) - len(todo)}")
    if args.list:
        for s, _, _, path in todo:
            print(f"  [{s}] {os.path.basename(path)}")
        return
    if not todo:
        print("nothing to do")
        return

    prefetch_datasets({spec["dataset"] for _, spec, _, _ in jobs})

    t0, done = time.perf_counter(), 0

    # On Windows each run gets its own process group and no console, so a
    # console control event (Ctrl+C, console closed) aimed at the launcher
    # cannot kill the runs: on 2026-12-12 one did, mid-grid (0xC000013A).
    flags = 0
    if os.name == "nt":
        flags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW

    def work(job):
        _, spec, out_dir, _ = job
        p = subprocess.run(spec_to_cmd(spec, out_dir), capture_output=True,
                           text=True, cwd=ROOT, creationflags=flags)
        return job, p.returncode, (p.stderr or "").strip().splitlines()[-3:]

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(work, j) for j in todo]
        for fut in as_completed(futs):
            job, rc, tail = fut.result()
            done += 1
            el = time.perf_counter() - t0
            eta = el / done * (len(todo) - done)
            status = "ok " if rc == 0 else f"FAIL({rc})"
            print(f"[{done}/{len(todo)}] {status} {os.path.basename(job[3])}"
                  f"  elapsed={el/60:.1f}m eta={eta/60:.1f}m", flush=True)
            if rc != 0:
                for line in tail:
                    print("      " + line)

    print(f"suite finished in {(time.perf_counter() - t0)/60:.1f} min")


if __name__ == "__main__":
    main()
