"""Check that moving local training to the GPU did not move the results.

The grid's numbers are the paper's evidence, so the device switch has to be
justified rather than assumed.  This runs a configuration on both devices and
compares them against the spread the study already tolerates: three seeds of the
same configuration differ from each other, and a CPU-vs-GPU difference is only
acceptable if it is small beside that.

    python experiments/validate_device.py --rounds 12 --seeds 1 2 3

A difference below the seed spread means the device is not a variable the
conclusions depend on.  A difference above it means the port changed something,
and the grid must not be rerun until that is understood.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from medfl.config import ExpConfig, TrustConfig
from medfl.data import load_dataset
from medfl.server import FederatedSimulator

# The headline numbers.  If these agree the paper's claims are unaffected.
KEYS = ("accuracy", "balanced_accuracy", "f1_macro", "asr")


def run_one(device: str, seed: int, rounds: int, aggregator: str,
            attack: str, bundle) -> dict:
    cfg = ExpConfig(
        dataset="dermamnist", n_hospitals=10, distribution="noniid",
        dirichlet_alpha=0.5, rounds=rounds, local_epochs=2, batch_size=32,
        lr=0.01, aggregator=aggregator, attack=attack,
        malicious_fraction=0.2 if attack != "none" else 0.0,
        seed=seed, eval_every=max(1, rounds // 3), num_threads=1,
        device=device, trust=TrustConfig(),
    )
    t0 = time.perf_counter()
    out = FederatedSimulator(cfg, bundle=bundle).run()
    got = out.get("mean_last3", {})
    got["_wall_s"] = time.perf_counter() - t0
    return got


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=12)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--aggregator", default="hta")
    ap.add_argument("--attack", default="signflip")
    ap.add_argument("--out", default="docs/device_validation.json")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        sys.exit("CUDA is not available in this interpreter; nothing to validate.")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"config: {args.aggregator} / {args.attack} / {args.rounds} rounds "
          f"/ seeds {args.seeds}\n")

    # Loaded once and shared, so both devices see byte-identical inputs.
    bundle = load_dataset("dermamnist", "./data", normalize=True, augment=True)

    rows = {}
    for dev in ("cpu", "cuda"):
        for seed in args.seeds:
            r = run_one(dev, seed, args.rounds, args.aggregator, args.attack, bundle)
            rows[(dev, seed)] = r
            print(f"  {dev:4s} seed {seed}: "
                  + "  ".join(f"{k}={r.get(k, float('nan')):.4f}" for k in KEYS)
                  + f"   [{r['_wall_s'] / 60:.1f} min]")

    print("\n--- verdict " + "-" * 52)
    report = {"gpu": torch.cuda.get_device_name(0), "rounds": args.rounds,
              "seeds": args.seeds, "aggregator": args.aggregator,
              "attack": args.attack, "metrics": {}}
    ok = True
    for k in KEYS:
        cpu = [rows[("cpu", s)].get(k) for s in args.seeds]
        gpu = [rows[("cuda", s)].get(k) for s in args.seeds]
        if any(v is None for v in cpu + gpu):
            continue
        # Seed spread: how much this metric already moves for reasons the study
        # accepts.  Paired gap: how much the device moved it, same seed.
        spread = (statistics.pstdev(cpu) if len(cpu) > 1 else 0.0)
        gap = max(abs(a - b) for a, b in zip(cpu, gpu))
        verdict = "OK" if gap <= max(spread, 1e-4) else "INVESTIGATE"
        if verdict != "OK":
            ok = False
        report["metrics"][k] = {"cpu_mean": statistics.fmean(cpu),
                                "gpu_mean": statistics.fmean(gpu),
                                "seed_spread_sd": spread,
                                "max_paired_gap": gap, "verdict": verdict}
        print(f"  {k:20s} cpu={statistics.fmean(cpu):.4f}  "
              f"gpu={statistics.fmean(gpu):.4f}  "
              f"seed sd={spread:.4f}  device gap={gap:.4f}  {verdict}")

    cpu_t = statistics.fmean([rows[("cpu", s)]["_wall_s"] for s in args.seeds])
    gpu_t = statistics.fmean([rows[("cuda", s)]["_wall_s"] for s in args.seeds])
    report["speedup"] = cpu_t / gpu_t if gpu_t else None
    print(f"\n  wall time: cpu {cpu_t / 60:.1f} min  gpu {gpu_t / 60:.1f} min  "
          f"speedup {cpu_t / gpu_t:.1f}x")

    report["overall"] = "OK" if ok else "INVESTIGATE"
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n  overall: {report['overall']}   (written to {args.out})")
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
