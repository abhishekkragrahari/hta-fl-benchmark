"""End-to-end smoke test of everything revision 1 added, on real data, on CPU.

Tiny runs (600 training images, 3 rounds): they check that each new rule and
attack runs through the real simulator and logs what the analysis needs, not
what any of them achieves.

    python experiments/smoke_revision.py
"""

from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

from medfl.config import ExpConfig  # noqa: E402
from medfl.server import FederatedSimulator  # noqa: E402

FAIL = []


def run(**kw):
    base = dict(dataset="dermamnist", data_root=os.path.join(ROOT, "data"),
                train_subset=600, rounds=3, eval_every=3, n_hospitals=10,
                device="cpu", num_threads=4, target_class=5, source_class=0)
    base.update(kw)
    return FederatedSimulator(ExpConfig(**base)).run()


def check(name, cond, detail=""):
    print(("  PASS  " if cond else "  FAIL  ") + name + (f"   [{detail}]" if detail else ""))
    if not cond:
        FAIL.append(name)


for agg in ["rfa", "bulyan", "flame", "deepsight"]:
    r = run(aggregator=agg, attack="backdoor", malicious_fraction=0.2)
    w = r["history"][-1]["weights"]
    # Weights are logged rounded to 6 decimals.
    check(f"{agg} runs end to end and its weights sum to one",
          abs(sum(w.values()) - 1) < 1e-4 and "balanced_accuracy" in r["final"],
          f"bal={r['final']['balanced_accuracy']:.3f}")

# HTA must validate global + *submitted* delta.  Record every model the
# validation evaluates and every delta handed to aggregation: then
# (evaluated - submitted) is the same global vector for every hospital in a
# round.  Under v1.0 it differed for the sign-flippers by 3x their delta.
import medfl.server as S  # noqa: E402
from medfl.models import state_to_vector  # noqa: E402

seen, submitted = [], []
_bal, _agg = S.balanced_accuracy_on, S.aggregate


def _rec_bal(model, ds, n):
    seen.append(state_to_vector(dict(model.named_parameters()),
                                [k for k, _ in model.named_parameters()]).detach().cpu())
    return _bal(model, ds, n)


def _rec_agg(name, deltas, sizes, **kw):
    submitted.append({h: d.clone() for h, d in deltas.items()})
    return _agg(name, deltas, sizes, **kw)


S.balanced_accuracy_on, S.aggregate = _rec_bal, _rec_agg
r = run(aggregator="hta", attack="signflip", malicious_fraction=0.2, rounds=1)
S.balanced_accuracy_on, S.aggregate = _bal, _agg
sub = submitted[0]
offsets = [seen[i] - sub[h] for i, h in enumerate(sorted(sub))]
spread = max(float((o - offsets[0]).abs().max()) for o in offsets)
check("HTA validates global + submitted (sign-flipped) delta for every hospital",
      len(seen) == len(sub) and spread < 1e-5, f"max offset spread={spread:.2e}")

r = run(aggregator="hta", attack="adaptive", malicious_fraction=0.2)
check("adaptive attack runs and reports a backdoor ASR", "asr" in r["final"],
      f"asr={r['final']['asr']:.3f}")
r = run(aggregator="fedavg", attack="adaptive", malicious_fraction=0.2,
        adaptive_period=2, size_inflation=5.0)
rs, sz = r["reported_sizes"], r["partition"]["hospital_sizes"]
check("size inflation multiplies only the adversaries' reported n_h",
      all(rs[h] == int(round(5 * sz[h])) for h in r["malicious_hospitals"])
      and all(rs[h] == sz[h] for h in rs if h not in r["malicious_hospitals"]))

r = run(aggregator="fedavg", attack="none", n_hospitals=1, distribution="iid")
check("centralized reference (one hospital) runs",
      len(r["partition"]["hospital_sizes"]) == 1)
# DermaMNIST's test split has 2005 images; the root set is capped at a quarter.
check("root-set composition and adversary holdings are logged",
      sum(r["root_class_counts"]) == min(512, 2005 // 4)
      and "adversary_source_samples" in r,
      f"root={r['root_class_counts']}")

print(f"\n{len(FAIL)} failed")
sys.exit(1 if FAIL else 0)
