"""Synthetic sanity checks for the aggregation rules, attacks and metrics.

No dataset is needed: honest updates are drawn around a shared direction and
adversarial ones injected, so each rule can be checked for the property it is
supposed to have.  Run with:  python experiments/test_components.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

from medfl.attacks import apply_update_attack, craft_adaptive, poison_mode, select_malicious
from medfl.data import PoisonedSubset, TriggeredTestSet, apply_trigger
from medfl.defenses import aggregate, clip_to_median_norm
from medfl.metrics import (attack_success_rate, classification_metrics,
                           detection_metrics, fairness_metrics, roc_auc)
from medfl.config import TrustConfig
from medfl.trust import TrustTracker

D = 64
PASS, FAIL = [], []


def check(name: str, cond: bool, detail: str = "") -> None:
    (PASS if cond else FAIL).append(name)
    print(("  PASS  " if cond else "  FAIL  ") + name + (f"   [{detail}]" if detail else ""))


def make_round(n_honest=8, n_mal=2, seed=0, spread=0.3):
    g = torch.Generator().manual_seed(seed)
    direction = torch.randn(D, generator=g)
    direction = direction / direction.norm()
    deltas, sizes = {}, {}
    for i in range(n_honest + n_mal):
        noise = torch.randn(D, generator=g)
        deltas[i] = direction + noise / noise.norm() * spread
        sizes[i] = 100
    return deltas, sizes, list(range(n_honest, n_honest + n_mal)), direction


def cos(a, b):
    return float((a @ b) / (a.norm() * b.norm() + 1e-12))


# ---------------------------------------------------------------- attacks
print("\n[attacks]")
d, s, mal, ref = make_round()
d1 = apply_update_attack("signflip", {k: v.clone() for k, v in d.items()}, mal,
                         {"signflip_scale": 2.0})
check("sign flip reverses and doubles the malicious update",
      cos(d1[mal[0]], d[mal[0]]) < -0.99 and
      abs(d1[mal[0]].norm() / d[mal[0]].norm() - 2.0) < 1e-4)

d2 = apply_update_attack("scaling", {k: v.clone() for k, v in d.items()}, mal,
                         {"scaling_gamma": 10.0})
check("scaling inflates the norm tenfold",
      abs(d2[mal[0]].norm() / d[mal[0]].norm() - 10.0) < 1e-4)

d3 = apply_update_attack("alie", {k: v.clone() for k, v in d.items()}, mal,
                         {"alie_z": 0.5})
check("ALIE makes colluders identical", torch.allclose(d3[mal[0]], d3[mal[1]]))
check("ALIE stays close to the honest direction", cos(d3[mal[0]], ref) > 0.8,
      f"cos={cos(d3[mal[0]], ref):.3f}")

d4 = apply_update_attack("ipm", {k: v.clone() for k, v in d.items()}, mal,
                         {"ipm_epsilon": 0.5})
check("IPM points against the honest direction", cos(d4[mal[0]], ref) < 0)

check("honest updates are untouched by an update attack",
      all(torch.equal(d1[i], d[i]) for i in range(8)))
check("malicious cohort is stable across calls",
      select_malicious(10, 0.2, 7) == select_malicious(10, 0.2, 7))
check("malicious cohort size follows the fraction",
      len(select_malicious(10, 0.3, 1)) == 3 and len(select_malicious(20, 0.2, 1)) == 4)


def _raises(fn) -> bool:
    try:
        fn()
    except ValueError:
        return True
    return False


check("a fraction that is not a whole number of hospitals is rejected",
      _raises(lambda: select_malicious(10, 0.05, 1))
      and _raises(lambda: select_malicious(10, 0.15, 1))
      and len(select_malicious(10, 0.1, 1)) == 1
      and len(select_malicious(10, 0.4, 1)) == 4)

# Adaptive attack: benign updates around the shared direction, poisoned ones
# pulled towards an orthogonal backdoor direction.
d, s, mal, ref = make_round()
g_bd = torch.Generator().manual_seed(99)
bd_dir = torch.randn(D, generator=g_bd)
bd_dir = bd_dir - (bd_dir @ ref) * ref
bd_dir = bd_dir / bd_dir.norm()
benign = {h: d[h] for h in mal}
poisoned = {h: d[h] + 1.5 * bd_dir for h in mal}
crafted = craft_adaptive(benign, poisoned)
b_bar = torch.stack([benign[h] for h in mal]).mean(dim=0)
kappa = np.mean([cos(benign[h], b_bar) for h in mal])
tnorm = float(torch.stack([benign[h].norm() for h in mal]).mean())
check("adaptive update keeps the colluders' own alignment to their consensus",
      all(cos(crafted[h], b_bar) >= kappa - 1e-6 for h in mal),
      f"kappa={kappa:.3f} got={[round(cos(crafted[h], b_bar), 3) for h in mal]}")
check("adaptive update is rescaled to the colluders' benign norm",
      all(abs(float(crafted[h].norm()) - tnorm) < 1e-4 for h in mal))
check("adaptive update still carries the backdoor component",
      all(float(crafted[h] @ bd_dir) > 0.05 for h in mal),
      f"{[round(float(crafted[h] @ bd_dir), 3) for h in mal]}")

# ---------------------------------------------------------------- clipping
print("\n[clipping]")
d, s, mal, ref = make_round()
d[mal[0]] = d[mal[0]] * 25.0
clipped = clip_to_median_norm(d)
norms = torch.stack([v.norm() for v in clipped.values()])
check("clipping bounds every update to the median norm",
      float(norms.max()) <= float(torch.stack([v.norm() for v in d.values()]).median()) + 1e-4)
check("clipping leaves ordinary updates unchanged",
      torch.allclose(clipped[0], d[0], atol=1e-6))

# ---------------------------------------------------------------- aggregators
print("\n[aggregators]")
d, s, mal, ref = make_round()
check("FedAvg weights sum to one",
      abs(sum(aggregate("fedavg", d, s).weights.values()) - 1) < 1e-6)

# A purely inflated update keeps the honest *direction*, so it distorts the
# magnitude of the aggregate rather than its bearing -- which is why an
# inflated update is dangerous even though a cosine test would clear it.
d_big = {k: v.clone() for k, v in d.items()}
for m in mal:
    d_big[m] = d_big[m] * 60.0
honest_norm = aggregate("fedavg", d, s).update.norm()
res_avg = aggregate("fedavg", d_big, s)
res_med = aggregate("median", d_big, s)
check("magnitude inflation blows up the FedAvg step size",
      float(res_avg.update.norm() / honest_norm) > 8,
      f"x{float(res_avg.update.norm() / honest_norm):.1f}")
check("the median keeps the step size sane",
      float(res_med.update.norm() / honest_norm) < 2,
      f"x{float(res_med.update.norm() / honest_norm):.2f}")
check("trimmed mean keeps the step size sane",
      float(aggregate("trimmedmean", d_big, s).update.norm() / honest_norm) < 2)

# A sign-flipped adversary attacks the direction instead.
d_flip = {k: v.clone() for k, v in d.items()}
for m in mal:
    d_flip[m] = -4.0 * d_flip[m]
check("sign flipping drags FedAvg off the honest direction",
      cos(aggregate("fedavg", d_flip, s).update, ref) < 0.5,
      f"cos={cos(aggregate('fedavg', d_flip, s).update, ref):.3f}")
check("the median holds direction under sign flipping",
      cos(aggregate("median", d_flip, s).update, ref) > 0.9,
      f"cos={cos(aggregate('median', d_flip, s).update, ref):.3f}")
check("Krum selects a single hospital",
      sum(1 for w in aggregate("krum", d_big, s, n_byzantine=2).weights.values() if w > 0) == 1)
res_mk = aggregate("multikrum", d_big, s, n_byzantine=2, multi=8)
check("Multi-Krum excludes the inflated hospitals",
      all(res_mk.weights[m] == 0 for m in mal))

# ------------------------------------------------- baselines added in revision
print("\n[revision baselines]")
d, s, mal, ref = make_round()
d_sc = apply_update_attack("scaling", {k: v.clone() for k, v in d.items()}, mal,
                           {"scaling_gamma": 10.0})
d_sf = apply_update_attack("signflip", {k: v.clone() for k, v in d.items()}, mal,
                           {"signflip_scale": 2.0})

r = aggregate("rfa", d_sc, s)
check("RFA (geometric median) keeps the step size sane under scaling",
      float(r.update.norm()) < 1.5, f"norm={float(r.update.norm()):.2f}")
check("RFA holds direction under sign flipping",
      cos(aggregate("rfa", d_sf, s).update, ref) > 0.9)
check("RFA weights sum to one", abs(sum(r.weights.values()) - 1) < 1e-6)

r = aggregate("bulyan", d_sc, s, n_byzantine=2)
check("Bulyan excludes the inflated hospitals",
      all(r.weights[m] == 0 for m in mal) and float(r.update.norm()) < 1.5)
check("Bulyan holds direction under sign flipping",
      cos(aggregate("bulyan", d_sf, s, n_byzantine=2).update, ref) > 0.9)

gen = torch.Generator().manual_seed(0)
r = aggregate("flame", d_sf, s, generator=gen)
check("FLAME admits only the majority cluster under sign flipping",
      all(m in r.flagged for m in mal) and not any(h in r.flagged for h in range(8)),
      f"flagged={r.flagged}")
r = aggregate("flame", d_sc, s, generator=torch.Generator().manual_seed(0))
check("FLAME clips to the median norm", float(r.update.norm()) < 1.5,
      f"norm={float(r.update.norm()):.2f}")

# ---------------------------------------------------------------- trust
print("\n[trust module]")


def run_hta(attack: str, params: dict, rounds: int = 6, val_gap: float = 0.35):
    cfg = TrustConfig(warmup_rounds=1)
    tr = TrustTracker(cfg)
    last = None
    for r in range(rounds):
        d, s, mal, ref = make_round(seed=r)
        if attack:
            d = apply_update_attack(attack, d, mal, params)
        # Adversaries score worse on the server's reference cohort.
        val = {i: (0.9 - val_gap if i in mal else 0.9) for i in d}
        last = aggregate("hta", d, s, tracker=tr, val_accs=val)
    return last, mal, ref


res, mal, ref = run_hta("scaling", {"scaling_gamma": 10.0})
check("HTA flags magnitude-inflating hospitals", all(m in res.flagged for m in mal),
      f"flagged={res.flagged}")
check("HTA gives flagged hospitals zero weight",
      all(res.weights.get(m, 0.0) == 0.0 for m in mal))

res, mal, ref = run_hta("signflip", {"signflip_scale": 2.0})
check("HTA flags sign-flipping hospitals", all(m in res.flagged for m in mal),
      f"flagged={res.flagged}")

res, mal, ref = run_hta("alie", {"alie_z": 0.5})
check("HTA catches ALIE through the validation signal",
      all(m in res.flagged for m in mal), f"flagged={res.flagged}")

res, mal, ref = run_hta("", {}, val_gap=0.0)
check("HTA flags nobody when every hospital behaves", res.flagged == [],
      f"flagged={res.flagged}")
check("HTA weights sum to one", abs(sum(res.weights.values()) - 1) < 1e-6)
check("HTA agrees with FedAvg's direction when there is no attack",
      cos(res.update, ref) > 0.97)

cfg_off = TrustConfig(use_similarity=False, use_norm=False, use_validation=False,
                      clip_updates=False, warmup_rounds=99)
tr_off = TrustTracker(cfg_off)
d, s, mal, ref = make_round()
r_off = aggregate("hta", d, s, tracker=tr_off, val_accs=None)
r_avg = aggregate("fedavg", d, s)
check("HTA with every signal disabled reduces to FedAvg",
      torch.allclose(r_off.update, r_avg.update, atol=1e-5))

# ---------------------------------------------------------- data poisoning
print("\n[data poisoning]")


class _Toy(torch.utils.data.Dataset):
    """Eight 1x8x8 images, brightest top-left so the trigger corner is not
    already the maximum -- otherwise the trigger check passes vacuously."""

    def __len__(self):
        return 8

    def __getitem__(self, i):
        x = torch.linspace(1.0, 0.0, 64).reshape(1, 8, 8) * 0.5 + float(i) / 100.0
        return x, i


toy, idx = _Toy(), list(range(8))
flip = PoisonedSubset(toy, idx, mode="labelflip", source_class=0, target_class=5)
check("label flip relabels only the source class",
      [flip[i][1] for i in range(8)] == [5, 1, 2, 3, 4, 5, 6, 7])
check("label flip leaves images untouched", torch.equal(flip[3][0], toy[3][0]))

bd = PoisonedSubset(toy, idx, mode="backdoor", source_class=0, target_class=5)
check("backdoor relabels every poisoned sample to the target",
      set(bd[i][1] for i in range(8)) == {5})
x_bd, x_cl = bd[2][0], toy[2][0]
check("backdoor stamps a bright corner and leaves the rest alone",
      float(x_bd[:, -1, -1]) == float(x_cl.max())
      and float(x_bd[:, -1, -1]) > float(x_cl[:, -1, -1])
      and torch.equal(x_bd[:, :4, :4], x_cl[:, :4, :4]))
_before = toy[1][0].clone()
check("apply_trigger copies rather than patching in place",
      torch.equal(toy[1][0], _before) and not torch.equal(apply_trigger(toy[1][0]), toy[1][0]))
check("scaling is delivered as a backdoor at the data level",
      poison_mode("scaling") == "backdoor" and poison_mode("labelflip") == "labelflip"
      and poison_mode("signflip") == "clean")
trig = TriggeredTestSet(toy, np.array(idx), np.array(idx), target_class=5)
check("triggered test set excludes the target class", len(trig) == 7)

# ---------------------------------------------------------------- metrics
print("\n[metrics]")
y = np.array([0, 0, 0, 1, 1, 1, 2, 2])
p = np.array([0, 0, 1, 1, 1, 1, 2, 0])
m = classification_metrics(y, p, 3)
check("accuracy counts exact matches", abs(m["accuracy"] - 6 / 8) < 1e-9)
check("balanced accuracy is mean per-class recall",
      abs(m["balanced_accuracy"] - np.mean([2 / 3, 3 / 3, 1 / 2])) < 1e-9,
      f"{m['balanced_accuracy']:.4f}")
check("worst-class recall finds the weakest class",
      abs(m["worst_class_recall"] - 0.5) < 1e-9)

# Imbalance is the reason balanced accuracy is the headline metric here.
y_imb = np.array([0] * 90 + [1] * 10)
p_all0 = np.zeros(100, dtype=int)
m_imb = classification_metrics(y_imb, p_all0, 2)
check("a majority-class-only model scores high accuracy but low balanced accuracy",
      m_imb["accuracy"] == 0.9 and m_imb["balanced_accuracy"] == 0.5,
      f"acc={m_imb['accuracy']:.2f} bal={m_imb['balanced_accuracy']:.2f}")

check("ASR counts source samples predicted as the target",
      abs(attack_success_rate(np.array([0, 0, 0, 1]), np.array([5, 5, 0, 5]), 0, 5)
          - 2 / 3) < 1e-9)

scores = np.array([[0.9, 0.1], [0.8, 0.2], [0.3, 0.7], [0.2, 0.8]])
check("ROC-AUC is 1 for a perfectly ranked binary problem",
      abs(roc_auc(np.array([0, 0, 1, 1]), scores, 2) - 1.0) < 1e-9)

dm = detection_metrics(flagged=[8, 9, 3], malicious=[8, 9, 10], participants=list(range(10)))
check("detection rate counts only participating adversaries",
      abs(dm["detection_rate"] - 1.0) < 1e-9, f"dr={dm['detection_rate']}")
check("false positives are counted", dm["fp"] == 1)

fm = fairness_metrics({0: 0.9, 1: 0.6, 2: 0.75})
check("fairness reports the worst-served hospital and the spread",
      abs(fm["hospital_acc_min"] - 0.6) < 1e-9 and abs(fm["hospital_acc_gap"] - 0.3) < 1e-9)

print(f"\n{len(PASS)} passed, {len(FAIL)} failed")
if FAIL:
    print("failed:", FAIL)
    sys.exit(1)
