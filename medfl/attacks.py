"""Adversarial hospitals: what they may corrupt and how.

Two families, distinguished by where they act.

Data-level attacks corrupt the hospital's own training data and then train
honestly on it.  Label flipping relabels a source class; the backdoor patches a
trigger into images and relabels them.  The update that leaves such a hospital
has an ordinary magnitude, which is precisely why norm-based screening cannot
see it.

Update-level attacks train normally (or not at all) and then tamper with the
vector before submission: sign flipping, magnitude scaling, and the two
collusion attacks ALIE and inner-product manipulation, both of which are
constructed to stay inside the distribution a robust rule accepts.
"""

from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np
import torch

DATA_ATTACKS = {"labelflip", "backdoor"}
UPDATE_ATTACKS = {"signflip", "scaling", "alie", "ipm"}
# Built against HTA's own signals; needs both a poisoned and a benign local
# update from each colluder, so the simulator handles it separately.
ADAPTIVE_ATTACKS = {"adaptive"}


def attack_family(name: str) -> str:
    if name in DATA_ATTACKS:
        return "data"
    if name in UPDATE_ATTACKS:
        return "update"
    if name in ADAPTIVE_ATTACKS:
        return "adaptive"
    return "none"


def poison_mode(name: str) -> str:
    """Dataset-level poisoning implied by an attack name."""
    if name == "labelflip":
        return "labelflip"
    if name in ("backdoor", "adaptive"):
        return "backdoor"
    if name == "scaling":
        # Model replacement is the delivery mechanism for a backdoor: the
        # hospital trains on triggered data, then scales the resulting update.
        return "backdoor"
    return "clean"


def select_malicious(n_hospitals: int, fraction: float, seed: int) -> List[int]:
    """Choose the adversarial cohort once, for the whole run.

    A hospital that is compromised stays compromised; an attacker does not get
    to re-roll which sites it controls between rounds.

    The fraction must correspond to a whole number of hospitals.  An earlier
    version rounded silently, so "5%" of ten hospitals meant 0.5 -> 0
    adversaries (Python rounds half to even) and "15%" meant 2, the same as
    20%.  A fraction that cannot be realised is now an error, not a relabelling.
    """
    exact = fraction * n_hospitals
    k = int(round(exact))
    if abs(exact - k) > 1e-6:
        raise ValueError(
            f"malicious_fraction={fraction} of {n_hospitals} hospitals is "
            f"{exact:g} hospitals; choose a fraction giving a whole number")
    if k <= 0:
        return []
    rng = np.random.default_rng(50_000 + seed)
    return sorted(rng.choice(n_hospitals, size=min(k, n_hospitals), replace=False).tolist())


def apply_update_attack(name: str, deltas: Dict[int, torch.Tensor],
                        malicious: Sequence[int], params: Dict,
                        generator: torch.Generator | None = None) -> Dict[int, torch.Tensor]:
    """Rewrite the malicious hospitals' updates in place and return the dict."""
    mal = [h for h in malicious if h in deltas]
    if not mal or attack_family(name) != "update":
        return deltas

    if name == "signflip":
        scale = float(params.get("signflip_scale", 2.0))
        for h in mal:
            deltas[h] = -scale * deltas[h]

    elif name == "scaling":
        gamma = float(params.get("scaling_gamma", 10.0))
        for h in mal:
            deltas[h] = gamma * deltas[h]

    elif name == "alie":
        # Baruch et al., NeurIPS 2019: shift the colluding mean by a fraction of
        # the coordinate-wise standard deviation, staying inside the band that
        # median- and distance-based rules accept.
        z = float(params.get("alie_z", 0.5))
        stack = torch.stack([deltas[h] for h in mal])
        mu = stack.mean(dim=0)
        sd = stack.std(dim=0, unbiased=False) if len(mal) > 1 else torch.zeros_like(mu)
        crafted = mu - z * sd
        for h in mal:
            deltas[h] = crafted.clone()

    elif name == "ipm":
        # Xie et al., UAI 2019: submit a vector whose inner product with the
        # honest descent direction is negative, at a plausible norm.
        eps = float(params.get("ipm_epsilon", 0.5))
        stack = torch.stack([deltas[h] for h in mal])
        crafted = -eps * stack.mean(dim=0)
        for h in mal:
            deltas[h] = crafted.clone()

    return deltas


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a @ b) / (a.norm() * b.norm() + 1e-12))


def craft_adaptive(benign: Dict[int, torch.Tensor], poisoned: Dict[int, torch.Tensor],
                   kappa: float = 0.0,
                   lambdas: Sequence[float] = (1.0, 0.8, 0.6, 0.4, 0.2, 0.1)
                   ) -> Dict[int, torch.Tensor]:
    """An attack built against HTA's three signals.

    Knowledge: only the colluders' own data and the global model -- the same
    threat model as every other attack here; no honest update is observed.
    Each colluder trains twice from the global model, once on its clean shard
    (b_h) and once on its backdoored shard (p_h).  The colluders' mean benign
    update b_bar is their estimate of the consensus direction.

      * direction  -- the poisoning component is added to b_bar with the
        largest step lambda for which the result keeps a cosine of at least
        kappa to b_bar (kappa = 0 means: as aligned as the colluders' own honest
        updates are, on average), so s_h looks honest;
      * magnitude  -- the result is rescaled to the colluders' mean benign
        norm, so m_h is ~1 and median-norm clipping does nothing;
      * validation -- because the submitted model is benign plus a damped
        backdoor, its balanced accuracy on clean data stays near an honest
        model's, so v_h is not depressed.
    """
    mal = sorted(benign)
    if not mal:
        return {}
    b_bar = torch.stack([benign[h] for h in mal]).mean(dim=0)
    target_norm = float(torch.stack([benign[h].norm() for h in mal]).mean())
    if kappa <= 0:
        kappa = sum(_cos(benign[h], b_bar) for h in mal) / len(mal)
    out = {}
    for h in mal:
        direction = poisoned[h] - benign[h]
        crafted = b_bar.clone()
        for lam in lambdas:
            cand = b_bar + lam * direction
            if _cos(cand, b_bar) >= kappa:
                crafted = cand
                break
        out[h] = crafted * (target_norm / (crafted.norm() + 1e-12))
    return out
