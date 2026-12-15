"""Hospital Trust Aggregation (HTA): the mechanism proposed by this study.

The coordinating server cannot see a hospital's data, so it judges a hospital by
the only thing it does see -- the sequence of updates that hospital has sent.
Three per-round signals are computed, each bounded in [0, 1]:

  s_h  directional agreement with a robust consensus direction, taken as the
       coordinate-wise median of the round's updates, which no minority of
       hospitals can move far;
  m_h  magnitude plausibility, 1 when the update norm equals the round median
       and decaying symmetrically in the log domain, so it penalises both the
       inflated updates of model replacement and vanishing ones;
  v_h  balanced accuracy of the hospital's model on the server's small curated
       reference cohort.

Balanced accuracy, rather than plain accuracy, is what makes v_h sensitive to a
targeted attack on a rare class: medical datasets are heavily imbalanced, and a
model that has learned to misclassify one minority condition keeps a high
overall accuracy while its recall on that condition collapses.

The three are combined as a weighted geometric mean, so one near-zero signal
suppresses a hospital regardless of the others, and the result is smoothed into
a reputation that persists across rounds.  A hospital is excluded only when its
reputation is both a statistical outlier (median/MAD) and materially below the
consensus -- the second condition is what keeps honest but unusual hospitals in
the federation when no attack is present.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import torch

EPS = 1e-12


@dataclass
class RoundTrust:
    hospitals: List[int]
    similarity: Dict[int, float] = field(default_factory=dict)
    norm_score: Dict[int, float] = field(default_factory=dict)
    validation: Dict[int, float] = field(default_factory=dict)
    tau: Dict[int, float] = field(default_factory=dict)
    reputation: Dict[int, float] = field(default_factory=dict)
    flagged: List[int] = field(default_factory=list)
    threshold: float = 0.0


class TrustTracker:
    """Carries per-hospital reputation across communication rounds."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.T: Dict[int, float] = {}      # reputation EMA
        self.S: Dict[int, float] = {}      # EMA of tau^2, for the variance penalty
        self.round = 0

    # ---------------- individual signals ----------------
    @staticmethod
    def _median_direction(stack: torch.Tensor) -> torch.Tensor:
        return stack.median(dim=0).values

    def _similarity(self, stack: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        if not self.cfg.use_similarity:
            return torch.ones(stack.shape[0])
        ref_n = ref / (ref.norm() + EPS)
        rows = stack / (stack.norm(dim=1, keepdim=True) + EPS)
        return (rows @ ref_n).clamp(min=0.0)

    def _norm_scores(self, norms: torch.Tensor) -> torch.Tensor:
        if not self.cfg.use_norm:
            return torch.ones_like(norms)
        med = norms.median().clamp(min=EPS)
        # Symmetric in the log domain, so a 2x inflated and a 2x shrunken update
        # are penalised equally.  Being a ratio, it needs no absolute scale and
        # adapts as updates shrink over training.
        return torch.exp(-(torch.log((norms + EPS) / med)).abs())

    def _val_scores(self, accs: Optional[Sequence[float]], n: int) -> torch.Tensor:
        if not self.cfg.use_validation or accs is None:
            return torch.ones(n)
        a = torch.tensor(list(accs), dtype=torch.float32)
        med = a.median().clamp(min=EPS)
        return (a / med).clamp(0.0, 1.0)

    # ---------------- scoring ----------------
    def score(self, deltas: Dict[int, torch.Tensor],
              val_accs: Optional[Dict[int, float]] = None) -> RoundTrust:
        self.round += 1
        cfg = self.cfg
        hospitals = sorted(deltas)
        stack = torch.stack([deltas[h] for h in hospitals])
        norms = stack.norm(dim=1)

        ref = self._median_direction(stack)
        sim = self._similarity(stack, ref)
        nrm = self._norm_scores(norms)
        val = self._val_scores([val_accs[h] for h in hospitals] if val_accs else None,
                               len(hospitals))

        rt = RoundTrust(hospitals=hospitals)
        for i, h in enumerate(hospitals):
            s, m, v = float(sim[i]), float(nrm[i]), float(val[i])
            tau = (max(s, 0.0) ** cfg.w_similarity) * (m ** cfg.w_norm) * (v ** cfg.w_validation)
            rt.similarity[h], rt.norm_score[h], rt.validation[h], rt.tau[h] = s, m, v, tau

            beta = cfg.ema
            self.T[h] = tau if h not in self.T else beta * self.T[h] + (1 - beta) * tau
            self.S[h] = tau ** 2 if h not in self.S else beta * self.S[h] + (1 - beta) * tau ** 2
            # Behavioural consistency: a hospital that alternates between
            # plausible and implausible rounds has a high implied variance even
            # when its mean score looks unremarkable.
            var = max(self.S[h] - self.T[h] ** 2, 0.0)
            rt.reputation[h] = self.T[h] * float(torch.exp(torch.tensor(
                -cfg.consistency_penalty * (var ** 0.5))))

        rt.flagged, rt.threshold = self._detect(rt)
        return rt

    def _detect(self, rt: RoundTrust) -> Tuple[List[int], float]:
        cfg = self.cfg
        vals = torch.tensor([rt.reputation[h] for h in rt.hospitals], dtype=torch.float32)
        med = vals.median()
        mad = (vals - med).abs().median() * 1.4826
        thr = float(med - cfg.mad_lambda * mad)
        if self.round <= cfg.warmup_rounds:
            return [], thr
        # A MAD rule is scale invariant, so on an attack-free round it would
        # still flag whatever sits in the lower tail.  Requiring the hospital to
        # be *materially* below the consensus as well is what keeps honest sites
        # in the federation when nobody is attacking.
        rel = float(med) * cfg.rel_floor
        flagged = [h for h in rt.hospitals
                   if (rt.reputation[h] < thr and rt.reputation[h] < rel)
                   or rt.reputation[h] < cfg.trust_floor]
        # Never exclude everyone: if the rule degenerates, keep the better half
        # so the global model still makes progress.
        if len(flagged) >= len(rt.hospitals):
            keep = sorted(rt.hospitals, key=lambda h: -rt.reputation[h])
            keep = keep[: max(1, len(rt.hospitals) // 2)]
            flagged = [h for h in rt.hospitals if h not in keep]
        return flagged, thr

    # ---------------- aggregation weights ----------------
    def weights(self, rt: RoundTrust, sizes: Dict[int, int]) -> Dict[int, float]:
        """Reputation- and size-proportional convex weights over kept hospitals.

        Size still matters: a large hospital with a good record should count for
        more than a small one with the same record, exactly as in FedAvg.
        """
        active = [h for h in rt.hospitals if h not in rt.flagged] or rt.hospitals
        raw = {h: max(rt.reputation[h], 0.0) * float(sizes.get(h, 1)) for h in active}
        total = sum(raw.values())
        if total <= EPS:
            return {h: 1.0 / len(active) for h in active}
        return {h: v / total for h, v in raw.items()}
