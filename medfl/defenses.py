"""Aggregation rules.

Every rule sees the same interface -- a mapping from hospital id to a flat update
vector, plus the hospitals' dataset sizes -- and returns an aggregated update
together with the weight it gave each hospital.  Reporting the weights, not only
the result, is what makes it possible to ask how much influence an adversary
actually obtained under each rule.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch

from .trust import RoundTrust, TrustTracker

EPS = 1e-12


@dataclass
class AggregationResult:
    update: torch.Tensor
    weights: Dict[int, float]
    flagged: List[int] = field(default_factory=list)
    diagnostics: Dict = field(default_factory=dict)


def _stack(deltas: Dict[int, torch.Tensor]):
    hospitals = sorted(deltas)
    return hospitals, torch.stack([deltas[h] for h in hospitals])


def _size_weights(hospitals: List[int], sizes: Dict[int, int]) -> Dict[int, float]:
    tot = sum(max(sizes.get(h, 1), 1) for h in hospitals)
    return {h: max(sizes.get(h, 1), 1) / tot for h in hospitals}


def clip_to_median_norm(deltas: Dict[int, torch.Tensor]) -> Dict[int, torch.Tensor]:
    """Scale down any update longer than the round's median norm.

    Bounds the influence of a hospital that evades exclusion, and is a no-op for
    every update that is already of ordinary length.
    """
    norms = torch.stack([d.norm() for d in deltas.values()])
    med = norms.median().clamp(min=EPS)
    return {h: d * torch.clamp(med / (d.norm() + EPS), max=1.0) for h, d in deltas.items()}


# ---------------------------------------------------------------------------
# Baselines
# ---------------------------------------------------------------------------
def agg_fedavg(deltas, sizes, **_) -> AggregationResult:
    """McMahan et al., AISTATS 2017.  FedProx shares this rule; the proximal
    term acts in the hospital's local objective, not in aggregation."""
    hospitals = sorted(deltas)
    w = _size_weights(hospitals, sizes)
    return AggregationResult(update=sum(w[h] * deltas[h] for h in hospitals), weights=w)


def agg_median(deltas, sizes, **_) -> AggregationResult:
    """Yin et al., ICML 2018: coordinate-wise median."""
    hospitals, stack = _stack(deltas)
    return AggregationResult(update=stack.median(dim=0).values,
                             weights={h: 1 / len(hospitals) for h in hospitals})


def agg_trimmed_mean(deltas, sizes, trim_ratio: float = 0.2, **_) -> AggregationResult:
    """Yin et al., ICML 2018: discard the extreme coordinates, then average."""
    hospitals, stack = _stack(deltas)
    n = stack.shape[0]
    k = int(trim_ratio * n)
    if 2 * k >= n:
        k = max((n - 1) // 2, 0)
    srt, _ = stack.sort(dim=0)
    kept = srt[k:n - k] if k > 0 else srt
    return AggregationResult(update=kept.mean(dim=0),
                             weights={h: 1 / len(hospitals) for h in hospitals})


def _krum_scores(stack: torch.Tensor, n_byzantine: int) -> torch.Tensor:
    n = stack.shape[0]
    d2 = torch.cdist(stack, stack) ** 2
    # Sum of squared distances to the closest n - f - 2 neighbours.
    keep = max(n - n_byzantine - 2, 1)
    srt, _ = d2.sort(dim=1)
    return srt[:, 1:keep + 1].sum(dim=1)


def agg_krum(deltas, sizes, n_byzantine: int = 1, multi: int = 1, **_) -> AggregationResult:
    """Blanchard et al., NeurIPS 2017.  multi=1 is Krum, multi>1 Multi-Krum."""
    hospitals, stack = _stack(deltas)
    scores = _krum_scores(stack, n_byzantine)
    m = max(1, min(multi, stack.shape[0]))
    order = scores.argsort()[:m].tolist()
    chosen = [hospitals[i] for i in order]
    upd = torch.stack([deltas[h] for h in chosen]).mean(dim=0)
    w = {h: (1 / len(chosen) if h in chosen else 0.0) for h in hospitals}
    return AggregationResult(update=upd, weights=w,
                             flagged=[h for h in hospitals if h not in chosen],
                             diagnostics={"krum_scores": scores.tolist()})


def agg_fltrust(deltas, sizes, server_delta: Optional[torch.Tensor] = None,
                **_) -> AggregationResult:
    """Cao et al., NDSS 2021: ReLU cosine against a server update, with norms
    rescaled to the server's."""
    hospitals, _ = _stack(deltas)
    if server_delta is None:
        return agg_fedavg(deltas, sizes)
    g0 = server_delta
    g0n = g0.norm().clamp(min=EPS)
    ts, normed = {}, {}
    for h in hospitals:
        d = deltas[h]
        dn = d.norm().clamp(min=EPS)
        ts[h] = float(torch.clamp((d @ g0) / (dn * g0n), min=0.0))
        normed[h] = d * (g0n / dn)
    tot = sum(ts.values())
    if tot <= EPS:
        return AggregationResult(update=torch.zeros_like(g0),
                                 weights={h: 0.0 for h in hospitals},
                                 flagged=list(hospitals))
    w = {h: ts[h] / tot for h in hospitals}
    return AggregationResult(update=sum(w[h] * normed[h] for h in hospitals), weights=w,
                             flagged=[h for h in hospitals if ts[h] <= EPS],
                             diagnostics={"trust": ts})


def cosine_distance_matrix(stack: torch.Tensor):
    """Pairwise cosine distance, exactly symmetric with a zero diagonal.

    Computed in float64 and symmetrised: float32 rounding makes u @ u.T
    asymmetric in the last bit, which HDBSCAN's precomputed mode rejects.
    """
    s = stack.double()
    unit = s / (s.norm(dim=1, keepdim=True) + EPS)
    dist = (1.0 - unit @ unit.T).clamp(min=0.0)
    dist = 0.5 * (dist + dist.T)
    dist.fill_diagonal_(0.0)
    return dist.numpy()


def agg_rfa(deltas, sizes, iters: int = 8, nu: float = 1e-6, **_) -> AggregationResult:
    """Pillutla et al., IEEE TSP 2022 (RFA): the size-weighted geometric median,
    computed with the smoothed Weiszfeld algorithm."""
    hospitals, stack = _stack(deltas)
    a = torch.tensor([float(max(sizes.get(h, 1), 1)) for h in hospitals])
    a = a / a.sum()
    z = (a[:, None] * stack).sum(dim=0)
    beta = a
    for _ in range(iters):
        dist = (stack - z).norm(dim=1).clamp(min=nu)
        beta = a / dist
        beta = beta / beta.sum()
        z = (beta[:, None] * stack).sum(dim=0)
    return AggregationResult(update=z,
                             weights={h: float(beta[i]) for i, h in enumerate(hospitals)})


def agg_bulyan(deltas, sizes, n_byzantine: int = 1, **_) -> AggregationResult:
    """El Mhamdi et al., ICML 2018.

    Select theta = n - 2f updates by repeated Krum, then average, per
    coordinate, the beta = theta - 2f values closest to the coordinate median.
    Bulyan's guarantee needs n >= 4f + 3; with ten hospitals and two adversaries
    that does not hold (it would need eleven), so here it is run as a heuristic
    and given the true f, exactly as Krum is.
    """
    hospitals, stack = _stack(deltas)
    n, f = stack.shape[0], max(int(n_byzantine), 0)
    theta = max(n - 2 * f, 1)
    remaining = list(range(n))
    selected: List[int] = []
    while len(selected) < theta and remaining:
        sub = stack[remaining]
        if len(remaining) > 2:
            pick = int(_krum_scores(sub, f).argmin())
        else:
            pick = 0
        selected.append(remaining.pop(pick))
    sel = stack[selected]
    beta = max(theta - 2 * f, 1)
    med = sel.median(dim=0).values
    order = (sel - med).abs().argsort(dim=0)[:beta]
    upd = torch.gather(sel, 0, order).mean(dim=0)
    chosen = {hospitals[i] for i in selected}
    w = {h: (1 / len(chosen) if h in chosen else 0.0) for h in hospitals}
    return AggregationResult(update=upd, weights=w,
                             flagged=[h for h in hospitals if h not in chosen])


def agg_flame(deltas, sizes, generator: Optional[torch.Generator] = None,
              flame_lambda: float = 0.001, **_) -> AggregationResult:
    """Nguyen et al., USENIX Security 2022 (FLAME).

    1. HDBSCAN on pairwise cosine distances, min_cluster_size = n/2 + 1; only
       the majority cluster is admitted.
    2. Every admitted update is clipped to the median L2 norm S_t of all updates.
    3. Gaussian noise with sigma = lambda * S_t is added to the aggregate
       (lambda = 0.001, the authors' value for image classification).
    The cosine is taken between updates rather than between full local models:
    the server here receives updates, and both share the global model as offset.
    """
    from sklearn.cluster import HDBSCAN

    hospitals, stack = _stack(deltas)
    n = stack.shape[0]
    dist = cosine_distance_matrix(stack)
    labels = HDBSCAN(metric="precomputed", min_cluster_size=n // 2 + 1,
                     min_samples=1, allow_single_cluster=True).fit_predict(dist)
    clusters = [c for c in set(labels.tolist()) if c >= 0]
    if clusters:
        big = max(clusters, key=lambda c: (labels == c).sum())
        keep = [i for i in range(n) if labels[i] == big]
    else:
        keep = list(range(n))            # no structure found: admit everyone
    norms = stack.norm(dim=1)
    s_t = float(norms.median())
    clipped = [stack[i] * min(1.0, s_t / (float(norms[i]) + EPS)) for i in keep]
    upd = torch.stack(clipped).mean(dim=0)
    noise = torch.randn(upd.shape, generator=generator) * (flame_lambda * s_t)
    upd = upd + noise
    kept = {hospitals[i] for i in keep}
    w = {h: (1 / len(kept) if h in kept else 0.0) for h in hospitals}
    return AggregationResult(update=upd, weights=w,
                             flagged=[h for h in hospitals if h not in kept])


def agg_deepsight(deltas, sizes, deepsight_ctx: Optional[Dict] = None,
                  generator: Optional[torch.Generator] = None,
                  tau: float = 1 / 3, **_) -> AggregationResult:
    """Rieger et al., NDSS 2022 (DeepSight).  Implementation in medfl/deepsight.py."""
    from .deepsight import deepsight_select

    hospitals, stack = _stack(deltas)
    if deepsight_ctx is None:
        return agg_fedavg(deltas, sizes)
    keep, diag = deepsight_select(hospitals, stack, deepsight_ctx, generator, tau)
    norms = stack.norm(dim=1)
    med = float(norms.median())
    idx = [hospitals.index(h) for h in keep]
    clipped = [stack[i] * min(1.0, med / (float(norms[i]) + EPS)) for i in idx]
    upd = torch.stack(clipped).mean(dim=0)
    w = {h: (1 / len(keep) if h in keep else 0.0) for h in hospitals}
    return AggregationResult(update=upd, weights=w,
                             flagged=[h for h in hospitals if h not in keep],
                             diagnostics=diag)


# ---------------------------------------------------------------------------
# Proposed rule
# ---------------------------------------------------------------------------
def agg_hta(deltas, sizes, tracker: TrustTracker = None,
            val_accs: Optional[Dict[int, float]] = None, **_) -> AggregationResult:
    """Hospital Trust Aggregation: reputation-weighted, with adaptive exclusion."""
    if tracker is None:
        return agg_fedavg(deltas, sizes)
    used = clip_to_median_norm(deltas) if tracker.cfg.clip_updates else dict(deltas)
    rt: RoundTrust = tracker.score(deltas, val_accs=val_accs)
    w = tracker.weights(rt, sizes)
    upd = sum(w[h] * used[h] for h in w)
    full = {h: w.get(h, 0.0) for h in rt.hospitals}
    return AggregationResult(
        update=upd, weights=full, flagged=list(rt.flagged),
        diagnostics={
            "tau": rt.tau, "reputation": rt.reputation, "threshold": rt.threshold,
            "similarity": rt.similarity, "norm_score": rt.norm_score,
            "validation": rt.validation,
        })


AGGREGATORS = {
    "fedavg": agg_fedavg,
    "median": agg_median,
    "trimmedmean": agg_trimmed_mean,
    "krum": agg_krum,
    "multikrum": agg_krum,
    "fltrust": agg_fltrust,
    "rfa": agg_rfa,
    "bulyan": agg_bulyan,
    "flame": agg_flame,
    "deepsight": agg_deepsight,
    "hta": agg_hta,
}


def aggregate(name: str, deltas, sizes, **kwargs) -> AggregationResult:
    if name not in AGGREGATORS:
        raise ValueError(f"unknown aggregator '{name}'")
    if name == "krum":
        kwargs["multi"] = 1
    return AGGREGATORS[name](deltas, sizes, **kwargs)
