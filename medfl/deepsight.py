"""DeepSight (Rieger et al., NDSS 2022): backdoor filtering by deep model inspection.

Reimplemented from the paper's description; no official code was available to
us.  Per round, for every submitted update:

  NEUPs    normalised update energies of the output neurons,
           e_j = |db_j| + sum_k |dW_jk|,  c_j = e_j^2 / sum_j e_j^2;
  TEs      threshold exceedings, #{j : c_j > max(0.01, 1/P) * max_j c_j}.
           A backdoored model is trained on a more homogeneous label
           distribution and has fewer; a model whose TE is at most half the
           round's median is labelled suspicious;
  DDifs    division differences: mean over random inputs of p_local / p_global,
           for three random-input seeds;
  cosine   pairwise cosine distance of the output-layer bias updates.

Each of the five feature sets is clustered with HDBSCAN; the clusterings are
combined into one distance (one minus the fraction of clusterings that put two
models together) and clustered again.  A cluster is accepted when fewer than
tau = 1/3 of its members are labelled suspicious.  Accepted updates are clipped
to the median norm and averaged (done by the caller).

Deviation from the paper, stated in the manuscript: 2000 random inputs per seed
rather than 20000, to keep the per-round cost of the grid tractable.
"""

from __future__ import annotations

import copy
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from .models import vector_to_state


def _hdbscan(features: np.ndarray, precomputed: bool = False) -> np.ndarray:
    from sklearn.cluster import HDBSCAN

    n = features.shape[0]
    if n < 3:
        return np.arange(n)
    lab = HDBSCAN(metric="precomputed" if precomputed else "euclidean",
                  min_cluster_size=2, min_samples=1,
                  allow_single_cluster=True).fit_predict(features)
    # Noise points are singletons, each its own cluster.
    nxt = lab.max() + 1
    for i in range(n):
        if lab[i] < 0:
            lab[i] = nxt
            nxt += 1
    return lab


@torch.no_grad()
def _softmax_on(model, vec, ctx, x) -> torch.Tensor:
    state = vector_to_state(vec.to(ctx["device"]), ctx["global_state"], ctx["keys"])
    model.load_state_dict(state, strict=False)
    model.eval()
    return torch.softmax(model(x), dim=1).double().cpu()


def deepsight_select(hospitals: List[int], stack: torch.Tensor, ctx: Dict,
                     generator: Optional[torch.Generator] = None,
                     tau: float = 1 / 3, n_samples: int = 2000,
                     n_seeds: int = 3) -> Tuple[List[int], Dict]:
    n = stack.shape[0]
    ws, we, bs, be = ctx["out_slices"]
    P = be - bs
    dW = stack[:, ws:we].reshape(n, P, -1)
    db = stack[:, bs:be]

    # --- NEUPs and threshold exceedings
    energy = db.abs() + dW.abs().sum(dim=2)
    neup = energy ** 2 / (energy ** 2).sum(dim=1, keepdim=True).clamp(min=1e-24)
    xi = max(0.01, 1.0 / P)
    te = (neup > xi * neup.max(dim=1, keepdim=True).values).sum(dim=1).numpy()
    boundary = float(np.median(te)) / 2.0
    suspicious = te <= boundary

    # --- DDifs on random inputs
    model = copy.deepcopy(ctx["model"])
    gvec = ctx["global_vec"]
    ddifs = []
    for _ in range(n_seeds):
        x = torch.rand((n_samples,) + tuple(ctx["in_shape"]), generator=generator)
        x = x.to(ctx["device"])
        pg = _softmax_on(model, gvec, ctx, x).clamp(min=1e-12)
        feats = []
        for i in range(n):
            pl = _softmax_on(model, gvec + stack[i], ctx, x)
            feats.append((pl / pg).mean(dim=0).numpy())
        ddifs.append(np.stack(feats))

    # --- cosine distance of output-bias updates
    from .defenses import cosine_distance_matrix
    cosd = cosine_distance_matrix(db)

    clusterings = [_hdbscan(cosd, precomputed=True), _hdbscan(neup.double().numpy())]
    clusterings += [_hdbscan(d) for d in ddifs]
    same = np.zeros((n, n))
    for lab in clusterings:
        same += (lab[:, None] == lab[None, :])
    combined = 1.0 - same / len(clusterings)
    final = _hdbscan(combined, precomputed=True)

    keep = []
    for c in set(final.tolist()):
        members = [i for i in range(n) if final[i] == c]
        if np.mean([suspicious[i] for i in members]) < tau:
            keep += members
    if not keep:                       # degenerate round: fall back to the
        keep = [i for i in range(n) if not suspicious[i]] or list(range(n))
    diag = {"threshold_exceedings": [int(t) for t in te],
            "suspicious": [hospitals[i] for i in range(n) if suspicious[i]]}
    return sorted(hospitals[i] for i in keep), diag
