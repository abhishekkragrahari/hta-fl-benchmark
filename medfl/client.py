"""Hospital-side local training, and the server-side scoring it enables."""

from __future__ import annotations

import copy
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from .models import state_to_vector, trainable_keys, vector_to_state


def class_weights_for(dataset: Dataset, n_classes: int) -> Optional[torch.Tensor]:
    """Inverse-frequency class weights for a hospital's own shard.

    Medical cohorts are severely imbalanced -- in DermaMNIST one class holds two
    thirds of the data -- and an unweighted loss lets a model reach high overall
    accuracy by predicting the dominant class and never learning the rare
    conditions that matter clinically.  Weights are computed per hospital,
    because each hospital sees its own case mix and cannot observe the others'.
    """
    labels = []
    for i in range(len(dataset)):
        labels.append(dataset[i][1])
    counts = np.bincount(np.asarray(labels, dtype=int), minlength=n_classes).astype(float)
    if (counts > 0).sum() < 2:
        return None                      # a single-class shard: weighting is vacuous
    w = np.zeros(n_classes, dtype=np.float32)
    present = counts > 0
    w[present] = counts[present].sum() / (present.sum() * counts[present])
    return torch.from_numpy(w)


def local_train(model: nn.Module, dataset: Dataset, keys: List[str], *,
                epochs: int, batch_size: int, lr: float, momentum: float,
                weight_decay: float, prox_mu: float = 0.0,
                class_weights: Optional[torch.Tensor] = None,
                global_vec: Optional[torch.Tensor] = None,
                generator: Optional[torch.Generator] = None) -> torch.Tensor:
    """Run local SGD and return the update, i.e. the change in parameters.

    With prox_mu > 0 this is the FedProx objective: the local loss plus a
    quadratic penalty on drift from the global model, which limits how far a
    hospital with an unusual case mix can pull the shared parameters in one
    round.
    """
    model.train()
    # The model's own placement decides where training runs, so no device
    # argument has to be threaded through the simulator.  The loader stays on
    # the CPU and each batch is moved as it is drawn: the dataset holds the
    # whole shard, which need not sit in VRAM.
    device = next(model.parameters()).device
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True,
                        num_workers=0, generator=generator, drop_last=False)
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum,
                          weight_decay=weight_decay)
    if class_weights is not None:
        class_weights = class_weights.to(device)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights)
    # The caller keeps the global vector on the CPU, where aggregation happens.
    if global_vec is not None:
        global_vec = global_vec.to(device)

    for _ in range(epochs):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), yb)
            if prox_mu > 0 and global_vec is not None:
                cur = torch.cat([p.reshape(-1) for p in model.parameters()])
                loss = loss + 0.5 * prox_mu * ((cur - global_vec) ** 2).sum()
            loss.backward()
            opt.step()

    new_vec = state_to_vector(dict(model.named_parameters()), keys)
    # Back to the CPU: every caller feeds this into aggregation.
    return new_vec.detach().cpu()


@torch.no_grad()
def evaluate(model: nn.Module, dataset: Dataset, batch_size: int = 256
             ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (labels, predictions, softmax scores) for a dataset."""
    model.eval()
    device = next(model.parameters()).device
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    ys, ps, ss = [], [], []
    for xb, yb in loader:
        logits = model(xb.to(device))
        ss.append(torch.softmax(logits, dim=1).cpu().numpy())
        ps.append(logits.argmax(dim=1).cpu().numpy())
        ys.append(np.asarray(yb))
    if not ys:
        return np.array([]), np.array([]), np.zeros((0, 1))
    return np.concatenate(ys), np.concatenate(ps), np.concatenate(ss)


@torch.no_grad()
def balanced_accuracy_on(model: nn.Module, dataset: Dataset,
                         n_classes: int, batch_size: int = 256) -> float:
    """Mean per-class recall on the server's reference cohort.

    This is the validation signal of the proposed rule.  Plain accuracy would be
    nearly blind to a targeted attack on a rare condition, because the dominant
    class carries the average; mean per-class recall is not.
    """
    y, p, _ = evaluate(model, dataset, batch_size)
    if len(y) == 0:
        return 0.0
    recs = []
    for c in range(n_classes):
        m = y == c
        if m.any():
            recs.append(float((p[m] == c).mean()))
    return float(np.mean(recs)) if recs else 0.0


def server_root_update(model: nn.Module, root_set: Dataset, keys: List[str], *,
                       epochs: int, batch_size: int, lr: float, momentum: float,
                       weight_decay: float) -> torch.Tensor:
    """FLTrust's server-side reference update, trained on the root set."""
    clone = copy.deepcopy(model)
    return local_train(clone, root_set, keys, epochs=epochs, batch_size=batch_size,
                       lr=lr, momentum=momentum, weight_decay=weight_decay)
