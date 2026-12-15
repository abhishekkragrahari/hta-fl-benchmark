"""Medical datasets and the simulation of hospitals over them.

Datasets come from MedMNIST v2 (Yang et al., Scientific Data 2023), which
repackages established medical collections at a size that permits a full
factorial study on CPU:

  dermamnist      7-class dermatoscopy, derived from HAM10000
  pneumoniamnist  binary paediatric chest radiography
  bloodmnist      8-class peripheral blood cell microscopy

These are stand-ins for the larger collections a clinical deployment would use.
They keep the properties that matter for this study -- multi-class medical
imaging with pronounced class imbalance -- while remaining tractable.  The
limitation is stated in the manuscript rather than papered over.

Hospitals are simulated by partitioning a dataset.  Three regimes are provided:
an IID split, a Dirichlet label-skew split (the standard synthetic non-IID
protocol), and a quantity-skew split in which hospitals differ in size rather
than in class mixture -- which is what distinguishes a large teaching hospital
from a small district one.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset, Subset

# Registry: name -> (channels, classes, MedMNIST python class name)
DATASETS = {
    "dermamnist": (3, 7, "DermaMNIST"),
    "pneumoniamnist": (1, 2, "PneumoniaMNIST"),
    "bloodmnist": (3, 8, "BloodMNIST"),
    "octmnist": (1, 4, "OCTMNIST"),
    "pathmnist": (3, 9, "PathMNIST"),
}

TRIGGER_SIZE = 4  # side of the square patch used by the backdoor attack


@dataclass
class DataBundle:
    train: Dataset          # hospitals' training view (augmented when enabled)
    test: Dataset
    train_labels: np.ndarray
    test_labels: np.ndarray
    in_channels: int
    num_classes: int
    img_size: int
    name: str
    # Untransformed view of the same training array, used whenever the training
    # split is *evaluated* rather than trained on -- per-hospital accuracy must
    # not be measured on augmented images.
    train_eval: Optional[Dataset] = None


# Augmentation is dataset-specific because anatomy is not symmetric.  A
# dermatoscopic image has no canonical orientation, so both flips and free
# rotation are label-preserving.  A chest radiograph does: mirroring it puts the
# heart on the wrong side, which is a different (and pathological) image, so
# only small rotations are applied there.
AUGMENT = {
    "dermamnist": dict(hflip=True, vflip=True, max_rot=3),
    "bloodmnist": dict(hflip=True, vflip=True, max_rot=3),
    "pathmnist": dict(hflip=True, vflip=True, max_rot=3),
    "pneumoniamnist": dict(hflip=False, vflip=False, max_rot=0),
    "octmnist": dict(hflip=True, vflip=False, max_rot=0),
}


class _ArrayDataset(Dataset):
    """MedMNIST's numpy arrays as float tensors in [0, 1], NCHW.

    Optionally per-channel standardised, and optionally augmented.  Augmentation
    is applied to a hospital's *training* view only; every evaluation view of the
    same array is constructed with augment=False, so no reported metric is ever
    computed on a transformed image.
    """

    def __init__(self, images: np.ndarray, labels: np.ndarray,
                 mean: Optional[np.ndarray] = None, std: Optional[np.ndarray] = None,
                 augment: Optional[Dict] = None):
        if images.ndim == 3:                      # (N, H, W) -> (N, H, W, 1)
            images = images[..., None]
        self.images = images
        self.labels = labels.astype(np.int64).ravel()
        self.mean = None if mean is None else torch.as_tensor(mean).float().view(-1, 1, 1)
        self.std = None if std is None else torch.as_tensor(std).float().view(-1, 1, 1)
        self.augment = augment or None

    def __len__(self) -> int:
        return len(self.labels)

    def _augmented(self, x: torch.Tensor) -> torch.Tensor:
        a = self.augment
        # torch's own RNG, so a run's augmentation stream is seeded with
        # everything else and the run stays reproducible.
        if a.get("hflip") and torch.rand(()) < 0.5:
            x = torch.flip(x, dims=[2])
        if a.get("vflip") and torch.rand(()) < 0.5:
            x = torch.flip(x, dims=[1])
        k = a.get("max_rot", 0)
        if k:
            # Multiples of 90 degrees: exact, cheap, and introduces no
            # interpolation blur at 28x28, where blur would cost more than the
            # augmentation gains.
            r = int(torch.randint(0, k + 1, ()).item())
            if r:
                x = torch.rot90(x, r, dims=[1, 2])
        return x

    def __getitem__(self, i: int):
        x = torch.from_numpy(self.images[i]).float().div_(255.0).permute(2, 0, 1)
        if self.augment is not None:
            x = self._augmented(x)
        if self.mean is not None:
            x = (x - self.mean) / self.std
        return x, int(self.labels[i])


def load_dataset(name: str, root: str = "./data", *, normalize: bool = True,
                 augment: bool = True, size: int = 28) -> DataBundle:
    """Load a MedMNIST collection, downloading on first use.

    Statistics for standardisation are computed on the *training* split only, so
    nothing about the test split leaks into training.
    """
    if name not in DATASETS:
        raise ValueError(f"unknown dataset '{name}'; available: {sorted(DATASETS)}")
    import medmnist  # imported here so the module loads without medmnist installed

    ch, ncls, cls_name = DATASETS[name]
    cls = getattr(medmnist, cls_name)
    kw = {} if size == 28 else {"size": size}   # 28 keeps the original files
    tr = cls(split="train", root=root, download=True, **kw)
    te = cls(split="test", root=root, download=True, **kw)

    mean = std = None
    if normalize:
        x = tr.imgs.astype(np.float32) / 255.0
        if x.ndim == 3:
            x = x[..., None]
        mean = x.mean(axis=(0, 1, 2))
        std = np.maximum(x.std(axis=(0, 1, 2)), 1e-6)

    aug = AUGMENT.get(name) if augment else None
    train = _ArrayDataset(tr.imgs, tr.labels, mean, std, augment=aug)
    train_eval = _ArrayDataset(tr.imgs, tr.labels, mean, std, augment=None)
    test = _ArrayDataset(te.imgs, te.labels, mean, std, augment=None)
    return DataBundle(
        train=train, test=test, train_eval=train_eval,
        train_labels=train.labels, test_labels=test.labels,
        in_channels=ch, num_classes=ncls,
        img_size=train.images.shape[1], name=name,
    )


# ---------------------------------------------------------------------------
# Hospital partitioning
# ---------------------------------------------------------------------------
def partition_iid(labels: np.ndarray, n: int, rng: np.random.Generator) -> List[np.ndarray]:
    idx = rng.permutation(len(labels))
    return [np.sort(p) for p in np.array_split(idx, n)]


def partition_dirichlet(labels: np.ndarray, n: int, alpha: float,
                        rng: np.random.Generator, min_size: int = 12) -> List[np.ndarray]:
    """Label-skew split: per class, hospital shares are drawn from Dir(alpha).

    Retried until every hospital holds at least `min_size` samples, because a
    hospital with almost no data contributes an update dominated by noise and
    makes the comparison between aggregation rules harder to read.
    """
    n_classes = int(labels.max()) + 1
    for _ in range(200):
        parts: List[List[int]] = [[] for _ in range(n)]
        for c in range(n_classes):
            idx_c = np.where(labels == c)[0]
            rng.shuffle(idx_c)
            p = rng.dirichlet(np.repeat(alpha, n))
            cuts = (np.cumsum(p) * len(idx_c)).astype(int)[:-1]
            for h, chunk in enumerate(np.split(idx_c, cuts)):
                parts[h].extend(chunk.tolist())
        sizes = [len(p) for p in parts]
        if min(sizes) >= min_size:
            return [np.sort(np.array(p)) for p in parts]
    # Fall back rather than loop forever on an infeasible alpha/hospital count.
    return [np.sort(np.array(p)) for p in parts]


def partition_quantity(labels: np.ndarray, n: int, beta: float,
                       rng: np.random.Generator, min_size: int = 12) -> List[np.ndarray]:
    """Quantity skew: class mixture is uniform, hospital *sizes* differ."""
    idx = rng.permutation(len(labels))
    for _ in range(200):
        p = rng.dirichlet(np.repeat(beta, n))
        sizes = np.maximum((p * len(idx)).astype(int), min_size)
        if sizes.sum() <= len(idx):
            cuts = np.cumsum(sizes)[:-1]
            return [np.sort(c) for c in np.split(idx, cuts)][:n]
    return partition_iid(labels, n, rng)


def build_hospitals(bundle: DataBundle, n_hospitals: int, distribution: str,
                    alpha: float, seed: int, train_subset: int = 0,
                    quantity_beta: float = 0.5) -> List[np.ndarray]:
    rng = np.random.default_rng(seed)
    labels = bundle.train_labels
    pool = np.arange(len(labels))
    if train_subset and train_subset < len(pool):
        pool = rng.choice(pool, size=train_subset, replace=False)
        pool.sort()
    sub_labels = labels[pool]

    if distribution == "iid":
        parts = partition_iid(sub_labels, n_hospitals, rng)
    elif distribution == "quantity":
        parts = partition_quantity(sub_labels, n_hospitals, quantity_beta, rng)
    else:
        parts = partition_dirichlet(sub_labels, n_hospitals, alpha, rng)
    return [pool[p] for p in parts]


def partition_stats(parts: Sequence[np.ndarray], labels: np.ndarray,
                    n_classes: int) -> Dict:
    sizes = [int(len(p)) for p in parts]
    per_class = np.zeros((len(parts), n_classes), dtype=int)
    for i, p in enumerate(parts):
        u, c = np.unique(labels[p], return_counts=True)
        per_class[i, u] = c
    frac = per_class / np.maximum(per_class.sum(axis=1, keepdims=True), 1)
    # Classes needed to cover 90% of a hospital's data: a readable measure of
    # concentration, since almost every class is *present* at moderate alpha.
    cover = [int((np.sort(f)[::-1].cumsum() < 0.9).sum()) + 1 for f in frac]
    return {
        "hospital_sizes": sizes,
        "size_min": min(sizes), "size_max": max(sizes),
        "size_mean": float(np.mean(sizes)),
        "classes_for_90pct_mean": float(np.mean(cover)),
        "classes_present_mean": float(np.mean((per_class > 0).sum(axis=1))),
        # Full hospital x class counts, so how much of an attacked class the
        # adversaries actually hold can be read off any run.
        "per_class": per_class.tolist(),
    }


# ---------------------------------------------------------------------------
# Poisoned views of a hospital's shard
# ---------------------------------------------------------------------------
def apply_trigger(x: torch.Tensor) -> torch.Tensor:
    """Stamp a bright square into the bottom-right corner (BadNets-style)."""
    x = x.clone()
    x[:, -TRIGGER_SIZE:, -TRIGGER_SIZE:] = x.max()
    return x


class PoisonedSubset(Dataset):
    """A hospital's shard with an optional data-level attack applied on the fly.

    mode 'labelflip' relabels the source class to the target and leaves images
    untouched; mode 'backdoor' patches a trigger into the image and relabels it.
    Both train honestly on the corrupted data, which is what makes the resulting
    update hard to tell apart by magnitude alone.
    """

    def __init__(self, base: Dataset, indices: np.ndarray, mode: str = "clean",
                 source_class: int = 0, target_class: int = 1,
                 poison_fraction: float = 1.0, seed: int = 0):
        self.base = base
        self.indices = np.asarray(indices)
        self.mode = mode
        self.source_class = source_class
        self.target_class = target_class
        rng = np.random.default_rng(seed)
        self.poison_mask = rng.random(len(self.indices)) < poison_fraction

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int):
        x, y = self.base[int(self.indices[i])]
        if self.mode == "clean" or not self.poison_mask[i]:
            return x, y
        if self.mode == "labelflip":
            if y == self.source_class:
                y = self.target_class
            return x, y
        if self.mode == "backdoor":
            return apply_trigger(x), self.target_class
        raise ValueError(f"unknown poison mode '{self.mode}'")


class TriggeredTestSet(Dataset):
    """Test set with the trigger applied to every non-target sample.

    The fraction predicted as `target_class` is the backdoor attack success rate.
    """

    def __init__(self, base: Dataset, indices: np.ndarray, labels: np.ndarray,
                 target_class: int):
        keep = [i for i in indices if labels[i] != target_class]
        self.base = base
        self.indices = np.asarray(keep)
        self.target_class = target_class

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int):
        x, y = self.base[int(self.indices[i])]
        return apply_trigger(x), y


def server_validation_split(bundle: DataBundle, size: int,
                            seed: int) -> Tuple[Subset, np.ndarray]:
    """Carve a small clean root set out of the test split.

    The coordinating server is assumed to hold a small validated dataset -- in a
    hospital federation, a curated reference cohort.  It is excluded from every
    reported metric so it cannot inflate them.

    Drawn uniformly at random, not stratified, so its class mixture follows the
    test split's; the per-class counts are written into every result record.
    Capped at a quarter of the test split: 501 images for DermaMNIST (2005 // 4,
    below the nominal 512) and 156 for PneumoniaMNIST (624 // 4).
    """
    rng = np.random.default_rng(10_000 + seed)
    n = len(bundle.test_labels)
    size = min(size, max(n // 4, 1))
    root_idx = rng.choice(n, size=size, replace=False)
    mask = np.ones(n, dtype=bool)
    mask[root_idx] = False
    eval_idx = np.where(mask)[0]
    return Subset(bundle.test, root_idx.tolist()), eval_idx
