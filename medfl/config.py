"""Experiment configuration for the multi-hospital federated learning study.

Every run is fully described by one ExpConfig, and the config is written into
the result JSON, so a result file is self-describing and a run can be recreated
from it alone.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
from typing import Dict, Optional


@dataclass
class TrustConfig:
    """Knobs of the proposed trust mechanism (HTA -- see medfl/trust.py)."""

    w_similarity: float = 1.0     # exponent on directional agreement
    w_norm: float = 1.0           # exponent on update-magnitude plausibility
    w_validation: float = 1.0     # exponent on root-set validation
    ema: float = 0.7              # reputation smoothing across rounds
    consistency_penalty: float = 1.0   # weight of the behavioural-variance penalty
    mad_lambda: float = 1.5       # robust-z threshold for exclusion
    rel_floor: float = 0.80       # a flagged hospital must also be this far below median
    trust_floor: float = 0.15     # absolute reputation below which a hospital is flagged
    warmup_rounds: int = 1        # rounds scored but never excluded
    clip_updates: bool = True     # clip each update to the round's median norm
    use_similarity: bool = True
    use_norm: bool = True
    use_validation: bool = True


@dataclass
class ExpConfig:
    # ---- data ----------------------------------------------------------
    dataset: str = "dermamnist"        # dermamnist | pneumoniamnist | bloodmnist
    data_root: str = "./data"
    img_size: int = 28                 # 28 (original files) | 64 | 128 | 224 (MedMNIST+)
    train_subset: int = 0              # 0 = use the whole training split
    server_val_size: int = 512         # clean root set held by the coordinating server

    # ---- federation ----------------------------------------------------
    n_hospitals: int = 10
    participation: float = 1.0         # cross-silo: hospitals are few and usually all join
    distribution: str = "noniid"       # iid | noniid | quantity
    dirichlet_alpha: float = 0.5       # 1.0 mild, 0.5 moderate, 0.1 severe
    quantity_beta: float = 0.5         # Dirichlet concentration for quantity skew

    # ---- model and local training --------------------------------------
    model: str = "smallcnn"            # smallcnn | resnet18
    rounds: int = 30
    local_epochs: int = 2
    batch_size: int = 32
    lr: float = 0.01
    momentum: float = 0.9
    weight_decay: float = 1e-4
    prox_mu: float = 0.0               # > 0 selects FedProx local objective
    # Inverse-frequency weighting is not merely unhelpful here, it is fatal:
    # tested directly on top of the chosen configuration (arm P5) it gives
    # balanced accuracy 0.143 -- one class for every input -- and ROC-AUC 0.500,
    # i.e. random ranking.  Off, and the switch is kept so the finding stays
    # reproducible.
    class_weighted_loss: bool = False
    # Per-channel standardisation and label-preserving augmentation of a
    # hospital's training view.  Evaluation views are never augmented.
    normalize: bool = True
    augment: bool = True
    # Cosine decay of the local learning rate across rounds, down to this
    # fraction of lr.  1.0 disables the schedule.  Measured (arm P4): equal
    # balanced accuracy to a constant rate, better ROC-AUC, and a visibly
    # steadier tail -- which matters across a 340-run grid, where round-to-round
    # variance is what makes two rules look different when they are not.
    lr_final_frac: float = 0.05
    server_lr: float = 1.0
    # Server-side momentum on the aggregated update (FedAvgM, Hsu et al. 2019).
    # Measured at 0.9 and it cost 3.4 points of balanced accuracy here -- with two
    # local epochs the effective step is roughly 10x the aggregate, which is too
    # large.  Off by default; kept as a switch.
    server_momentum: float = 0.0

    # ---- adversary -----------------------------------------------------
    attack: str = "none"               # none|labelflip|signflip|scaling|backdoor|alie|ipm
    malicious_fraction: float = 0.0
    source_class: int = 0
    target_class: int = 1
    signflip_scale: float = 2.0
    scaling_gamma: float = 10.0
    alie_z: float = 0.5
    ipm_epsilon: float = 0.5
    # Adaptive attack against HTA (medfl/attacks.py: craft_adaptive).
    adaptive_kappa: float = 0.0        # cosine floor to the colluders' consensus; 0 = auto
    adaptive_period: int = 1           # attack every k-th round, benign otherwise (2 = on-off)
    # Hospitals report their own sample counts n_h, and FedAvg-style rules weight
    # by them.  A compromised hospital can lie; this multiplies what it reports.
    size_inflation: float = 1.0

    # ---- defence -------------------------------------------------------
    # fedavg|median|trimmedmean|krum|multikrum|fltrust|rfa|bulyan|flame|deepsight|hta
    aggregator: str = "fedavg"
    trim_ratio: float = 0.2
    flame_lambda: float = 0.001
    trust: TrustConfig = field(default_factory=TrustConfig)

    # ---- bookkeeping ---------------------------------------------------
    seed: int = 1
    eval_every: int = 2
    num_threads: int = 1
    # Where local training runs.  "auto" uses CUDA when it is available and
    # falls back to CPU otherwise; "cpu" or "cuda" force the choice.
    #
    # Only local training moves.  Aggregation, the trust mechanism and the
    # attacks stay on the CPU: they operate on a handful of 218k-element
    # vectors, which is negligible next to training, and keeping them on one
    # device keeps their arithmetic identical to the CPU-only results rather
    # than exposing it to a second set of floating-point reassociations.
    device: str = "auto"
    tag: str = ""

    def to_dict(self) -> Dict:
        d = asdict(self)
        return d

    def run_name(self) -> str:
        """Filename-safe identifier that encodes what actually varies."""
        dist = "iid" if self.distribution == "iid" else (
            "qty" if self.distribution == "quantity" else f"dir{self.dirichlet_alpha:g}")
        rule = self.aggregator
        if self.aggregator == "fedavg" and self.prox_mu > 0:
            rule = "fedprox"
        parts = [
            self.dataset,
            f"h{self.n_hospitals}",
            dist,
            rule,
            self.attack,
            f"m{int(round(self.malicious_fraction * 100))}",
            f"s{self.seed}",
        ]
        if self.tag:
            parts.append(self.tag)
        return "_".join(parts)


def _add(group, name, default, **kw):
    group.add_argument("--" + name.replace("_", "-"), default=default, **kw)


def build_parser() -> argparse.ArgumentParser:
    d = ExpConfig()
    p = argparse.ArgumentParser(description="One multi-hospital FL experiment")

    g = p.add_argument_group("data")
    _add(g, "dataset", d.dataset)
    _add(g, "data_root", d.data_root)
    _add(g, "img_size", d.img_size, type=int, choices=[28, 64, 128, 224])
    _add(g, "train_subset", d.train_subset, type=int)
    _add(g, "server_val_size", d.server_val_size, type=int)

    g = p.add_argument_group("federation")
    _add(g, "n_hospitals", d.n_hospitals, type=int)
    _add(g, "participation", d.participation, type=float)
    _add(g, "distribution", d.distribution, choices=["iid", "noniid", "quantity"])
    _add(g, "dirichlet_alpha", d.dirichlet_alpha, type=float)
    _add(g, "quantity_beta", d.quantity_beta, type=float)

    g = p.add_argument_group("training")
    _add(g, "model", d.model, choices=["smallcnn", "resnet18"])
    _add(g, "rounds", d.rounds, type=int)
    _add(g, "local_epochs", d.local_epochs, type=int)
    _add(g, "batch_size", d.batch_size, type=int)
    _add(g, "lr", d.lr, type=float)
    _add(g, "momentum", d.momentum, type=float)
    _add(g, "weight_decay", d.weight_decay, type=float)
    _add(g, "prox_mu", d.prox_mu, type=float)
    g.add_argument("--class-weighted-loss", dest="class_weighted_loss",
                   action="store_true", default=d.class_weighted_loss)
    g.add_argument("--no-class-weighted-loss", dest="class_weighted_loss",
                   action="store_false")
    g.add_argument("--no-normalize", dest="normalize", action="store_false",
                   default=d.normalize)
    g.add_argument("--no-augment", dest="augment", action="store_false",
                   default=d.augment)
    _add(g, "lr_final_frac", d.lr_final_frac, type=float)
    _add(g, "server_lr", d.server_lr, type=float)
    _add(g, "server_momentum", d.server_momentum, type=float)

    g = p.add_argument_group("attack")
    _add(g, "attack", d.attack,
         choices=["none", "labelflip", "signflip", "scaling", "backdoor", "alie", "ipm",
                  "adaptive"])
    _add(g, "malicious_fraction", d.malicious_fraction, type=float)
    _add(g, "source_class", d.source_class, type=int)
    _add(g, "target_class", d.target_class, type=int)
    _add(g, "signflip_scale", d.signflip_scale, type=float)
    _add(g, "scaling_gamma", d.scaling_gamma, type=float)
    _add(g, "alie_z", d.alie_z, type=float)
    _add(g, "ipm_epsilon", d.ipm_epsilon, type=float)
    _add(g, "adaptive_kappa", d.adaptive_kappa, type=float)
    _add(g, "adaptive_period", d.adaptive_period, type=int)
    _add(g, "size_inflation", d.size_inflation, type=float)

    g = p.add_argument_group("defence")
    _add(g, "aggregator", d.aggregator,
         choices=["fedavg", "median", "trimmedmean", "krum", "multikrum", "fltrust",
                  "rfa", "bulyan", "flame", "deepsight", "hta"])
    _add(g, "trim_ratio", d.trim_ratio, type=float)
    _add(g, "flame_lambda", d.flame_lambda, type=float)

    t = d.trust
    g = p.add_argument_group("trust (HTA)")
    _add(g, "trust_ema", t.ema, type=float)
    _add(g, "mad_lambda", t.mad_lambda, type=float)
    _add(g, "rel_floor", t.rel_floor, type=float)
    g.add_argument("--no-trust-similarity", action="store_true")
    g.add_argument("--no-trust-norm", action="store_true")
    g.add_argument("--no-trust-validation", action="store_true")
    g.add_argument("--no-trust-clip", action="store_true")

    g = p.add_argument_group("bookkeeping")
    _add(g, "seed", d.seed, type=int)
    _add(g, "eval_every", d.eval_every, type=int)
    _add(g, "num_threads", d.num_threads, type=int)
    _add(g, "device", d.device, type=str)
    _add(g, "tag", d.tag)
    g.add_argument("--out-dir", default="results")
    return p


def config_from_args(args: argparse.Namespace) -> ExpConfig:
    trust = TrustConfig(
        ema=args.trust_ema,
        mad_lambda=args.mad_lambda,
        rel_floor=args.rel_floor,
        use_similarity=not args.no_trust_similarity,
        use_norm=not args.no_trust_norm,
        use_validation=not args.no_trust_validation,
        clip_updates=not args.no_trust_clip,
    )
    fields = {f for f in ExpConfig().to_dict() if f != "trust"}
    kw = {k: v for k, v in vars(args).items() if k in fields}
    return ExpConfig(trust=trust, **kw)
