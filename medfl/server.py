"""The federated simulation: one coordinating server, many hospitals, one run.

The federation is simulated sequentially in a single process.  This is the usual
protocol for FL robustness research: it makes a run deterministic given a seed
and removes network variance from the measurements.  The interface each
aggregation rule sees -- a set of flat update vectors plus a server-side
weighting decision -- is the same one a real deployment exposes, so a rule
transfers unchanged.

Cross-silo, not cross-device: hospitals are few, identified, and usually all
participate, which is why the default participation rate is 1.0.
"""

from __future__ import annotations

import copy
import math
import time
from typing import Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import Subset

from .attacks import (apply_update_attack, attack_family, craft_adaptive, poison_mode,
                      select_malicious)
from .client import (balanced_accuracy_on, class_weights_for, evaluate, local_train,
                     server_root_update)
from .config import ExpConfig
from .data import (DataBundle, PoisonedSubset, TriggeredTestSet, build_hospitals,
                   load_dataset, partition_stats, server_validation_split)
from .defenses import aggregate
from .metrics import (attack_success_rate, backdoor_success_rate,
                      classification_metrics, confusion_matrix, detection_metrics,
                      fairness_metrics, roc_auc)
from .models import build_model, state_to_vector, trainable_keys, vector_to_state
from .trust import TrustTracker

# Diagnostic fields that are per-hospital scores, worth keeping per round.
_SCORE_FIELDS = ("reputation", "tau", "similarity", "norm_score", "validation",
                 "trust", "krum_scores", "threshold_exceedings")


def resolve_device(spec: str) -> torch.device:
    """Turn the config's device string into a concrete device.

    "auto" prefers CUDA and silently falls back to the CPU, so the same config
    runs on a machine without a GPU.  An explicit "cuda" is not silently
    downgraded: a grid launched expecting the GPU should fail loudly rather
    than quietly take thirty hours instead of seven.
    """
    spec = (spec or "auto").lower()
    if spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if spec.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            "device='cuda' was requested but torch.cuda.is_available() is False. "
            "This build of torch is CPU-only if its version ends in '+cpu'.")
    return torch.device(spec)


def configure_backend(device: torch.device) -> None:
    """Pin CUDA to full FP32 and to repeatable kernels.

    Two defaults would otherwise cost the grid more than they buy it.

    TF32 is on by default for convolutions on Ampere, which keeps about ten
    mantissa bits instead of twenty-four.  Measured on one hospital's local
    update from identical weights and an identical data order, that shows up as
    a relative L2 difference from the CPU update of 1.0e-2, against 6.3e-3 with
    TF32 off -- so it is a real numerical change, not reduction-order noise, and
    the model here is far too small for the speed to pay for it.

    Non-deterministic cuDNN kernels are the second: the CPU pipeline is
    bit-exact across repeats, and a grid whose numbers cannot be reproduced on
    the machine that produced them is not evidence.  Determinism is therefore
    requested rather than assumed, and benchmark mode is off because its
    autotuning picks kernels by timing and so varies run to run.
    """
    if device.type != "cuda":
        return
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _round_scores(diagnostics: Dict) -> Dict:
    """Keep the per-hospital scores a rule exposed, rounded to keep logs small."""
    out: Dict[str, Dict] = {}
    for name in _SCORE_FIELDS:
        v = diagnostics.get(name)
        if isinstance(v, dict):
            out[name] = {int(h): round(float(x), 6) for h, x in v.items()}
        elif isinstance(v, list):
            out[name] = [round(float(x), 6) for x in v]
    return out


class FederatedSimulator:
    def __init__(self, cfg: ExpConfig, bundle: Optional[DataBundle] = None):
        self.cfg = cfg
        if cfg.num_threads:
            torch.set_num_threads(cfg.num_threads)
        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)

        self.bundle = bundle or load_dataset(
            cfg.dataset, cfg.data_root,
            normalize=cfg.normalize, augment=cfg.augment,
            size=getattr(cfg, "img_size", 28))
        b = self.bundle

        self.parts = build_hospitals(b, cfg.n_hospitals, cfg.distribution,
                                     cfg.dirichlet_alpha, cfg.seed,
                                     cfg.train_subset, cfg.quantity_beta)
        self.partition = partition_stats(self.parts, b.train_labels, b.num_classes)
        self.sizes = {h: len(p) for h, p in enumerate(self.parts)}

        self.root_set, self.eval_idx = server_validation_split(
            b, cfg.server_val_size, cfg.seed)
        self.eval_set = Subset(b.test, self.eval_idx.tolist())
        self.eval_labels = b.test_labels[self.eval_idx]

        self.malicious = select_malicious(cfg.n_hospitals, cfg.malicious_fraction, cfg.seed)
        self.family = attack_family(cfg.attack)
        self.pmode = poison_mode(cfg.attack)
        # n_h is self-reported.  Size-weighted rules see what the hospitals
        # claim; a compromised hospital may inflate it.
        self.reported_sizes = {
            h: (int(round(n * cfg.size_inflation)) if h in self.malicious else n)
            for h, n in self.sizes.items()}
        root_labels = np.asarray([self.root_set.dataset.labels[i]
                                  for i in self.root_set.indices])
        self.root_class_counts = np.bincount(
            root_labels, minlength=b.num_classes).tolist()

        # Built on the CPU and only then moved.  Construction draws the initial
        # weights from the seeded CPU RNG, so a run starts from exactly the same
        # parameters whichever device it goes on to train on -- which is what
        # makes a CPU run and a CUDA run of the same seed comparable.
        self.model = build_model(cfg.model, b.in_channels, b.num_classes, b.img_size)
        self.keys = trainable_keys(self.model)
        self.n_params = sum(p.numel() for p in self.model.parameters())
        self.device = resolve_device(cfg.device)
        configure_backend(self.device)
        self.model.to(self.device)

        # Class weights depend only on a hospital's own shard, so they are
        # computed once rather than every round.
        self._cls_w: Dict[int, Optional[torch.Tensor]] = {}

        self.tracker = TrustTracker(cfg.trust) if cfg.aggregator == "hta" else None
        self.history: List[Dict] = []
        self.server_velocity: Optional[torch.Tensor] = None   # FedAvgM state

        # Triggered test set, for measuring backdoor success.
        self.trig_set = None
        if cfg.attack in ("backdoor", "scaling", "adaptive"):
            self.trig_set = TriggeredTestSet(b.test, self.eval_idx,
                                             b.test_labels, cfg.target_class)

    # ---------------- per-hospital data views ----------------
    def _hospital_dataset(self, h: int, clean: bool = False):
        idx = self.parts[h]
        if h in self.malicious and self.pmode != "clean" and not clean:
            return PoisonedSubset(self.bundle.train, idx, mode=self.pmode,
                                  source_class=self.cfg.source_class,
                                  target_class=self.cfg.target_class,
                                  seed=self.cfg.seed + h)
        return PoisonedSubset(self.bundle.train, idx, mode="clean")

    def _output_slices(self, n_out: int, total: int):
        """Offsets of the output layer's weight and bias in the flat vector."""
        params = dict(self.model.named_parameters())
        w_key, b_key = self.keys[-2], self.keys[-1]
        nw, nb = params[w_key].numel(), params[b_key].numel()
        assert nb == n_out and params[w_key].shape[0] == n_out, \
            "last two parameters are not the output layer"
        return total - nb - nw, total - nb, total - nb, total

    def _participants(self, rnd: int) -> List[int]:
        cfg = self.cfg
        k = max(1, int(round(cfg.participation * cfg.n_hospitals)))
        if k >= cfg.n_hospitals:
            return list(range(cfg.n_hospitals))
        rng = np.random.default_rng(cfg.seed * 1000 + rnd)
        return sorted(rng.choice(cfg.n_hospitals, size=k, replace=False).tolist())

    # ---------------- evaluation ----------------
    def _evaluate(self, final: bool = False) -> Dict:
        cfg, b = self.cfg, self.bundle
        y, p, s = evaluate(self.model, self.eval_set)
        rec = classification_metrics(y, p, b.num_classes)
        auc = roc_auc(y, s, b.num_classes)
        if auc is not None:
            rec["roc_auc"] = auc

        if cfg.attack == "labelflip":
            rec["asr"] = attack_success_rate(y, p, cfg.source_class, cfg.target_class)
        elif self.trig_set is not None:
            _, tp, _ = evaluate(self.model, self.trig_set)
            rec["asr"] = backdoor_success_rate(tp, cfg.target_class)
        else:
            rec["asr"] = 0.0

        # Per-hospital accuracy on that hospital's own held-out class mixture is
        # approximated by evaluating on its training shard: what matters for the
        # fairness question is whether the global model serves each hospital's
        # case mix, and the shard is the only sample of that mix available.
        if final:
            per_hosp = {}
            # The untransformed view: a hospital's accuracy on its own case mix
            # must not be measured on augmented images.
            train_view = self.bundle.train_eval or self.bundle.train
            for h, idx in enumerate(self.parts):
                sub = Subset(train_view, idx.tolist()[:512])
                yh, ph, _ = evaluate(self.model, sub)
                if len(yh):
                    per_hosp[h] = float((yh == ph).mean())
            rec.update(fairness_metrics(per_hosp))
            rec["per_hospital_accuracy"] = per_hosp
            rec["confusion_matrix"] = confusion_matrix(y, p, b.num_classes).tolist()
        return rec

    # ---------------- main loop ----------------
    def run(self) -> Dict:
        cfg = self.cfg
        t0 = time.perf_counter()
        gen = torch.Generator().manual_seed(cfg.seed)

        for rnd in range(1, cfg.rounds + 1):
            r0 = time.perf_counter()
            # Cosine decay of the local step size across rounds.  Federated
            # training spends its last rounds oscillating around a solution
            # otherwise, which costs most on the minority classes.
            if cfg.rounds > 1 and cfg.lr_final_frac < 1.0:
                prog = (rnd - 1) / (cfg.rounds - 1)
                f = cfg.lr_final_frac
                round_lr = cfg.lr * (f + (1 - f) * 0.5 * (1 + math.cos(math.pi * prog)))
            else:
                round_lr = cfg.lr
            participants = self._participants(rnd)
            global_state = {k: v.detach().clone()
                            for k, v in self.model.named_parameters()}
            # Aggregation, the attacks and the trust mechanism all run on the
            # CPU, so the round's reference vector is materialised there once
            # and every update is compared against it on the same device.
            global_vec = state_to_vector(global_state, self.keys).cpu()

            def train(h: int, clean: bool = False) -> torch.Tensor:
                local = copy.deepcopy(self.model)
                ds = self._hospital_dataset(h, clean=clean)
                if cfg.class_weighted_loss and h not in self._cls_w:
                    self._cls_w[h] = class_weights_for(ds, self.bundle.num_classes)
                new_vec = local_train(
                    local, ds, self.keys,
                    epochs=cfg.local_epochs, batch_size=cfg.batch_size, lr=round_lr,
                    momentum=cfg.momentum, weight_decay=cfg.weight_decay,
                    prox_mu=cfg.prox_mu,
                    class_weights=self._cls_w.get(h) if cfg.class_weighted_loss else None,
                    global_vec=global_vec, generator=gen)
                return new_vec - global_vec

            adaptive_on = (self.family == "adaptive"
                           and rnd % max(cfg.adaptive_period, 1) == 0)
            deltas: Dict[int, torch.Tensor] = {}
            benign, poisoned = {}, {}
            for h in participants:
                if self.family == "adaptive" and h in self.malicious:
                    benign[h] = train(h, clean=True)
                    if adaptive_on:
                        poisoned[h] = train(h)
                    deltas[h] = benign[h]
                else:
                    deltas[h] = train(h)

            if self.family == "update":
                deltas = apply_update_attack(
                    cfg.attack, deltas, self.malicious,
                    {"signflip_scale": cfg.signflip_scale,
                     "scaling_gamma": cfg.scaling_gamma,
                     "alie_z": cfg.alie_z, "ipm_epsilon": cfg.ipm_epsilon},
                    generator=gen)
            elif adaptive_on and poisoned:
                deltas.update(craft_adaptive(benign, poisoned, kappa=cfg.adaptive_kappa))

            # HTA's validation signal scores the update the server actually
            # received -- global model plus the *submitted* delta, after any
            # tampering -- not the model the hospital trained.  The submitted
            # version (v1.0) scored the locally trained model, which let an
            # update-level attacker pass validation with a benign model and
            # then upload a different vector (reviewers 2 and 3).
            val_accs: Dict[int, float] = {}
            if cfg.aggregator == "hta" and cfg.trust.use_validation:
                probe = copy.deepcopy(self.model)
                for h in participants:
                    probe.load_state_dict(vector_to_state(
                        (global_vec + deltas[h]).to(self.device),
                        global_state, self.keys), strict=False)
                    val_accs[h] = balanced_accuracy_on(
                        probe, self.root_set, self.bundle.num_classes)

            kwargs: Dict = {"trim_ratio": cfg.trim_ratio}
            if cfg.aggregator == "bulyan":
                n_mal = len([h for h in participants if h in self.malicious])
                kwargs["n_byzantine"] = max(n_mal, 1)
            elif cfg.aggregator == "flame":
                kwargs["generator"] = gen
                kwargs["flame_lambda"] = cfg.flame_lambda
            elif cfg.aggregator == "deepsight":
                n_out = self.bundle.num_classes
                total = global_vec.numel()
                kwargs["generator"] = gen
                kwargs["deepsight_ctx"] = {
                    "model": self.model, "keys": self.keys,
                    "global_state": global_state, "global_vec": global_vec,
                    "device": self.device,
                    "in_shape": (self.bundle.in_channels, self.bundle.img_size,
                                 self.bundle.img_size),
                    # The last two trainable tensors are the output layer's
                    # weight (P x K) and bias (P), in that order.
                    "out_slices": self._output_slices(n_out, total),
                }
            if cfg.aggregator in ("krum", "multikrum"):
                # The strongest possible setting for Krum: it is told the true
                # number of adversaries in the round.
                n_mal = len([h for h in participants if h in self.malicious])
                kwargs["n_byzantine"] = max(n_mal, 1)
                kwargs["multi"] = max(len(participants) - n_mal, 1) \
                    if cfg.aggregator == "multikrum" else 1
            elif cfg.aggregator == "fltrust":
                # The root update must be computed the way a hospital computes
                # its own, or FLTrust's norm rescaling becomes a step-size
                # change rather than a trust rule: with a single root epoch
                # against the hospitals' cfg.local_epochs, every update is
                # rescaled down to a much shorter server update and the global
                # model barely moves.
                # Minus the global vector, because server_root_update returns the
                # trained parameters rather than the change in them -- exactly as
                # a hospital's new_vec does, which is why the hospital path
                # subtracts it too.  Passing the parameters themselves made
                # FLTrust compare each hospital's *delta* against the server's
                # *weights*: the cosine is then meaningless (~0.05, and as often
                # negative as not), and since the rule rescales every update to
                # the server vector's norm, each step was inflated to the norm of
                # the whole model. The result diverged, after which every cosine
                # went negative, the rule zeroed every weight, and the model
                # froze at 1/7 balanced accuracy for the rest of the run.
                kwargs["server_delta"] = server_root_update(
                    self.model, self.root_set, self.keys, epochs=cfg.local_epochs,
                    batch_size=cfg.batch_size, lr=round_lr, momentum=cfg.momentum,
                    weight_decay=cfg.weight_decay) - global_vec
            elif cfg.aggregator == "hta":
                kwargs["tracker"] = self.tracker
                kwargs["val_accs"] = val_accs or None

            res = aggregate(cfg.aggregator, deltas, self.reported_sizes, **kwargs)

            # FedAvgM: momentum on the server's own step.  Applied after the
            # aggregation rule, so every rule receives the same treatment and the
            # comparison between them is unaffected.
            step = res.update
            if cfg.server_momentum > 0:
                if self.server_velocity is None:
                    self.server_velocity = torch.zeros_like(step)
                self.server_velocity.mul_(cfg.server_momentum).add_(step)
                step = self.server_velocity
            new_vec = global_vec + cfg.server_lr * step
            self.model.load_state_dict(
                vector_to_state(new_vec, global_state, self.keys), strict=False)

            mal_weight = sum(res.weights.get(h, 0.0)
                             for h in participants if h in self.malicious)
            entry = {
                "round": rnd,
                "participants": participants,
                "flagged": list(res.flagged),
                "weight_on_malicious": float(mal_weight),
                "update_norm": float(res.update.norm()),
                "round_time_s": time.perf_counter() - r0,
                # Per-hospital influence and, for the rules that score hospitals
                # individually, the scores behind it.  Without this the question
                # the proposed rule exists to answer -- does it separate honest
                # from malicious sites? -- cannot be examined after the fact.
                "weights": {int(h): round(float(w), 6)
                            for h, w in res.weights.items()},
                "scores": _round_scores(res.diagnostics),
            }
            entry.update(detection_metrics(res.flagged, self.malicious, participants))
            if rnd % cfg.eval_every == 0 or rnd == cfg.rounds:
                entry.update(self._evaluate(final=(rnd == cfg.rounds)))
            self.history.append(entry)

        return self._summarise(time.perf_counter() - t0)

    # ---------------- result assembly ----------------
    def _summarise(self, wall: float) -> Dict:
        evals = [h for h in self.history if "accuracy" in h]
        final = evals[-1] if evals else {}
        last = evals[-3:] if len(evals) >= 3 else evals
        keys = ("accuracy", "balanced_accuracy", "f1_macro", "f1_weighted",
                "sensitivity_macro", "specificity_macro", "worst_class_recall",
                "roc_auc", "asr")
        mean_last = {k: float(np.mean([e[k] for e in last if e.get(k) is not None]))
                     for k in keys
                     if any(e.get(k) is not None for e in last)}

        det = [h for h in self.history if h.get("detection_rate") is not None]
        fpr = [h["false_positive_rate"] for h in self.history]
        return {
            "config": self.cfg.to_dict(),
            "run_name": self.cfg.run_name(),
            # The resolved device, not the config's request: "auto" alone would
            # not say which machine a result came off, and CPU and CUDA runs are
            # not bit-identical.  A result file has to be able to answer that.
            "device": str(self.device),
            "torch_version": torch.__version__,
            "malicious_hospitals": self.malicious,
            "reported_sizes": {int(h): int(n) for h, n in self.reported_sizes.items()},
            "root_class_counts": self.root_class_counts,
            # Source-class samples the adversaries hold: how much a label flip
            # actually corrupts depends on it under a Dirichlet partition.
            "adversary_source_samples": int(sum(
                self.partition["per_class"][h][self.cfg.source_class]
                for h in self.malicious)) if self.malicious else 0,
            "n_params": self.n_params,
            "partition": self.partition,
            "final": {k: v for k, v in final.items() if k != "per_hospital_accuracy"},
            "mean_last3": mean_last,
            "best_accuracy": max((e["accuracy"] for e in evals), default=0.0),
            "best_balanced_accuracy": max((e.get("balanced_accuracy", 0.0) for e in evals),
                                          default=0.0),
            "per_hospital_accuracy": final.get("per_hospital_accuracy", {}),
            "confusion_matrix": final.get("confusion_matrix"),
            "detection": {
                "detection_rate": float(np.mean([h["detection_rate"] for h in det]))
                if det else None,
                "false_positive_rate": float(np.mean(fpr)) if fpr else 0.0,
            },
            "weight_on_malicious_mean": float(
                np.mean([h["weight_on_malicious"] for h in self.history])),
            "wall_time_s": wall,
            "mean_round_time_s": float(
                np.mean([h["round_time_s"] for h in self.history])),
            "history": self.history,
        }
