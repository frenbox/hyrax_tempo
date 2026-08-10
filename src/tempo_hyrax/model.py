"""Hyrax model adapter for TEMPO (evidential photometry classifier).

Wraps the unchanged `EvidentialClassifier` (tempo_model.py) in Hyrax's model
interface:

  * `@hyrax_model` registers the class and injects save/load. Its wrapped __init__
    uses `self.optimizer` / `self.criterion` if we set them (we do), else builds
    from config -- so we own the AdamW optimizer and the evidential loss.
  * `prepare_inputs(data_dict)` returns a FLAT numpy tuple; Hyrax does
    `torch.from_numpy(x).to(device)` on each element, so multi-tensor input
    (events, pad_mask, globals, labels) works.
  * `train_batch` computes the evidential Dirichlet loss under bf16 autocast with
    the same non-finite guard used in the native pipeline.

KNOWN DIFFERENCES vs native `tempo_photometry/train.py` (Hyrax owns the loop):
  * No EMA (Hyrax has no hook; it barely helped TEMPO -- selected=model always).
  * No LR warmup / weighted sampler unless expressed via Hyrax config.
  * EDL KL annealing uses an internal epoch counter bumped in log_epoch_metrics
    (train_batch gets no epoch); good enough, slightly different schedule.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from hyrax.models.model_registry import hyrax_model

from .losses import EvidentialDirichletLoss
from .taxonomy import get_taxonomy
from .tempo_model import EventTransformerEncoder, EvidentialClassifier, global_feature_dim
from .uncertainty import alpha_from_evidence, dirichlet_mean, predictive_entropy, vacuity


@hyrax_model
class TempoEvidential(nn.Module):
    def __init__(self, config, data_sample=None):
        super().__init__()
        self.config = config
        mc = config["model"]["TempoEvidential"]
        taxonomy = get_taxonomy(str(mc.get("taxonomy_preset", "scheme_a_5c")))
        num_classes = taxonomy.num_classes

        encoder = EventTransformerEncoder(
            d_model=int(mc.get("d_model", 128)),
            n_heads=int(mc.get("n_heads", 8)),
            n_layers=int(mc.get("n_layers", 4)),
            dropout=float(mc.get("dropout", 0.4)),
            band_mode=str(mc.get("band_mode", "embed")),
            band_embed_dim=int(mc.get("band_embed_dim", 8)),
            time_encoding=str(mc.get("time_encoding", "dt_both")),
        )
        self.model = EvidentialClassifier(
            encoder,
            num_classes=num_classes,
            dropout=float(mc.get("dropout", 0.4)),
            pool=str(mc.get("pool", "attn")),
            use_global_features=bool(mc.get("use_global_features", True)),
            global_dim=global_feature_dim(str(mc.get("global_feature_set", "basic"))),
            global_hidden_dim=int(mc.get("global_hidden_dim", 64)),
        )

        # bf16 avoids the fp16 overflow that NaN'd the encoders in fusion run1.
        self._amp = bool(mc.get("amp", True))
        self._epoch = 0
        self._skipped = 0

        # We define our own optimizer + criterion so the @hyrax_model wrapper
        # uses these rather than building from config.
        self.optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=float(mc.get("lr", 2.0e-4)),
            weight_decay=float(mc.get("weight_decay", 1.0e-2)),
        )
        self.criterion = EvidentialDirichletLoss(
            num_classes=num_classes,
            anneal_epochs=int(mc.get("edl_anneal_epochs", 10)),
            kl_strength=float(mc.get("edl_kl_strength", 1.0e-3)),
            sup_strength=float(mc.get("edl_sup_strength", 2.0e-2)),
            label_smoothing=float(mc.get("label_smoothing", 0.02)),
            focal_gamma=float(mc.get("focal_gamma", 0.0)),
        )

    # ---- data plumbing ----
    @staticmethod
    def prepare_inputs(data_dict) -> tuple:
        # Hyrax snapshots this method's *source text only* (hyrax.plugin_utils.
        # save_prepare_inputs -> inspect.getsource) into the results dir at train
        # time, then execs that file standalone at infer/test time (load_model_weights
        # -> model.load -> load_prepare_inputs) -- no access to model.py's module-level
        # imports. Import numpy here so the extracted snippet is self-contained.
        import numpy as np

        if "data" not in data_dict:
            raise RuntimeError("Unable to find `data` key in data_dict")
        d = data_dict["data"]
        events = np.asarray(d["events"], dtype=np.float32)
        pad_mask = np.asarray(d["pad_mask"], dtype=bool)
        globals_ = np.asarray(d["globals"], dtype=np.float32)
        label = np.asarray(d.get("label", []), dtype=np.int64)
        return events, pad_mask, globals_, label

    def _evidence(self, events, pad_mask, globals_):
        return self.model(events, pad_mask, globals_)  # softplus evidence, >= 0

    def forward(self, batch):
        events, pad_mask, globals_, _ = batch
        return self._evidence(events, pad_mask, globals_)

    # ---- Hyrax batch verbs ----
    def train_batch(self, batch):
        events, pad_mask, globals_, labels = batch
        self.optimizer.zero_grad(set_to_none=True)
        dtype = torch.bfloat16 if self._amp else torch.float32
        with torch.amp.autocast("cuda", dtype=dtype, enabled=self._amp and events.is_cuda):
            evidence = self._evidence(events, pad_mask, globals_)
            loss = self.criterion(evidence, labels, epoch=self._epoch)
        if not torch.isfinite(loss):
            self._skipped += 1
            self.optimizer.zero_grad(set_to_none=True)
            return {"loss": float("nan"), "skipped": self._skipped}
        loss.backward()
        self.optimizer.step()
        return {"loss": loss.item()}

    @torch.no_grad()
    def validate_batch(self, batch):
        events, pad_mask, globals_, labels = batch
        evidence = self._evidence(events, pad_mask, globals_)
        loss = self.criterion(evidence, labels, epoch=None)
        return {"loss": loss.item()}

    @torch.no_grad()
    def test_batch(self, batch):
        return self.validate_batch(batch)

    @torch.no_grad()
    def infer_batch(self, batch):
        # Hyrax's save_batch_callback writes Engine.state.output as ONE flat
        # per-object tensor (hyrax.pytorch_ignite._save_batch does `for t in
        # batch_results`) -- there's no second output channel for uncertainty, so
        # it rides along as trailing columns instead: [0:C)=class probabilities
        # (order = taxonomy.broad_classes), C=vacuity, C+1=predictive_entropy.
        events, pad_mask, globals_, _ = batch
        evidence = self._evidence(events, pad_mask, globals_)
        alpha = alpha_from_evidence(evidence)
        probs = dirichlet_mean(alpha)
        uncertainty = torch.stack([vacuity(alpha), predictive_entropy(probs)], dim=-1)
        return torch.cat([probs, uncertainty], dim=-1)

    def log_epoch_metrics(self):
        self._epoch += 1
        out = {"epoch": self._epoch}
        if self._skipped:
            out["skipped_nonfinite_batches"] = self._skipped
        return out
