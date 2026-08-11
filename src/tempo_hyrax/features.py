"""Shared inference feature pipeline: raw photometry -> model-ready tensors.

Every entry point that classifies photometry outside the Hyrax training loop goes
through this module, so the preprocessing has exactly one definition:

  * `predict.TempoPredictor` -- a training run's checkpoint + its runtime TOML.
  * `serving.bundle.TempoBundle` -- a deployed bundle directory, behind the HTTP API.

The steps mirror `dataset.py`'s train-time path (horizon truncation -> max_len cap
-> stat normalization); that agreement is the whole point of keeping them in one
place. A copy that drifts produces confident nonsense rather than an error.

Imports are limited to torch/numpy/pandas on purpose. `model.TempoEvidential` is
decorated with `@hyrax_model`, so importing it drags in the entire hyrax training
stack (pytorch-ignite, tensorboard, mlflow, chromadb, ...) and a ~2 minute import
that a serving process has no use for.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
import pandas as pd
import torch
from torch.nn.utils.rnn import pad_sequence

from .raw_photometry import raw_photometry_to_event_array
from .tempo_model import FeatureStats, _global_features_from_sequence, build_event_tensor
from .uncertainty import alpha_from_evidence, dirichlet_mean, predictive_entropy, vacuity

# Takes (events, pad_mask, globals) and returns the evidential head's raw output.
# A callable rather than a model, because the two callers hold different objects:
# `TempoEvidential._evidence` on one side, a bare `EvidentialClassifier` on the other.
EvidenceFn = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]

# Defaults match those `model.TempoEvidential` applies when a config omits them.
DEFAULT_BAND_MODE = "embed"
DEFAULT_GLOBAL_FEATURE_SET = "basic"
DEFAULT_HORIZON_DAYS = 100.0
DEFAULT_MAX_LEN = 257


@dataclass(frozen=True)
class FeatureConfig:
    """Preprocessing hyperparameters that must match the trained checkpoint."""

    band_mode: str = DEFAULT_BAND_MODE
    global_feature_set: str = DEFAULT_GLOBAL_FEATURE_SET
    horizon_days: float = DEFAULT_HORIZON_DAYS
    max_len: int = DEFAULT_MAX_LEN


class TempoFeaturePipeline:
    """Raw photometry tables -> the (events, pad_mask, globals) triple the model takes."""

    def __init__(self, stats: FeatureStats, config: FeatureConfig, device: torch.device):
        self.stats = stats
        self.config = config
        self.device = device
        self._mean = stats.mean.view(1, 1, 4)
        self._std = stats.std.view(1, 1, 4)

    def event_tensor(self, raw: np.ndarray) -> torch.Tensor:
        """(N, 5) event array -> the model's event tensor, truncated to the horizon.

        `max(1, end)` keeps a single event rather than an empty sequence when every
        point falls past the horizon; `max_len - 1` leaves room for the pooling token.
        """
        config = self.config
        if config.horizon_days is not None and raw.shape[0] > 0:
            end = int(np.searchsorted(raw[:, 0], float(config.horizon_days), side="right"))
            raw = raw[: max(1, end)]
        if raw.shape[0] > config.max_len - 1:
            raw = raw[-(config.max_len - 1) :]
        return build_event_tensor(raw, band_mode=config.band_mode)

    def prepare(self, photometry: pd.DataFrame, object_id: str) -> dict | None:
        """One object's raw table -> its features, or None if it yields no events."""
        raw = raw_photometry_to_event_array(photometry, obj_id=object_id)
        if raw.shape[0] == 0:
            return None
        events = self.event_tensor(raw)
        globals_ = _global_features_from_sequence(
            events,
            band_mode=self.config.band_mode,
            feature_set=self.config.global_feature_set,
        )
        return {
            "object_id": object_id,
            "events": events,
            "globals": globals_,
            "n_events_used": int(events.size(0)),
        }

    def collate(self, prepared: Sequence[dict]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Pad a batch of prepared objects and normalize the continuous channels."""
        seqs = [item["events"] for item in prepared]
        lens = torch.tensor([seq.size(0) for seq in seqs], dtype=torch.long)
        padded = pad_sequence(seqs, batch_first=True)
        batch, length, _ = padded.shape
        pad_mask = torch.arange(length).unsqueeze(0).expand(batch, length) >= lens.unsqueeze(1)

        # Only the 4 continuous channels are standardized; the band id stays categorical.
        cont = (padded[..., :4].float() - self._mean) / (self._std + 1e-8)
        if self.config.band_mode == "embed":
            events = torch.cat([cont, padded[..., 4:5].float()], dim=-1)
        else:
            events = torch.cat([cont, padded[..., 4:].float()], dim=-1)
        globals_ = torch.stack([item["globals"] for item in prepared], dim=0)
        return events.to(self.device), pad_mask.to(self.device), globals_.to(self.device)


def decode_evidence(evidence: torch.Tensor, class_names: Sequence[str]) -> list[dict]:
    """Evidential head output -> one result dict per row.

    The full probability vector is reported, not just the argmax: a 0.34/0.33 split
    and a 0.99 collapse to the same label otherwise. `vacuity` is the evidential
    part -- how little evidence the model had to go on at all, which is distinct
    from a spread-out but well-evidenced distribution.
    """
    alpha = alpha_from_evidence(evidence)
    probs = dirichlet_mean(alpha).cpu()
    vac = vacuity(alpha).cpu()
    entropy = predictive_entropy(probs)

    results = []
    for i in range(probs.size(0)):
        row = probs[i]
        best = int(row.argmax())
        results.append(
            {
                "classes": {name: float(row[c]) for c, name in enumerate(class_names)},
                "pred_class": class_names[best],
                "pred_confidence": float(row[best]),
                "vacuity": float(vac[i]),
                "predictive_entropy": float(entropy[i]),
            }
        )
    return results


@torch.no_grad()
def classify_prepared(
    evidence_fn: EvidenceFn,
    pipeline: TempoFeaturePipeline,
    prepared: Sequence[dict],
    class_names: Sequence[str],
    batch_size: int = 256,
) -> list[dict]:
    """Run prepared objects through the model in batches, in the order given."""
    results: list[dict] = []
    for start in range(0, len(prepared), batch_size):
        chunk = prepared[start : start + batch_size]
        events, pad_mask, globals_ = pipeline.collate(chunk)
        for item, decoded in zip(chunk, decode_evidence(evidence_fn(events, pad_mask, globals_), class_names)):
            results.append(
                {
                    "object_id": item["object_id"],
                    "n_events_used": item["n_events_used"],
                    **decoded,
                }
            )
    return results
