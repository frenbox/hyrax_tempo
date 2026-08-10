"""Hyrax dataset adapters for TEMPO photometry-only sequences.

Two adapters share one base class (`_TempoSequenceDataset`): they differ only
in where a sample's raw (N, 5) event array comes from.

  * `TempoHyraxDataset` -- from a preprocessed per-object NPZ (`event_data`),
    the normal train/validate path.
  * `RawPhotometryHyraxDataset` -- from a raw ZTF `photometry.csv` directly, via
    `raw_photometry.py` (verified byte-identical to the NPZ path -- see
    `predict.py`). Point a `[data_request.infer.data]` group at it to run
    `hyrax infer` straight off raw photometry, no NPZ build step needed.

Both mirror the native `tempo_photometry/dataset.py::TempoOnlyDataset` but
expressed as `hyrax.datasets.HyraxDataset` subclasses:

  * subclassing auto-registers it (no decorator); only `__len__` is strictly
    required, plus per-field `get_<field>` getters and a custom `collate`.
  * `collate(samples)` pads the variable-length event sequences, builds the
    boolean pad mask, and normalizes the 4 continuous channels with the training
    FeatureStats -- exactly what `TempoCollator` did -- and returns a dict with a
    top-level "data" key (Hyrax's contract).
  * `sample_data()` returns one raw sample so Hyrax can build a `data_sample` for
    model construction.

The model's `prepare_inputs` (see model.py) then selects the batched fields out
of the "data" dict and returns them as a flat numpy tuple; Hyrax does
`torch.from_numpy(x).to(device)` on each element (see hyrax/pytorch_ignite.py).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.nn.utils.rnn import pad_sequence

from hyrax.datasets import HyraxDataset

from .raw_photometry import raw_photometry_to_event_array
from .taxonomy import get_taxonomy
from .tempo_model import FeatureStats, _global_features_from_sequence, build_event_tensor

_CANONICAL = ("dt", "dt_prev", "band_id", "logflux", "logflux_err")


def _canonical_event_array(z) -> np.ndarray:
    arr = np.asarray(z["event_data"], dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"event_data must be 2D, got {arr.shape}")
    cols = [str(c) for c in z["event_columns"].tolist()] if "event_columns" in z.files else list(_CANONICAL)
    if all(c in cols for c in _CANONICAL):
        idx = [cols.index(c) for c in _CANONICAL]
        return arr[:, idx].astype(np.float32, copy=False)
    if arr.shape[1] >= 5:
        return arr[:, :5].astype(np.float32, copy=False)
    raise ValueError(f"event_data has too few columns: {arr.shape}")


class _TempoSequenceDataset(HyraxDataset):
    """Shared getters/collate for a TEMPO photometry sequence dataset.

    Subclasses set `self.df` (the per-group manifest) and implement
    `_load_raw_events(idx) -> np.ndarray` (an (N, 5) event array, unordered by
    horizon -- truncation/capping happens once here, in `_event_tensor`).
    """

    def _init_common(self, tcfg: dict) -> None:
        self.band_mode = str(tcfg.get("band_mode", "embed"))
        self.global_feature_set = str(tcfg.get("global_feature_set", "basic"))
        self.horizon_days = float(tcfg.get("horizon_days", 100.0))
        self.max_len = int(tcfg.get("max_len", 257))

        taxonomy = get_taxonomy(str(tcfg.get("taxonomy_preset", "scheme_a_5c")))
        self._id2broad = taxonomy.id2broad_id
        self.num_classes = taxonomy.num_classes

        self.stats = FeatureStats.load(Path(tcfg["stats_file"]))
        self._mean = self.stats.mean.view(1, 1, 4)
        self._std = self.stats.std.view(1, 1, 4)

    def __len__(self) -> int:
        return len(self.df)

    def _label(self, idx: int) -> int:
        raw = int(self.df.iloc[idx]["label"])
        return int(self._id2broad.get(raw, raw))

    def _load_raw_events(self, idx: int) -> np.ndarray:
        raise NotImplementedError

    def _event_tensor(self, idx: int) -> torch.Tensor:
        raw = self._load_raw_events(idx)
        # horizon truncation on dt_first (col 0), then cap length
        if self.horizon_days is not None and raw.shape[0] > 0:
            end = int(np.searchsorted(raw[:, 0], float(self.horizon_days), side="right"))
            end = max(1, end)
            raw = raw[:end]
        if raw.shape[0] > self.max_len - 1:
            raw = raw[-(self.max_len - 1):]
        return build_event_tensor(raw, band_mode=self.band_mode)

    # ---- per-field getters ----
    # Hyrax auto-discovers get_<field> methods and builds each sample as
    # {field: get_<field>(idx)} (data_provider.resolve_data). Getters MUST return
    # numpy / basic types -- Hyrax's data cache rejects torch.Tensor. The custom
    # collate() below re-tensorizes for padding + normalization.
    def get_events(self, idx: int) -> np.ndarray:
        return self._event_tensor(idx).numpy().astype(np.float32)   # (L, 5) variable length

    def get_globals(self, idx: int) -> np.ndarray:
        glob = _global_features_from_sequence(
            self._event_tensor(idx), band_mode=self.band_mode, feature_set=self.global_feature_set
        )
        return glob.numpy().astype(np.float32)                      # (8,)

    def get_label(self, idx: int) -> int:
        return int(self._label(idx))

    def get_object_id(self, idx: int) -> str:
        row = self.df.iloc[idx]
        if "object_id" in row and pd.notna(row["object_id"]):
            return str(row["object_id"])
        if "filepath" in row:
            return Path(str(row["filepath"])).stem
        return Path(str(row["photometry_path"])).parent.name

    def sample_data(self) -> dict[str, Any]:
        """One per-sample field dict for Hyrax's data_sample step (collate([sample])).
        Must match the structure resolve_data produces for a real batch."""
        return {
            "events": self.get_events(0),
            "globals": self.get_globals(0),
            "label": self.get_label(0),
            "object_id": self.get_object_id(0),
        }

    def collate(self, samples: list[dict[str, Any]]) -> dict[str, Any]:
        """Pad + mask + normalize a list of samples -> {"data": {...}} of numpy arrays."""
        seqs = [torch.as_tensor(np.asarray(s["events"], dtype=np.float32)) for s in samples]
        lens = torch.tensor([s.size(0) for s in seqs], dtype=torch.long)
        padded = pad_sequence(seqs, batch_first=True)         # (B, L, 5)
        B, L, _ = padded.shape
        pad_mask = torch.arange(L).unsqueeze(0).expand(B, L) >= lens.unsqueeze(1)  # True = pad

        cont = (padded[..., :4].float() - self._mean) / (self._std + 1e-8)
        if self.band_mode == "embed":
            events = torch.cat([cont, padded[..., 4:5].float()], dim=-1)
        else:
            events = torch.cat([cont, padded[..., 4:].float()], dim=-1)

        globs = torch.stack([torch.as_tensor(np.asarray(s["globals"], dtype=np.float32)) for s in samples], dim=0)
        labels = np.asarray([s["label"] for s in samples], dtype=np.int64)
        # Hyrax stores this return AT batch_dict[friendly_name] (the dataset key,
        # "data"), so return the flat fields dict -- no extra {"data": ...} wrapper
        # (that would double-nest to data["data"]["events"]).
        return {
            "events": events.numpy().astype(np.float32),
            "pad_mask": pad_mask.numpy(),                     # bool
            "globals": globs.numpy().astype(np.float32),
            "label": labels,
            "object_id": [s["object_id"] for s in samples],
        }


class TempoHyraxDataset(_TempoSequenceDataset):
    """One horizon-truncated photometry sequence per object, from preprocessed NPZs."""

    def __init__(self, config: dict, data_location=None):
        # `data_location` is this group's (train/validate/infer) manifest CSV,
        # passed per-group by Hyrax's [data_request]. Shared knobs come from the
        # [data_set.TempoHyraxDataset] table. This is how we keep the SAME fixed
        # stratified splits as the native pipeline instead of fraction-splitting.
        tcfg = config.get("data_set", {}).get("TempoHyraxDataset", {})
        manifest = data_location or tcfg.get("manifest_file")
        if not manifest:
            raise ValueError("TempoHyraxDataset needs a manifest CSV via data_request data_location "
                             "or [data_set.TempoHyraxDataset].manifest_file")

        self.df = pd.read_csv(manifest).reset_index(drop=True)
        if "filepath" not in self.df.columns or "label" not in self.df.columns:
            raise ValueError("manifest must have filepath and label columns")

        self._init_common(tcfg)
        super().__init__(config)

    def _load_raw_events(self, idx: int) -> np.ndarray:
        path = Path(str(self.df.iloc[idx]["filepath"]))
        with np.load(path, allow_pickle=True) as z:
            return _canonical_event_array(z)


class RawPhotometryHyraxDataset(_TempoSequenceDataset):
    """One horizon-truncated photometry sequence per object, straight from a raw
    ZTF `photometry.csv` -- no NPZ preprocessing step. Meant for `[data_request.infer.data]`
    (or `test`) against genuinely new data, or against a raw export you don't want
    to preprocess first. Uses `raw_photometry.py`, verified byte-identical to the
    NPZ event_data used at training time (see `predict.py`'s parity check).

    Manifest columns: `object_id`, `photometry_path` (path to a raw photometry.csv).
    `label` is optional -- if absent, a -1 placeholder is used (harmless: only
    train/validate/test read labels; infer doesn't).
    """

    def __init__(self, config: dict, data_location=None):
        tcfg = config.get("data_set", {}).get("TempoHyraxDataset", {})
        manifest = data_location or tcfg.get("manifest_file")
        if not manifest:
            raise ValueError("RawPhotometryHyraxDataset needs a manifest CSV via data_request data_location "
                             "or [data_set.TempoHyraxDataset].manifest_file")

        self.df = pd.read_csv(manifest).reset_index(drop=True)
        if "photometry_path" not in self.df.columns:
            raise ValueError("manifest must have a photometry_path column (path to a raw photometry.csv)")
        if "label" not in self.df.columns:
            self.df["label"] = -1

        self._init_common(tcfg)
        super().__init__(config)

    def _load_raw_events(self, idx: int) -> np.ndarray:
        row = self.df.iloc[idx]
        photometry = pd.read_csv(row["photometry_path"])
        obj_id = str(row.get("object_id", Path(str(row["photometry_path"])).parent.name))
        return raw_photometry_to_event_array(photometry, obj_id=obj_id)
