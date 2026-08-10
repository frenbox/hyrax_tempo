"""Raw photometry -> classification, without going through the Hyrax train/infer
verbs (neither computes classification metrics; see README "Gaps"). Loads a
trained checkpoint directly and runs the same feature pipeline `dataset.py`
uses at train time (horizon truncation, max_len cap, stat normalization).

    from tempo_hyrax.predict import TempoPredictor
    p = TempoPredictor(checkpoint_path, runtime_config_path)
    p.predict_csv("path/to/photometry.csv")                    # one object
    p.predict(df, object_id_col="obj_id")                       # many, one df
    p.predict({"ZTF18...": df1, "ZTF19...": df2})                # many, dict

CLI:
    python -m tempo_hyrax.predict --checkpoint ckpt.pt --config runtime_config.toml \
        photometry_a.csv photometry_b.csv --out predictions.csv
"""
from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Union

import numpy as np
import pandas as pd
import torch
from torch.nn.utils.rnn import pad_sequence

from .model import TempoEvidential
from .raw_photometry import raw_photometry_to_event_array
from .taxonomy import get_taxonomy
from .tempo_model import FeatureStats, _global_features_from_sequence, build_event_tensor
from .uncertainty import alpha_from_evidence, dirichlet_mean, predictive_entropy, vacuity

PhotometryLike = Union[pd.DataFrame, str, Path]


class TempoPredictor:
    """Loads a trained TempoEvidential checkpoint and classifies raw photometry."""

    def __init__(self, checkpoint_path: PhotometryLike, config_path: PhotometryLike, device: str | None = None):
        config_path = Path(config_path)
        config = tomllib.loads(config_path.read_text())
        mc = config["model"]["TempoEvidential"]
        dc = config["data_set"]["TempoHyraxDataset"]

        self.band_mode = str(dc.get("band_mode", "embed"))
        self.global_feature_set = str(dc.get("global_feature_set", "basic"))
        self.horizon_days = float(dc.get("horizon_days", 100.0))
        self.max_len = int(dc.get("max_len", 257))

        # A relative stats_file is resolved against the config file's own
        # directory, not the process cwd -- so a config + its stats npz can be
        # moved/shipped together (see pretrained/scheme_a_5c/) and just work
        # regardless of where the caller runs from.
        stats_path = Path(dc["stats_file"])
        if not stats_path.is_absolute():
            stats_path = config_path.parent / stats_path
        self.stats = FeatureStats.load(stats_path)
        self._mean = self.stats.mean.view(1, 1, 4)
        self._std = self.stats.std.view(1, 1, 4)

        taxonomy = get_taxonomy(str(mc.get("taxonomy_preset", "scheme_a_5c")))
        self.class_names = list(taxonomy.broad_classes)

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = TempoEvidential(config)
        ckpt = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=False)
        state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        self.model.load_state_dict(state)
        self.model.eval().to(self.device)

    # ---- feature pipeline (mirrors dataset.py's _event_tensor / get_globals) ----
    def _event_tensor(self, raw: np.ndarray) -> torch.Tensor:
        if self.horizon_days is not None and raw.shape[0] > 0:
            end = int(np.searchsorted(raw[:, 0], float(self.horizon_days), side="right"))
            raw = raw[: max(1, end)]
        if raw.shape[0] > self.max_len - 1:
            raw = raw[-(self.max_len - 1):]
        return build_event_tensor(raw, band_mode=self.band_mode)

    def _prepare_one(self, photometry: pd.DataFrame, object_id: str) -> dict | None:
        raw = raw_photometry_to_event_array(photometry, obj_id=object_id)
        if raw.shape[0] == 0:
            return None
        events = self._event_tensor(raw)
        globs = _global_features_from_sequence(events, band_mode=self.band_mode, feature_set=self.global_feature_set)
        return {"object_id": object_id, "events": events, "globals": globs, "n_events_used": int(events.size(0))}

    def _collate(self, prepared: list[dict]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        seqs = [p["events"] for p in prepared]
        lens = torch.tensor([s.size(0) for s in seqs], dtype=torch.long)
        padded = pad_sequence(seqs, batch_first=True)
        B, L, _ = padded.shape
        pad_mask = torch.arange(L).unsqueeze(0).expand(B, L) >= lens.unsqueeze(1)

        cont = (padded[..., :4].float() - self._mean) / (self._std + 1e-8)
        if self.band_mode == "embed":
            events = torch.cat([cont, padded[..., 4:5].float()], dim=-1)
        else:
            events = torch.cat([cont, padded[..., 4:].float()], dim=-1)
        globs = torch.stack([p["globals"] for p in prepared], dim=0)
        return events.to(self.device), pad_mask.to(self.device), globs.to(self.device)

    @torch.no_grad()
    def _run_batch(self, prepared: list[dict]) -> pd.DataFrame:
        events, pad_mask, globs = self._collate(prepared)
        evidence = self.model._evidence(events, pad_mask, globs)
        alpha = alpha_from_evidence(evidence)
        probs = dirichlet_mean(alpha).cpu().numpy()
        vac = vacuity(alpha).cpu().numpy()
        ent = predictive_entropy(torch.from_numpy(probs)).numpy()

        rows = []
        for i, p in enumerate(prepared):
            row = {
                "object_id": p["object_id"],
                "n_events_used": p["n_events_used"],
                "pred_class": self.class_names[int(probs[i].argmax())],
                "pred_confidence": float(probs[i].max()),
                "vacuity": float(vac[i]),
                "predictive_entropy": float(ent[i]),
            }
            for c, name in enumerate(self.class_names):
                row[f"prob_{name}"] = float(probs[i, c])
            rows.append(row)
        return pd.DataFrame(rows)

    # ---- public API ----
    def predict(self, photometry: pd.DataFrame | dict[str, pd.DataFrame], object_id_col: str = "obj_id",
                batch_size: int = 256) -> pd.DataFrame:
        """Classify one or more objects' raw photometry.

        `photometry` is either a dict {object_id: raw_photometry_df}, or a single
        DataFrame containing multiple objects distinguished by `object_id_col`
        (falls back to treating the whole frame as one object if that column is
        absent).
        """
        if isinstance(photometry, dict):
            groups = list(photometry.items())
        elif object_id_col in photometry.columns:
            groups = list(photometry.groupby(object_id_col))
        else:
            groups = [("object", photometry)]

        prepared, skipped = [], []
        for object_id, df in groups:
            p = self._prepare_one(df, str(object_id))
            (prepared if p is not None else skipped).append(p or str(object_id))

        results = []
        for i in range(0, len(prepared), batch_size):
            results.append(self._run_batch(prepared[i:i + batch_size]))
        out = pd.concat(results, ignore_index=True) if results else pd.DataFrame()

        if skipped:
            empty = pd.DataFrame({"object_id": skipped, "n_events_used": 0})
            out = pd.concat([out, empty], ignore_index=True)
        return out

    def predict_csv(self, path: PhotometryLike, object_id: str | None = None) -> pd.DataFrame:
        """Classify a single object from a raw photometry.csv file."""
        df = pd.read_csv(path)
        oid = object_id or (str(df["obj_id"].iloc[0]) if "obj_id" in df.columns else Path(path).stem)
        return self.predict({oid: df})


def load_pretrained(name: str = "scheme_a_5c", device: str | None = None) -> TempoPredictor:
    """A ready-to-use TempoPredictor from the weights shipped in pretrained/.

    `name` is a subdirectory of pretrained/ (currently only "scheme_a_5c" --
    checkpoint_epoch_160 from the full local run, ~89% val accuracy; see README).
    Works regardless of cwd or install mode (editable or not): resolved relative
    to this installed module's own location, not the caller's cwd.
    """
    base = Path(__file__).parent / "pretrained" / name
    if not base.is_dir():
        available = sorted(p.name for p in (Path(__file__).parent / "pretrained").iterdir() if p.is_dir())
        raise ValueError(f"No pretrained bundle {name!r}; available: {available}")
    return TempoPredictor(base / "weights.pth", base / "inference_config.toml", device=device)


def _cli() -> None:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", required=True, type=Path)
    ap.add_argument("--config", required=True, type=Path, help="runtime_config.toml from the training run")
    ap.add_argument("csvs", nargs="+", type=Path, help="one raw photometry.csv per object")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    predictor = TempoPredictor(args.checkpoint, args.config)
    # This project's raw layout is data/<obj_id>/photometry.csv -- every file
    # shares that basename, so p.stem alone would collide all objects onto the
    # same id "photometry". Use the parent dir name in that case instead.
    frames = {(p.parent.name if p.name == "photometry.csv" else p.stem): pd.read_csv(p) for p in args.csvs}
    out = predictor.predict(frames)
    if args.out:
        out.to_csv(args.out, index=False)
        print(f"wrote {args.out}")
    else:
        print(out.to_string(index=False))


if __name__ == "__main__":
    _cli()
