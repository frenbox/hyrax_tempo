"""Raw photometry -> classification, without going through the Hyrax train/infer
verbs (neither computes classification metrics; see README "Gaps"). Loads a
trained checkpoint directly and runs the same feature pipeline `dataset.py`
uses at train time (horizon truncation, max_len cap, stat normalization).

    from tempo_hyrax.predict import TempoPredictor
    p = TempoPredictor(checkpoint_path, runtime_config_path)
    p.predict_csv("path/to/photometry.csv")                    # one object
    p.predict(df, object_id_col="obj_id")                       # many, one df
    p.predict({"ZTF18...": df1, "ZTF19...": df2})                # many, dict

This is the *training-run* entry point: it takes a run's checkpoint and its
runtime TOML, and builds a `TempoEvidential` (so it pulls in hyrax). To serve a
deployed bundle instead, use `tempo_hyrax.serving.TempoBundle`, which skips that
import entirely. Both share the feature pipeline in `features.py`.

CLI:
    python -m tempo_hyrax.predict --checkpoint ckpt.pt --config runtime_config.toml \
        photometry_a.csv photometry_b.csv --out predictions.csv
"""
from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Union

import pandas as pd
import torch

from .features import FeatureConfig, TempoFeaturePipeline, classify_prepared
from .model import TempoEvidential
from .taxonomy import get_taxonomy
from .tempo_model import FeatureStats

PhotometryLike = Union[pd.DataFrame, str, Path]


class TempoPredictor:
    """Loads a trained TempoEvidential checkpoint and classifies raw photometry."""

    def __init__(self, checkpoint_path: PhotometryLike, config_path: PhotometryLike, device: str | None = None):
        config = tomllib.loads(Path(config_path).read_text())
        mc = config["model"]["TempoEvidential"]
        dc = config["data_set"]["TempoHyraxDataset"]

        taxonomy = get_taxonomy(str(mc.get("taxonomy_preset", "scheme_a_5c")))
        self.class_names = list(taxonomy.broad_classes)

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.pipeline = TempoFeaturePipeline(
            stats=FeatureStats.load(Path(dc["stats_file"])),
            config=FeatureConfig(
                band_mode=str(dc.get("band_mode", "embed")),
                global_feature_set=str(dc.get("global_feature_set", "basic")),
                horizon_days=float(dc.get("horizon_days", 100.0)),
                max_len=int(dc.get("max_len", 257)),
            ),
            device=torch.device(self.device),
        )

        self.model = TempoEvidential(config)
        ckpt = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=False)
        state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        self.model.load_state_dict(state)
        self.model.eval().to(self.device)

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
            p = self.pipeline.prepare(df, str(object_id))
            (prepared if p is not None else skipped).append(p or str(object_id))

        results = classify_prepared(
            self.model._evidence, self.pipeline, prepared, self.class_names, batch_size=batch_size
        )
        # `classes` is a dict; this CLI/DataFrame surface flattens it to one
        # prob_<class> column per class instead.
        rows = [
            {k: v for k, v in result.items() if k != "classes"}
            | {f"prob_{name}": prob for name, prob in result["classes"].items()}
            for result in results
        ]
        out = pd.DataFrame(rows)

        if skipped:
            empty = pd.DataFrame({"object_id": skipped, "n_events_used": 0})
            out = pd.concat([out, empty], ignore_index=True)
        return out

    def predict_csv(self, path: PhotometryLike, object_id: str | None = None) -> pd.DataFrame:
        """Classify a single object from a raw photometry.csv file."""
        df = pd.read_csv(path)
        oid = object_id or (str(df["obj_id"].iloc[0]) if "obj_id" in df.columns else Path(path).stem)
        return self.predict({oid: df})


def _cli() -> None:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", required=True, type=Path)
    ap.add_argument("--config", required=True, type=Path, help="runtime_config.toml from the training run")
    ap.add_argument("csvs", nargs="+", type=Path, help="one raw photometry.csv per object")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    predictor = TempoPredictor(args.checkpoint, args.config)
    frames = {p.stem: pd.read_csv(p) for p in args.csvs}
    out = predictor.predict(frames)
    if args.out:
        out.to_csv(args.out, index=False)
        print(f"wrote {args.out}")
    else:
        print(out.to_string(index=False))


if __name__ == "__main__":
    _cli()
