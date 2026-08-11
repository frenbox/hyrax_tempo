"""A deployed TEMPO model bundle: checkpoint + config + feature stats in one directory.

    <bundle_dir>/
        best_evidential.pt      trained weights
        config.json             the hyperparameters they were trained under
        feature_stats_*.npz     normalization stats (named by `stats_file` in the config)

This is the serving counterpart to `predict.TempoPredictor`. Both share the feature
pipeline in `features.py`; they differ only in where the model and its configuration
come from:

  * `TempoPredictor` reads a training run's TOML and builds a `TempoEvidential`,
    which holds the classifier at `self.model` and so expects every state_dict key
    to be prefixed `model.`.
  * A deployed bundle is a bare `EvidentialClassifier` state_dict (`encoder.*`,
    `global_mlp.*`, `head.*`) with a small JSON config, and is built here with
    `build_tempo_model` -- no `@hyrax_model` decorator, so no hyrax training stack
    and no ~2 minute import in a serving process.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import torch

from ..features import (
    DEFAULT_BAND_MODE,
    DEFAULT_GLOBAL_FEATURE_SET,
    DEFAULT_HORIZON_DAYS,
    DEFAULT_MAX_LEN,
    FeatureConfig,
    TempoFeaturePipeline,
    classify_prepared,
)
from ..taxonomy import get_taxonomy
from ..tempo_model import FeatureStats, build_tempo_model

log = logging.getLogger(__name__)

CHECKPOINT_NAME = "best_evidential.pt"
CONFIG_NAME = "config.json"

#: Architecture hyperparameters that must match the trained checkpoint, with the
#: same defaults `model.TempoEvidential` applies when a config omits them.
MODEL_DEFAULTS = {
    "d_model": 128,
    "n_heads": 8,
    "n_layers": 4,
    "dropout": 0.4,
    "pool": "attn",
    "band_mode": DEFAULT_BAND_MODE,
    "band_embed_dim": 8,
    "time_encoding": "dt_both",
    "use_global_features": True,
    "global_feature_set": DEFAULT_GLOBAL_FEATURE_SET,
    "global_hidden_dim": 64,
    "taxonomy_preset": "scheme_a_5c",
    "horizon_days": DEFAULT_HORIZON_DAYS,
    "max_len": DEFAULT_MAX_LEN,
}


class TempoBundle:
    """Loads a bundle directory and classifies raw ZTF photometry against it."""

    def __init__(self, bundle_dir: str | Path, device: str | None = None):
        self.bundle_dir = Path(bundle_dir)
        config = {**MODEL_DEFAULTS, **self._read_config()}

        self.taxonomy_preset = str(config["taxonomy_preset"])
        taxonomy = get_taxonomy(self.taxonomy_preset)
        self.class_names = list(taxonomy.broad_classes)

        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.pipeline = TempoFeaturePipeline(
            stats=FeatureStats.load(self._resolve_stats_file(config)),
            config=FeatureConfig(
                band_mode=str(config["band_mode"]),
                global_feature_set=str(config["global_feature_set"]),
                horizon_days=float(config["horizon_days"]),
                max_len=int(config["max_len"]),
            ),
            device=self.device,
        )

        # build_tempo_model duck-types its config, so a namespace of the resolved
        # hyperparameters is enough and keeps model construction in one place.
        self.model = build_tempo_model(SimpleNamespace(**config), taxonomy, self.device)
        # Strict load: a silently partial one produces confident nonsense, which is
        # far worse than refusing to start.
        self.model.load_state_dict(_load_state_dict(self.bundle_dir / CHECKPOINT_NAME))
        self.model.eval()

        log.info(
            "loaded TEMPO bundle %s (%s, %d classes, device=%s)",
            self.bundle_dir,
            self.taxonomy_preset,
            len(self.class_names),
            self.device,
        )

    def _read_config(self) -> dict:
        config_path = self.bundle_dir / CONFIG_NAME
        if not config_path.is_file():
            raise FileNotFoundError(f"bundle is missing {CONFIG_NAME}: {config_path}")
        return json.loads(config_path.read_text())

    def _resolve_stats_file(self, config: dict) -> Path:
        """Locate the feature stats file named by the bundle config.

        `stats_file` is usually a bare filename relative to the bundle, but absolute
        paths left over from the training machine also appear, so fall back to
        looking for the same basename inside the bundle.
        """
        stats_file = Path(str(config.get("stats_file", "")))
        if stats_file.name and not stats_file.is_file():
            stats_file = self.bundle_dir / stats_file.name
        if not stats_file.name or not stats_file.is_file():
            raise FileNotFoundError(f"bundle is missing its feature stats file: {stats_file}")
        return stats_file

    def classify(self, photometry: pd.DataFrame, object_id: str) -> dict | None:
        """Classify one object. Returns None when its photometry yields no events."""
        prepared = self.pipeline.prepare(photometry, object_id)
        if prepared is None:
            return None
        return classify_prepared(self.model, self.pipeline, [prepared], self.class_names)[0]


def _load_state_dict(path: Path):
    """Read a checkpoint, tolerating both bare state_dicts and {"model": ...} wrappers."""
    if not path.is_file():
        raise FileNotFoundError(f"bundle is missing {path.name}: {path}")
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        # Older bundles pickle more than tensors. They are operator-supplied files,
        # not user input, so a full unpickle is acceptable here.
        log.warning("%s could not be loaded with weights_only=True; retrying", path)
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(checkpoint, dict) and "model" in checkpoint:
        return checkpoint["model"]
    return checkpoint
