#!/usr/bin/env python3
"""Template: chain `hyrax.train()` -> `hyrax.infer()` in one script.

    python run_train_and_infer.py --config local_run/config_full_local.toml

Trains, then infers against the model it just trained, then pulls the
predictions out of Hyrax's `ResultDataset` into a tidy CSV. Two configs (train
uses one dataset, infer uses another -- e.g. NPZ-based `TempoHyraxDataset` for
train, raw-CSV `RawPhotometryHyraxDataset` for infer) is also supported:

    python run_train_and_infer.py --config local_run/config_full_local.toml \\
        --infer-config local_run/config_infer_raw_local.toml

Or skip training and just run inference against a checkpoint you already have:

    python run_train_and_infer.py --config local_run/config_infer_raw_local.toml \\
        --skip-train --weights local_run/runs/full/.../example_model.pth \\
        --out predictions.csv

How the two verbs connect
--------------------------
`[infer].model_weights_file` (see hyrax_default_config.toml) is `false` by
default, in which case Hyrax auto-discovers the most recent `*-train-*`
subdirectory under `[general].results_dir` and loads its `example_model.pth`
(hyrax/config_utils.py::find_most_recent_results_dir + hyrax/models/model_utils.py
::load_model_weights). That auto-discovery only works if the train and infer
configs share the same `results_dir` -- if yours don't (as with this repo's own
config_full_local.toml / config_infer_raw_local.toml, which write to separate
run trees), pass --weights explicitly instead of relying on it; this script
does that via `h.set_config("infer.model_weights_file", ...)`.

Prediction output columns (see model.py::TempoEvidential.infer_batch): the
`ResultDataset`'s per-object tensor is `[0:C)` = class probabilities in
`taxonomy.broad_classes` order, `[C]` = vacuity, `[C+1]` = predictive entropy.
This script splits that back out by name.
"""
from __future__ import annotations

import argparse
import tomllib
from pathlib import Path

import pandas as pd

# Register our classes with Hyrax's registries (both train & infer verbs need this).
import tempo_hyrax.dataset  # noqa: F401,E402
import tempo_hyrax.model  # noqa: F401,E402
from tempo_hyrax.taxonomy import get_taxonomy  # noqa: E402
import hyrax  # noqa: E402


def extract_predictions(result_dataset, taxonomy_preset: str) -> pd.DataFrame:
    """Hyrax's ResultDataset -> a tidy DataFrame (probabilities + uncertainty)."""
    class_names = list(get_taxonomy(taxonomy_preset).broad_classes)
    tensors = result_dataset.__get_all__()  # (N, C+2)
    n_classes = len(class_names)
    if tensors.shape[1] != n_classes + 2:
        raise ValueError(
            f"Expected {n_classes + 2} columns (C class probs + vacuity + entropy) "
            f"for taxonomy {taxonomy_preset!r}, got {tensors.shape[1]}. Was infer_batch "
            "changed without updating this script?"
        )
    df = pd.DataFrame(tensors, columns=[f"prob_{c}" for c in class_names] + ["vacuity", "predictive_entropy"])
    df.insert(0, "object_id", result_dataset.ids())
    df.insert(1, "pred_class", [class_names[i] for i in tensors[:, :n_classes].argmax(axis=1)])
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, type=Path, help="config for training (and inference, if --infer-config omitted)")
    ap.add_argument("--infer-config", type=Path, default=None, help="separate config for inference, if it differs from --config")
    ap.add_argument("--skip-train", action="store_true", help="skip training; infer against an existing checkpoint")
    ap.add_argument("--weights", type=Path, default=None,
                     help="explicit model_weights_file for inference; overrides the infer config's own setting "
                          "and Hyrax's most-recent-train-dir auto-discovery")
    ap.add_argument("--out", type=Path, default=None, help="write predictions here (CSV); prints a preview if omitted")
    args = ap.parse_args()

    if not args.skip_train:
        h_train = hyrax.Hyrax(config_file=str(args.config))
        train_result = h_train.train()
        print("[train] RESULT:", train_result)
        # If inference shares the train config's results_dir, Hyrax's own
        # model_weights_file=false auto-discovery will find this run without
        # needing --weights.

    infer_config_path = args.infer_config or args.config
    h_infer = hyrax.Hyrax(config_file=str(infer_config_path))
    if args.weights:
        h_infer.set_config("infer.model_weights_file", str(args.weights))
    infer_result = h_infer.infer()
    print("[infer] RESULT:", infer_result)

    taxonomy_preset = h_infer.config["model"]["TempoEvidential"]["taxonomy_preset"]
    predictions = extract_predictions(infer_result, taxonomy_preset)

    if args.out:
        predictions.to_csv(args.out, index=False)
        print(f"[infer] wrote {len(predictions)} predictions -> {args.out}")
    else:
        print(predictions.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
