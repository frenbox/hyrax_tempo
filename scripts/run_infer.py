#!/usr/bin/env python3
"""Classify raw ZTF photometry.csv files through Hyrax's own `infer` verb.

Unlike predict.py's TempoPredictor (which runs the feature pipeline directly,
outside Hyrax), this drives Hyrax's actual `infer` verb end to end:
RawPhotometryHyraxDataset (dataset.py) does the raw-CSV -> event-array
preprocessing as part of Hyrax's own data pipeline, and `hyrax.infer()` does
the inference. Results come out of Hyrax's `ResultDataset`.

    python run_infer.py photometry_a.csv photometry_b.csv --out predictions.csv

Defaults to the weights shipped in src/tempo_hyrax/pretrained/scheme_a_5c/;
pass --config/--weights to use a checkpoint you trained yourself instead (the
config needs a [data_request.infer.data] table already present -- even with
placeholder values, see pretrained/scheme_a_5c/inference_config.toml -- since
Hyrax's set_config() can only override a leaf whose parent path already
exists, not create new nested tables).
"""
from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import pandas as pd

import tempo_hyrax
import tempo_hyrax.dataset  # noqa: F401 -- registers RawPhotometryHyraxDataset
import tempo_hyrax.model  # noqa: F401 -- registers TempoEvidential
import hyrax

_PRETRAINED_DIR = Path(tempo_hyrax.__file__).parent / "pretrained" / "scheme_a_5c"


def extract_predictions(result_dataset, taxonomy_preset: str) -> pd.DataFrame:
    """Hyrax's ResultDataset -> a tidy DataFrame (probabilities + uncertainty).

    Column layout (see model.py::TempoEvidential.infer_batch): [0:C) = class
    probabilities in taxonomy.broad_classes order, [C] = vacuity, [C+1] =
    predictive entropy.
    """
    from tempo_hyrax.taxonomy import get_taxonomy

    class_names = list(get_taxonomy(taxonomy_preset).broad_classes)
    tensors = result_dataset.__get_all__()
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
    ap.add_argument("csvs", nargs="+", type=Path, help="one raw photometry.csv per object")
    ap.add_argument("--config", type=Path, default=_PRETRAINED_DIR / "inference_config.toml",
                     help="Hyrax config with a [data_request.infer.data] table already defined "
                          "(default: the shipped pretrained config)")
    ap.add_argument("--weights", type=Path, default=_PRETRAINED_DIR / "weights.pth",
                     help="model weights file (default: the shipped pretrained weights)")
    ap.add_argument("--out", type=Path, default=None, help="write predictions here (CSV); prints if omitted")
    ap.add_argument("--results-dir", type=Path, default=Path.cwd() / "hyrax_infer_results",
                     help="where Hyrax writes its own run dir (Lance results, logs); "
                          "overrides the config's [general].results_dir, which is a stale "
                          "absolute path from wherever the config was originally written")
    args = ap.parse_args()

    # This project's raw layout is data/<obj_id>/photometry.csv -- every file
    # shares that basename, so p.stem alone would collide all objects onto the
    # same id "photometry". Use the parent dir name in that case instead.
    object_ids = [p.parent.name if p.name == "photometry.csv" else p.stem for p in args.csvs]
    if len(set(object_ids)) != len(object_ids):
        raise SystemExit(f"Derived object_ids are not unique: {object_ids}. Rename inputs or pass CSVs "
                          "with distinct filenames/parent directories.")

    with tempfile.TemporaryDirectory() as tmp:
        manifest_path = Path(tmp) / "manifest_infer.csv"
        pd.DataFrame({
            "object_id": object_ids,
            "photometry_path": [str(p.resolve()) for p in args.csvs],
        }).to_csv(manifest_path, index=False)

        h = hyrax.Hyrax(config_file=str(args.config))
        h.set_config("data_request.infer.data.dataset_class", "tempo_hyrax.dataset.RawPhotometryHyraxDataset")
        h.set_config("data_request.infer.data.data_location", str(manifest_path))
        h.set_config("infer.model_weights_file", str(args.weights))
        args.results_dir.mkdir(parents=True, exist_ok=True)
        h.set_config("general.results_dir", str(args.results_dir))

        # dataset.py resolves a relative stats_file against the process cwd, not
        # the config file's own directory (unlike TempoPredictor in predict.py) --
        # so make it absolute here, relative to wherever --config actually lives.
        stats_file = Path(h.config["data_set"]["TempoHyraxDataset"]["stats_file"])
        if not stats_file.is_absolute():
            stats_file = (args.config.parent / stats_file).resolve()
        h.set_config("data_set.TempoHyraxDataset.stats_file", str(stats_file))

        result = h.infer()
        taxonomy_preset = h.config["model"]["TempoEvidential"]["taxonomy_preset"]

    predictions = extract_predictions(result, taxonomy_preset)
    if args.out:
        predictions.to_csv(args.out, index=False)
        print(f"wrote {len(predictions)} predictions -> {args.out}")
    else:
        print(predictions.to_string(index=False))


if __name__ == "__main__":
    main()
