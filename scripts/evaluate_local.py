#!/usr/bin/env python3
"""Quick val/test accuracy for a tempo_hyrax checkpoint (no Hyrax eval verb yet).

Requires tempo_hyrax to be installed (`pip install -e .` from the repo root).

    python evaluate_local.py <checkpoint.pt> <runtime_config.toml> [validate|test]
"""
from __future__ import annotations

import sys
import tomllib
from pathlib import Path

import numpy as np
import torch

from tempo_hyrax.dataset import TempoHyraxDataset
from tempo_hyrax.model import TempoEvidential
from tempo_hyrax.taxonomy import get_taxonomy


def main() -> None:
    ckpt_path = Path(sys.argv[1])
    config_path = Path(sys.argv[2])
    split = sys.argv[3] if len(sys.argv) > 3 else "validate"

    config = tomllib.loads(config_path.read_text())
    manifest = config["data_request"][split]["data"]["data_location"]

    ds = TempoHyraxDataset(config, data_location=manifest)
    model = TempoEvidential(config)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])
    model.eval()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    taxonomy = get_taxonomy(config["model"]["TempoEvidential"]["taxonomy_preset"])
    class_names = taxonomy.broad_classes
    n = len(class_names)

    confusion = np.zeros((n, n), dtype=np.int64)
    batch_size = 128
    idxs = list(range(len(ds)))
    with torch.no_grad():
        for i in range(0, len(idxs), batch_size):
            chunk = idxs[i:i + batch_size]
            samples = [
                {
                    "events": ds.get_events(j),
                    "globals": ds.get_globals(j),
                    "label": ds.get_label(j),
                    "object_id": ds.get_object_id(j),
                }
                for j in chunk
            ]
            batch = ds.collate(samples)
            events = torch.from_numpy(batch["events"]).to(device)
            pad_mask = torch.from_numpy(batch["pad_mask"]).to(device)
            globals_ = torch.from_numpy(batch["globals"]).to(device)
            labels = batch["label"]

            # infer_batch returns [0:C)=class probs, C=vacuity, C+1=predictive
            # entropy concatenated into one tensor (see model.py) -- argmax only
            # over the class-probability slice.
            out = model.infer_batch((events, pad_mask, globals_, None))
            preds = out[:, :n].argmax(dim=-1).cpu().numpy()
            for t, p in zip(labels, preds):
                confusion[t, p] += 1

    acc = np.trace(confusion) / confusion.sum()
    print(f"[{split}] n={len(ds)} overall accuracy={acc:.4f}")
    print(f"{'':14s}" + "".join(f"{c:>10s}" for c in class_names) + "   recall")
    for i, name in enumerate(class_names):
        row = confusion[i]
        recall = row[i] / max(row.sum(), 1)
        print(f"{name:14s}" + "".join(f"{v:10d}" for v in row) + f"   {recall:.3f}")


if __name__ == "__main__":
    main()
