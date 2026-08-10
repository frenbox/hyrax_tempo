#!/usr/bin/env python3
"""Build local NPZs + manifests from a raw ZTF photometry export, csv_only mode.

`fusion_model_basics/tempo_photometry/preprocessing.py`'s `build_config()`
hardcodes `photometry_mode="alerts_only"`, so its main()/SLURM-shard entrypoint
can't be used directly against a raw export that has no `alerts.npy` (only
`photometry.csv` per object). This script drives
`build_photometry_npz_for_object()` directly instead, in csv_only mode, and
uses the export's `manifests/splits.csv` for split/label assignment rather than
rerunning the stratified split (so results match whatever pipeline produced
that export's splits).

    python build_local_dataset.py \\
        --raw-root /path/to/ztf_photometry_raw \\
        --fusion-preprocessing-path /path/to/fusion_model_basics/tempo_photometry \\
        --out-root /path/to/local_run
"""
from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

# Must match tempo_hyrax.taxonomy.SCHEME_A_5C_BROAD order exactly.
BROAD2ID = {"AGN_like": 0, "CCSN": 1, "CV_Nova": 2, "SN_Ia": 3, "Stellar": 4}


def _build_one(args):
    obj_id, label_str, raw_root, out_root = args
    import preprocessing as P  # imported per-worker; see main()'s sys.path setup

    cfg = P.Config(
        data_dir=raw_root / "data",
        spec_csv=Path("unused"),
        output_root=out_root / "npz",
        photometry_mode="csv_only",
        merge_photometry=False,
        min_events=1,
    )
    r = P.build_photometry_npz_for_object(obj_id, BROAD2ID[label_str], label_str, out_root / "npz", cfg)
    if r is None:
        return None
    return {
        "object_id": obj_id,
        "filepath": r["filepath"],
        "label": BROAD2ID[label_str],
        "label_str": label_str,
        "n_events": r["n_events"],
    }


def _init_worker(fusion_preprocessing_path: str) -> None:
    sys.path.insert(0, fusion_preprocessing_path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-root", required=True, type=Path,
                     help="raw export dir (contains data/<obj_id>/photometry.csv and manifests/splits.csv)")
    ap.add_argument("--fusion-preprocessing-path", required=True, type=Path,
                     help="path to fusion_model_basics/tempo_photometry (for build_photometry_npz_for_object)")
    ap.add_argument("--out-root", required=True, type=Path,
                     help="output dir for npz/ and manifests/ (e.g. local_run/)")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    splits = pd.read_csv(args.raw_root / "manifests" / "splits.csv")
    print(f"[load] {len(splits)} objects in splits.csv")
    assert set(splits["label_str"].unique()) <= set(BROAD2ID), (
        f"unexpected label_str values: {set(splits['label_str'].unique()) - set(BROAD2ID)}"
    )

    jobs = [(oid, label, args.raw_root, args.out_root) for oid, label in zip(splits["object_id"], splits["label_str"])]
    t0 = time.time()
    recs = []
    n_missing = 0
    with ProcessPoolExecutor(
        max_workers=args.workers, initializer=_init_worker, initargs=(str(args.fusion_preprocessing_path),)
    ) as ex:
        futs = {ex.submit(_build_one, j): j[0] for j in jobs}
        for i, fut in enumerate(as_completed(futs), 1):
            r = fut.result()
            if r is None:
                n_missing += 1
            else:
                recs.append(r)
            if i % 2000 == 0:
                print(f"[progress] {i}/{len(jobs)}")
    dt = time.time() - t0
    print(f"[done] {len(recs)} ok, {n_missing} produced no events, in {dt:.1f}s")

    built = pd.DataFrame(recs)
    split_lookup = splits.set_index("object_id")["split"]
    built["split"] = built["object_id"].map(split_lookup)

    manifests_dir = args.out_root / "manifests"
    manifests_dir.mkdir(parents=True, exist_ok=True)
    cols = ["object_id", "filepath", "label", "label_str", "n_events"]
    for split in ("train", "val", "test"):
        sub = built[built["split"] == split][cols].reset_index(drop=True)
        sub.to_csv(manifests_dir / f"manifest_{split}.csv", index=False)
        dist = sub["label"].value_counts().sort_index().to_dict()
        print(f"[{split}] {len(sub)} objects | per-class {dist}")


if __name__ == "__main__":
    main()
