"""Raw ZTF photometry (single object, in-memory DataFrame) -> canonical event array.

Ported from `fusion_model_basics/tempo_photometry/preprocessing.py`'s csv_only
path (`_read_csv_photometry` + `_normalize_filter_columns` + `_dedup_pref_csv` +
`build_event_features`), so that `predict.py` doesn't need that sibling repo on
the path at inference time -- same reason `model.py`/`dataset.py` carry their
own copies of `tempo_model.py` rather than importing it from there.

Only the single-source (csv-only, no alerts.npy merge) path is ported: that's
the only source `predict.py` ever has -- a photometry table, not an alert
stream. `merge_by_filter` (optional re-binning) is not ported; it defaults off
in every tempo_hyrax config and needs numba's _merge_jit to be worth it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FID2BAND = {1: "ztfg", 2: "ztfr", 3: "ztfi"}
BAND2ID = {"ztfg": 0, "ztfr": 1, "ztfi": 2}
LOG_CONST = 1.0 / np.log(10)

_EVENT_COLUMNS = ("dt", "dt_prev", "band_id", "logflux", "logflux_err")


def mag_to_flux(mag: np.ndarray, magerr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    flux = 10 ** (-0.4 * (mag - 23.9))
    flux_err = (magerr / (2.5 / np.log(10))) * flux
    return flux, flux_err


def _normalize_filter_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "fid" in df.columns and df["fid"].notna().any():
        df["fid"] = pd.to_numeric(df["fid"], errors="coerce").astype("Int64")
        df["filter"] = df.get("filter", pd.Series([pd.NA] * len(df))).copy()
        df.loc[df["filter"].isna(), "filter"] = df.loc[df["filter"].isna(), "fid"].map(FID2BAND)
    elif "filter" in df.columns and df["filter"].notna().any():
        mapping = {"ztfg": "ztfg", "ztfr": "ztfr", "ztfi": "ztfi", "g": "ztfg", "r": "ztfr", "i": "ztfi"}
        df["filter"] = df["filter"].astype(str).str.strip().str.lower().map(mapping)
        inv = {"ztfg": 1, "ztfr": 2, "ztfi": 3}
        df["fid"] = df["filter"].map(inv).astype("Int64")
    else:
        raise ValueError("photometry table needs a 'fid' or 'filter' column")
    return df


def _dedup(df: pd.DataFrame, jd_round_decimals: int = 5) -> pd.DataFrame:
    rounded = df.copy()
    rounded["jd_round"] = rounded["jd"].round(jd_round_decimals)
    rounded = rounded.drop_duplicates(subset=["fid", "jd_round"], keep="first")
    return rounded.drop(columns=["jd_round"]).reset_index(drop=True)


def normalize_raw_photometry(df: pd.DataFrame, obj_id: str = "") -> pd.DataFrame:
    """Raw alert-packet-style photometry table -> the unified schema `build_event_features` expects.

    Accepts the same column variants as `_read_csv_photometry`: `magpsf`/`sigmapsf`
    (renamed mag/magerr), `jdobs`/`JD`/`MJD` (renamed jd/mjd, either derivable
    from the other), and either `fid` (1/2/3) or a string `filter` column.
    """
    df = df.rename(columns={"magpsf": "mag", "sigmapsf": "magerr", "jdobs": "jd", "MJD": "mjd", "JD": "jd"})
    if "jd" not in df.columns and "mjd" in df.columns:
        df["jd"] = df["mjd"] + 2400000.5
    if "mjd" not in df.columns and "jd" in df.columns:
        df["mjd"] = df["jd"] - 2400000.5
    for col in ("jd", "mjd", "mag", "magerr"):
        if col not in df.columns:
            raise ValueError(f"photometry table missing required column (or derivable pair): {col}")
    df = df.dropna(subset=["jd", "mjd", "mag", "magerr"]).copy()
    df = _normalize_filter_columns(df)
    df["flux"], df["flux_error"] = mag_to_flux(df["mag"].astype(float), df["magerr"].astype(float))
    df["obj_id"] = obj_id
    df = df[df["filter"].isin(["ztfg", "ztfr", "ztfi"])].reset_index(drop=True)
    if len(df) == 0:
        return df

    df = _dedup(df, jd_round_decimals=5)
    df["mjd"] = df["mjd"] - df["mjd"].min()
    return df


def build_event_features(merged: pd.DataFrame) -> pd.DataFrame:
    """Verbatim port of preprocessing.py::build_event_features (photometry-only)."""
    df = merged.sort_values("mjd").reset_index(drop=True)
    if len(df) == 0:
        return df
    t0 = df["mjd"].iloc[0]
    dt = df["mjd"] - t0
    dt_prev = np.diff(np.r_[t0, df["mjd"].values])
    f = np.clip(df["flux"].values.astype(np.float32), 1e-6, None)
    logf = np.log10(f)
    sig_logf = df["flux_error"].values.astype(np.float32) * LOG_CONST / f
    out = pd.DataFrame({
        "dt": dt.values.astype(np.float32),
        "dt_prev": dt_prev.astype(np.float32),
        "band_id": df["filter"].map(BAND2ID).astype(np.int8),
        "logflux": logf.astype(np.float32),
        "logflux_err": sig_logf.astype(np.float32),
    })
    return out


def raw_photometry_to_event_array(df: pd.DataFrame, obj_id: str = "") -> np.ndarray:
    """Raw photometry table (one object) -> (N, 5) event_data array, same layout as the
    training NPZs' `event_data` (dt, dt_prev, band_id, logflux, logflux_err, time-ordered)."""
    unified = normalize_raw_photometry(df, obj_id=obj_id)
    if len(unified) == 0:
        return np.zeros((0, 5), dtype=np.float32)
    events = build_event_features(unified)
    return events[list(_EVENT_COLUMNS)].to_numpy(dtype=np.float32)
