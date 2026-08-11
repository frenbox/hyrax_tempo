"""boom's photometry block -> the flat ZTF table `raw_photometry` expects.

boom forwards an object's light curve exactly as it holds it::

    {"prv_candidates": [...], "prv_nondetections": [...], "fp_hists": [...]}

so its Rust API never has to reshape a light curve for a model whose input format
it does not own. That reshaping happens here instead, next to `raw_photometry`,
which is what defines the shape wanted.

Only detections are used. Non-detections carry no `magpsf`, and
`normalize_raw_photometry` drops rows with a null magnitude anyway, so passing
them through would be a no-op with a misleading name.
"""
from __future__ import annotations

from typing import Any

import pandas as pd

#: Alert detections. Always used.
DETECTION_SOURCE = "prv_candidates"
#: Forced photometry: a different measurement of the same epochs, so mixing it with
#: alert magnitudes changes what the model sees. Opt-in, per the caller's request.
FORCED_SOURCE = "fp_hists"

#: What `normalize_raw_photometry` needs from an alert-style row: it renames
#: magpsf/sigmapsf -> mag/magerr and maps fid -> filter. A row missing any of these
#: cannot be turned into an event, so it is dropped rather than defaulted.
REQUIRED_FIELDS = ("jd", "magpsf", "sigmapsf", "fid")


def boom_photometry_to_frame(
    photometry: dict[str, Any] | None,
    include_forced_photometry: bool = False,
) -> pd.DataFrame:
    """Flatten boom's photometry block into a one-object ZTF table.

    Returns an empty frame (with the right columns) when nothing usable is present;
    callers turn that into their own "no usable photometry" error rather than
    letting an empty light curve reach the model.
    """
    photometry = photometry or {}
    sources = [DETECTION_SOURCE]
    if include_forced_photometry:
        sources.append(FORCED_SOURCE)

    rows = []
    for source in sources:
        for point in photometry.get(source) or []:
            if not isinstance(point, dict):
                continue
            values = {field: point.get(field) for field in REQUIRED_FIELDS}
            if any(value is None for value in values.values()):
                continue
            rows.append(values)

    return pd.DataFrame(rows, columns=list(REQUIRED_FIELDS))
