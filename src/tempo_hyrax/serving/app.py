"""HTTP API for classifying an object's photometry with a TEMPO bundle.

boom's Rust API cannot load a TEMPO checkpoint itself -- it is a PyTorch
transformer, not an ONNX graph -- so it forwards the photometry it has already
gathered to this service and renders what comes back. boom's side of this contract
is `src/enrichment/models/hyrax.rs` (`classify_with_service`).

The request body carries boom's own photometry block unchanged, so the Rust side
never has to reshape a light curve; the ZTF-table conversion happens here, in
`serving.boom_photometry`, next to the model that defines the shape it wants.

Run it::

    pip install 'tempo-hyrax[serve]'
    TEMPO_BUNDLE_DIR=/models/tempo tempo-hyrax-serve

Configuration, all optional except the bundle directory:

    TEMPO_BUNDLE_DIR    bundle to load                  (default /models/tempo)
    TEMPO_MODEL_ID      id this service answers to      (default tempo_evidential)
    TEMPO_DEVICE        torch device                    (default cuda if available)
    TEMPO_HOST/PORT     bind address                    (default 0.0.0.0:8500)
    TEMPO_LOG_LEVEL     log level                       (default INFO)
"""
from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .boom_photometry import boom_photometry_to_frame
from .bundle import TempoBundle

log = logging.getLogger("tempo_hyrax.serving")

BUNDLE_DIR = os.environ.get("TEMPO_BUNDLE_DIR", "/models/tempo")
MODEL_ID = os.environ.get("TEMPO_MODEL_ID", "tempo_evidential")
DEVICE = os.environ.get("TEMPO_DEVICE") or None

_bundle: TempoBundle | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Loaded once at startup rather than per request: a cold torch load is seconds,
    # and a bad bundle should fail the container's healthcheck rather than the
    # first user to ask for a classification.
    global _bundle
    _bundle = TempoBundle(BUNDLE_DIR, device=DEVICE)
    yield
    _bundle = None


app = FastAPI(title="TEMPO inference", version="1.0", lifespan=lifespan)


class ClassifyRequest(BaseModel):
    object_id: str
    #: boom's photometry block: {"prv_candidates": [...], "prv_nondetections": [...],
    #: "fp_hists": [...]}. Only detections carry a magnitude, so only they are used.
    photometry: dict[str, Any] = Field(default_factory=dict)
    #: The scored alert's candidate block and cross-matches. boom sends this to every
    #: model; TEMPO is photometry-only, so it is accepted and ignored rather than
    #: rejected -- a model that wants candidate features reads it by name.
    metadata: dict[str, Any] | None = None
    #: Which model the caller meant. Rejected if it is not the one loaded, so a
    #: request routed to the wrong sidecar fails loudly instead of being answered.
    model: str | None = None
    include_forced_photometry: bool = False


def _ready() -> TempoBundle:
    if _bundle is None:
        raise HTTPException(status_code=503, detail="model bundle is not loaded yet")
    return _bundle


@app.get("/health")
def health() -> dict[str, Any]:
    bundle = _ready()
    return {
        "status": "ok",
        "model": MODEL_ID,
        "taxonomy": bundle.taxonomy_preset,
        "classes": bundle.class_names,
        "device": str(bundle.device),
    }


@app.post("/classify")
def classify(request: ClassifyRequest) -> dict[str, Any]:
    bundle = _ready()
    if request.model is not None and request.model != MODEL_ID:
        raise HTTPException(status_code=400, detail=f"unknown model: {request.model}")

    frame = boom_photometry_to_frame(request.photometry, request.include_forced_photometry)
    if frame.empty:
        raise HTTPException(
            status_code=422,
            detail=(
                f"no usable photometry for {request.object_id}: "
                "need detections with jd, magpsf, sigmapsf and fid"
            ),
        )

    try:
        result = bundle.classify(frame, request.object_id)
    except Exception as error:  # noqa: BLE001 - surfaced to the caller as a 500
        log.exception("inference failed for %s", request.object_id)
        raise HTTPException(status_code=500, detail=f"inference failed: {error}") from error

    if result is None:
        # Rows survived the flattening but none survived the model's own
        # preprocessing (e.g. every point past the horizon, or an unusable band).
        raise HTTPException(
            status_code=422,
            detail=f"photometry for {request.object_id} produced no usable events",
        )

    result["model"] = MODEL_ID
    return result


def main() -> None:
    """Console-script entry point (`tempo-hyrax-serve`)."""
    import uvicorn

    logging.basicConfig(level=os.environ.get("TEMPO_LOG_LEVEL", "INFO").upper())
    uvicorn.run(
        app,
        host=os.environ.get("TEMPO_HOST", "0.0.0.0"),
        port=int(os.environ.get("TEMPO_PORT", "8500")),
    )


if __name__ == "__main__":
    main()
