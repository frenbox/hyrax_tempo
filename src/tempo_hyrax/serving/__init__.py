"""Serving layer: run a trained TEMPO bundle behind an HTTP API.

`bundle` and `boom_photometry` need only torch/numpy/pandas. `app` additionally
needs FastAPI and uvicorn (`pip install 'tempo-hyrax[serve]'`) and so is NOT
imported here -- loading a bundle in a script should not require a web stack.
"""
from .boom_photometry import boom_photometry_to_frame
from .bundle import TempoBundle

__all__ = ["TempoBundle", "boom_photometry_to_frame"]
