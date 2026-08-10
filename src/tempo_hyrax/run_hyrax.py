#!/usr/bin/env python3
"""Launch a Hyrax verb (train/infer) for the TEMPO evidential model.

    tempo-hyrax --config config_local.toml --verb train          # pip-installed
    python -m tempo_hyrax.run_hyrax --config config_local.toml --verb train

Importing tempo_hyrax.model / .dataset registers the classes (via @hyrax_model
and HyraxDataset.__init_subclass__) so Hyrax can resolve them by import-path name.
This is a src-layout package (code under src/tempo_hyrax/), so running from a
source checkout without installing does NOT work via cwd alone -- either
`pip install -e .` from the repo root (recommended; also gives you the
`tempo-hyrax` console script) or set `PYTHONPATH=src` first.
"""
from __future__ import annotations

import argparse
from pathlib import Path

# Register our classes with Hyrax's registries.
import tempo_hyrax.dataset  # noqa: F401,E402
import tempo_hyrax.model  # noqa: F401,E402
import hyrax  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--verb", default="train", choices=["train", "infer"])
    args = ap.parse_args()

    h = hyrax.Hyrax(config_file=str(args.config))
    verb = getattr(h, args.verb)
    result = verb()
    print("RESULT:", result)


if __name__ == "__main__":
    main()
