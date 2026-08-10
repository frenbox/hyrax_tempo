from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch


def set_seed(seed: int) -> None:
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_device(device: str | None = None) -> torch.device:
    if device is None or str(device).lower() in {"auto", ""}:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def ensure_dir(path: str | os.PathLike) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def to_jsonable(obj: Any) -> Any:
    """Convert common scientific Python objects to JSON-compatible objects."""
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if torch.is_tensor(obj):
        return obj.detach().cpu().tolist()
    if isinstance(obj, Mapping):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    return obj


def write_json(path: str | os.PathLike, payload: Any) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(to_jsonable(payload), indent=2, sort_keys=True))


def read_config_file(path: str | os.PathLike) -> dict:
    """Read YAML if PyYAML exists, otherwise JSON.

    Keeping YAML optional makes this launchable in minimal cluster environments.
    """
    path = Path(path)
    text = path.read_text()
    if path.suffix.lower() in {".yaml", ".yml"}:
        try:
            import yaml  # type: ignore
        except Exception as exc:  # pragma: no cover - environment dependent
            raise RuntimeError(
                f"{path} is YAML but PyYAML is not installed. Either install pyyaml or use JSON."
            ) from exc
        return yaml.safe_load(text) or {}
    return json.loads(text)


def dump_config_file(path: str | os.PathLike, payload: dict) -> None:
    path = Path(path)
    if path.suffix.lower() in {".yaml", ".yml"}:
        try:
            import yaml  # type: ignore
            path.write_text(yaml.safe_dump(to_jsonable(payload), sort_keys=False))
            return
        except Exception:
            pass
    write_json(path, payload)


class EMA:
    """Exponential moving average for model weights."""

    def __init__(self, model: torch.nn.Module, decay: float = 0.999):
        self.decay = float(decay)
        self.shadow = {
            k: v.detach().clone()
            for k, v in model.state_dict().items()
            if torch.is_floating_point(v)
        }
        self.backup: dict[str, torch.Tensor] | None = None

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        state = model.state_dict()
        for k, s in self.shadow.items():
            if k in state:
                s.mul_(self.decay).add_(state[k], alpha=1.0 - self.decay)

    @torch.no_grad()
    def apply(self, model: torch.nn.Module) -> None:
        self.backup = {}
        state = model.state_dict()
        for k, s in self.shadow.items():
            if k in state:
                self.backup[k] = state[k].detach().clone()
                state[k].copy_(s)

    @torch.no_grad()
    def restore(self, model: torch.nn.Module) -> None:
        if self.backup is None:
            return
        state = model.state_dict()
        for k, v in self.backup.items():
            if k in state:
                state[k].copy_(v)
        self.backup = None
