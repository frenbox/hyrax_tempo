from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# Time2Vec + event transformer (photometry_edl/models/time2vec.py + transformer.py)
# --------------------------------------------------------------------------- #


class Time2Vec(nn.Module):
    """Time2Vec positional encoding (Kazemi et al., 2019).

    Maps scalar time t to a d-dimensional embedding:
      v0 = w0 * t + b0
      vi = sin(wi * t + bi), i>=1
    """

    def __init__(self, d_model: int):
        super().__init__()
        if d_model < 2:
            raise ValueError("d_model must be >= 2")
        self.w0 = nn.Parameter(torch.randn(1))
        self.b0 = nn.Parameter(torch.zeros(1))
        self.w = nn.Parameter(torch.randn(d_model - 1))
        self.b = nn.Parameter(torch.zeros(d_model - 1))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """t: (B, L) returns (B, L, d_model)."""
        v0 = self.w0 * t + self.b0  # (B, L)
        vp = torch.sin(t.unsqueeze(-1) * self.w + self.b)  # (B, L, d_model-1)
        return torch.cat([v0.unsqueeze(-1), vp], dim=-1)


class EventTransformerEncoder(nn.Module):
    """Transformer encoder for variable-length event sequences."""

    def __init__(
        self,
        *,
        d_model: int,
        n_heads: int,
        n_layers: int,
        dropout: float,
        band_mode: Literal["onehot", "embed"] = "onehot",
        band_embed_dim: int = 8,
        time_encoding: Literal["dt_first", "dt_both"] = "dt_both",
        ff_mult: int = 4,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.band_mode = band_mode
        self.time_encoding = time_encoding

        self.cont_proj = nn.Linear(4, self.d_model)
        if band_mode == "onehot":
            self.band_proj = nn.Linear(3, self.d_model)
            self.band_emb = None
            self.token_dim = 7
        elif band_mode == "embed":
            # Learned band representation (g/r/i) added to token state.
            self.band_emb = nn.Embedding(3, self.d_model)
            self.band_proj = None
            self.token_dim = 5
        else:
            raise ValueError(f"Unknown band_mode={band_mode}")

        if time_encoding == "dt_first":
            self.time2vec = Time2Vec(self.d_model)
            self.time_mlp = None
        elif time_encoding == "dt_both":
            self.time2vec = None
            self.time_mlp = nn.Sequential(
                nn.Linear(2, self.d_model),
                nn.GELU(),
                nn.Linear(self.d_model, self.d_model),
            )
        else:
            raise ValueError(f"Unknown time_encoding={time_encoding}")

        self.cls_tok = nn.Parameter(torch.zeros(1, 1, self.d_model))

        enc_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=n_heads,
            dim_feedforward=self.d_model * ff_mult,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(self.d_model)

        nn.init.normal_(self.cls_tok, mean=0.0, std=0.02)

    def _band_term(self, x: torch.Tensor) -> torch.Tensor:
        if self.band_mode == "onehot":
            return self.band_proj(x[..., 4:7])
        band_id = x[..., 4].long().clamp(0, 2)
        return self.band_emb(band_id)

    def _time_term(self, x: torch.Tensor) -> torch.Tensor:
        if self.time_encoding == "dt_first":
            return self.time2vec(x[..., 0])
        return self.time_mlp(x[..., :2])

    def forward(self, x: torch.Tensor, pad_mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode a batch.

        Args:
            x: (B, L, 7|5) normalized event tensor
            pad_mask: (B, L) boolean, True = pad
        """
        if x.ndim != 3 or pad_mask.ndim != 2:
            raise ValueError(f"Invalid shapes x={tuple(x.shape)} pad_mask={tuple(pad_mask.shape)}")
        if x.shape[:2] != pad_mask.shape:
            raise ValueError("x and pad_mask leading dims must match")

        B, _, D = x.shape
        if D != self.token_dim:
            raise ValueError(f"Expected token_dim={self.token_dim}, got {D}")

        h = self.cont_proj(x[..., :4]) + self._band_term(x)
        h = h + self.dropout(self._time_term(x))

        tok = self.cls_tok.expand(B, 1, -1)
        h = torch.cat([tok, h], dim=1)
        pad_full = torch.cat([torch.zeros(B, 1, device=pad_mask.device, dtype=torch.bool), pad_mask], dim=1)

        z = self.encoder(h, src_key_padding_mask=pad_full)
        z = self.norm(z)
        return z, pad_full


class AttentionPool(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.q = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.q, mean=0.0, std=0.02)

    def forward(self, tokens: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        q = self.q.expand(tokens.size(0), 1, -1)
        scale = tokens.size(-1) ** 0.5
        attn = (q * tokens).sum(dim=-1) / scale
        attn = attn.masked_fill(pad_mask, float("-inf"))
        w = torch.softmax(attn, dim=-1).unsqueeze(-1)
        return (w * tokens).sum(dim=1)


class EvidentialClassifier(nn.Module):
    """Evidential (Dirichlet) classifier head -- the TEMPO model itself."""

    def __init__(
        self,
        encoder: EventTransformerEncoder,
        *,
        num_classes: int,
        dropout: float,
        pool: Literal["cls", "attn", "mean"] = "attn",
        use_global_features: bool = False,
        global_dim: int = 8,
        global_hidden_dim: int = 64,
    ):
        super().__init__()
        self.encoder = encoder
        self.pool = pool
        self.use_global_features = bool(use_global_features)
        self.attn_pool = AttentionPool(encoder.d_model) if pool == "attn" else None

        if self.use_global_features:
            self.global_mlp = nn.Sequential(
                nn.LayerNorm(global_dim),
                nn.Linear(global_dim, global_hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(global_hidden_dim, encoder.d_model),
            )
            head_in = encoder.d_model * 2
        else:
            self.global_mlp = None
            head_in = encoder.d_model

        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(head_in, num_classes),
        )

    def _pool_tokens(self, z: torch.Tensor, pad_full: torch.Tensor) -> torch.Tensor:
        if self.pool == "cls":
            return z[:, 0]
        tok = z[:, 1:]
        pm = pad_full[:, 1:]
        if self.pool == "mean":
            w = (~pm).float().unsqueeze(-1)
            return (tok * w).sum(dim=1) / torch.clamp(w.sum(dim=1), min=1.0)
        if self.pool == "attn":
            if self.attn_pool is None:
                raise RuntimeError("Attention pool module not initialized")
            return self.attn_pool(tok, pm)
        raise ValueError(f"Unknown pool={self.pool}")

    def forward(self, x: torch.Tensor, pad_mask: torch.Tensor, global_features: Optional[torch.Tensor] = None) -> torch.Tensor:
        z, pad_full = self.encoder(x, pad_mask)
        pooled = self._pool_tokens(z, pad_full)

        if self.use_global_features:
            if global_features is None:
                raise ValueError("global_features required when use_global_features=True")
            g = self.global_mlp(global_features.float())
            pooled = torch.cat([pooled, g], dim=-1)

        logits = self.head(pooled)
        evidence = F.softplus(logits)
        if torch.any(evidence < 0):
            raise RuntimeError("Evidence must be non-negative")
        return evidence

    @staticmethod
    def alpha_from_evidence(evidence: torch.Tensor) -> torch.Tensor:
        alpha = (evidence + 1.0).clamp_min(1.0 + 1e-6)
        if torch.any(alpha <= 1.0):
            raise RuntimeError("Alpha must be > 1")
        return alpha

    @staticmethod
    def mean_from_alpha(alpha: torch.Tensor) -> torch.Tensor:
        return alpha / alpha.sum(dim=-1, keepdim=True)


# --------------------------------------------------------------------------- #
# Event-tensor construction + feature normalization (photometry_edl/data.py)
# --------------------------------------------------------------------------- #

_BAND_OH = np.eye(3, dtype=np.float32)


def _ensure_valid_band(band: np.ndarray) -> None:
    if (band < 0).any() or (band > 2).any():
        raise ValueError("band_id must be in {0,1,2}")


def build_event_tensor(arr: np.ndarray, *, band_mode: str = "onehot") -> torch.Tensor:
    """Convert raw photometry array to event-token representation.

    Expected raw columns:
      0: dt_first, 1: dt_prev, 2: band_id, 3: log_flux, 4: log_flux_err

    Output channels for `band_mode`:
      - onehot: [log1p(dt_first), log1p(dt_prev), log_flux, log_flux_err, onehot(band,3)]
      - embed : [log1p(dt_first), log1p(dt_prev), log_flux, log_flux_err, band_id]
    """
    if arr.ndim != 2 or arr.shape[1] < 5:
        raise ValueError(f"Expected arr shape (N,>=5), got {arr.shape}")
    dt = np.log1p(arr[:, 0]).astype(np.float32)
    dt_prev = np.log1p(arr[:, 1]).astype(np.float32)
    logf = arr[:, 3].astype(np.float32)
    logfe = arr[:, 4].astype(np.float32)
    band = arr[:, 2].astype(np.int64)
    _ensure_valid_band(band)

    vec4 = np.stack([dt, dt_prev, logf, logfe], axis=1)
    if band_mode == "onehot":
        oh = _BAND_OH[band]
        out = np.concatenate([vec4, oh], axis=1)
    elif band_mode == "embed":
        out = np.concatenate([vec4, band.astype(np.float32)[:, None]], axis=1)
    else:
        raise ValueError(f"Unknown band_mode={band_mode}")
    return torch.from_numpy(out)


def global_feature_dim(feature_set: str) -> int:
    if feature_set == "basic":
        return 8
    if feature_set == "enhanced":
        return 16
    if feature_set == "physics":
        return 24
    raise ValueError(f"Unknown global feature set: {feature_set}")


def _safe_slope(x: torch.Tensor, y: torch.Tensor) -> float:
    n = int(x.numel())
    if n < 2:
        return 0.0
    xm = torch.mean(x)
    ym = torch.mean(y)
    denom = torch.sum((x - xm) ** 2)
    if float(denom.item()) <= 1e-12:
        return 0.0
    slope = torch.sum((x - xm) * (y - ym)) / denom
    return float(slope.item())


def _global_features_from_sequence(x: torch.Tensor, *, band_mode: str, feature_set: str = "basic") -> torch.Tensor:
    """Compute global features per light curve from unnormalized token sequence."""
    if x.size(0) == 0:
        # Defensive fallback for any upstream truncation edge case.
        return torch.zeros(global_feature_dim(feature_set), dtype=torch.float32)
    cont = x[:, :4].float()
    dt_first = torch.expm1(cont[:, 0]).clamp_min(0.0)
    dt_prev = torch.expm1(cont[:, 1]).clamp_min(0.0)
    logf = cont[:, 2]

    n_obs = float(x.size(0))
    duration = float(dt_first.max().item() if x.size(0) > 0 else 0.0)
    amp = float((logf.max() - logf.min()).item() if x.size(0) > 0 else 0.0)

    if band_mode == "onehot":
        onehot = x[:, 4:7].float()
        counts = onehot.sum(dim=0)
        band_id = onehot.argmax(dim=1)
    else:
        band_id = x[:, 4].long().clamp(0, 2)
        counts = torch.stack([(band_id == k).sum() for k in range(3)], dim=0).float()

    # Color proxies: average log-flux differences by band.
    means = []
    for k in range(3):
        m = band_id == k
        means.append(logf[m].mean() if m.any() else torch.tensor(0.0, dtype=logf.dtype, device=logf.device))
    color_gr = means[0] - means[1]
    color_ri = means[1] - means[2]

    basic = [
        duration,
        n_obs,
        counts[0].item(),
        counts[1].item(),
        counts[2].item(),
        amp,
        float(color_gr.item()),
        float(color_ri.item()),
    ]
    if feature_set == "basic":
        return torch.tensor(basic, dtype=torch.float32)

    if feature_set not in {"enhanced", "physics"}:
        raise ValueError(f"Unknown global feature set: {feature_set}")

    idx_peak = int(torch.argmax(logf).item())
    peak_t = float(dt_first[idx_peak].item())
    peak_frac_h = peak_t / max(1e-6, duration)
    peak_flux = float(logf[idx_peak].item())
    med_dt_prev = float(torch.median(dt_prev).item())
    std_flux = float(torch.std(logf, unbiased=False).item()) if x.size(0) > 1 else 0.0
    p90 = float(torch.quantile(logf, 0.90).item()) if x.size(0) > 1 else peak_flux
    p10 = float(torch.quantile(logf, 0.10).item()) if x.size(0) > 1 else peak_flux

    t = dt_first
    rise_mask = t <= t[idx_peak]
    fall_mask = t >= t[idx_peak]
    rise_slope = _safe_slope(t[rise_mask], logf[rise_mask])
    fall_slope = _safe_slope(t[fall_mask], logf[fall_mask])
    rise_fall_ratio = rise_slope / max(1e-6, abs(fall_slope))

    enhanced = basic + [
        peak_frac_h,
        peak_flux,
        med_dt_prev,
        std_flux,
        p90 - p10,
        rise_slope,
        fall_slope,
        rise_fall_ratio,
    ]
    if feature_set == "enhanced":
        return torch.tensor(enhanced, dtype=torch.float32)

    # Physically motivated extras for hierarchical experiments:
    # band-occupancy fractions and per-band rise/decline slope proxies.
    n_safe = max(1.0, n_obs)
    frac_g = float(counts[0].item() / n_safe)
    frac_r = float(counts[1].item() / n_safe)
    frac_i = float(counts[2].item() / n_safe)
    slope_g = _safe_slope(t[band_id == 0], logf[band_id == 0])
    slope_r = _safe_slope(t[band_id == 1], logf[band_id == 1])
    slope_i = _safe_slope(t[band_id == 2], logf[band_id == 2])
    color_gr_slope = slope_g - slope_r
    color_ri_slope = slope_r - slope_i

    physics = enhanced + [
        frac_g,
        frac_r,
        frac_i,
        slope_g,
        slope_r,
        slope_i,
        color_gr_slope,
        color_ri_slope,
    ]
    return torch.tensor(physics, dtype=torch.float32)


@dataclass(frozen=True)
class FeatureStats:
    mean: torch.Tensor
    std: torch.Tensor

    @staticmethod
    def load(path: Path) -> "FeatureStats":
        st = np.load(path)
        mean = torch.from_numpy(st["mean"]).float().view(-1)
        std = torch.from_numpy(st["std"]).float().view(-1)
        if mean.numel() != 4 or std.numel() != 4:
            raise ValueError("Stats file must store mean/std for 4 continuous channels")
        return FeatureStats(mean=mean, std=std)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, mean=self.mean.cpu().numpy(), std=self.std.cpu().numpy())


def build_tempo_model(cfg, taxonomy, device: torch.device) -> EvidentialClassifier:
    """Build a fresh (untrained) TEMPO EvidentialClassifier from a TempoConfig."""
    enc = EventTransformerEncoder(
        d_model=cfg.d_model,
        n_heads=cfg.n_heads,
        n_layers=cfg.n_layers,
        dropout=cfg.dropout,
        band_mode=cfg.band_mode,
        band_embed_dim=cfg.band_embed_dim,
        time_encoding=cfg.time_encoding,
    )
    model = EvidentialClassifier(
        enc,
        num_classes=taxonomy.num_classes,
        dropout=cfg.dropout,
        pool=cfg.pool,
        use_global_features=cfg.use_global_features,
        global_dim=global_feature_dim(cfg.global_feature_set),
        global_hidden_dim=cfg.global_hidden_dim,
    )
    return model.to(device)
