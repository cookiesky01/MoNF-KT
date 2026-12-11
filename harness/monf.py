"""MoNF layer — public interface only (framework release).

This file is part of the *framework-only* release: the training/evaluation
harness, data pipeline and experiment runner are complete, but the core MoNF
implementation (the content forecast, the support gate, scale alignment and the
forecast-aware item embedding) is intentionally not distributed.

Every symbol below keeps the signature used by the harness so that the rest of
the repository can be read, imported and type-checked. Calling a builder or
instantiating the embedding raises ``NotImplementedError``.

The data-side helpers (:func:`load_qkc`, :func:`load_features`) are real: they
only read the offline ``.npz`` files.

Running the harness with ``--forecast none`` trains a plain ID backbone and does
not touch this module.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch
from torch import nn

# Default feature locations (built by the data pipeline in data/README.md).
_DATA_ROOT = Path(
    os.environ.get("MNF_DATA_ROOT")
    or (Path(__file__).resolve().parents[1] / "data" / "xes3g5m")
)
FEAT_DIR = _DATA_ROOT / "features"
FEATS = FEAT_DIR / "content.npz"            # warm-start protocol features
FEATS_COLD = FEAT_DIR / "content_warm.npz"  # cold-start protocol features
QKC = FEAT_DIR / "qkc.npz"                  # question -> leaf KC ids (padding -1)

_MSG = (
    "The MoNF layer implementation is not part of the framework-only release. "
    "See the paper and the complete release for the reference implementation."
)


def _missing(name: str):
    raise NotImplementedError(f"{name}: {_MSG}")


def load_qkc(path: Path = QKC) -> tuple[torch.Tensor, int]:
    """Read the question -> leaf KC map and return ``(q2kc[nq, max_kc], num_kc)``."""
    arr = np.load(path)
    q2kc = torch.from_numpy(arr["q2kc"].astype(np.int64))
    return q2kc, int(arr["q2kc"].max()) + 1


def load_features(path: Path = FEATS) -> dict:
    """Read offline content features: neighbours, weights, content, support."""
    arr = np.load(path)
    return {
        "nb_idx": torch.from_numpy(arr["nb_idx"].astype(np.int64)),
        "nb_w": torch.from_numpy(arr["nb_w"].astype(np.float32)),
        "z": torch.from_numpy(arr["z"].astype(np.float32)),
        "support": torch.from_numpy(arr["support"].astype(np.int64)),
    }


def rebuild_pool(feats: dict, exclude: set[int] | None, k: int = 10, tau: float = 0.07) -> dict:
    _missing("rebuild_pool")


class ContentItemEmbedding(nn.Module):
    """Drop-in replacement of a KT backbone's item embedding (not implemented)."""

    def __init__(self, num_q: int, dim: int, nb_idx: torch.Tensor, nb_w: torch.Tensor,
                 z: torch.Tensor, support: torch.Tensor, q2kc: torch.Tensor | None = None,
                 num_kc: int = 865, s0: float = 50.0, T: float = 0.5,
                 mode: str = "knn", item_drop: float = 0.0, aux_w: float = 0.0,
                 metric: bool = False, metric_rank: int = 64, tau_m: float = 0.07,
                 kc_pos: torch.Tensor | None = None, head_site: bool = False,
                 input_site: bool = True, no_scale: bool = False):
        super().__init__()
        _missing("ContentItemEmbedding")


def kc_positive_mask(q2kc: torch.Tensor, nb_idx: torch.Tensor) -> torch.Tensor:
    _missing("kc_positive_mask")


def build_akt_content(num_q: int, emb_size: int, dropout: float, cold_set: set[int] | None,
                      mode: str = "knn", feats_path: Path = FEATS, item_drop: float = 0.0,
                      use_kc: bool = True, aux_w: float = 0.0, metric: bool = False,
                      metric_rank: int = 64, metric_w: float = 0.1,
                      s0: float = 50.0, gate_t: float = 0.5,
                      qkc_path: Path | None = None, exclude_pool: set[int] | None = None,
                      no_scale: bool = False):
    _missing("build_akt_content")


def build_dkt_content(num_q: int, emb_size: int, dropout: float, cold_set: set[int] | None,
                      mode: str = "knn", feats_path: Path = FEATS_COLD, item_drop: float = 0.0,
                      use_kc: bool = True, aux_w: float = 0.0, metric: bool = False,
                      metric_rank: int = 64, metric_w: float = 0.1, head_site: bool = False,
                      input_site: bool = True, s0: float = 50.0, gate_t: float = 0.5,
                      exclude_pool: set[int] | None = None, no_scale: bool = False):
    _missing("build_dkt_content")


def build_saint_content(num_q: int, num_c: int, emb_size: int, dropout: float,
                        cold_set: set[int] | None, mode: str = "knn",
                        feats_path: Path = FEATS_COLD, item_drop: float = 0.0,
                        use_kc: bool = True, aux_w: float = 0.0, metric: bool = False,
                        metric_rank: int = 64, metric_w: float = 0.1,
                        s0: float = 50.0, gate_t: float = 0.5,
                        exclude_pool: set[int] | None = None, no_scale: bool = False):
    _missing("build_saint_content")
