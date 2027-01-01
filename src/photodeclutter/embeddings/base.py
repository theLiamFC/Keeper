"""Abstract interface for local visual similarity embedding backends."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from pathlib import Path

import numpy as np


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """L2-normalize a 2D array of embeddings (N, D) safely."""
    arr = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return arr / norms


class Embedder(ABC):
    """Pluggable local image embedding model."""

    backend_name: str

    @abstractmethod
    def embed_paths(self, paths: Sequence[Path], batch_size: int = 16) -> list[np.ndarray]:
        """Compute L2-normalized float32 embeddings for the given image paths."""
        raise NotImplementedError
