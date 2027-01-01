"""Factory for pluggable local image embedding backends."""

from __future__ import annotations

from photodeclutter.embeddings.base import Embedder, l2_normalize
from photodeclutter.embeddings.dino import DINO_MODEL_IDS, DinoEmbedder
from photodeclutter.embeddings.siglip import SIGLIP_MODEL_IDS, SiglipEmbedder

AVAILABLE_BACKENDS = tuple(list(DINO_MODEL_IDS) + list(SIGLIP_MODEL_IDS))


def create_embedder(backend: str, device: str = "mps") -> Embedder:
    if backend in DINO_MODEL_IDS:
        return DinoEmbedder(backend_name=backend, device=device)
    if backend in SIGLIP_MODEL_IDS:
        return SiglipEmbedder(backend_name=backend, device=device)
    raise ValueError(
        f"Unsupported backend '{backend}'. Available: {', '.join(AVAILABLE_BACKENDS)}"
    )


__all__ = [
    "AVAILABLE_BACKENDS",
    "DinoEmbedder",
    "Embedder",
    "SiglipEmbedder",
    "create_embedder",
    "l2_normalize",
]
