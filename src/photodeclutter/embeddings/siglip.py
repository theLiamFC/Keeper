"""Optional SigLIP / SigLIP 2 embedding backend (shared backbone with Aesthetic Predictor V2.5)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from photodeclutter.embeddings.base import Embedder, l2_normalize

SIGLIP_MODEL_IDS: dict[str, str] = {
    "siglip-so400m": "google/siglip-so400m-patch14-384",
    "siglip2-base": "google/siglip2-base-patch16-256",
}


class SiglipEmbedder(Embedder):
    """Extracts L2-normalized vision embeddings using SigLIP or SigLIP 2."""

    def __init__(self, backend_name: str = "siglip2-base", device: str = "mps") -> None:
        if backend_name not in SIGLIP_MODEL_IDS:
            raise ValueError(
                f"Unknown SigLIP backend '{backend_name}'. Choose one of: {', '.join(SIGLIP_MODEL_IDS)}"
            )
        self.backend_name = backend_name
        self.model_id = SIGLIP_MODEL_IDS[backend_name]
        self.device = device
        self._processor = None
        self._model = None

    def _lazy_load(self) -> None:
        if self._model is not None:
            return
        try:
            from pillow_heif import register_heif_opener

            register_heif_opener()
        except Exception:
            pass

        import torch
        from transformers import AutoModel, AutoProcessor

        self._processor = AutoProcessor.from_pretrained(self.model_id)
        dtype = torch.float16 if self.device == "mps" else torch.float32
        self._model = AutoModel.from_pretrained(self.model_id, dtype=dtype)
        self._model.to(self.device)
        self._model.eval()

    def embed_paths(self, paths: Sequence[Path], batch_size: int = 16) -> list[np.ndarray]:
        if not paths:
            return []
        import torch

        self._lazy_load()
        assert self._processor is not None and self._model is not None

        outputs: list[np.ndarray] = []
        for start in range(0, len(paths), batch_size):
            batch_paths = paths[start : start + batch_size]
            images: list[Image.Image] = []
            for p in batch_paths:
                with Image.open(p) as img:
                    images.append(ImageOps.exif_transpose(img).convert("RGB"))

            inputs = self._processor(images=images, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

            with torch.inference_mode():
                feats = self._model.get_image_features(**inputs)
                vecs = feats.float().cpu().numpy()

            normed = l2_normalize(vecs)
            outputs.extend(normed[i] for i in range(normed.shape[0]))

        return outputs
