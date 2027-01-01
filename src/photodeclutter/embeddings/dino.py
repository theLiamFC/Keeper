"""Local DINOv2 / DINOv3 embedding backend via HuggingFace Transformers (MPS/CPU)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from photodeclutter.embeddings.base import Embedder, l2_normalize

DINO_MODEL_IDS: dict[str, str] = {
    "dinov2-small": "facebook/dinov2-small",
    "dinov2-base": "facebook/dinov2-base",
    "dinov3-small": "facebook/dinov3-vits16-pretrain-lvd1689m",
    "dinov3-base": "facebook/dinov3-vitb16-pretrain-lvd1689m",
}


class DinoEmbedder(Embedder):
    """Extracts L2-normalized CLS/pooled visual embeddings using DINOv2 or DINOv3."""

    def __init__(self, backend_name: str = "dinov2-small", device: str = "mps") -> None:
        if backend_name not in DINO_MODEL_IDS:
            raise ValueError(
                f"Unknown DINO backend '{backend_name}'. Choose one of: {', '.join(DINO_MODEL_IDS)}"
            )
        self.backend_name = backend_name
        self.model_id = DINO_MODEL_IDS[backend_name]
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
        from transformers import AutoImageProcessor, AutoModel

        self._processor = AutoImageProcessor.from_pretrained(self.model_id)
        dtype = torch.float16 if self.device == "mps" else torch.float32
        try:
            self._model = AutoModel.from_pretrained(self.model_id, dtype=dtype, use_kernels=False)
        except TypeError:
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
                    oriented = ImageOps.exif_transpose(img).convert("RGB")
                    images.append(oriented)

            inputs = self._processor(images=images, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

            with torch.inference_mode():
                result = self._model(**inputs)
                if getattr(result, "pooler_output", None) is not None:
                    feats = result.pooler_output
                else:
                    # CLS token embedding
                    feats = result.last_hidden_state[:, 0]
                vecs = feats.float().cpu().numpy()

            normed = l2_normalize(vecs)
            outputs.extend(normed[i] for i in range(normed.shape[0]))

        return outputs
