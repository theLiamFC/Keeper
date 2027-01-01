"""Configuration and Apple Silicon (MPS) device detection."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


def detect_best_device() -> str:
    """Select the fastest available local PyTorch device (MPS on M1/Apple Silicon)."""
    try:
        import torch

        if torch.backends.mps.is_available():
            return "mps"
        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return "cpu"


@dataclass(slots=True)
class AppConfig:
    db_path: Path = Path("data/photodeclutter.db")
    embedding_backend: str = "dinov2-small"
    device: str = "auto"  # "auto" | "mps" | "cpu"
    batch_size: int = 16
    max_time_gap_seconds: float = 120.0  # 2 min burst window (photoshoot mode: up to 900s)
    bucket_by: str = "day"  # "day" | "hour" | "none" (pre-filter skips singleton buckets)
    similarity_threshold: float = 0.87
    max_group_size_before_split: int = 40

    def resolved_device(self) -> str:
        if self.device == "auto":
            return detect_best_device()
        return self.device
