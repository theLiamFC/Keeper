"""Core data models shared across adapters, embeddings, grouping, and storage."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class PhotoRecord:
    """Normalized metadata for a single photo from any supported library."""

    uuid: str
    library_type: str  # "apple_photos" | "iphoto" | "folder"
    filename: str
    timestamp: datetime | None
    path: Path | None = None
    thumbnail_path: Path | None = None
    width: int | None = None
    height: int | None = None
    file_size: int | None = None
    is_favorite: bool = False
    has_edits: bool = False
    is_burst_keyframe: bool = False
    in_user_albums: bool = False
    is_raw: bool = False
    is_original: bool = True
    is_missing_local: bool = False
    burst_id: str | None = None
    iso: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def best_preview_path(self) -> Path | None:
        """Prefer a local thumbnail/preview for fast embedding; fall back to original."""
        if self.thumbnail_path and self.thumbnail_path.exists():
            return self.thumbnail_path
        if self.path and self.path.exists():
            return self.path
        return None

    @property
    def is_vertical(self) -> bool | None:
        if self.width and self.height:
            return self.height > self.width
        return None

    @property
    def megapixels(self) -> float | None:
        if self.width and self.height:
            return (self.width * self.height) / 1_000_000.0
        return None


@dataclass(slots=True)
class PhotoGroup:
    """A cluster of near-duplicate / burst photos from the same photoshoot moment."""

    group_id: str
    photo_uuids: list[str]
    start_time: datetime | None
    end_time: datetime | None
    avg_similarity: float
    min_similarity: float
    max_similarity: float
    photo_type: str = "unknown"  # "portrait" | "non_portrait" | "unknown"
    status: str = "pending"  # "pending" | "reviewed" | "staged" | "deleted" | "skipped"
    estimated_reclaimable_bytes: int = 0

    @property
    def size(self) -> int:
        return len(self.photo_uuids)
