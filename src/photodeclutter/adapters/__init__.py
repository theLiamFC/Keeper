"""Library adapter factory with auto-detection for Apple Photos, iPhoto, and folders."""

from __future__ import annotations

from pathlib import Path

from photodeclutter.adapters.apple_photos import ApplePhotosAdapter
from photodeclutter.adapters.base import LibraryAdapter
from photodeclutter.adapters.folder import FolderAdapter
from photodeclutter.adapters.iphoto import IPhotoAdapter


def open_library(path: str | Path, library_type: str = "auto") -> LibraryAdapter:
    """Return the appropriate read-only LibraryAdapter for the given path."""
    target = Path(path).expanduser().resolve()
    kind = library_type.lower().strip()

    if kind == "apple_photos":
        return ApplePhotosAdapter(target)
    if kind == "iphoto":
        return IPhotoAdapter(target)
    if kind == "folder":
        return FolderAdapter(target)
    if kind != "auto":
        raise ValueError(f"Unknown library_type '{library_type}'. Use auto|apple_photos|iphoto|folder.")

    # Auto-detect by package suffix & internal marker files
    suffix = target.suffix.lower()
    if suffix == ".photoslibrary":
        return ApplePhotosAdapter(target)
    if suffix == ".photolibrary" or (target / "AlbumData.xml").is_file():
        return IPhotoAdapter(target)
    if (target / "database" / "Photos.sqlite").is_file():
        return ApplePhotosAdapter(target)
    if target.is_dir():
        return FolderAdapter(target)

    raise FileNotFoundError(f"Library path not found or unsupported: {target}")


__all__ = [
    "ApplePhotosAdapter",
    "FolderAdapter",
    "IPhotoAdapter",
    "LibraryAdapter",
    "open_library",
]
