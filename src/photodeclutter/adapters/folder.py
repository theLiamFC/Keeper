"""Plain folder adapter for local photos (great for testing and non-library shoots)."""

from __future__ import annotations

import hashlib
from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path

from PIL import ExifTags, Image

from photodeclutter.adapters.base import LibraryAdapter
from photodeclutter.models import PhotoRecord

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".heic",
    ".heif",
    ".webp",
    ".tif",
    ".tiff",
    ".bmp",
    ".dng",
    ".cr2",
    ".cr3",
    ".nef",
    ".arw",
}

RAW_EXTENSIONS = {".dng", ".cr2", ".cr3", ".nef", ".arw"}


def _register_heif_if_available() -> None:
    try:
        from pillow_heif import register_heif_opener

        register_heif_opener()
    except Exception:
        pass


def _extract_exif_info(path: Path) -> tuple[datetime | None, int | None, int | None, int | None]:
    """Return (timestamp, width, height, iso) from EXIF/image header when readable."""
    timestamp: datetime | None = None
    width: int | None = None
    height: int | None = None
    iso: int | None = None

    try:
        with Image.open(path) as img:
            width, height = img.size
            exif = img.getexif()
            if exif:
                tag_map = {ExifTags.TAGS.get(k, str(k)): v for k, v in exif.items()}
                raw_dt = tag_map.get("DateTimeOriginal") or tag_map.get("DateTime")
                if isinstance(raw_dt, str):
                    for fmt in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M:%S"):
                        try:
                            timestamp = datetime.strptime(raw_dt.strip(), fmt)
                            break
                        except ValueError:
                            continue
                # Sub-IFD Exif (0x8769) often holds DateTimeOriginal and ISOSpeedRatings
                try:
                    exif_ifd = exif.get_ifd(0x8769)
                    if exif_ifd:
                        sub_map = {ExifTags.TAGS.get(k, str(k)): v for k, v in exif_ifd.items()}
                        if timestamp is None:
                            sub_dt = sub_map.get("DateTimeOriginal") or sub_map.get("DateTimeDigitized")
                            if isinstance(sub_dt, str):
                                try:
                                    timestamp = datetime.strptime(sub_dt.strip(), "%Y:%m:%d %H:%M:%S")
                                except ValueError:
                                    pass
                        raw_iso = sub_map.get("ISOSpeedRatings") or sub_map.get("PhotographicSensitivity")
                        if raw_iso is not None:
                            iso = int(raw_iso[0] if isinstance(raw_iso, (tuple, list)) else raw_iso)
                except Exception:
                    pass
    except Exception:
        pass

    return timestamp, width, height, iso


class FolderAdapter(LibraryAdapter):
    """Read-only adapter scanning a directory tree for image files."""

    library_type = "folder"

    def __init__(self, library_path: Path) -> None:
        super().__init__(library_path)
        _register_heif_if_available()

    def iter_photos(self, limit: int | None = None) -> Iterator[PhotoRecord]:
        if not self.library_path.is_dir():
            raise FileNotFoundError(f"Folder not found: {self.library_path}")

        files = sorted(
            p
            for p in self.library_path.rglob("*")
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS and not p.name.startswith("._")
        )
        if limit is not None:
            files = files[:limit]

        for p in files:
            stat = p.stat()
            timestamp, width, height, iso = _extract_exif_info(p)
            if timestamp is None:
                timestamp = datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).replace(tzinfo=None)

            # Stable UUID derived from relative path + size + mtime_ns
            digest = hashlib.sha1(f"{p.relative_to(self.library_path)}:{stat.st_size}".encode()).hexdigest()
            uuid = f"folder-{digest[:24]}"

            yield PhotoRecord(
                uuid=uuid,
                library_type=self.library_type,
                filename=p.name,
                timestamp=timestamp,
                path=p,
                thumbnail_path=None,
                width=width,
                height=height,
                file_size=stat.st_size,
                is_raw=p.suffix.lower() in RAW_EXTENSIONS,
                iso=iso,
                metadata={"relative_path": str(p.relative_to(self.library_path))},
            )
