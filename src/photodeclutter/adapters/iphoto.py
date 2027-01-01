"""Read-only adapter for legacy iPhoto libraries (AlbumData.xml)."""

from __future__ import annotations

import hashlib
import plistlib
from collections.abc import Iterator
from datetime import datetime, timedelta
from pathlib import Path

from photodeclutter.adapters.base import LibraryAdapter
from photodeclutter.models import PhotoRecord

# Apple Core Data / Cocoa epoch (2001-01-01 00:00:00 UTC)
COCOA_EPOCH = datetime(2001, 1, 1)


def _cocoa_to_datetime(value: object) -> datetime | None:
    if isinstance(value, (int, float)):
        try:
            return COCOA_EPOCH + timedelta(seconds=float(value))
        except OverflowError:
            return None
    if isinstance(value, datetime):
        return value.replace(tzinfo=None)
    return None


class IPhotoAdapter(LibraryAdapter):
    """Safely parses legacy iPhoto libraries via AlbumData.xml (zero extra dependencies)."""

    library_type = "iphoto"

    def _find_album_data_xml(self) -> Path:
        candidates = [
            self.library_path / "AlbumData.xml",
            self.library_path / "Contents" / "AlbumData.xml",
        ]
        for candidate in candidates:
            if candidate.is_file():
                return candidate
        raise FileNotFoundError(
            f"Could not find AlbumData.xml inside iPhoto library: {self.library_path}"
        )

    def iter_photos(self, limit: int | None = None) -> Iterator[PhotoRecord]:
        album_xml = self._find_album_data_xml()
        with album_xml.open("rb") as f:
            plist = plistlib.load(f)

        master_images = plist.get("Master Image List", {})
        # Collect image keys that appear in user-created regular albums
        album_member_keys: set[str] = set()
        for album in plist.get("List of Albums", []) or []:
            if album.get("Album Type") == "Regular":
                for key in album.get("KeyList", []) or []:
                    album_member_keys.add(str(key))

        count = 0
        for key, item in master_images.items():
            if not isinstance(item, dict):
                continue
            media_type = str(item.get("MediaType", "Image"))
            if media_type.lower() != "image":
                continue

            image_path_str = item.get("ImagePath")
            orig_path_str = item.get("OriginalPath")
            thumb_path_str = item.get("ThumbPath")

            # Use original if present for full quality metadata; ImagePath holds edited version
            edited_path = Path(image_path_str) if image_path_str else None
            orig_path = Path(orig_path_str) if orig_path_str else edited_path
            thumb_path = Path(thumb_path_str) if thumb_path_str else None

            active_path = orig_path if (orig_path and orig_path.exists()) else edited_path
            has_edits = bool(orig_path_str and image_path_str and orig_path_str != image_path_str)
            is_missing_local = active_path is None or not active_path.exists()

            file_size = None
            if active_path is not None and active_path.exists():
                try:
                    file_size = active_path.stat().st_size
                except OSError:
                    file_size = None

            guid = str(item.get("GUID") or "")
            if not guid:
                guid = f"iphoto-{hashlib.sha1(f'{key}:{image_path_str}'.encode()).hexdigest()[:24]}"

            rating = int(item.get("Rating") or 0)
            flagged = bool(item.get("Flagged", False))
            filename = str(
                item.get("Caption")
                or (active_path.name if active_path is not None else f"{key}.jpg")
            )

            meta_info = item.get("MetaModDate")
            timestamp = _cocoa_to_datetime(item.get("DateAsTimerInterval") or meta_info)

            yield PhotoRecord(
                uuid=guid,
                library_type=self.library_type,
                filename=filename,
                timestamp=timestamp,
                path=active_path,
                thumbnail_path=thumb_path,
                width=item.get("Width"),
                height=item.get("Height"),
                file_size=file_size,
                is_favorite=flagged or rating >= 4,
                has_edits=has_edits,
                in_user_albums=str(key) in album_member_keys,
                is_raw=bool(active_path and active_path.suffix.lower() in {".raw", ".dng", ".cr2", ".nef", ".arw"}),
                is_missing_local=is_missing_local,
                metadata={
                    "iphoto_key": str(key),
                    "rating": rating,
                    "flagged": flagged,
                    "roll_id": item.get("Roll"),
                    "edited_path": str(edited_path) if has_edits and edited_path else None,
                },
            )

            count += 1
            if limit is not None and count >= limit:
                break
