"""Read-only adapter for modern Apple Photos (.photoslibrary) via osxphotos."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import date
from pathlib import Path

from photodeclutter.adapters.base import LibraryAdapter
from photodeclutter.models import PhotoRecord


class ApplePhotosAdapter(LibraryAdapter):
    """Safely reads metadata and local preview paths from an Apple Photos library.

    Strictly read-only: never writes to the .photoslibrary database or deletes files directly.
    """

    library_type = "apple_photos"

    def iter_photos(
        self,
        limit: int | None = None,
        exclude_shared: bool = True,
        camera_filter: str | None = None,
        filename_prefix: str | None = None,
        min_size_mb: float = 0.0,
        album_filter: str | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
        sort_order: str = "newest",
        exclude_uuids: set[str] | None = None,
        extend_for_time_gap_seconds: float | None = None,
        max_extend: int = 50,
    ) -> Iterator[PhotoRecord]:
        try:
            import osxphotos
        except ImportError as exc:
            raise RuntimeError(
                f"Failed to import osxphotos ({exc}). "
                "Install with: pip install osxphotos"
            ) from exc

        if not self.library_path.exists():
            raise FileNotFoundError(f"Apple Photos library not found: {self.library_path}")

        photosdb = osxphotos.PhotosDB(str(self.library_path))
        photos = photosdb.photos(images=True, movies=False)
        order = sort_order.lower().strip()
        if order == "newest":
            photos = sorted(
                photos,
                key=lambda p: (p.date is None, -(p.date.timestamp() if p.date is not None else 0.0)),
            )
        elif order == "oldest":
            photos = sorted(
                photos,
                key=lambda p: (p.date is None, p.date.timestamp() if p.date is not None else 0.0),
            )
        cam_needle = camera_filter.lower().strip() if camera_filter else None
        prefix_needle = filename_prefix.lower().strip() if filename_prefix else None
        album_needle = album_filter.lower().strip() if album_filter else None
        min_bytes = int(min_size_mb * 1024 * 1024) if min_size_mb > 0 else 0
        start_d = date.fromisoformat(start_date.strip()) if start_date and start_date.strip() else None
        end_d = date.fromisoformat(end_date.strip()) if end_date and end_date.strip() else None

        count = 0
        last_dt = None
        for photo in photos:
            if exclude_uuids and str(photo.uuid) in exclude_uuids:
                continue
            if getattr(photo, "intrash", False) or getattr(photo, "hidden", False):
                continue
            if start_d is not None or end_d is not None:
                pdt = getattr(photo, "date", None)
                if pdt is None:
                    continue
                pd = pdt.date()
                if start_d is not None and pd < start_d:
                    continue
                if end_d is not None and pd > end_d:
                    continue
            # Skip Messages / "Shared with You" (syndicated) and read-only Shared Albums
            # (shared=True and shared_library=False -> PhotoKit returns canDelete=False).
            # Personal iCloud Library AND editable iCloud Shared Library photos are kept!
            is_readonly_shared_album = bool(getattr(photo, "shared", False)) and not bool(
                getattr(photo, "shared_library", False)
            )
            if exclude_shared and (is_readonly_shared_album or getattr(photo, "syndicated", False)):
                continue
            if album_needle:
                if album_needle in {"imports", "import"}:
                    if getattr(photo, "import_info", None) is None:
                        continue
                else:
                    album_names = [str(a).lower() for a in (getattr(photo, "albums", None) or [])]
                    if not any(album_needle in a for a in album_names):
                        continue

            fname = photo.original_filename or photo.filename or str(photo.uuid)
            if prefix_needle and not fname.lower().startswith(prefix_needle):
                continue

            exif_info = getattr(photo, "exif_info", None)
            if cam_needle:
                make = str(getattr(exif_info, "camera_make", "") or "")
                model = str(getattr(exif_info, "camera_model", "") or "")
                if cam_needle not in f"{make} {model}".lower():
                    continue

            orig_path = Path(photo.path) if photo.path else None
            # Prefer a local derivative/preview for fast DINO embedding
            thumb_path: Path | None = None
            derivatives = getattr(photo, "path_derivatives", None) or []
            for d in derivatives:
                candidate = Path(d)
                if candidate.exists():
                    thumb_path = candidate
                    break

            is_missing_local = orig_path is None or not orig_path.exists()
            file_size = None
            if not is_missing_local and orig_path is not None:
                try:
                    file_size = orig_path.stat().st_size
                except OSError:
                    file_size = None
            if file_size is None:
                file_size = getattr(photo, "original_filesize", None)

            if min_bytes and (file_size or 0) < min_bytes:
                continue

            iso = getattr(exif_info, "iso", None) if exif_info is not None else None

            dt = photo.date
            if dt is not None and dt.tzinfo is not None:
                dt = dt.replace(tzinfo=None)

            # Avoid splitting a burst/photoshoot across batch boundaries: once `limit`
            # is reached, keep extending (up to `max_extend`) only while consecutive
            # photos remain within `extend_for_time_gap_seconds`.
            if limit is not None and count >= limit:
                can_extend = (
                    extend_for_time_gap_seconds is not None
                    and (count - limit) < max_extend
                    and last_dt is not None
                    and dt is not None
                    and abs((dt - last_dt).total_seconds()) <= extend_for_time_gap_seconds
                )
                if not can_extend:
                    break

            in_user_albums = bool(getattr(photo, "albums", None))

            location_str: str | None = None
            place = getattr(photo, "place", None)
            if place is not None:
                names = getattr(place, "names", None)
                if names is not None:
                    city = (getattr(names, "city", None) or [None])[0]
                    state = (getattr(names, "state_province", None) or [None])[0]
                    country = (getattr(names, "country", None) or [None])[0]
                    parts = [p for p in (city, state or country) if p]
                    if parts:
                        location_str = ", ".join(parts)
                if not location_str and getattr(place, "name", None):
                    location_str = str(place.name)

            yield PhotoRecord(
                uuid=str(photo.uuid),
                library_type=self.library_type,
                filename=photo.original_filename or photo.filename or str(photo.uuid),
                timestamp=dt,
                path=orig_path,
                thumbnail_path=thumb_path,
                width=getattr(photo, "width", None),
                height=getattr(photo, "height", None),
                file_size=file_size,
                is_favorite=bool(getattr(photo, "favorite", False)),
                has_edits=bool(getattr(photo, "hasadjustments", False)),
                is_burst_keyframe=bool(getattr(photo, "burst_key", False)),
                in_user_albums=in_user_albums,
                is_raw=bool(getattr(photo, "israw", False)),
                is_original=True,
                is_missing_local=is_missing_local,
                burst_id=getattr(photo, "burst_uuid", None),
                iso=int(iso) if iso is not None else None,
                metadata={
                    "albums": list(getattr(photo, "albums", None) or []),
                    "iscloudasset": bool(getattr(photo, "iscloudasset", False)),
                    "live_photo": bool(getattr(photo, "live_photo", False)),
                    "is_screenshot": bool(getattr(photo, "screenshot", False)),
                    "location": location_str,
                },
            )

            count += 1
            last_dt = dt
