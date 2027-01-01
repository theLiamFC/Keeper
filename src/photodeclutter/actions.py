"""Safe staging album sync and deletion adapter using Apple's official PhotoKit API.

Never deletes files directly inside .photoslibrary/originals/ or mutates Photos.sqlite.
Deletions go through PHAssetChangeRequest.deleteAssets_ -> Recently Deleted (30-day undo).
"""

from __future__ import annotations

import shutil
import threading
from dataclasses import dataclass, field
from pathlib import Path

from photodeclutter.models import PhotoRecord

DEFAULT_STAGING_ALBUM = "PhotoDeclutter - To Delete"


@dataclass(slots=True)
class ActionResult:
    ok: bool
    count: int
    skipped: int
    message: str
    deleted_uuids: list[str] = field(default_factory=list)


def _plural(n: int, word: str, plural: str | None = None) -> str:
    return f"{n} {word if n == 1 else (plural or word + 's')}"


def _local_ids(photos: list[PhotoRecord]) -> list[str]:
    return [p.uuid if "/L0/" in p.uuid else f"{p.uuid}/L0/001" for p in photos]


def _ensure_photokit_auth(timeout_seconds: float = 60.0) -> tuple[bool, str]:
    """Request Read/Write PhotoKit authorization (PHAccessLevelReadWrite = 2)."""
    try:
        import Photos
    except ImportError:
        return False, "pyobjc-framework-Photos is not installed."

    ph_lib = Photos.PHPhotoLibrary
    # 0=notDetermined, 1=restricted, 2=denied, 3=authorized, 4=limited
    status = int(ph_lib.authorizationStatusForAccessLevel_(2))
    if status == 3:
        return True, ""
    if status in (1, 2):
        return (
            False,
            "Photos access denied. Enable it in System Settings -> Privacy & Security -> Photos.",
        )

    event = threading.Event()
    result_holder = {"status": status}

    def _cb(new_status: int) -> None:
        result_holder["status"] = int(new_status)
        event.set()

    ph_lib.requestAuthorizationForAccessLevel_handler_(2, _cb)
    if not event.wait(timeout=timeout_seconds):
        return False, "Timed out waiting for macOS Photos permission dialog."

    if result_holder["status"] in (3, 4):
        return True, ""
    return (
        False,
        "Photos permission was not granted. Enable it in System Settings -> Privacy & Security -> Photos.",
    )


def sync_staging_album(
    photos: list[PhotoRecord],
    album_name: str = DEFAULT_STAGING_ALBUM,
) -> ActionResult:
    """Create/update a Photos.app staging album using official Apple PhotoKit."""
    apple_photos = [p for p in photos if p.library_type == "apple_photos"]
    if not apple_photos:
        return ActionResult(
            ok=True,
            count=0,
            skipped=len(photos),
            message="No Apple Photos items to sync to Photos.app staging album.",
        )

    ok_auth, auth_err = _ensure_photokit_auth()
    if not ok_auth:
        return ActionResult(ok=False, count=0, skipped=len(apple_photos), message=auth_err)

    try:
        import Photos

        ids = _local_ids(apple_photos)
        assets = Photos.PHAsset.fetchAssetsWithLocalIdentifiers_options_(ids, None)
        found_count = int(assets.count())
        if found_count == 0:
            return ActionResult(
                ok=False,
                count=0,
                skipped=len(apple_photos),
                message="No matching assets found in Photos library.",
            )

        # Find existing album by title
        from Foundation import NSPredicate

        opts = Photos.PHFetchOptions.alloc().init()
        opts.setPredicate_(NSPredicate.predicateWithFormat_("title == %@", album_name))
        existing = Photos.PHAssetCollection.fetchAssetCollectionsWithType_subtype_options_(
            Photos.PHAssetCollectionTypeAlbum,
            Photos.PHAssetCollectionSubtypeAlbumRegular,
            opts,
        )
        album = existing.firstObject() if int(existing.count()) > 0 else None

        done = threading.Event()
        outcome: dict[str, object] = {"ok": False, "err": None}

        def _changes() -> None:
            if album is not None:
                req = Photos.PHAssetCollectionChangeRequest.changeRequestForAssetCollection_(album)
            else:
                req = Photos.PHAssetCollectionChangeRequest.creationRequestForAssetCollectionWithTitle_(
                    album_name
                )
            req.addAssets_(assets)

        def _completion(success: bool, error: object) -> None:
            outcome["ok"] = bool(success)
            outcome["err"] = str(error) if error is not None else None
            done.set()

        Photos.PHPhotoLibrary.sharedPhotoLibrary().performChanges_completionHandler_(
            _changes, _completion
        )
        if not done.wait(timeout=60.0):
            return ActionResult(
                ok=False,
                count=0,
                skipped=len(apple_photos),
                message="Timed out waiting for PhotoKit album sync.",
            )
        if not outcome["ok"]:
            return ActionResult(
                ok=False,
                count=0,
                skipped=len(apple_photos),
                message=f"PhotoKit album sync failed: {outcome['err']}",
            )
        return ActionResult(
            ok=True,
            count=found_count,
            skipped=len(photos) - found_count,
            message=f"Added {_plural(found_count, 'photo')} to Photos.app album '{album_name}'.",
        )
    except Exception as exc:
        return ActionResult(
            ok=False,
            count=0,
            skipped=len(apple_photos),
            message=f"Could not sync Photos.app album '{album_name}': {exc}",
        )


def delete_verified_photos(
    photos: list[PhotoRecord],
    dry_run: bool = False,
) -> ActionResult:
    """Safely delete verified rejects:

    - Apple Photos items -> moved to Photos.app 'Recently Deleted' via official PhotoKit
      (PHAssetChangeRequest.deleteAssets_). Pops a single native macOS confirmation dialog.
    - Plain folder items -> moved to macOS ~/.Trash (never permanently unlinked).
    - Legacy iPhoto items -> skipped with instructions (export/migrate before deleting).
    """
    if not photos:
        return ActionResult(ok=True, count=0, skipped=0, message="No photos to delete.")

    if dry_run:
        return ActionResult(
            ok=True,
            count=len(photos),
            skipped=0,
            message=f"Dry run: would move {_plural(len(photos), 'photo')} to Recently Deleted / Trash.",
        )

    apple_photos = [p for p in photos if p.library_type == "apple_photos"]
    folder_photos = [p for p in photos if p.library_type == "folder"]
    iphoto_photos = [p for p in photos if p.library_type == "iphoto"]

    deleted_count = 0
    deleted_uuids: list[str] = []
    errors: list[str] = []

    if apple_photos:
        ok_auth, auth_err = _ensure_photokit_auth()
        if not ok_auth:
            errors.append(auth_err)
        else:
            try:
                import Photos

                ids = _local_ids(apple_photos)
                id_to_uuid = {lid: p.uuid for lid, p in zip(ids, apple_photos)}
                assets = Photos.PHAsset.fetchAssetsWithLocalIdentifiers_options_(ids, None)
                total_found = int(assets.count())
                if total_found == 0:
                    errors.append("No matching assets found in Photos library.")
                else:
                    # Filter to deletable assets only (Shared Album / read-only items cause
                    # PHPhotosErrorDomain Code=3300 and abort the entire batch).
                    deletable = []
                    deletable_uuids: list[str] = []
                    read_only_count = 0
                    for i in range(total_found):
                        asset = assets.objectAtIndex_(i)
                        if asset.canPerformEditOperation_(Photos.PHAssetEditOperationDelete):
                            deletable.append(asset)
                            lid = str(asset.localIdentifier())
                            orig_uuid = id_to_uuid.get(lid) or lid.split("/L0/")[0]
                            deletable_uuids.append(orig_uuid)
                        else:
                            read_only_count += 1

                    if read_only_count:
                        errors.append(
                            f"Skipped {_plural(read_only_count, 'read-only/Shared Album photo')} that PhotoKit cannot delete"
                        )

                    if not deletable:
                        errors.append("None of the staged photos are deletable via PhotoKit.")
                    else:
                        # Send ALL deletable assets in ONE PhotoKit call so macOS shows only
                        # a single confirmation dialog regardless of batch size.
                        def _run_batch(batch: list[object]) -> tuple[bool, str | None, bool]:
                            done = threading.Event()
                            outcome: dict[str, object] = {"ok": False, "err": None}

                            def _changes() -> None:
                                Photos.PHAssetChangeRequest.deleteAssets_(batch)

                            def _completion(success: bool, error: object) -> None:
                                outcome["ok"] = bool(success)
                                outcome["err"] = str(error) if error is not None else None
                                done.set()

                            Photos.PHPhotoLibrary.sharedPhotoLibrary().performChanges_completionHandler_(
                                _changes, _completion
                            )
                            if not done.wait(timeout=90.0):
                                return False, "timed_out", True
                            return bool(outcome["ok"]), outcome["err"], False

                        ok_all, err_all, timed_out = _run_batch(deletable)
                        if timed_out:
                            errors.append(
                                "Timed out waiting for the macOS 'Allow Delete?' dialog — check behind your browser."
                            )
                        elif ok_all:
                            deleted_count += len(deletable)
                            deleted_uuids.extend(deletable_uuids)
                        elif err_all and "3300" in err_all and len(deletable) > 50:
                            # Only fall back to chunking if a very large single call hits a limit.
                            chunk_size = 50
                            for start in range(0, len(deletable), chunk_size):
                                chunk = deletable[start : start + chunk_size]
                                chunk_uuids = deletable_uuids[start : start + chunk_size]
                                ok_c, err_c, to_c = _run_batch(chunk)
                                if to_c:
                                    errors.append(
                                        "Timed out waiting for the macOS 'Allow Delete?' dialog — check behind your browser."
                                    )
                                    break
                                if ok_c:
                                    deleted_count += len(chunk)
                                    deleted_uuids.extend(chunk_uuids)
                                else:
                                    errors.append(
                                        f"PhotoKit delete failed on batch {start + 1}-{start + len(chunk)}: {err_c}"
                                    )
                                    break
                        else:
                            errors.append(
                                f"PhotoKit delete failed or cancelled: {err_all}"
                            )
            except Exception as exc:
                errors.append(f"Apple Photos delete failed: {exc}")

    if folder_photos:
        trash_dir = Path.home() / ".Trash"
        trash_dir.mkdir(exist_ok=True)
        for p in folder_photos:
            if p.path is None or not p.path.exists():
                continue
            dest = trash_dir / p.path.name
            if dest.exists():
                dest = trash_dir / f"{p.path.stem}_{p.uuid[:6]}{p.path.suffix}"
            try:
                shutil.move(str(p.path), str(dest))
                deleted_count += 1
                deleted_uuids.append(p.uuid)
            except Exception as exc:
                errors.append(f"Trash move failed for {p.filename}: {exc}")

    if iphoto_photos:
        errors.append(
            f"Skipped {_plural(len(iphoto_photos), 'legacy iPhoto item')}: migrate to Photos.app or delete inside iPhoto."
        )

    skipped = len(photos) - deleted_count
    ok = deleted_count > 0 or not errors
    msg = (
        f"Moved {_plural(deleted_count, 'photo')} to Recently Deleted / Trash."
        + (f" ({'; '.join(errors)})" if errors else "")
    )
    return ActionResult(
        ok=ok,
        count=deleted_count,
        skipped=skipped,
        message=msg,
        deleted_uuids=deleted_uuids,
    )


def set_photo_favorite(photo: PhotoRecord, favorite: bool) -> ActionResult:
    """Toggle Apple Photos Favorite (heart) via official PhotoKit."""
    if photo.library_type != "apple_photos":
        return ActionResult(
            ok=True,
            count=1,
            skipped=0,
            message=f"{'Favorited' if favorite else 'Unfavorited'} {photo.filename} locally.",
        )

    ok_auth, auth_err = _ensure_photokit_auth()
    if not ok_auth:
        return ActionResult(ok=False, count=0, skipped=1, message=auth_err)

    try:
        import Photos

        lids = _local_ids([photo])
        assets = Photos.PHAsset.fetchAssetsWithLocalIdentifiers_options_(lids, None)
        if int(assets.count()) == 0:
            return ActionResult(
                ok=False,
                count=0,
                skipped=1,
                message="Photo not found in Photos library.",
            )
        asset = assets.objectAtIndex_(0)
        done = threading.Event()
        outcome: dict[str, object] = {"ok": False, "err": None}

        def _changes() -> None:
            req = Photos.PHAssetChangeRequest.changeRequestForAsset_(asset)
            req.setFavorite_(bool(favorite))

        def _completion(success: bool, error: object) -> None:
            outcome["ok"] = bool(success)
            outcome["err"] = str(error) if error is not None else None
            done.set()

        Photos.PHPhotoLibrary.sharedPhotoLibrary().performChanges_completionHandler_(
            _changes, _completion
        )
        if not done.wait(timeout=30.0):
            return ActionResult(ok=False, count=0, skipped=1, message="Timed out updating favorite.")
        if not outcome["ok"]:
            return ActionResult(
                ok=False,
                count=0,
                skipped=1,
                message=f"Could not update favorite: {outcome['err']}",
            )
        return ActionResult(
            ok=True,
            count=1,
            skipped=0,
            message=f"{'Favorited' if favorite else 'Unfavorited'} {photo.filename} in Apple Photos.",
        )
    except Exception as exc:
        return ActionResult(ok=False, count=0, skipped=1, message=f"Favorite update failed: {exc}")
