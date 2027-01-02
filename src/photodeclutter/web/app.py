"""FastAPI local web server for PhotoDeclutter Phase 3."""

from __future__ import annotations

import io
import json
import os
import signal
import subprocess
import threading
import urllib.request
from pathlib import Path
from typing import Any
from datetime import date

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse, Response
from PIL import Image, ImageOps
from pydantic import BaseModel

from photodeclutter import __version__
from photodeclutter.actions import (
    DEFAULT_STAGING_ALBUM,
    delete_verified_photos,
    set_photo_favorite,
    sync_staging_album,
)
from photodeclutter.adapters import open_library
from photodeclutter.config import AppConfig
from photodeclutter.embeddings import create_embedder
from photodeclutter.grouping import filter_candidate_photos_for_embedding, group_similar_photos
from photodeclutter.lifetime import load_lifetime_stats, record_lifetime_deletion
from photodeclutter.scoring.features import extract_photo_features
from photodeclutter.scoring.preferences import (
    HUMAN_LABELS,
    load_blended_weights,
    load_preferences,
    reset_preferences,
    train_preferences_from_db,
)
from photodeclutter.scoring.ranker import PORTRAIT_DEFAULT_WEIGHTS, UNIVERSAL_DEFAULT_WEIGHTS, rank_group
from photodeclutter.storage import DeclutterStore

STATIC_DIR = Path(__file__).parent / "static"


class DecideRequest(BaseModel):
    winner_uuids: list[str]
    reject_uuids: list[str]
    reason_tag: str | None = None
    sync_album: bool = False


class SwapRequest(BaseModel):
    reason_tag: str | None = None


class RejectKeeperRequest(BaseModel):
    photo_uuid: str


class CommitDeleteRequest(BaseModel):
    dry_run: bool = False


class ScanRequest(BaseModel):
    library_path: str = str(Path.home() / "Pictures" / "Photos Library.photoslibrary")
    scan_mode: str = "groups"  # "groups" | "junk"
    album: str | None = None
    start_date: str | None = None
    end_date: str | None = None
    prefix: str | None = None
    camera: str | None = None
    min_size_mb: float = 0.0
    bucket_by: str = "day"
    time_window: float = 120.0
    threshold: float = 0.87
    limit: int | None = 500
    sort_order: str = "newest"
    include_shared: bool = False
    include_reviewed: bool = False
    match_orientation: bool = True
    use_subject_masking: bool = False
    backend: str = "dinov2-small"


def _register_heif() -> None:
    try:
        from pillow_heif import register_heif_opener

        register_heif_opener()
    except Exception:
        pass


def create_app(
    db_path: Path | str = "data/photodeclutter.db",
    lifetime_path: Path | str | None = None,
) -> FastAPI:
    _register_heif()
    resolved_db = Path(db_path).expanduser()
    resolved_lifetime = (
        Path(lifetime_path).expanduser()
        if lifetime_path is not None
        else resolved_db.parent / "lifetime_stats.json"
    )
    resolved_prefs = resolved_db.parent / "learned_preferences.json"
    resolved_settings = resolved_db.parent / "settings.json"
    app = FastAPI(title="Keeper", version=__version__)
    scan_lock = threading.Lock()
    scan_state: dict[str, Any] = {
        "running": False,
        "phase": "idle",
        "message": "Ready to scan.",
        "error": None,
        "summary": None,
    }

    def _plural(n: int, word: str, plural: str | None = None) -> str:
        return f"{n} {word if n == 1 else (plural or word + 's')}"

    def _store() -> DeclutterStore:
        return DeclutterStore(resolved_db)

    def _merged_stats(store: DeclutterStore) -> dict[str, Any]:
        stats = store.get_ui_stats()
        lt = load_lifetime_stats(resolved_lifetime)
        stats["lifetime_deleted_photos"] = lt["total_deleted_photos"]
        stats["lifetime_deleted_bytes"] = lt["total_deleted_bytes"]
        return stats

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        html_path = STATIC_DIR / "index.html"
        return HTMLResponse(html_path.read_text(encoding="utf-8"))

    @app.get("/api/stats")
    def api_stats() -> dict[str, Any]:
        with _store() as store:
            return _merged_stats(store)

    @app.get("/api/config")
    def api_config() -> dict[str, Any]:
        return {
            "version": __version__,
            "default_library_path": str(Path.home() / "Pictures" / "Photos Library.photoslibrary"),
            "data_dir": str(resolved_db.parent),
        }

    @app.get("/api/settings")
    def api_get_settings() -> dict[str, Any]:
        defaults: dict[str, Any] = {
            "auto_multi": True,
            "auto_multi_strictness": "balanced",
            "dino_strictness": "balanced",
            "time_window": "120",
            "protect_fav_edited": True,
            "use_subject_masking": False,
            "theme": "system",
            "preview_size": 340,
        }
        if resolved_settings.is_file():
            try:
                stored = json.loads(resolved_settings.read_text(encoding="utf-8"))
                if isinstance(stored, dict):
                    defaults.update(stored)
            except Exception:
                pass
        return defaults

    @app.post("/api/settings")
    def api_save_settings(body: dict[str, Any]) -> dict[str, Any]:
        resolved_settings.parent.mkdir(parents=True, exist_ok=True)
        tmp = resolved_settings.with_suffix(".tmp")
        tmp.write_text(json.dumps(body, indent=2), encoding="utf-8")
        tmp.replace(resolved_settings)
        return {"ok": True}

    def _is_scannable_apple_photo(p: Any, include_shared: bool = False) -> bool:
        if getattr(p, "intrash", False) or getattr(p, "hidden", False):
            return False
        if not include_shared:
            is_ro = bool(getattr(p, "shared", False)) and not bool(getattr(p, "shared_library", False))
            if is_ro or getattr(p, "syndicated", False):
                return False
        return True

    def _in_date_range(pdt: Any, start_date: str, end_date: str) -> bool:
        s = date.fromisoformat(start_date.strip()) if start_date and start_date.strip() else None
        e = date.fromisoformat(end_date.strip()) if end_date and end_date.strip() else None
        if s is None and e is None:
            return True
        if pdt is None:
            return False
        pd = pdt.date() if hasattr(pdt, "date") else pdt
        if s is not None and pd < s:
            return False
        if e is not None and pd > e:
            return False
        return True

    # Lightweight in-memory metadata snapshot for /api/albums and /api/scan/progress.
    # Stores only compact tuples (uuid, date, flags, album names) — never full PhotosDB
    # objects or pixels — and skips caching libraries larger than MAX_CACHED_PHOTOS.
    MAX_CACHED_PHOTOS = 100_000
    _meta_lock = threading.Lock()
    _meta_cache: dict[str, tuple[tuple[int, int], list[tuple[str, date | None, bool, bool, bool, tuple[str, ...]]]]] = {}

    def _photos_db_sig(target: Path) -> tuple[int, int]:
        db_file = target / "database" / "Photos.sqlite"
        wal_file = target / "database" / "Photos.sqlite-wal"
        db_m = db_file.stat().st_mtime_ns if db_file.exists() else 0
        wal_m = wal_file.stat().st_mtime_ns if wal_file.exists() else 0
        return (db_m, wal_m)

    def _load_apple_meta_snapshot(
        target: Path,
        force_refresh: bool = False,
    ) -> list[tuple[str, date | None, bool, bool, bool, tuple[str, ...]]]:
        key = str(target.resolve())
        sig = _photos_db_sig(target)
        with _meta_lock:
            if not force_refresh and key in _meta_cache:
                cached_sig, cached_entries = _meta_cache[key]
                if cached_sig == sig:
                    return cached_entries
            import osxphotos

            db = osxphotos.PhotosDB(str(target))
            entries: list[tuple[str, date | None, bool, bool, bool, tuple[str, ...]]] = []
            for p in db.photos(images=True, movies=False):
                if getattr(p, "intrash", False) or getattr(p, "hidden", False):
                    continue
                is_ro = bool(getattr(p, "shared", False)) and not bool(getattr(p, "shared_library", False))
                is_syn = bool(getattr(p, "syndicated", False))
                has_imp = getattr(p, "import_info", None) is not None
                pdt = getattr(p, "date", None)
                pdate = pdt.date() if pdt is not None else None
                albums = tuple(str(a) for a in (getattr(p, "albums", None) or []) if a)
                entries.append((str(p.uuid), pdate, is_ro, is_syn, has_imp, albums))
            if len(entries) <= MAX_CACHED_PHOTOS:
                _meta_cache[key] = (sig, entries)
            else:
                _meta_cache.pop(key, None)
            return entries

    @app.get("/api/scan/progress")
    def api_scan_progress(
        library_path: str = Query(default=""),
        album: str = Query(default=""),
        include_shared: bool = Query(default=False),
        start_date: str = Query(default=""),
        end_date: str = Query(default=""),
        force_refresh: bool = Query(default=False),
    ) -> dict[str, Any]:
        target = (
            Path(library_path).expanduser()
            if library_path
            else (Path.home() / "Pictures" / "Photos Library.photoslibrary")
        )
        if not target.exists():
            return {"ok": False, "total": 0, "scanned": 0, "percent": 0.0}
        try:
            with _store() as store:
                done = store.get_reviewed_uuids(include_skipped=True)
            adapter = open_library(target, library_type="auto")
            if adapter.library_type == "apple_photos":
                entries = _load_apple_meta_snapshot(target, force_refresh=force_refresh)
                album_lc = album.lower().strip() if album else ""
                is_imports = album_lc in {"imports", "import"}
                eligible = []
                for uuid, pdate, is_ro, is_syn, has_imp, albums in entries:
                    if not include_shared and (is_ro or is_syn):
                        continue
                    if not _in_date_range(pdate, start_date, end_date):
                        continue
                    if album_lc:
                        if is_imports:
                            if not has_imp:
                                continue
                        elif not any(a.lower() == album_lc for a in albums):
                            continue
                    eligible.append(uuid)
            else:
                eligible = [p.uuid for p in adapter.iter_photos()]

            total = len(eligible)
            scanned = sum(1 for u in eligible if u in done)
            pct = round((scanned / total) * 100.0, 1) if total > 0 else 0.0
            return {"ok": True, "total": total, "scanned": scanned, "percent": pct}
        except Exception as exc:
            return {"ok": False, "total": 0, "scanned": 0, "percent": 0.0, "message": str(exc)}

    @app.get("/api/update-check")
    def api_update_check() -> dict[str, Any]:
        url = "https://api.github.com/repos/theLiamFC/Keeper/releases/latest"
        req = urllib.request.Request(url, headers={"User-Agent": f"Keeper/{__version__}"})
        try:
            with urllib.request.urlopen(req, timeout=5.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            tag = str(data.get("tag_name", "")).lstrip("v").strip()
            html_url = str(data.get("html_url", "https://github.com/theLiamFC/Keeper/releases/latest"))
            download_url = "https://github.com/theLiamFC/Keeper/releases/latest/download/Keeper.dmg"

            def _parse_ver(v: str) -> tuple[int, ...]:
                parts = []
                for p in v.split("."):
                    try:
                        parts.append(int(p))
                    except ValueError:
                        parts.append(0)
                return tuple(parts)

            has_update = bool(tag and _parse_ver(tag) > _parse_ver(__version__))
            return {
                "ok": True,
                "current": __version__,
                "latest": tag or __version__,
                "update_available": has_update,
                "url": html_url,
                "download_url": download_url,
            }
        except Exception as exc:
            return {
                "ok": False,
                "current": __version__,
                "latest": __version__,
                "update_available": False,
                "message": str(exc),
            }

    @app.get("/api/albums")
    def api_albums(
        library_path: str = Query(default=""),
        include_shared: bool = Query(default=False),
        force_refresh: bool = Query(default=False),
    ) -> dict[str, Any]:
        target = Path(library_path).expanduser() if library_path else (Path.home() / "Pictures" / "Photos Library.photoslibrary")
        if not target.exists():
            return {"ok": False, "albums": [], "message": "Library not found."}
        try:
            with _store() as store:
                done = store.get_reviewed_uuids(include_skipped=True)
            entries = _load_apple_meta_snapshot(target, force_refresh=force_refresh)
            # Count scannable & scanned images per user album (matching /api/scan/progress)
            totals: dict[str, list[int]] = {}
            for uuid, _pdate, is_ro, is_syn, _has_imp, albums in entries:
                if not include_shared and (is_ro or is_syn):
                    continue
                is_done = 1 if uuid in done else 0
                for name in albums:
                    bucket = totals.get(name)
                    if bucket is None:
                        totals[name] = [1, is_done]
                    else:
                        bucket[0] += 1
                        bucket[1] += is_done
            albums = [
                {
                    "name": name,
                    "count": total,
                    "scanned": scanned,
                    "percent": round((scanned / total) * 100.0, 1) if total > 0 else 0.0,
                }
                for name, (total, scanned) in sorted(totals.items(), key=lambda kv: kv[0].lower())
                if total > 0
            ]
            return {"ok": True, "albums": albums}
        except Exception as exc:
            return {"ok": False, "albums": [], "message": str(exc)}

    @app.post("/api/quit")
    def api_quit() -> dict[str, Any]:
        def _stop() -> None:
            import time

            time.sleep(0.3)
            os.kill(os.getpid(), signal.SIGTERM)

        threading.Thread(target=_stop, daemon=True).start()
        return {"ok": True, "message": "Keeper is shutting down."}

    @app.get("/api/groups")
    def api_groups(status: str = Query(default="all")) -> list[dict[str, Any]]:
        with _store() as store:
            return store.list_groups_for_ui(status=status)

    @app.get("/api/groups/{group_id}")
    def api_group_detail(group_id: str) -> dict[str, Any]:
        with _store() as store:
            detail = store.get_group_detail(group_id)
            if detail is None:
                raise HTTPException(status_code=404, detail="Group not found")
            return detail

    @app.post("/api/groups/{group_id}/decide")
    def api_decide_group(group_id: str, body: DecideRequest) -> dict[str, Any]:
        with _store() as store:
            if not body.winner_uuids and not body.reject_uuids:
                raise HTTPException(status_code=400, detail="Provide photos to keep or reject.")
            store.stage_group_decision(
                group_id,
                winner_uuids=body.winner_uuids,
                reject_uuids=body.reject_uuids,
                reason_tag=body.reason_tag,
            )
            sync_msg = None
            if body.sync_album and body.reject_uuids:
                all_photos = {p.uuid: p for p in store.load_photos()}
                reject_records = [all_photos[u] for u in body.reject_uuids if u in all_photos]
                res = sync_staging_album(reject_records, album_name=DEFAULT_STAGING_ALBUM)
                sync_msg = res.message
            return {
                "ok": True,
                "stats": _merged_stats(store),
                "sync_message": sync_msg,
            }

    @app.post("/api/groups/{group_id}/skip")
    def api_skip_group(group_id: str) -> dict[str, Any]:
        with _store() as store:
            store.skip_group(group_id)
            return {"ok": True, "stats": store.get_ui_stats()}

    @app.get("/api/staging")
    def api_staging() -> list[dict[str, Any]]:
        with _store() as store:
            return store.list_staged_pairs()

    @app.post("/api/staging/{pair_id}/swap")
    def api_swap_pair(pair_id: int, body: SwapRequest) -> dict[str, Any]:
        with _store() as store:
            res = store.swap_staged_pair(pair_id, reason_tag=body.reason_tag)
            if res is None:
                raise HTTPException(status_code=404, detail="Staged pair not found")
            return {"ok": True, "swapped": res, "stats": store.get_ui_stats()}

    @app.post("/api/staging/{pair_id}/keep")
    def api_keep_both(pair_id: int) -> dict[str, Any]:
        with _store() as store:
            ok = store.keep_both_staged_pair(pair_id)
            if not ok:
                raise HTTPException(status_code=404, detail="Staged pair not found")
            return {"ok": True, "stats": _merged_stats(store)}

    @app.post("/api/staging/group/{group_id}/reopen")
    def api_reopen_group(group_id: str) -> dict[str, Any]:
        with _store() as store:
            ok = store.reopen_group_for_review(group_id)
            if not ok:
                raise HTTPException(status_code=404, detail="Group not found")
            return {"ok": True, "stats": _merged_stats(store)}

    @app.post("/api/staging/group/{group_id}/reject")
    def api_reject_keeper(group_id: str, body: RejectKeeperRequest) -> dict[str, Any]:
        with _store() as store:
            ok = store.move_keeper_to_staged(group_id, body.photo_uuid)
            if not ok:
                raise HTTPException(status_code=404, detail="Group not found")
            return {"ok": True, "stats": _merged_stats(store)}

    @app.post("/api/staging/sync-album")
    def api_sync_album() -> dict[str, Any]:
        with _store() as store:
            staged = store.get_staged_photo_records()
            photos = [p for _, p in staged]
            res = sync_staging_album(photos, album_name=DEFAULT_STAGING_ALBUM)
            return {"ok": res.ok, "count": res.count, "skipped": res.skipped, "message": res.message}

    @app.post("/api/staging/commit-delete")
    def api_commit_delete(body: CommitDeleteRequest) -> dict[str, Any]:
        with _store() as store:
            staged = store.get_staged_photo_records()
            pair_ids = [pid for pid, _ in staged]
            photos = [p for _, p in staged]
            res = delete_verified_photos(photos, dry_run=body.dry_run)
            deleted_set = set(res.deleted_uuids)
            if not body.dry_run and res.ok and res.count > 0:
                if deleted_set:
                    confirmed_pair_ids = [pid for pid, p in staged if p.uuid in deleted_set]
                    freed_bytes = sum((p.file_size or 0) for p in photos if p.uuid in deleted_set)
                else:
                    confirmed_pair_ids = pair_ids
                    freed_bytes = sum((p.file_size or 0) for p in photos)
                store.mark_staged_deleted(confirmed_pair_ids)
                record_lifetime_deletion(len(confirmed_pair_ids), freed_bytes, path=resolved_lifetime)
                try:
                    train_preferences_from_db(resolved_db, prefs_path=resolved_prefs)
                except Exception:
                    pass
            else:
                freed_bytes = 0
            return {
                "ok": res.ok,
                "count": res.count,
                "skipped": res.skipped,
                "freed_bytes": freed_bytes,
                "message": res.message,
                "stats": _merged_stats(store),
            }

    @app.post("/api/photos/{uuid}/favorite")
    def api_toggle_favorite(uuid: str) -> dict[str, Any]:
        with _store() as store:
            all_photos = {p.uuid: p for p in store.load_photos()}
            photo = all_photos.get(uuid)
            if photo is None:
                raise HTTPException(status_code=404, detail="Photo not found")
            new_state = not bool(photo.is_favorite)
            res = set_photo_favorite(photo, new_state)
            if not res.ok:
                return {"ok": False, "is_favorite": bool(photo.is_favorite), "message": res.message}
            store.conn.execute(
                "UPDATE photos SET is_favorite = ? WHERE uuid = ?",
                (int(new_state), uuid),
            )
            store.conn.commit()
            return {"ok": True, "is_favorite": new_state, "message": res.message}

    @app.get("/api/image/{uuid}")
    def api_image(uuid: str, size: int = Query(default=1200, ge=200, le=2400)) -> Response:
        with _store() as store:
            row = store.conn.execute(
                "SELECT path, thumbnail_path FROM photos WHERE uuid = ?",
                (uuid,),
            ).fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail="Photo not found")

        thumb = Path(row["thumbnail_path"]) if row["thumbnail_path"] else None
        orig = Path(row["path"]) if row["path"] else None
        target = thumb if (thumb and thumb.exists()) else (orig if (orig and orig.exists()) else None)
        if target is None:
            raise HTTPException(status_code=404, detail="No local image file available")

        with Image.open(target) as img:
            oriented = ImageOps.exif_transpose(img).convert("RGB")
            oriented.thumbnail((size, size), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            oriented.save(buf, format="JPEG", quality=86)
        return Response(
            content=buf.getvalue(),
            media_type="image/jpeg",
            headers={"Cache-Control": "public, max-age=3600"},
        )

    @app.get("/api/scan/status")
    def api_scan_status() -> dict[str, Any]:
        with scan_lock:
            return dict(scan_state)

    @app.post("/api/scan/browse")
    def api_scan_browse() -> dict[str, Any]:
        script = 'POSIX path of (choose folder with prompt "Select Photos Library, iPhoto Library, or Folder")'
        proc = subprocess.run(
            ["osascript", "-e", script],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        if proc.returncode != 0:
            return {"ok": False, "path": None, "message": "Selection cancelled."}
        chosen = proc.stdout.strip().rstrip("/")
        return {"ok": bool(chosen), "path": chosen or None}

    @app.post("/api/scan/start")
    def api_scan_start(body: ScanRequest) -> dict[str, Any]:
        with scan_lock:
            if scan_state["running"]:
                return {"ok": False, "message": "A scan is already running."}
            scan_state.update(
                {
                    "running": True,
                    "phase": "indexing",
                    "message": "Scanning library metadata…",
                    "error": None,
                    "summary": None,
                }
            )

        def _worker() -> None:
            try:
                cfg = AppConfig(
                    db_path=resolved_db,
                    embedding_backend=body.backend,
                    max_time_gap_seconds=body.time_window,
                    bucket_by=body.bucket_by,
                    similarity_threshold=body.threshold,
                )
                adapter = open_library(body.library_path, library_type="auto")
                effective_limit = 500 if body.limit is None else max(1, min(500, int(body.limit)))
                # Load already-reviewed UUIDs BEFORE applying limit so each scan advances
                # to the NEXT batch of unreviewed photos instead of re-reading the same 500!
                already_done: set[str] = set()
                if not body.include_reviewed:
                    with _store() as store:
                        already_done = store.get_reviewed_uuids(include_skipped=True)

                if adapter.library_type == "apple_photos":
                    # In Junk mode, ignore the 500-photo cap when finding screenshots
                    # (metadata check is instant across the whole library!), then cap
                    # Vision isUtility checks to effective_limit so scans stay fast.
                    scan_limit = None if body.scan_mode == "junk" else effective_limit
                    photos = list(
                        adapter.iter_photos(
                            limit=scan_limit,
                            exclude_shared=not body.include_shared,
                            camera_filter=None if body.scan_mode == "junk" else (body.camera or None),
                            filename_prefix=None if body.scan_mode == "junk" else (body.prefix or None),
                            min_size_mb=0.0 if body.scan_mode == "junk" else body.min_size_mb,
                            album_filter=body.album or None,
                            start_date=body.start_date or None,
                            end_date=body.end_date or None,
                            sort_order=body.sort_order,
                            exclude_uuids=already_done if already_done else None,
                            extend_for_time_gap_seconds=None if body.scan_mode == "junk" else body.time_window,
                        )
                    )
                else:
                    photos = list(adapter.iter_photos(limit=effective_limit))

                with _store() as store:
                    store.upsert_photos(photos)

                    # JUNK MODE: fast screenshot + Apple Vision isUtility detection (no embeddings needed!)
                    if body.scan_mode == "junk":
                        with scan_lock:
                            scan_state["phase"] = "ranking"
                            scan_state["message"] = f"Checking {_plural(len(photos), 'photo')} for screenshots, receipts & clutter…"
                        from photodeclutter.models import PhotoGroup
                        from photodeclutter.scoring.apple_vision import analyze_with_apple_vision
                        import hashlib

                        # 1. Grab ALL unreviewed screenshots instantly (metadata check)
                        junk_photos = []
                        vision_checked = 0
                        for p in photos:
                            is_shot = bool(p.metadata.get("is_screenshot", False))
                            if is_shot:
                                junk_photos.append((p, ["Screenshot"]))
                                continue
                            # 2. Check up to effective_limit non-screenshot photos with Vision isUtility
                            if vision_checked >= effective_limit:
                                continue
                            preview = p.best_preview_path
                            if preview is not None:
                                vision_checked += 1
                                va = analyze_with_apple_vision(preview)
                                if va.is_utility:
                                    junk_photos.append((p, ["Utility / clutter"]))

                        # Pack junk photos into manageable Review groups of 12 (all posed for deletion)
                        junk_groups = []
                        chunk_size = 12
                        for start in range(0, len(junk_photos), chunk_size):
                            chunk = junk_photos[start : start + chunk_size]
                            uuids = [p.uuid for p, _ in chunk]
                            sizes = [p.file_size or 0 for p, _ in chunk]
                            gid = f"junk-{hashlib.sha1('|'.join(sorted(uuids)).encode()).hexdigest()[:14]}"
                            junk_groups.append(
                                PhotoGroup(
                                    group_id=gid,
                                    photo_uuids=uuids,
                                    start_time=min((p.timestamp for p, _ in chunk if p.timestamp), default=None),
                                    end_time=max((p.timestamp for p, _ in chunk if p.timestamp), default=None),
                                    avg_similarity=1.0,
                                    min_similarity=1.0,
                                    max_similarity=1.0,
                                    photo_type="junk",
                                    estimated_reclaimable_bytes=sum(sizes),
                                )
                            )
                        store.replace_groups(junk_groups)
                        # Tag each junk member with its reason badge
                        import json as _json
                        for g in junk_groups:
                            chunk_map = {p.uuid: badges for p, badges in junk_photos}
                            for idx, u in enumerate(g.photo_uuids):
                                store.conn.execute(
                                    "UPDATE group_members SET rank_index=?, score=0.0, badges_json=? WHERE group_id=? AND photo_uuid=?",
                                    (idx, _json.dumps(chunk_map.get(u, ["Utility / clutter"])), g.group_id, u),
                                )
                        store.conn.commit()
                        summary = store.summary_stats()
                        with scan_lock:
                            scan_state.update(
                                {
                                    "running": False,
                                    "phase": "done",
                                    "message": (
                                        f"Found {_plural(len(junk_photos), 'junk photo')} across {_plural(len(junk_groups), 'group')} "
                                        f"from {_plural(len(photos), 'scanned photo')}."
                                    ),
                                    "error": None,
                                    "summary": summary,
                                }
                            )
                        return

                    # SIMILAR GROUPS MODE: auto-advance through empty batches (up to max_iters)
                    # and mark quiet standalone photos as 'scanned' so future scans never repeat them.
                    max_iters = 5
                    groups = []
                    total_scanned_this_run = 0
                    for batch_num in range(1, max_iters + 1):
                        if batch_num > 1:
                            with scan_lock:
                                scan_state["phase"] = "indexing"
                                scan_state["message"] = (
                                    f"No groups in previous batch — scanning batch {batch_num}/{max_iters}…"
                                )
                            if adapter.library_type == "apple_photos":
                                photos = list(
                                    adapter.iter_photos(
                                        limit=effective_limit,
                                        exclude_shared=not body.include_shared,
                                        camera_filter=body.camera or None,
                                        filename_prefix=body.prefix or None,
                                        min_size_mb=body.min_size_mb,
                                        album_filter=body.album or None,
                                        start_date=body.start_date or None,
                                        end_date=body.end_date or None,
                                        sort_order=body.sort_order,
                                        exclude_uuids=already_done if already_done else None,
                                        extend_for_time_gap_seconds=body.time_window,
                                    )
                                )
                            else:
                                break
                            if not photos:
                                break
                            store.upsert_photos(photos)

                        total_scanned_this_run += len(photos)
                        if not body.include_reviewed and already_done:
                            active_photos = [p for p in photos if p.uuid not in already_done]
                            skipped_reviewed = len(photos) - len(active_photos)
                        else:
                            active_photos = photos
                            skipped_reviewed = 0

                        candidates = filter_candidate_photos_for_embedding(
                            active_photos,
                            bucket_by=cfg.bucket_by,
                            max_time_gap_seconds=cfg.max_time_gap_seconds,
                        )
                        existing = store.get_existing_embedding_uuids(cfg.embedding_backend)
                        to_embed = [
                            p for p in candidates
                            if p.uuid not in existing and p.best_preview_path is not None
                        ]
                        if to_embed:
                            single_shots = len(active_photos) - len(candidates)
                            with scan_lock:
                                scan_state["phase"] = "embedding"
                                if single_shots > 0:
                                    scan_state["message"] = (
                                        f"Batch {batch_num}/{max_iters}: comparing {len(to_embed)} photos, "
                                        f"skipped {single_shots} single shot{'s' if single_shots != 1 else ''}…"
                                    )
                                else:
                                    scan_state["message"] = f"Batch {batch_num}/{max_iters}: comparing {len(to_embed)} photos…"
                            embedder = create_embedder(cfg.embedding_backend, device=cfg.resolved_device())
                            paths = [p.best_preview_path for p in to_embed if p.best_preview_path is not None]
                            uuids = [p.uuid for p in to_embed if p.best_preview_path is not None]
                            vecs = embedder.embed_paths(paths, batch_size=cfg.batch_size)
                            store.save_embeddings(cfg.embedding_backend, dict(zip(uuids, vecs)))

                        subject_embeddings = None
                        if body.use_subject_masking and candidates:
                            from photodeclutter.embeddings.subject_mask import embed_subject_paths

                            to_mask = [p for p in candidates if p.best_preview_path is not None]
                            if to_mask:
                                with scan_lock:
                                    scan_state["phase"] = "embedding"
                                    scan_state["message"] = (
                                        f"Batch {batch_num}/{max_iters}: isolating subjects in {_plural(len(to_mask), 'photo')}…"
                                    )
                                embedder = create_embedder(cfg.embedding_backend, device=cfg.resolved_device())
                                s_paths = [p.best_preview_path for p in to_mask if p.best_preview_path is not None]
                                s_uuids = [p.uuid for p in to_mask if p.best_preview_path is not None]
                                s_map = embed_subject_paths(embedder, s_paths, batch_size=cfg.batch_size, max_side=256)
                                subject_embeddings = {s_uuids[i]: vec for i, vec in s_map.items()}

                        # Map Grouping strictness threshold -> global/subject blend weight
                        if cfg.similarity_threshold >= 0.90:
                            subj_alpha = 0.25  # Conservative: strongest subject separation
                        elif cfg.similarity_threshold <= 0.84:
                            subj_alpha = 0.75  # Generous: highest recall
                        else:
                            subj_alpha = 0.50  # Balanced: 1.000 head-turn F1 + fewer wrong merges

                        with scan_lock:
                            scan_state["phase"] = "grouping"
                            scan_state["message"] = f"Batch {batch_num}/{max_iters}: grouping similar photos…"
                        embeddings = store.load_embeddings(cfg.embedding_backend)
                        groups = group_similar_photos(
                            active_photos,
                            embeddings,
                            max_time_gap_seconds=cfg.max_time_gap_seconds,
                            similarity_threshold=cfg.similarity_threshold,
                            bucket_by=cfg.bucket_by,
                            match_orientation=body.match_orientation,
                            subject_embeddings=subject_embeddings,
                            subject_blend_alpha=subj_alpha,
                            burst_bypass_seconds=3.0,
                            ambiguous_band=(0.50, 0.96),
                        )
                        if groups:
                            break

                        # Mark this quiet batch as 'scanned' so future scans advance past them!
                        if not body.include_reviewed and active_photos:
                            from datetime import datetime as _dt, timezone as _tz

                            now_iso = _dt.now(_tz.utc).isoformat()
                            store.conn.executemany(
                                """
                                INSERT INTO reviewed_photos (photo_uuid, outcome, updated_at)
                                VALUES (?, 'scanned', ?)
                                ON CONFLICT(photo_uuid) DO NOTHING
                                """,
                                [(p.uuid, now_iso) for p in active_photos],
                            )
                            store.conn.commit()
                            already_done.update(p.uuid for p in active_photos)

                    store.replace_groups(groups)

                    # Rank all grouped photos immediately using Apple Vision
                    grouped_uuids = store.load_grouped_photo_uuids()
                    photos_by_uuid = {p.uuid: p for p in store.load_photos()}
                    existing_feats = store.load_photo_features()
                    to_score = [
                        photos_by_uuid[u]
                        for u in sorted(grouped_uuids)
                        if u in photos_by_uuid and u not in existing_feats
                    ]
                    if to_score:
                        with scan_lock:
                            scan_state["phase"] = "ranking"
                            scan_state["message"] = f"Scoring {_plural(len(to_score), 'grouped photo')}…"
                        batch = []
                        for idx, photo in enumerate(to_score, start=1):
                            batch.append(extract_photo_features(photo, use_vision=True))
                            if len(batch) >= 20 or idx == len(to_score):
                                store.save_photo_features(batch)
                                batch.clear()

                    all_feats = store.load_photo_features()
                    u_weights, p_weights = load_blended_weights(resolved_prefs)
                    for gdict, member_uuids in store.load_groups_with_members():
                        mphotos = [photos_by_uuid[u] for u in member_uuids if u in photos_by_uuid]
                        ptype, ranked = rank_group(
                            mphotos,
                            all_feats,
                            universal_weights=u_weights,
                            portrait_weights=p_weights,
                        )
                        store.update_group_rankings(gdict["group_id"], ptype, ranked)

                    summary = store.summary_stats()
                    with scan_lock:
                        scan_state.update(
                            {
                                "running": False,
                                "phase": "done",
                                "message": (
                                    f"Done! Found {_plural(summary['group_count'], 'group')} "
                                    f"({_plural(summary['candidate_deletes'], 'candidate reject')}) from {_plural(len(photos), 'matched photo')}."
                                ),
                                "error": None,
                                "summary": summary,
                            }
                        )
            except Exception as exc:
                with scan_lock:
                    scan_state.update(
                        {
                            "running": False,
                            "phase": "error",
                            "message": f"Scan failed: {exc}",
                            "error": str(exc),
                        }
                    )

        threading.Thread(target=_worker, daemon=True).start()
        return {"ok": True, "message": "Scan started."}

    @app.get("/api/preferences")
    def api_get_preferences() -> dict[str, Any]:
        with _store() as store:
            stats = store.get_ui_stats()
        prefs = load_preferences(resolved_prefs)
        return {
            "logged_decisions": stats["preference_decisions"],
            "trained": prefs is not None,
            "labels": HUMAN_LABELS,
            "preferences": prefs,
            "default_universal": UNIVERSAL_DEFAULT_WEIGHTS,
            "default_portrait": PORTRAIT_DEFAULT_WEIGHTS,
        }

    @app.post("/api/preferences/train")
    def api_train_preferences() -> dict[str, Any]:
        prefs = train_preferences_from_db(resolved_db, prefs_path=resolved_prefs)
        # Re-rank pending groups immediately using the newly learned weights
        with _store() as store:
            photos_by_uuid = {p.uuid: p for p in store.load_photos()}
            all_feats = store.load_photo_features()
            u_w, p_w = load_blended_weights(resolved_prefs)
            for gdict, member_uuids in store.load_groups_with_members():
                if gdict["status"] != "pending":
                    continue
                mphotos = [photos_by_uuid[u] for u in member_uuids if u in photos_by_uuid]
                ptype, ranked = rank_group(mphotos, all_feats, universal_weights=u_w, portrait_weights=p_w)
                store.update_group_rankings(gdict["group_id"], ptype, ranked)
        return {
            "ok": True,
            "preferences": prefs,
            "message": f"Trained on {prefs['total_decisions']} decision(s) ({prefs['portrait_decisions']} portrait).",
        }

    @app.post("/api/preferences/reset")
    def api_reset_preferences() -> dict[str, Any]:
        reset_preferences(resolved_prefs)
        return {"ok": True, "message": "Reset to default ranking weights."}

    return app
