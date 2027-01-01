"""Offline unit and integration tests for PhotoDeclutter Phase 1."""

from __future__ import annotations

import plistlib
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from PIL import Image

from photodeclutter.adapters import (
    ApplePhotosAdapter,
    FolderAdapter,
    IPhotoAdapter,
    open_library,
)
from photodeclutter.cli import main as cli_main
from photodeclutter.embeddings.base import l2_normalize
from photodeclutter.grouping import filter_candidate_photos_for_embedding, group_similar_photos
from photodeclutter.models import PhotoRecord
from photodeclutter.storage import DeclutterStore


def _make_vec(base: np.ndarray, noise_seed: int, scale: float = 0.05) -> np.ndarray:
    rng = np.random.default_rng(noise_seed)
    v = base + rng.normal(0.0, scale, size=base.shape)
    return l2_normalize(v.reshape(1, -1))[0]


def test_folder_adapter_and_autodetect(tmp_path: Path) -> None:
    img_dir = tmp_path / "shoot"
    img_dir.mkdir()
    for name in ("a.jpg", "b.png"):
        Image.new("RGB", (64, 48), color=(120, 150, 180)).save(img_dir / name)

    adapter = open_library(img_dir)
    assert isinstance(adapter, FolderAdapter)

    photos = list(adapter.iter_photos())
    assert len(photos) == 2
    assert {p.filename for p in photos} == {"a.jpg", "b.png"}
    assert all(p.width == 64 and p.height == 48 for p in photos)
    assert all(p.file_size and p.file_size > 0 for p in photos)
    assert all(p.timestamp is not None for p in photos)


def test_apple_photos_autodetect(tmp_path: Path) -> None:
    lib = tmp_path / "Photos Library.photoslibrary"
    lib.mkdir()
    adapter = open_library(lib)
    assert isinstance(adapter, ApplePhotosAdapter)


def test_iphoto_adapter_parses_album_data_xml(tmp_path: Path) -> None:
    lib = tmp_path / "iPhoto Library.photolibrary"
    lib.mkdir()
    img_path = lib / "Masters" / "img1.jpg"
    img_path.parent.mkdir(parents=True)
    Image.new("RGB", (100, 80), color=(200, 100, 50)).save(img_path)

    thumb_path = lib / "Thumbnails" / "img1_t.jpg"
    thumb_path.parent.mkdir(parents=True)
    Image.new("RGB", (20, 16), color=(200, 100, 50)).save(thumb_path)

    # 2024-06-01 12:00:00 in Cocoa epoch seconds (since 2001-01-01)
    cocoa_seconds = (datetime(2024, 6, 1, 12, 0, 0) - datetime(2001, 1, 1)).total_seconds()
    plist = {
        "Master Image List": {
            "1": {
                "MediaType": "Image",
                "GUID": "iphoto-guid-1",
                "Caption": "Beach Sunset",
                "ImagePath": str(img_path),
                "OriginalPath": str(img_path),
                "ThumbPath": str(thumb_path),
                "Width": 100,
                "Height": 80,
                "DateAsTimerInterval": cocoa_seconds,
                "Rating": 5,
                "Flagged": False,
                "Roll": 10,
            }
        },
        "List of Albums": [
            {"Album Type": "Regular", "KeyList": ["1"]},
        ],
    }
    with (lib / "AlbumData.xml").open("wb") as f:
        plistlib.dump(plist, f)

    adapter = open_library(lib)
    assert isinstance(adapter, IPhotoAdapter)
    photos = list(adapter.iter_photos())
    assert len(photos) == 1
    p = photos[0]
    assert p.uuid == "iphoto-guid-1"
    assert p.filename == "Beach Sunset"
    assert p.is_favorite is True
    assert p.in_user_albums is True
    assert p.timestamp == datetime(2024, 6, 1, 12, 0, 0)
    assert p.best_preview_path == thumb_path


def test_grouping_respects_time_window_and_similarity() -> None:
    t0 = datetime(2026, 7, 1, 15, 0, 0)
    scene_a = np.zeros(16, dtype=np.float32)
    scene_a[0] = 1.0
    scene_b = np.zeros(16, dtype=np.float32)
    scene_b[1] = 1.0

    photos = [
        PhotoRecord("a1", "folder", "a1.jpg", t0, file_size=2_000_000),
        PhotoRecord("a2", "folder", "a2.jpg", t0 + timedelta(seconds=3), file_size=1_500_000),
        PhotoRecord("a3", "folder", "a3.jpg", t0 + timedelta(seconds=6), file_size=1_800_000),
        # Same scene A, but 1 hour later -> should NOT group with a1/a2/a3
        PhotoRecord("a_later", "folder", "a_later.jpg", t0 + timedelta(hours=1), file_size=1_900_000),
        # Different scene B at same time -> should NOT group with A
        PhotoRecord("b1", "folder", "b1.jpg", t0 + timedelta(seconds=4), file_size=1_000_000),
        # Native burst ID groups even if embeddings differ slightly
        PhotoRecord("x1", "apple_photos", "x1.heic", t0 + timedelta(minutes=10), burst_id="B1", file_size=1_200_000),
        PhotoRecord("x2", "apple_photos", "x2.heic", t0 + timedelta(minutes=10, seconds=1), burst_id="B1", file_size=1_100_000),
    ]

    embeddings = {
        "a1": _make_vec(scene_a, 1, 0.03),
        "a2": _make_vec(scene_a, 2, 0.03),
        "a3": _make_vec(scene_a, 3, 0.03),
        "a_later": _make_vec(scene_a, 4, 0.03),
        "b1": _make_vec(scene_b, 5, 0.03),
        "x1": _make_vec(scene_a, 6, 0.5),
        "x2": _make_vec(scene_b, 7, 0.5),
    }

    groups = group_similar_photos(
        photos,
        embeddings,
        max_time_gap_seconds=120.0,
        similarity_threshold=0.85,
    )
    assert len(groups) == 2
    group_sets = [set(g.photo_uuids) for g in groups]
    assert {"a1", "a2", "a3"} in group_sets
    assert {"x1", "x2"} in group_sets
    # Largest group comes first; reclaimable = sum - max = (2M+1.5M+1.8M) - 2M = 3.3M
    assert groups[0].estimated_reclaimable_bytes == 3_300_000


def test_storage_roundtrip_and_cli_summary(tmp_path: Path, capsys) -> None:
    db_path = tmp_path / "test.db"
    t0 = datetime(2026, 8, 10, 9, 0, 0)
    scene = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

    photos = [
        PhotoRecord("p1", "folder", "p1.jpg", t0, file_size=500_000, width=1000, height=800),
        PhotoRecord("p2", "folder", "p2.jpg", t0 + timedelta(seconds=2), file_size=400_000, width=1000, height=800),
    ]
    embs = {"p1": _make_vec(scene, 10, 0.02), "p2": _make_vec(scene, 11, 0.02)}

    with DeclutterStore(db_path) as store:
        store.upsert_photos(photos)
        store.save_embeddings("dinov2-small", embs)
        loaded_embs = store.load_embeddings("dinov2-small")
        assert set(loaded_embs.keys()) == {"p1", "p2"}
        groups = group_similar_photos(photos, loaded_embs, similarity_threshold=0.85)
        store.replace_groups(groups)
        stats = store.summary_stats()
        assert stats["total_photos"] == 2
        assert stats["group_count"] == 1
        assert stats["candidate_deletes"] == 1

    # Re-group and summarize via CLI
    rc = cli_main(["group", "--db", str(db_path), "--threshold", "0.85"])
    assert rc == 0
    rc = cli_main(["summary", "--db", str(db_path)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Burst groups found   : 1" in out
    assert "Candidate rejects    : 1" in out


def test_bucket_prefilter_skips_singletons_and_respects_hour_day() -> None:
    # Two photos straddling midnight: 23:59:50 and 00:00:10 (only 20s apart, different days)
    d1 = datetime(2026, 7, 1, 23, 59, 50)
    d2 = datetime(2026, 7, 2, 0, 0, 10)
    # Two photos in the same hour, 10s apart
    h1 = datetime(2026, 7, 3, 14, 10, 0)
    h2 = datetime(2026, 7, 3, 14, 10, 10)
    # Isolated standalone photo on a different day
    solo = datetime(2026, 7, 10, 12, 0, 0)

    photos = [
        PhotoRecord("d1", "folder", "d1.jpg", d1),
        PhotoRecord("d2", "folder", "d2.jpg", d2),
        PhotoRecord("h1", "folder", "h1.jpg", h1),
        PhotoRecord("h2", "folder", "h2.jpg", h2),
        PhotoRecord("solo", "folder", "solo.jpg", solo),
    ]

    # With bucket_by='day', d1/d2 and solo are skipped (only h1/h2 need embeddings!)
    day_cands = filter_candidate_photos_for_embedding(
        photos, bucket_by="day", max_time_gap_seconds=120.0
    )
    assert {p.uuid for p in day_cands} == {"h1", "h2"}

    # With bucket_by='none', d1/d2 ARE kept because they are only 20s apart
    none_cands = filter_candidate_photos_for_embedding(
        photos, bucket_by="none", max_time_gap_seconds=120.0
    )
    assert {p.uuid for p in none_cands} == {"d1", "d2", "h1", "h2"}

    # Grouping also respects bucket_by='hour' across hour boundaries
    same_vec = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    embs = {p.uuid: same_vec for p in photos}
    hour_groups = group_similar_photos(
        photos, embs, max_time_gap_seconds=120.0, similarity_threshold=0.85, bucket_by="hour"
    )
    assert len(hour_groups) == 1
    assert set(hour_groups[0].photo_uuids) == {"h1", "h2"}


def test_grouping_separates_landscape_and_portrait_orientation() -> None:
    t0 = datetime(2024, 5, 10, 14, 0, 0)
    same_vec = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    horiz = PhotoRecord("h", "apple_photos", "DSC08672.JPG", t0, width=6000, height=4000)
    vert = PhotoRecord("v", "apple_photos", "DSC08681.JPG", t0 + timedelta(seconds=8), width=4000, height=6000)
    embs = {"h": same_vec, "v": same_vec}

    strict = group_similar_photos([horiz, vert], embs, match_orientation=True)
    assert strict == []

    loose = group_similar_photos([horiz, vert], embs, match_orientation=False)
    assert len(loose) == 1

