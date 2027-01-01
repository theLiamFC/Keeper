"""Offline tests for Phase 5 additions: date range, albums/progress, settings, verify actions, partial deletes, and packaging assets."""

from __future__ import annotations

import importlib
import importlib.util
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image

from photodeclutter.actions import ActionResult
from photodeclutter.adapters.apple_photos import ApplePhotosAdapter
from photodeclutter.lifetime import load_lifetime_stats
from photodeclutter.models import PhotoGroup, PhotoRecord
from photodeclutter.scoring.features import PhotoFeatures
from photodeclutter.scoring.ranker import rank_group
from photodeclutter.storage import DeclutterStore
from photodeclutter.web.app import create_app


def _seed_db(tmp_path: Path) -> Path:
    db_path = tmp_path / "phase5.db"
    img1 = tmp_path / "k1.jpg"
    img2 = tmp_path / "k2.jpg"
    img3 = tmp_path / "r1.jpg"
    Image.new("RGB", (60, 60), (90, 170, 90)).save(img1)
    Image.new("RGB", (60, 60), (90, 150, 130)).save(img2)
    Image.new("RGB", (60, 60), (170, 90, 90)).save(img3)

    t0 = datetime(2026, 7, 5, 10, 0, 0)
    p1 = PhotoRecord("k1", "folder", "k1.jpg", t0, path=img1, file_size=500_000)
    p2 = PhotoRecord("k2", "folder", "k2.jpg", t0, path=img2, file_size=450_000)
    p3 = PhotoRecord("r1", "folder", "r1.jpg", t0, path=img3, file_size=300_000)
    grp = PhotoGroup("grp-5", ["k1", "k2", "r1"], t0, t0, 0.94, 0.94, 0.94, estimated_reclaimable_bytes=750_000)
    feats = [
        PhotoFeatures("k1", {"overall_sharpness": 100.0}),
        PhotoFeatures("k2", {"overall_sharpness": 80.0}),
        PhotoFeatures("r1", {"overall_sharpness": 20.0}),
    ]
    with DeclutterStore(db_path) as store:
        store.upsert_photos([p1, p2, p3])
        store.replace_groups([grp])
        store.save_photo_features(feats)
        ptype, ranked = rank_group([p1, p2, p3], {f.photo_uuid: f for f in feats})
        store.update_group_rankings("grp-5", ptype, ranked)
    return db_path


def _fake_apple_photos():
    return [
        SimpleNamespace(
            uuid="a1",
            filename="IMG_1.JPG",
            original_filename="IMG_1.JPG",
            date=datetime(2026, 7, 1, 9, 0, 0),
            path=None,
            path_derivatives=[],
            intrash=False,
            hidden=False,
            shared=False,
            shared_library=False,
            syndicated=False,
            albums=["Vacation"],
            import_info=object(),
            exif_info=None,
        ),
        SimpleNamespace(
            uuid="a2",
            filename="IMG_2.JPG",
            original_filename="IMG_2.JPG",
            date=datetime(2026, 7, 5, 18, 0, 0),
            path=None,
            path_derivatives=[],
            intrash=False,
            hidden=False,
            shared=False,
            shared_library=False,
            syndicated=False,
            albums=["Vacation"],
            import_info=None,
            exif_info=None,
        ),
        SimpleNamespace(
            uuid="a3",
            filename="IMG_3.JPG",
            original_filename="IMG_3.JPG",
            date=datetime(2026, 7, 10, 12, 0, 0),
            path=None,
            path_derivatives=[],
            intrash=False,
            hidden=False,
            shared=True,
            shared_library=False,  # read-only Shared Album copy
            syndicated=False,
            albums=["Vacation"],
            import_info=None,
            exif_info=None,
        ),
        SimpleNamespace(
            uuid="a4",
            filename="IMG_4.JPG",
            original_filename="IMG_4.JPG",
            date=None,  # dateless
            path=None,
            path_derivatives=[],
            intrash=False,
            hidden=False,
            shared=False,
            shared_library=False,
            syndicated=False,
            albums=["Other"],
            import_info=None,
            exif_info=None,
        ),
    ]


class _FakePhotosDB:
    def __init__(self, _path: str) -> None:
        self._photos = _fake_apple_photos()

    def photos(self, **_kwargs):
        return self._photos


def test_apple_photos_date_range_filter(tmp_path: Path) -> None:
    lib = tmp_path / "Photos Library.photoslibrary"
    lib.mkdir()
    adapter = ApplePhotosAdapter(lib)

    with patch.dict("sys.modules", {"osxphotos": SimpleNamespace(PhotosDB=_FakePhotosDB)}):
        # Inclusive both ends (default sort_order='newest'), excludes dateless & read-only shared
        uuids = [p.uuid for p in adapter.iter_photos(start_date="2026-07-01", end_date="2026-07-05")]
        assert uuids == ["a2", "a1"]

        # Open-ended start date + include shared
        uuids_shared = [p.uuid for p in adapter.iter_photos(start_date="2026-07-05", exclude_shared=False)]
        assert set(uuids_shared) == {"a2", "a3"}

        # Open-ended end date
        uuids_end = [p.uuid for p in adapter.iter_photos(end_date="2026-07-01")]
        assert uuids_end == ["a1"]


def test_albums_and_scan_progress_agree_and_respect_date_and_shared(tmp_path: Path) -> None:
    db_path = tmp_path / "prog.db"
    lib = tmp_path / "Photos Library.photoslibrary"
    (lib / "database").mkdir(parents=True)
    (lib / "database" / "Photos.sqlite").write_bytes(b"v1")

    with DeclutterStore(db_path) as store:
        store.conn.execute(
            "INSERT INTO reviewed_photos (photo_uuid, outcome, updated_at) VALUES ('a1', 'kept', '2026-07-06T00:00:00+00:00')"
        )
        store.conn.commit()

    app = create_app(db_path=db_path)
    client = TestClient(app)

    with patch.dict("sys.modules", {"osxphotos": SimpleNamespace(PhotosDB=_FakePhotosDB)}):
        albums = client.get(f"/api/albums?library_path={lib}").json()
        assert albums["ok"] is True
        vac = next(a for a in albums["albums"] if a["name"] == "Vacation")
        # a1 + a2 are scannable; a3 is read-only Shared Album
        assert vac["count"] == 2
        assert vac["scanned"] == 1
        assert vac["percent"] == 50.0

        prog = client.get(f"/api/scan/progress?library_path={lib}&album=Vacation").json()
        assert prog["ok"] is True
        assert (prog["scanned"], prog["total"], prog["percent"]) == (1, 2, 50.0)

        # With include_shared=true, both endpoints include a3
        albums_sh = client.get(f"/api/albums?library_path={lib}&include_shared=true").json()
        vac_sh = next(a for a in albums_sh["albums"] if a["name"] == "Vacation")
        prog_sh = client.get(f"/api/scan/progress?library_path={lib}&album=Vacation&include_shared=true").json()
        assert vac_sh["count"] == 3
        assert prog_sh["total"] == 3

        # Date range filter narrows progress cleanly
        prog_dt = client.get(
            f"/api/scan/progress?library_path={lib}&album=Vacation&start_date=2026-07-01&end_date=2026-07-02"
        ).json()
        assert (prog_dt["scanned"], prog_dt["total"], prog_dt["percent"]) == (1, 1, 100.0)


def test_settings_roundtrip(tmp_path: Path) -> None:
    db_path = _seed_db(tmp_path)
    app = create_app(db_path=db_path)
    client = TestClient(app)

    payload = {
        "auto_multi": False,
        "auto_multi_strictness": "conservative",
        "dino_strictness": "generous",
        "time_window": "600",
        "protect_fav_edited": True,
        "theme": "dark",
        "preview_size": 420,
        "seen_welcome": True,
    }
    assert client.post("/api/settings", json=payload).status_code == 200
    loaded = client.get("/api/settings").json()
    for k, v in payload.items():
        assert loaded[k] == v


def test_verify_reopen_and_demote_keeper(tmp_path: Path) -> None:
    db_path = _seed_db(tmp_path)
    app = create_app(db_path=db_path)
    client = TestClient(app)

    res = client.post(
        "/api/groups/grp-5/decide",
        json={"winner_uuids": ["k1", "k2"], "reject_uuids": ["r1"]},
    )
    assert res.status_code == 200
    assert res.json()["stats"]["staged_rejects"] == 1

    # Demote keeper k2 to delete list
    rej = client.post("/api/staging/group/grp-5/reject", json={"photo_uuid": "k2"})
    assert rej.status_code == 200
    assert rej.json()["stats"]["staged_rejects"] == 2

    # Reopen group back to Review
    reopen = client.post("/api/staging/group/grp-5/reopen")
    assert reopen.status_code == 200
    assert reopen.json()["stats"]["staged_rejects"] == 0
    assert reopen.json()["stats"]["pending_groups"] == 1


def test_partial_deletion_only_counts_confirmed_uuids(tmp_path: Path) -> None:
    db_path = _seed_db(tmp_path)
    lifetime_path = tmp_path / "lifetime_stats.json"
    app = create_app(db_path=db_path, lifetime_path=lifetime_path)
    client = TestClient(app)

    client.post(
        "/api/groups/grp-5/decide",
        json={"winner_uuids": ["k1"], "reject_uuids": ["k2", "r1"]},
    )
    fake_result = ActionResult(
        ok=True,
        count=1,
        skipped=1,
        message="Moved 1 photo to Recently Deleted / Trash.",
        deleted_uuids=["r1"],  # k2 was NOT deleted
    )
    with patch("photodeclutter.web.app.delete_verified_photos", return_value=fake_result):
        resp = client.post("/api/staging/commit-delete", json={"dry_run": False})

    assert resp.status_code == 200
    data = resp.json()
    assert data["count"] == 1
    assert data["freed_bytes"] == 300_000  # only r1's size

    lt = load_lifetime_stats(lifetime_path)
    assert lt["total_deleted_photos"] == 1
    assert lt["total_deleted_bytes"] == 300_000
    # k2 must remain staged so user doesn't lose track of it
    remaining = client.get("/api/staging").json()
    assert [p["reject"]["uuid"] for p in remaining] == ["k2"]


def test_critical_packaging_assets_exist() -> None:
    # Ensure dynamic modules & data files required by the DMG bundle are present in this env.
    assert importlib.util.find_spec("bitstring.bitstore_bitarray") is not None

    for pkg, rel in [
        ("utitools", "uti.csv"),
        ("textx", "textx.tx"),
        ("kernels", "_internals/python_depends.json"),
    ]:
        spec = importlib.util.find_spec(pkg)
        if spec is None or not spec.origin:
            continue  # optional in minimal test envs
        asset = Path(spec.origin).parent / rel
        assert asset.is_file(), f"Missing bundled asset: {asset}"


def test_iter_photos_extends_past_limit_to_avoid_splitting_burst(tmp_path: Path) -> None:
    # Photos b1..b4 are 5s apart (same burst); b5 is 2 hours later (separate session)
    burst_photos = [
        SimpleNamespace(
            uuid=f"b{i}",
            filename=f"B{i}.JPG",
            original_filename=f"B{i}.JPG",
            date=datetime(2026, 7, 1, 12, 0, i * 5),
            path=None,
            path_derivatives=[],
            intrash=False,
            hidden=False,
            shared=False,
            shared_library=False,
            syndicated=False,
            albums=[],
            import_info=None,
            exif_info=None,
        )
        for i in range(1, 5)
    ]
    burst_photos.append(
        SimpleNamespace(
            uuid="b5",
            filename="B5.JPG",
            original_filename="B5.JPG",
            date=datetime(2026, 7, 1, 15, 0, 0),
            path=None,
            path_derivatives=[],
            intrash=False,
            hidden=False,
            shared=False,
            shared_library=False,
            syndicated=False,
            albums=[],
            import_info=None,
            exif_info=None,
        )
    )

    class _BurstDB:
        def __init__(self, _path: str) -> None:
            pass

        def photos(self, **_kwargs):
            return burst_photos

    lib = tmp_path / "Photos Library.photoslibrary"
    lib.mkdir()
    adapter = ApplePhotosAdapter(lib)

    with patch.dict("sys.modules", {"osxphotos": SimpleNamespace(PhotosDB=_BurstDB)}):
        # limit=2 cuts mid-burst; with extend_for_time_gap_seconds=120 it includes b1..b4 and stops before b5
        uuids = [
            p.uuid
            for p in adapter.iter_photos(
                limit=2,
                sort_order="oldest",
                extend_for_time_gap_seconds=120.0,
            )
        ]
        assert uuids == ["b1", "b2", "b3", "b4"]

