"""Offline tests for PhotoDeclutter Phase 3 web API, staging, swap, and dry-run deletion."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from photodeclutter.models import PhotoGroup, PhotoRecord
from photodeclutter.scoring.features import PhotoFeatures
from photodeclutter.scoring.ranker import rank_group
from photodeclutter.storage import DeclutterStore
from photodeclutter.web.app import create_app


def _seed_db(tmp_path: Path) -> Path:
    db_path = tmp_path / "phase3.db"
    img1 = tmp_path / "w.jpg"
    img2 = tmp_path / "r.jpg"
    Image.new("RGB", (80, 60), (100, 180, 100)).save(img1)
    Image.new("RGB", (80, 60), (180, 100, 100)).save(img2)

    t0 = datetime(2026, 7, 1, 12, 0, 0)
    p1 = PhotoRecord("w1", "folder", "w.jpg", t0, path=img1, file_size=500_000)
    p2 = PhotoRecord("r1", "folder", "r.jpg", t0, path=img2, file_size=400_000)
    grp = PhotoGroup("grp-1", ["w1", "r1"], t0, t0, 0.95, 0.95, 0.95, estimated_reclaimable_bytes=400_000)
    f1 = PhotoFeatures("w1", {"overall_sharpness": 100.0, "apple_aesthetic_score": 0.8})
    f2 = PhotoFeatures("r1", {"overall_sharpness": 20.0, "apple_aesthetic_score": 0.3})

    with DeclutterStore(db_path) as store:
        store.upsert_photos([p1, p2])
        store.replace_groups([grp])
        store.save_photo_features([f1, f2])
        ptype, ranked = rank_group([p1, p2], {"w1": f1, "r1": f2})
        store.update_group_rankings("grp-1", ptype, ranked)

    return db_path


def test_web_review_staging_swap_and_dry_run_delete(tmp_path: Path) -> None:
    db_path = _seed_db(tmp_path)
    app = create_app(db_path=db_path)
    client = TestClient(app)

    # Serve UI HTML
    assert client.get("/").status_code == 200
    assert client.get("/api/image/w1?size=200").status_code == 200

    # List pending group and detail
    groups = client.get("/api/groups?status=pending").json()
    assert len(groups) == 1
    detail = client.get("/api/groups/grp-1").json()
    assert detail["photos"][0]["uuid"] == "w1"

    # Decide: keep w1, stage r1
    res = client.post(
        "/api/groups/grp-1/decide",
        json={"winner_uuids": ["w1"], "reject_uuids": ["r1"]},
    )
    assert res.status_code == 200
    assert res.json()["stats"]["staged_rejects"] == 1
    assert res.json()["stats"]["preference_decisions"] == 1

    # Side-by-side verification pair exists
    pairs = client.get("/api/staging").json()
    assert len(pairs) == 1
    pair_id = pairs[0]["id"]
    assert pairs[0]["winner"]["uuid"] == "w1"
    assert pairs[0]["reject"]["uuid"] == "r1"

    # Swap winner with optional reason tag -> logs corrected preference!
    swapped = client.post(f"/api/staging/{pair_id}/swap", json={"reason_tag": "Framing"})
    assert swapped.status_code == 200
    assert swapped.json()["swapped"]["winner_uuid"] == "r1"
    assert swapped.json()["stats"]["preference_decisions"] == 2

    # Dry-run delete should succeed without removing the file
    dry = client.post("/api/staging/commit-delete", json={"dry_run": True})
    assert dry.status_code == 200
    assert dry.json()["ok"] is True
    assert dry.json()["count"] == 1
    assert (tmp_path / "w.jpg").exists()
    assert (tmp_path / "r.jpg").exists()

    # Keep both removes from staging cleanly
    kept = client.post(f"/api/staging/{pair_id}/keep")
    assert kept.status_code == 200
    assert client.get("/api/staging").json() == []


def test_delete_all_stages_without_winner(tmp_path: Path) -> None:
    db_path = _seed_db(tmp_path)
    app = create_app(db_path=db_path)
    client = TestClient(app)

    res = client.post(
        "/api/groups/grp-1/decide",
        json={"winner_uuids": [], "reject_uuids": ["w1", "r1"], "reason_tag": "AllBad"},
    )
    assert res.status_code == 200
    assert res.json()["stats"]["staged_rejects"] == 2
    # Should NOT log bogus preference pairs when there is no winner
    assert res.json()["stats"]["preference_decisions"] == 0

    pairs = client.get("/api/staging").json()
    assert len(pairs) == 2
    assert all(p["winner"] is None for p in pairs)
    assert {p["reject"]["uuid"] for p in pairs} == {"w1", "r1"}


def test_lifetime_stats_persist_across_calls(tmp_path: Path) -> None:
    from photodeclutter.lifetime import load_lifetime_stats, record_lifetime_deletion

    stats_file = tmp_path / "lifetime_stats.json"
    record_lifetime_deletion(3, 12_500_000, path=stats_file)
    record_lifetime_deletion(2, 7_500_000, path=stats_file)
    loaded = load_lifetime_stats(stats_file)
    assert loaded["total_deleted_photos"] == 5
    assert loaded["total_deleted_bytes"] == 20_000_000
    assert len(loaded["history"]) == 2


def test_reviewed_photos_are_remembered_across_rescans(tmp_path: Path) -> None:
    db_path = _seed_db(tmp_path)
    with DeclutterStore(db_path) as store:
        store.stage_group_decision("grp-1", winner_uuids=["w1"], reject_uuids=["r1"])
        done = store.get_reviewed_uuids()
        assert "w1" in done
        assert "r1" not in done  # still staged, not deleted/kept yet
        # Even after replacing groups, w1 stays remembered!
        store.replace_groups([])
        assert "w1" in store.get_reviewed_uuids()
