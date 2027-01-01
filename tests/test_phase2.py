"""Offline unit and integration tests for PhotoDeclutter Phase 2 scoring & ranking."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from photodeclutter.models import PhotoGroup, PhotoRecord
from photodeclutter.scoring.features import (
    PhotoFeatures,
    _symmetric_composition_features,
    extract_photo_features,
)
from photodeclutter.scoring.ranker import rank_group
from photodeclutter.storage import DeclutterStore


def test_rule_of_thirds_is_symmetric() -> None:
    left_third = _symmetric_composition_features((0.23, 0.25, 0.43, 0.75))  # cx=0.33
    right_third = _symmetric_composition_features((0.57, 0.25, 0.77, 0.75))  # cx=0.67
    center = _symmetric_composition_features((0.40, 0.25, 0.60, 0.75))  # cx=0.50

    assert left_third["rule_of_thirds_x"] > 0.98
    assert right_third["rule_of_thirds_x"] > 0.98
    assert center["rule_of_thirds_x"] < 0.55
    assert center["center_bias_x"] > 0.98
    assert left_third["left_third_affinity"] > right_third["left_third_affinity"]
    assert right_third["right_third_affinity"] > left_third["right_third_affinity"]


def test_sharp_image_beats_blurred_image(tmp_path: Path) -> None:
    # Build a crisp checkerboard pattern vs Gaussian-blurred copy
    arr = np.zeros((256, 256, 3), dtype=np.uint8)
    for y in range(0, 256, 16):
        for x in range(0, 256, 16):
            if ((x // 16) + (y // 16)) % 2 == 0:
                arr[y : y + 16, x : x + 16] = [230, 230, 230]
            else:
                arr[y : y + 16, x : x + 16] = [25, 25, 25]

    sharp_path = tmp_path / "sharp.png"
    blur_path = tmp_path / "blur.png"
    sharp_img = Image.fromarray(arr)
    sharp_img.save(sharp_path)
    sharp_img.filter(ImageFilter.GaussianBlur(radius=4)).save(blur_path)

    p_sharp = PhotoRecord("s1", "folder", "sharp.png", datetime(2026, 7, 1), path=sharp_path)
    p_blur = PhotoRecord("b1", "folder", "blur.png", datetime(2026, 7, 1), path=blur_path)

    f_sharp = extract_photo_features(p_sharp, use_vision=False)
    f_blur = extract_photo_features(p_blur, use_vision=False)

    assert f_sharp.universal["overall_sharpness"] > f_blur.universal["overall_sharpness"] * 5

    photo_type, ranked = rank_group([p_sharp, p_blur], {"s1": f_sharp, "b1": f_blur})
    assert photo_type == "non_portrait"
    assert ranked[0].photo_uuid == "s1"
    assert ranked[0].portrait_score == 0.0
    assert "Sharpest" in ranked[0].badges


def test_portrait_split_penalizes_blink_and_missing_face() -> None:
    photos = [
        PhotoRecord("good", "folder", "good.jpg", datetime(2026, 7, 1)),
        PhotoRecord("blink", "folder", "blink.jpg", datetime(2026, 7, 1)),
        PhotoRecord("missing", "folder", "missing.jpg", datetime(2026, 7, 1)),
    ]
    base_u = {
        "subject_sharpness": 100.0,
        "overall_sharpness": 100.0,
        "apple_aesthetic_score": 0.6,
        "exposure_balance": 0.8,
        "highlight_clip_pct": 0.01,
        "shadow_crush_pct": 0.01,
        "dynamic_range": 0.7,
        "noise_estimate": 0.1,
        "rule_of_thirds_x": 0.8,
        "edge_clearance_min": 0.1,
        "subject_bg_separation": 2.0,
        "bg_clutter_score": 0.2,
        "border_distraction_score": 0.1,
        "horizon_tilt_abs": 0.0,
        "saturation_balance": 0.8,
        "megapixels": 24.0,
        "is_raw": 0.0,
        "is_favorite": 0.0,
        "has_edits": 0.0,
        "in_user_albums": 0.0,
        "is_burst_keyframe": 0.0,
        "is_utility": 0.0,
    }
    feats = {
        "good": PhotoFeatures(
            "good",
            dict(base_u),
            {
                "eyes_open_min": 0.90,
                "eyes_open_mean": 0.92,
                "blink_fraction": 0.0,
                "blink_penalty_nl": 0.01,
                "eye_sharpness_min": 90.0,
                "face_sharpness_min": 95.0,
                "face_cutoff_penalty": 0.0,
                "headroom_score": 1.0,
                "group_overlap_penalty": 0.0,
                "smile_score_mean": 0.8,
                "awkward_mouth_penalty": 0.05,
                "gaze_forward_score": 0.9,
                "all_looking_forward_min": 0.85,
                "lead_room_score": 0.9,
            },
            face_count=2,
        ),
        "blink": PhotoFeatures(
            "blink",
            {**base_u, "subject_sharpness": 115.0},  # slightly sharper, BUT one blink!
            {
                "eyes_open_min": 0.10,
                "eyes_open_mean": 0.50,
                "blink_fraction": 0.5,
                "blink_penalty_nl": 0.81,
                "eye_sharpness_min": 92.0,
                "face_sharpness_min": 96.0,
                "face_cutoff_penalty": 0.0,
                "headroom_score": 1.0,
                "group_overlap_penalty": 0.0,
                "smile_score_mean": 0.8,
                "awkward_mouth_penalty": 0.05,
                "gaze_forward_score": 0.9,
                "all_looking_forward_min": 0.85,
                "lead_room_score": 0.9,
            },
            face_count=2,
        ),
        "missing": PhotoFeatures(
            "missing",
            dict(base_u),
            {
                "eyes_open_min": 0.90,
                "eyes_open_mean": 0.90,
                "blink_fraction": 0.0,
                "blink_penalty_nl": 0.01,
                "eye_sharpness_min": 90.0,
                "face_sharpness_min": 95.0,
                "face_cutoff_penalty": 0.0,
                "headroom_score": 1.0,
                "group_overlap_penalty": 0.0,
                "smile_score_mean": 0.8,
                "awkward_mouth_penalty": 0.05,
                "gaze_forward_score": 0.9,
                "all_looking_forward_min": 0.85,
                "lead_room_score": 0.9,
            },
            face_count=1,
        ),
    }

    photo_type, ranked = rank_group(photos, feats)
    assert photo_type == "portrait"
    assert ranked[0].photo_uuid == "good"
    by_id = {r.photo_uuid: r for r in ranked}
    assert "Eyes open" in by_id["good"].badges
    assert "Blink detected" in by_id["blink"].badges
    assert "Missing 1 face" in by_id["missing"].badges


def test_storage_persists_features_and_rankings(tmp_path: Path) -> None:
    db_path = tmp_path / "phase2.db"
    p1 = PhotoRecord("u1", "folder", "u1.jpg", datetime(2026, 7, 1))
    p2 = PhotoRecord("u2", "folder", "u2.jpg", datetime(2026, 7, 1))
    grp = PhotoGroup("grp-1", ["u1", "u2"], p1.timestamp, p2.timestamp, 0.95, 0.95, 0.95)
    f1 = PhotoFeatures("u1", {"overall_sharpness": 50.0, "apple_aesthetic_score": 0.7})
    f2 = PhotoFeatures("u2", {"overall_sharpness": 10.0, "apple_aesthetic_score": 0.4})

    with DeclutterStore(db_path) as store:
        store.upsert_photos([p1, p2])
        store.replace_groups([grp])
        store.save_photo_features([f1, f2])
        loaded = store.load_photo_features()
        assert set(loaded.keys()) == {"u1", "u2"}
        photo_type, ranked = rank_group([p1, p2], loaded)
        store.update_group_rankings("grp-1", photo_type, ranked)
        groups = store.list_groups()
        assert groups[0]["photo_type"] == "non_portrait"
