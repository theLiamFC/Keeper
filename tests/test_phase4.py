"""Offline tests for Phase 4 split Bradley-Terry preference learning."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from photodeclutter.scoring.preferences import (
    load_blended_weights,
    reset_preferences,
    train_preferences_from_db,
)
from photodeclutter.storage import DeclutterStore


def test_preference_learner_discovers_smile_and_candid_taste(tmp_path: Path) -> None:
    db_path = tmp_path / "prefs.db"
    prefs_path = tmp_path / "learned_preferences.json"

    with DeclutterStore(db_path):
        pass

    conn = sqlite3.connect(str(db_path))
    now = datetime.now(timezone.utc).isoformat()
    # Synthetic user: strongly prefers smiles AND candids (low gaze_forward) AND rule of thirds
    for i in range(40):
        w = {
            "rule_of_thirds_x": 0.9,
            "center_bias_x": 0.1,
            "subject_sharpness": 80.0 + (i % 5),
            "smile_score_mean": 0.9,
            "gaze_forward_score": 0.15,
            "eyes_open_min": 0.85,
        }
        l = {
            "rule_of_thirds_x": 0.2,
            "center_bias_x": 0.9,
            "subject_sharpness": 78.0 + (i % 5),
            "smile_score_mean": 0.2,
            "gaze_forward_score": 0.9,
            "eyes_open_min": 0.85,
        }
        conn.execute(
            """
            INSERT INTO preference_decisions (
                group_id, photo_type, is_vertical, winner_features_json, loser_features_json, reason_tag, created_at
            ) VALUES (?, 'portrait', 0, ?, ?, NULL, ?)
            """,
            (f"g-{i}", json.dumps(w), json.dumps(l), now),
        )
    conn.commit()
    conn.close()

    res = train_preferences_from_db(db_path, prefs_path=prefs_path)
    assert res["method"] == "bayesian_bradley_terry_laplace"
    assert res["total_decisions"] == 40
    assert res["portrait_decisions"] == 40
    assert res["universal_learned"]["rule_of_thirds_x"] > 0
    assert res["universal_learned"]["center_bias_x"] < 0
    assert res["portrait_learned"]["smile_score_mean"] > 0
    assert res["portrait_learned"]["gaze_forward_score"] < 0
    # Traits that varied in decisions should gain positive Bayesian confidence
    assert res["universal_confidence"]["rule_of_thirds_x"] > 0.05
    assert res["portrait_confidence"]["smile_score_mean"] > 0.05
    # Unobserved trait stays anchored at prior with near-zero confidence
    assert res["universal_confidence"]["horizon_tilt_abs"] < res["universal_confidence"]["rule_of_thirds_x"]

    u_w, p_w = load_blended_weights(prefs_path)
    assert "rule_of_thirds_x" in u_w
    assert "smile_score_mean" in p_w

    reset_preferences(prefs_path)
    assert not prefs_path.exists()
