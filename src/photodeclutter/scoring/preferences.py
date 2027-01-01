"""Privacy-preserving split preference learning (Bradley-Terry pairwise logistic regression).

Learns separate universal (all photos) and portrait (people photos) weight vectors
strictly from anonymized numerical feature differences — zero raw photos stored.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from photodeclutter.scoring.ranker import PORTRAIT_DEFAULT_WEIGHTS, UNIVERSAL_DEFAULT_WEIGHTS

DEFAULT_PREFS_PATH = Path("data/learned_preferences.json")

HUMAN_LABELS: dict[str, str] = {
    "subject_sharpness": "Subject sharpness",
    "overall_sharpness": "Overall sharpness",
    "apple_aesthetic_score": "Aesthetics",
    "exposure_balance": "Exposure balance",
    "highlight_clip_pct": "Blown highlights",
    "shadow_crush_pct": "Crushed shadows",
    "dynamic_range": "Dynamic range",
    "noise_estimate": "Noise / grain",
    "rule_of_thirds_x": "Rule of thirds (horizontal)",
    "center_bias_x": "Centered subject",
    "left_third_affinity": "Left-third placement",
    "right_third_affinity": "Right-third placement",
    "rule_of_thirds_y": "Rule of thirds (vertical)",
    "edge_clearance_min": "Edge clearance",
    "subject_bg_separation": "Subject/bg separation",
    "bg_clutter_score": "Background clutter",
    "border_distraction_score": "Border distractions",
    "horizon_tilt_abs": "Horizon tilt",
    "saturation_balance": "Color saturation balance",
    "warmth_wb_bias": "Warmth (white balance)",
    "megapixels": "Resolution (MP)",
    "is_raw": "RAW format",
    "is_favorite": "Favorited (heart)",
    "has_edits": "Already edited",
    "in_user_albums": "In user album",
    "is_burst_keyframe": "Burst keyframe",
    "is_utility": "Utility / clutter",
    "eyes_open_min": "Eyes open (worst face)",
    "eyes_open_mean": "Eyes open (average)",
    "blink_penalty_nl": "Blink dealbreaker",
    "blink_fraction": "Blink fraction",
    "eye_sharpness_min": "Eye sharpness",
    "face_sharpness_min": "Face sharpness",
    "face_count_ratio": "Everyone in frame",
    "face_cutoff_penalty": "Face edge cutoff",
    "headroom_score": "Headroom framing",
    "group_overlap_penalty": "Group overlap",
    "smile_score_mean": "Smiles",
    "awkward_mouth_penalty": "Mid-speech / open mouth",
    "gaze_forward_score": "Looking at camera (avg)",
    "all_looking_forward_min": "Everyone looking at camera",
    "lead_room_score": "Lead room direction",
}


def _fit_pairwise_logistic(
    deltas: np.ndarray,
    l2_reg: float = 1.5,
    lr: float = 0.25,
    steps: int = 400,
) -> np.ndarray:
    """Fit L2-regularized symmetric Bradley-Terry logistic regression (no intercept)."""
    if deltas.shape[0] == 0:
        return np.zeros(deltas.shape[1], dtype=np.float64)

    # Standardize each feature delta by its std so weights are comparable
    stds = np.std(deltas, axis=0)
    stds = np.where(stds < 1e-6, 1.0, stds)
    X = deltas / stds

    # Symmetric augmentation: (+delta -> 1) and (-delta -> 0)
    X_sym = np.vstack([X, -X])
    y_sym = np.concatenate([np.ones(X.shape[0]), np.zeros(X.shape[0])])

    n, d = X_sym.shape
    w = np.zeros(d, dtype=np.float64)

    for _ in range(steps):
        logits = np.clip(X_sym @ w, -20.0, 20.0)
        probs = 1.0 / (1.0 + np.exp(-logits))
        grad = (X_sym.T @ (probs - y_sym)) / n + (l2_reg / max(1, n)) * w
        w -= lr * grad

    # Rescale weight magnitude to match typical default weight range (~0..0.45)
    max_abs = float(np.max(np.abs(w)))
    if max_abs > 1e-6:
        w = w * (0.40 / max_abs)
    return w


def _train_model_for_keys(
    pairs: list[tuple[dict[str, float], dict[str, float]]],
    keys: list[str],
    default_weights: dict[str, float],
    blend_full_at: int = 60,
) -> tuple[dict[str, float], dict[str, float], float]:
    """Return (learned_weights, blended_weights, alpha)."""
    if len(pairs) < 5:
        return {}, dict(default_weights), 0.0

    rows = []
    for w_feat, l_feat in pairs:
        rows.append([float(w_feat.get(k, 0.0)) - float(l_feat.get(k, 0.0)) for k in keys])
    deltas = np.asarray(rows, dtype=np.float64)

    weights_arr = _fit_pairwise_logistic(deltas)
    learned = {k: round(float(weights_arr[i]), 4) for i, k in enumerate(keys)}
    alpha = min(1.0, len(pairs) / float(blend_full_at))

    blended: dict[str, float] = {}
    for k in keys:
        d_val = float(default_weights.get(k, 0.0))
        l_val = learned.get(k, 0.0)
        blended[k] = round((1.0 - alpha) * d_val + alpha * l_val, 4)

    return learned, blended, round(alpha, 3)


def train_preferences_from_db(
    db_path: Path | str,
    prefs_path: Path | str = DEFAULT_PREFS_PATH,
) -> dict[str, Any]:
    """Train split θ_universal and θ_portrait models from SQLite preference_decisions."""
    conn = sqlite3.connect(str(Path(db_path).expanduser()))
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            "SELECT photo_type, winner_features_json, loser_features_json FROM preference_decisions"
        ).fetchall()
    finally:
        conn.close()

    all_pairs: list[tuple[dict[str, float], dict[str, float]]] = []
    portrait_pairs: list[tuple[dict[str, float], dict[str, float]]] = []

    for r in rows:
        w_f = json.loads(r["winner_features_json"] or "{}")
        l_f = json.loads(r["loser_features_json"] or "{}")
        all_pairs.append((w_f, l_f))
        if r["photo_type"] == "portrait":
            portrait_pairs.append((w_f, l_f))

    # Include extra symmetric composition features so the model can learn left/right third vs center
    universal_keys = list(
        dict.fromkeys(
            list(UNIVERSAL_DEFAULT_WEIGHTS.keys())
            + ["center_bias_x", "left_third_affinity", "right_third_affinity", "rule_of_thirds_y", "warmth_wb_bias"]
        )
    )
    portrait_keys = list(PORTRAIT_DEFAULT_WEIGHTS.keys())

    u_learned, u_blended, u_alpha = _train_model_for_keys(
        all_pairs, universal_keys, UNIVERSAL_DEFAULT_WEIGHTS
    )
    p_learned, p_blended, p_alpha = _train_model_for_keys(
        portrait_pairs, portrait_keys, PORTRAIT_DEFAULT_WEIGHTS
    )

    payload: dict[str, Any] = {
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "total_decisions": len(all_pairs),
        "portrait_decisions": len(portrait_pairs),
        "non_portrait_decisions": len(all_pairs) - len(portrait_pairs),
        "universal_alpha": u_alpha,
        "portrait_alpha": p_alpha,
        "universal_learned": u_learned,
        "universal_blended": u_blended,
        "portrait_learned": p_learned,
        "portrait_blended": p_blended,
    }

    target = Path(prefs_path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(target)
    return payload


def load_preferences(prefs_path: Path | str = DEFAULT_PREFS_PATH) -> dict[str, Any] | None:
    target = Path(prefs_path).expanduser()
    if not target.is_file():
        return None
    try:
        return json.loads(target.read_text(encoding="utf-8"))
    except Exception:
        return None


def load_blended_weights(
    prefs_path: Path | str = DEFAULT_PREFS_PATH,
) -> tuple[dict[str, float], dict[str, float]]:
    """Return (universal_weights, portrait_weights) blending learned taste when available."""
    prefs = load_preferences(prefs_path)
    if not prefs:
        return dict(UNIVERSAL_DEFAULT_WEIGHTS), dict(PORTRAIT_DEFAULT_WEIGHTS)
    u = prefs.get("universal_blended") or dict(UNIVERSAL_DEFAULT_WEIGHTS)
    p = prefs.get("portrait_blended") or dict(PORTRAIT_DEFAULT_WEIGHTS)
    return u, p


def reset_preferences(prefs_path: Path | str = DEFAULT_PREFS_PATH) -> None:
    target = Path(prefs_path).expanduser()
    if target.is_file():
        target.unlink()
