"""Split universal + portrait burst ranker with within-group normalization and badges."""

from __future__ import annotations

from dataclasses import dataclass, field

from photodeclutter.models import PhotoRecord
from photodeclutter.scoring.features import PhotoFeatures

# Default hand-tuned weights (Phase 4 replaces/blends these with learned Bradley-Terry weights).
UNIVERSAL_DEFAULT_WEIGHTS: dict[str, float] = {
    "subject_sharpness": 0.24,
    "overall_sharpness": 0.14,
    "apple_aesthetic_score": 0.22,
    "exposure_balance": 0.10,
    "highlight_clip_pct": -0.08,
    "shadow_crush_pct": -0.06,
    "dynamic_range": 0.06,
    "noise_estimate": -0.08,
    "rule_of_thirds_x": 0.08,
    "edge_clearance_min": 0.06,
    "subject_bg_separation": 0.08,
    "bg_clutter_score": -0.05,
    "border_distraction_score": -0.05,
    "horizon_tilt_abs": -0.04,
    "saturation_balance": 0.04,
    "megapixels": 0.04,
    "is_raw": 0.02,
    "is_favorite": 0.35,
    "has_edits": 0.25,
    "in_user_albums": 0.10,
    "is_burst_keyframe": 0.08,
    "is_utility": -0.40,
}

# Active ONLY for portrait groups (never zero-padded into non-portrait scoring).
PORTRAIT_DEFAULT_WEIGHTS: dict[str, float] = {
    "eyes_open_min": 0.30,
    "eyes_open_mean": 0.10,
    "blink_penalty_nl": -0.45,
    "blink_fraction": -0.25,
    "eye_sharpness_min": 0.22,
    "face_sharpness_min": 0.14,
    "face_count_ratio": 0.32,
    "face_cutoff_penalty": -0.20,
    "headroom_score": 0.08,
    "group_overlap_penalty": -0.15,
    "smile_score_mean": 0.20,
    "laughter_score_mean": 0.14,
    "awkward_mouth_penalty": -0.12,
    "gaze_forward_score": 0.04,
    "all_looking_forward_min": 0.05,
    "lead_room_score": 0.05,
}


@dataclass(slots=True)
class RankedPhoto:
    """Ranking result for one photo inside a burst group."""

    photo_uuid: str
    rank_index: int  # 0 = recommended winner
    score: float
    universal_score: float
    portrait_score: float
    badges: list[str] = field(default_factory=list)


def _normalize_within_group(
    feature_dicts: list[dict[str, float]],
    keys: set[str],
) -> list[dict[str, float]]:
    """Min-max normalize continuous features inside the group (leaves binary flags intact)."""
    binary_keys = {
        "is_raw",
        "is_favorite",
        "has_edits",
        "in_user_albums",
        "is_burst_keyframe",
        "is_utility",
        "blink_penalty_nl",
        "blink_fraction",
        "face_count_ratio",
        "face_cutoff_penalty",
    }
    normed = [dict(d) for d in feature_dicts]
    for k in keys:
        if k in binary_keys:
            continue
        vals = [d[k] for d in feature_dicts if k in d]
        if len(vals) < 2:
            continue
        vmin, vmax = min(vals), max(vals)
        span = vmax - vmin
        if span < 1e-6:
            # No difference inside this burst -> neutral 0.5
            for nd in normed:
                if k in nd:
                    nd[k] = 0.5
        else:
            for nd, d in zip(normed, feature_dicts):
                if k in d:
                    nd[k] = (d[k] - vmin) / span
    return normed


def _dot(weights: dict[str, float], feats: dict[str, float]) -> float:
    return sum(w * feats[k] for k, w in weights.items() if k in feats)


def rank_group(
    photos: list[PhotoRecord],
    features_by_uuid: dict[str, PhotoFeatures],
    universal_weights: dict[str, float] | None = None,
    portrait_weights: dict[str, float] | None = None,
) -> tuple[str, list[RankedPhoto]]:
    """Rank all photos in a burst group using split universal + portrait scoring.

    Returns (photo_type, ranked_photos_sorted_best_first).
    """
    u_weights = universal_weights or UNIVERSAL_DEFAULT_WEIGHTS
    p_weights = portrait_weights or PORTRAIT_DEFAULT_WEIGHTS

    items = [features_by_uuid[p.uuid] for p in photos if p.uuid in features_by_uuid]
    if not items:
        return "unknown", []

    max_faces = max(it.face_count for it in items)
    photo_type = "portrait" if max_faces >= 1 else "non_portrait"

    u_raw = [dict(it.universal) for it in items]
    u_norm = _normalize_within_group(u_raw, set(u_weights.keys()))

    p_raw: list[dict[str, float]] = []
    if photo_type == "portrait":
        for it in items:
            pd = dict(it.portrait)
            # Every photo in a portrait group gets face_count_ratio relative to group max
            pd["face_count_ratio"] = float(it.face_count / max_faces) if max_faces > 0 else 1.0
            p_raw.append(pd)
        p_norm = _normalize_within_group(p_raw, set(p_weights.keys()))
    else:
        p_norm = [{} for _ in items]

    # Identify group sharpness & aesthetic leaders for human-readable badges
    best_sharp = max(it.universal.get("subject_sharpness", 0.0) for it in items)
    best_aes = max(it.universal.get("apple_aesthetic_score", 0.0) for it in items)

    ranked: list[RankedPhoto] = []
    for idx, it in enumerate(items):
        u_score = _dot(u_weights, u_norm[idx])
        p_score = _dot(p_weights, p_norm[idx]) if photo_type == "portrait" else 0.0
        total = u_score + p_score

        badges: list[str] = []
        if it.universal.get("is_favorite", 0.0) >= 0.5:
            badges.append("Favorite")
        if it.universal.get("has_edits", 0.0) >= 0.5:
            badges.append("Edited")
        if it.universal.get("is_burst_keyframe", 0.0) >= 0.5:
            badges.append("Burst pick")
        if it.is_utility:
            badges.append("Utility/clutter")
        if it.universal.get("subject_sharpness", 0.0) >= best_sharp - 1e-6 and len(items) > 1:
            badges.append("Sharpest")
        if (
            it.universal.get("apple_aesthetic_score", 0.0) >= best_aes - 1e-6
            and best_aes > 0.52
            and len(items) > 1
        ):
            badges.append("Top aesthetic")
        if it.universal.get("rule_of_thirds_x", 0.0) >= 0.78:
            badges.append("Rule of thirds")

        if photo_type == "portrait":
            if it.face_count < max_faces:
                diff = max_faces - it.face_count
                badges.append(f"Missing {diff} face{'s' if diff > 1 else ''}")
            elif it.portrait.get("blink_fraction", 0.0) > 0.0:
                badges.append("Blink detected")
            elif it.portrait.get("eyes_open_min", 0.0) >= 0.60:
                badges.append("Eyes open")
            if it.portrait.get("laughter_score_mean", 0.0) >= 0.30:
                badges.append("Laughter")

        ranked.append(
            RankedPhoto(
                photo_uuid=it.photo_uuid,
                rank_index=0,
                score=float(total),
                universal_score=float(u_score),
                portrait_score=float(p_score),
                badges=badges,
            )
        )

    ranked.sort(key=lambda r: r.score, reverse=True)
    for r_idx, entry in enumerate(ranked):
        entry.rank_index = r_idx

    return photo_type, ranked
