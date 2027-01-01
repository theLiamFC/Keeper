"""Universal and portrait feature extraction (pure NumPy/Pillow + Apple Vision)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from photodeclutter.models import PhotoRecord
from photodeclutter.scoring.apple_vision import FaceAnalysis, VisionAnalysis, analyze_with_apple_vision


@dataclass(slots=True)
class PhotoFeatures:
    """Extracted numerical features for a single photo (never stores raw image bytes)."""

    photo_uuid: str
    universal: dict[str, float]
    portrait: dict[str, float] = field(default_factory=dict)  # empty if no faces detected
    face_count: int = 0
    is_utility: bool = False
    is_vertical: bool = False
    width: int = 0
    height: int = 0


def _ensure_heif() -> None:
    try:
        from pillow_heif import register_heif_opener

        register_heif_opener()
    except Exception:
        pass


def _laplacian_variance(gray: np.ndarray) -> float:
    """Fast 4-neighbor Laplacian variance (higher = sharper)."""
    if gray.shape[0] < 3 or gray.shape[1] < 3:
        return 0.0
    lap = (
        -4.0 * gray[1:-1, 1:-1]
        + gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
    )
    return float(np.var(lap))


def _crop_normalized(arr: np.ndarray, box: tuple[float, float, float, float]) -> np.ndarray:
    h, w = arr.shape[:2]
    x0 = max(0, min(w - 1, int(box[0] * w)))
    x1 = max(x0 + 1, min(w, int(box[2] * w)))
    y0 = max(0, min(h - 1, int(box[1] * h)))
    y1 = max(y0 + 1, min(h, int(box[3] * h)))
    return arr[y0:y1, x0:x1]


def _box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    if inter <= 0.0:
        return 0.0
    area_a = max(1e-8, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1e-8, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / (area_a + area_b - inter)


def _symmetric_composition_features(box: tuple[float, float, float, float]) -> dict[str, float]:
    """Symmetric framing metrics so linear preference models learn left/right third vs center."""
    x0, y0, x1, y1 = box
    cx = (x0 + x1) * 0.5
    cy = (y0 + y1) * 0.5
    dist_left_third = abs(cx - (1.0 / 3.0))
    dist_right_third = abs(cx - (2.0 / 3.0))
    rule_of_thirds_x = max(0.0, 1.0 - min(dist_left_third, dist_right_third) / (1.0 / 3.0))
    left_third_affinity = max(0.0, 1.0 - dist_left_third / (1.0 / 3.0))
    right_third_affinity = max(0.0, 1.0 - dist_right_third / (1.0 / 3.0))
    center_bias_x = max(0.0, 1.0 - abs(cx - 0.5) / 0.5)

    dist_y_third = min(abs(cy - (1.0 / 3.0)), abs(cy - (2.0 / 3.0)))
    rule_of_thirds_y = max(0.0, 1.0 - dist_y_third / (1.0 / 3.0))
    edge_clearance_min = min(x0, y0, 1.0 - x1, 1.0 - y1)
    subject_area_ratio = max(0.0, min(1.0, (x1 - x0) * (y1 - y0)))

    return {
        "rule_of_thirds_x": float(rule_of_thirds_x),
        "center_bias_x": float(center_bias_x),
        "left_third_affinity": float(left_third_affinity),
        "right_third_affinity": float(right_third_affinity),
        "rule_of_thirds_y": float(rule_of_thirds_y),
        "edge_clearance_min": float(max(0.0, edge_clearance_min)),
        "subject_area_ratio": float(subject_area_ratio),
    }


def _estimate_horizon_tilt(gray: np.ndarray) -> float:
    """Fast gradient-orientation deviation (0..1, 0 = level) for horizontal edges."""
    if gray.shape[0] < 16 or gray.shape[1] < 16:
        return 0.0
    gx = gray[1:-1, 2:] - gray[1:-1, :-2]
    gy = gray[2:, 1:-1] - gray[:-2, 1:-1]
    mag = np.hypot(gx, gy)
    strong = mag > np.percentile(mag, 90)
    if not np.any(strong):
        return 0.0
    angles = np.degrees(np.arctan2(gy[strong], gx[strong]))
    # Horizontal edges have gradient angle near +-90 deg -> tilt from vertical
    deviations = np.abs(np.abs(angles) - 90.0)
    near_horiz = deviations[deviations < 20.0]
    if near_horiz.size < 10:
        return 0.0
    return float(min(1.0, float(np.median(near_horiz)) / 15.0))


def _estimate_noise(gray: np.ndarray) -> float:
    """Estimate high-frequency noise using flat (low-gradient) patches (0..1, higher = noisier)."""
    if gray.shape[0] < 16 or gray.shape[1] < 16:
        return 0.0
    gx = np.abs(gray[1:-1, 2:] - gray[1:-1, :-2])
    gy = np.abs(gray[2:, 1:-1] - gray[:-2, 1:-1])
    grad = gx + gy
    thresh = np.percentile(grad, 30)
    flat_mask = grad <= thresh
    if np.count_nonzero(flat_mask) < 20:
        return 0.0
    lap = np.abs(
        -4.0 * gray[1:-1, 1:-1]
        + gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
    )
    sigma_est = float(np.median(lap[flat_mask]))
    return max(0.0, min(1.0, sigma_est / 18.0))


def _compute_portrait_features(
    gray: np.ndarray,
    faces: list[FaceAnalysis],
) -> dict[str, float]:
    """Compute portrait-only features from Apple Vision faces + landmarks."""
    if not faces:
        return {}

    eye_open_vals = [f.eye_openness for f in faces]
    eyes_open_min = float(min(eye_open_vals))
    eyes_open_mean = float(sum(eye_open_vals) / len(eye_open_vals))
    blink_count = sum(1 for f in faces if f.is_blink)
    blink_fraction = float(blink_count / len(faces))
    # Non-linear squared penalty so severe blinks behave as dealbreakers
    blink_penalty_nl = float((1.0 - eyes_open_min) ** 2)

    face_sharps: list[float] = []
    eye_sharps: list[float] = []
    cutoff_hits = 0
    headroom_scores: list[float] = []
    gaze_scores: list[float] = []
    lead_room_scores: list[float] = []

    for f in faces:
        crop = _crop_normalized(gray, f.box)
        face_sharps.append(_laplacian_variance(crop))

        e_vals = []
        for ebox in (f.left_eye_box, f.right_eye_box):
            if ebox is not None:
                # Expand slightly around eye for reliable Laplacian focus measure
                pad = 0.015
                eb = (
                    max(0.0, ebox[0] - pad),
                    max(0.0, ebox[1] - pad),
                    min(1.0, ebox[2] + pad),
                    min(1.0, ebox[3] + pad),
                )
                e_vals.append(_laplacian_variance(_crop_normalized(gray, eb)))
        eye_sharps.append(float(np.mean(e_vals)) if e_vals else face_sharps[-1])

        x0, y0, x1, y1 = f.box
        if x0 < 0.015 or y0 < 0.015 or x1 > 0.985 or y1 > 0.985:
            cutoff_hits += 1

        # Ideal headroom above top of face box ~ 0.08–0.22 of frame height
        if y0 < 0.04:
            headroom_scores.append(max(0.0, y0 / 0.04))
        elif y0 <= 0.25:
            headroom_scores.append(1.0)
        else:
            headroom_scores.append(max(0.0, 1.0 - (y0 - 0.25) / 0.45))

        # Head pose closeness to camera (yaw/pitch in radians)
        angle_dev = math.hypot(f.yaw, f.pitch)
        gaze_scores.append(max(0.0, 1.0 - angle_dev / 0.9))

        # Lead room: positive if face sits off-center and turns toward open frame space
        cx = (x0 + x1) * 0.5
        if abs(cx - 0.5) < 0.08:
            lead_room_scores.append(0.5)
        elif cx < 0.5:
            # On left third, positive yaw turns right (toward open space)
            lead_room_scores.append(1.0 if f.yaw >= -0.05 else 0.0)
        else:
            lead_room_scores.append(1.0 if f.yaw <= 0.05 else 0.0)

    # Overlap / occlusion among multiple faces
    max_iou = 0.0
    for i in range(len(faces)):
        for j in range(i + 1, len(faces)):
            max_iou = max(max_iou, _box_iou(faces[i].box, faces[j].box))

    return {
        "eyes_open_min": eyes_open_min,
        "eyes_open_mean": eyes_open_mean,
        "blink_fraction": blink_fraction,
        "blink_penalty_nl": blink_penalty_nl,
        "face_sharpness_min": float(min(face_sharps)),
        "eye_sharpness_min": float(min(eye_sharps)),
        "face_cutoff_penalty": float(cutoff_hits / len(faces)),
        "headroom_score": float(sum(headroom_scores) / len(headroom_scores)),
        "group_overlap_penalty": float(min(1.0, max_iou / 0.25)),
        "smile_score_mean": float(sum(f.smile_proxy for f in faces) / len(faces)),
        "laughter_score_mean": float(sum(f.smile_proxy * f.mouth_openness for f in faces) / len(faces)),
        # Only penalize open mouth as mid-speech when NOT smiling (avoids penalizing big laughs!)
        "awkward_mouth_penalty": float(
            max((f.mouth_openness for f in faces if f.smile_proxy < 0.45), default=0.0)
        ),
        "gaze_forward_score": float(sum(gaze_scores) / len(gaze_scores)),
        "all_looking_forward_min": float(min(gaze_scores)),
        "lead_room_score": float(sum(lead_room_scores) / len(lead_room_scores)),
        "raw_face_count": float(len(faces)),
    }


def extract_photo_features(
    photo: PhotoRecord,
    image_path: Path | None = None,
    use_vision: bool = True,
    max_analysis_dim: int = 1024,
) -> PhotoFeatures:
    """Extract universal + optional portrait features for a single photo."""
    _ensure_heif()
    target = image_path or photo.best_preview_path
    if target is None or not target.exists():
        return PhotoFeatures(
            photo_uuid=photo.uuid,
            universal={"apple_aesthetic_score": 0.5},
            is_vertical=bool(photo.is_vertical),
            width=photo.width or 0,
            height=photo.height or 0,
        )

    vision = analyze_with_apple_vision(target) if use_vision else VisionAnalysis(available=False)

    with Image.open(target) as raw_img:
        img = ImageOps.exif_transpose(raw_img).convert("RGB")
        orig_w, orig_h = img.size
        # Downscale cleanly for fast, consistent sharpness/noise/tone metrics on M1
        if max(orig_w, orig_h) > max_analysis_dim:
            img.thumbnail((max_analysis_dim, max_analysis_dim), Image.Resampling.LANCZOS)
        rgb = np.asarray(img, dtype=np.float32)

    gray = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    h, w = gray.shape

    # Determine primary subject anchor box: union of faces -> saliency box -> center fallback
    if vision.faces:
        fx0 = min(f.box[0] for f in vision.faces)
        fy0 = min(f.box[1] for f in vision.faces)
        fx1 = max(f.box[2] for f in vision.faces)
        fy1 = max(f.box[3] for f in vision.faces)
        subject_box = (fx0, fy0, fx1, fy1)
    elif vision.saliency_box is not None:
        subject_box = vision.saliency_box
    else:
        subject_box = (0.25, 0.25, 0.75, 0.75)

    comp = _symmetric_composition_features(subject_box)

    overall_sharpness = _laplacian_variance(gray)
    subj_crop = _crop_normalized(gray, subject_box)
    subject_sharpness = _laplacian_variance(subj_crop)

    # Background mask outside subject box
    bg_mask = np.ones((h, w), dtype=bool)
    sx0, sx1 = max(0, int(subject_box[0] * w)), min(w, int(subject_box[2] * w))
    sy0, sy1 = max(0, int(subject_box[1] * h)), min(h, int(subject_box[3] * h))
    bg_mask[sy0:sy1, sx0:sx1] = False

    if np.count_nonzero(bg_mask) > 50 and h >= 4 and w >= 4:
        lap_full = np.abs(
            -4.0 * gray[1:-1, 1:-1]
            + gray[:-2, 1:-1]
            + gray[2:, 1:-1]
            + gray[1:-1, :-2]
            + gray[1:-1, 2:]
        )
        bg_inner = bg_mask[1:-1, 1:-1]
        bg_sharp_proxy = float(np.var(lap_full[bg_inner])) if np.any(bg_inner) else overall_sharpness
        bg_clutter = float(min(1.0, float(np.mean(lap_full[bg_inner])) / 22.0)) if np.any(bg_inner) else 0.0
    else:
        bg_sharp_proxy = overall_sharpness
        bg_clutter = 0.0

    subject_bg_separation = float(subject_sharpness / (bg_sharp_proxy + 1e-3))

    # Border distraction (outer 6% frame edge energy)
    bw = max(2, int(w * 0.06))
    bh = max(2, int(h * 0.06))
    border_mask = np.zeros((h, w), dtype=bool)
    border_mask[:bh, :] = True
    border_mask[-bh:, :] = True
    border_mask[:, :bw] = True
    border_mask[:, -bw:] = True
    gx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
    gy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))
    edge_mag = gx + gy
    border_distraction = float(min(1.0, float(np.mean(edge_mag[border_mask])) / 40.0))

    # Exposure, clipping, dynamic range
    mean_lum = float(np.mean(gray)) / 255.0
    exposure_balance = max(0.0, 1.0 - abs(mean_lum - 0.50) / 0.50)
    highlight_clip_pct = float(np.mean(gray >= 250.0))
    shadow_crush_pct = float(np.mean(gray <= 5.0))
    p5, p95 = np.percentile(gray, [5, 95])
    dynamic_range = float((p95 - p5) / 255.0)

    # Color saturation balance & white-balance warmth bias
    c_max = rgb.max(axis=2)
    c_min = rgb.min(axis=2)
    sat = np.where(c_max > 1.0, (c_max - c_min) / (c_max + 1e-5), 0.0)
    mean_sat = float(np.mean(sat))
    saturation_balance = max(0.0, 1.0 - abs(mean_sat - 0.32) / 0.35)
    warmth_wb_bias = float((np.mean(rgb[:, :, 0]) - np.mean(rgb[:, :, 2])) / 255.0)

    noise_est = _estimate_noise(gray)
    horizon_tilt = _estimate_horizon_tilt(gray)

    megapixels = float((photo.width or orig_w) * (photo.height or orig_h)) / 1_000_000.0
    apple_aes = vision.apple_aesthetic_score if vision.apple_aesthetic_score is not None else 0.5

    universal: dict[str, float] = {
        **comp,
        "horizon_tilt_abs": horizon_tilt,
        "overall_sharpness": overall_sharpness,
        "subject_sharpness": subject_sharpness,
        "subject_bg_separation": min(10.0, subject_bg_separation),
        "bg_clutter_score": bg_clutter,
        "border_distraction_score": border_distraction,
        "noise_estimate": noise_est,
        "exposure_balance": exposure_balance,
        "highlight_clip_pct": highlight_clip_pct,
        "shadow_crush_pct": shadow_crush_pct,
        "dynamic_range": dynamic_range,
        "saturation_balance": saturation_balance,
        "warmth_wb_bias": warmth_wb_bias,
        "apple_aesthetic_score": apple_aes,
        "megapixels": megapixels,
        "is_raw": 1.0 if photo.is_raw else 0.0,
        "is_favorite": 1.0 if photo.is_favorite else 0.0,
        "has_edits": 1.0 if photo.has_edits else 0.0,
        "in_user_albums": 1.0 if photo.in_user_albums else 0.0,
        "is_burst_keyframe": 1.0 if photo.is_burst_keyframe else 0.0,
        "is_utility": 1.0 if vision.is_utility else 0.0,
    }

    portrait = _compute_portrait_features(gray, vision.faces)

    return PhotoFeatures(
        photo_uuid=photo.uuid,
        universal=universal,
        portrait=portrait,
        face_count=len(vision.faces),
        is_utility=vision.is_utility,
        is_vertical=orig_h > orig_w,
        width=photo.width or orig_w,
        height=photo.height or orig_h,
    )
