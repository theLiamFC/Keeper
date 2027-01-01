"""Native macOS Apple Vision wrapper (runs on M1 Neural Engine, zero downloads)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(slots=True)
class FaceAnalysis:
    """Normalized top-left face metrics extracted from Apple Vision landmarks."""

    box: tuple[float, float, float, float]  # (x0, y0, x1, y1) in [0, 1] top-left origin
    eye_openness: float = 0.75  # [0, 1] normalized EAR proxy
    is_blink: bool = False
    mouth_openness: float = 0.0  # [0, 1] inner-lip opening ratio
    smile_proxy: float = 0.5  # [0, 1] outer-lip aspect/width proxy
    yaw: float = 0.0  # radians (0 = looking straight at camera)
    pitch: float = 0.0  # radians
    roll: float = 0.0  # radians
    left_eye_box: tuple[float, float, float, float] | None = None
    right_eye_box: tuple[float, float, float, float] | None = None


@dataclass(slots=True)
class VisionAnalysis:
    """Combined Apple Vision output for a single photo."""

    saliency_box: tuple[float, float, float, float] | None = None  # (x0, y0, x1, y1) top-left
    faces: list[FaceAnalysis] = field(default_factory=list)
    apple_aesthetic_score: float | None = None  # [0, 1] mapped from Vision [-1, 1]
    is_utility: bool = False
    available: bool = False


def _vision_box_to_topleft(bbox: Any) -> tuple[float, float, float, float]:
    """Convert Vision normalized CGRect (bottom-left origin) to (x0, y0, x1, y1) top-left."""
    x = float(bbox.origin.x)
    y = float(bbox.origin.y)
    w = float(bbox.size.width)
    h = float(bbox.size.height)
    x0 = max(0.0, min(1.0, x))
    x1 = max(0.0, min(1.0, x + w))
    y0 = max(0.0, min(1.0, 1.0 - (y + h)))
    y1 = max(0.0, min(1.0, 1.0 - y))
    return (x0, y0, x1, y1)


def _landmark_points(region: Any, face_box_bl: Any) -> np.ndarray | None:
    """Return normalized top-left (N, 2) points for a VNFaceLandmarkRegion2D."""
    if region is None:
        return None
    count = int(region.pointCount())
    if count < 3:
        return None
    pts = region.normalizedPoints()
    fx = float(face_box_bl.origin.x)
    fy = float(face_box_bl.origin.y)
    fw = float(face_box_bl.size.width)
    fh = float(face_box_bl.size.height)
    coords = np.empty((count, 2), dtype=np.float32)
    for i in range(count):
        p = pts[i]
        # Normalized inside face box (bottom-left) -> image normalized top-left
        coords[i, 0] = fx + float(p.x) * fw
        coords[i, 1] = 1.0 - (fy + float(p.y) * fh)
    return coords


def _region_ear(pts: np.ndarray | None) -> tuple[float | None, tuple[float, float, float, float] | None]:
    """Compute Eye Aspect Ratio proxy (height / width) and bounding box from eye contour points."""
    if pts is None or pts.shape[0] < 4:
        return None, None
    x0, y0 = float(pts[:, 0].min()), float(pts[:, 1].min())
    x1, y1 = float(pts[:, 0].max()), float(pts[:, 1].max())
    w = max(1e-5, x1 - x0)
    h = max(0.0, y1 - y0)
    ear = h / w
    return ear, (max(0.0, x0), max(0.0, y0), min(1.0, x1), min(1.0, y1))


def analyze_with_apple_vision(image_path: Path) -> VisionAnalysis:
    """Run saliency, face landmarks, and macOS 15+ aesthetics via Apple Vision on M1 ANE."""
    try:
        import Vision
        from Foundation import NSURL
    except ImportError:
        return VisionAnalysis(available=False)

    url = NSURL.fileURLWithPath_(str(image_path))
    handler = Vision.VNImageRequestHandler.alloc().initWithURL_options_(url, None)

    requests: list[Any] = []
    sal_req = Vision.VNGenerateAttentionBasedSaliencyImageRequest.alloc().init()
    face_req = Vision.VNDetectFaceLandmarksRequest.alloc().init()
    requests.extend([sal_req, face_req])

    aes_req = None
    if hasattr(Vision, "VNCalculateImageAestheticsScoresRequest"):
        aes_req = Vision.VNCalculateImageAestheticsScoresRequest.alloc().init()
        requests.append(aes_req)

    ok, err = handler.performRequests_error_(requests, None)
    if not ok:
        return VisionAnalysis(available=False)

    result = VisionAnalysis(available=True)

    # 1. Attention-based saliency box
    sal_obs = sal_req.results()
    if sal_obs and len(sal_obs) > 0:
        sal_objects = sal_obs[0].salientObjects()
        if sal_objects and len(sal_objects) > 0:
            # Take highest-confidence salient object
            best_obj = max(sal_objects, key=lambda o: float(o.confidence()))
            result.saliency_box = _vision_box_to_topleft(best_obj.boundingBox())

    # 2. Native macOS 15+ Image Aesthetics
    if aes_req is not None:
        aes_obs = aes_req.results()
        if aes_obs and len(aes_obs) > 0:
            obs = aes_obs[0]
            raw_score = float(obs.overallScore())  # typically in [-1, 1]
            result.apple_aesthetic_score = max(0.0, min(1.0, (raw_score + 1.0) * 0.5))
            result.is_utility = bool(obs.isUtility())

    # 3. Faces & landmarks
    face_obs = face_req.results()
    if face_obs:
        for fobs in face_obs:
            bbox_bl = fobs.boundingBox()
            box_tl = _vision_box_to_topleft(bbox_bl)
            yaw_val = float(fobs.yaw().doubleValue()) if fobs.yaw() is not None else 0.0
            pitch_val = float(fobs.pitch().doubleValue()) if fobs.pitch() is not None else 0.0
            roll_val = float(fobs.roll().doubleValue()) if fobs.roll() is not None else 0.0

            eye_openness = 0.75
            is_blink = False
            mouth_openness = 0.0
            smile_proxy = 0.5
            left_eye_box = None
            right_eye_box = None

            lm = fobs.landmarks()
            if lm is not None:
                l_pts = _landmark_points(lm.leftEye(), bbox_bl)
                r_pts = _landmark_points(lm.rightEye(), bbox_bl)
                l_ear, left_eye_box = _region_ear(l_pts)
                r_ear, right_eye_box = _region_ear(r_pts)
                ears = [e for e in (l_ear, r_ear) if e is not None]
                if ears:
                    # Typical open eye EAR ~ 0.25–0.42; blink/squint < 0.17
                    min_ear = min(ears)
                    eye_openness = max(0.0, min(1.0, (min_ear - 0.10) / 0.25))
                    is_blink = min_ear < 0.165

                inner_lips = _landmark_points(lm.innerLips(), bbox_bl)
                outer_lips = _landmark_points(lm.outerLips(), bbox_bl)
                if inner_lips is not None and inner_lips.shape[0] >= 4:
                    iw = max(1e-5, float(inner_lips[:, 0].max() - inner_lips[:, 0].min()))
                    ih = max(0.0, float(inner_lips[:, 1].max() - inner_lips[:, 1].min()))
                    # Large vertical gap relative to mouth width suggests mid-speech/open mouth
                    mouth_openness = max(0.0, min(1.0, (ih / iw) / 0.45))
                if outer_lips is not None and outer_lips.shape[0] >= 4:
                    ow = max(1e-5, float(outer_lips[:, 0].max() - outer_lips[:, 0].min()))
                    face_w = max(1e-5, box_tl[2] - box_tl[0])
                    width_score = max(0.0, min(1.0, ((ow / face_w) - 0.28) / 0.22))
                    # Lip corner upward curl proxy (top-left origin: smaller y = higher)
                    left_idx = int(np.argmin(outer_lips[:, 0]))
                    right_idx = int(np.argmax(outer_lips[:, 0]))
                    corner_y = 0.5 * (float(outer_lips[left_idx, 1]) + float(outer_lips[right_idx, 1]))
                    center_y = float(np.mean(outer_lips[:, 1]))
                    face_h = max(1e-5, box_tl[3] - box_tl[1])
                    curl_score = max(0.0, min(1.0, ((center_y - corner_y) / face_h + 0.01) / 0.045))
                    smile_proxy = 0.55 * width_score + 0.45 * curl_score

            result.faces.append(
                FaceAnalysis(
                    box=box_tl,
                    eye_openness=eye_openness,
                    is_blink=is_blink,
                    mouth_openness=mouth_openness,
                    smile_proxy=smile_proxy,
                    yaw=yaw_val,
                    pitch=pitch_val,
                    roll=roll_val,
                    left_eye_box=left_eye_box,
                    right_eye_box=right_eye_box,
                )
            )

    return result
