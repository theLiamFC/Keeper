"""Privacy-preserving Bayesian Bradley-Terry preference learning (Laplace approximation).

Maintains a Gaussian posterior N(mu, Sigma) over separate universal (all photos) and
portrait (people photos) weight vectors, anchored on a prior centered at default weights.
Zero raw photos or crops are ever stored.
"""

from __future__ import annotations

import json
import math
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
    "laughter_score_mean": "Laughter",
    "awkward_mouth_penalty": "Mid-speech / open mouth",
    "gaze_forward_score": "Looking at camera (avg)",
    "all_looking_forward_min": "Everyone looking at camera",
    "lead_room_score": "Lead room direction",
}


def posterior_win_probability(
    delta: np.ndarray,
    mu: np.ndarray,
    cov: np.ndarray,
) -> float:
    """Bayesian predictive win probability P(w > l | D) via probit approximation."""
    mean = float(np.dot(mu, delta))
    var = max(0.0, float(delta @ cov @ delta))
    scale = math.sqrt(1.0 + (math.pi / 8.0) * var)
    z = max(-20.0, min(20.0, mean / scale))
    return 1.0 / (1.0 + math.exp(-z))


def _fit_bayesian_bradley_terry(
    deltas: np.ndarray,
    prior_mean: np.ndarray,
    prior_std: float = 0.50,
    noise_eps: float = 0.05,
    delta_clip: float = 3.0,
    steps: int = 30,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit robust Bayesian Bradley-Terry posterior N(mu, Sigma) via Newton-Raphson + Laplace.

    Includes:
      - Standardized delta clipping [-delta_clip, +delta_clip] against extreme feature outliers.
      - Symmetric label-noise tolerance (noise_eps) so misclassified blinks/labels don't distort weights.

    Returns (mu, stds, confidence_per_feature).
    """
    d = prior_mean.shape[0]
    prior_var = float(prior_std ** 2)
    prior_prec = np.eye(d, dtype=np.float64) / prior_var

    if deltas.shape[0] == 0:
        stds = np.full(d, prior_std, dtype=np.float64)
        return prior_mean.copy(), stds, np.zeros(d, dtype=np.float64)

    # Standardize using RMS magnitude so constant-delta features (e.g., always +0.7) stay properly scaled
    raw_rms = np.sqrt(np.mean(deltas ** 2, axis=0))
    scale = np.where(raw_rms < 1e-6, 1.0, raw_rms)
    X = np.clip(deltas / scale, -delta_clip, delta_clip)

    # Symmetric augmentation stabilizes finite-sample posteriors without bias
    X_sym = np.vstack([X, -X])
    y_sym = np.concatenate([np.ones(X.shape[0]), np.zeros(X.shape[0])])

    def _robust_grad_and_w(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        sig = 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))
        sig_prime = sig * (1.0 - sig)
        # Noisy probability: P(y=1|z) = (1 - eps) * sig + eps / 2
        p1 = (1.0 - noise_eps) * sig + 0.5 * noise_eps
        p_obs = np.where(y_sym > 0.5, p1, 1.0 - p1)
        sign = np.where(y_sym > 0.5, -1.0, 1.0)
        # Exact gradient wrt logit z: vanishes smoothly on extreme outlier contradictions
        g_z = sign * (1.0 - noise_eps) * sig_prime / np.maximum(p_obs, 1e-9)
        # Positive Gauss-Newton curvature keeps Hessian strictly positive-definite
        w_gn = np.maximum(1e-9, ((1.0 - noise_eps) * sig_prime) ** 2 / np.maximum(p1 * (1.0 - p1), 1e-9))
        return g_z, w_gn

    mu = prior_mean.copy()
    for _ in range(steps):
        g_z, w_diag = _robust_grad_and_w(X_sym @ mu)
        grad = 0.5 * (X_sym.T @ g_z) + prior_prec @ (mu - prior_mean)
        hess = 0.5 * (X_sym.T * w_diag) @ X_sym + prior_prec
        try:
            step = np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError:
            break
        mu -= 0.7 * step
        if float(np.max(np.abs(step))) < 1e-5:
            break

    # Final Laplace covariance: Sigma = H(mu)^{-1}
    _, w_diag = _robust_grad_and_w(X_sym @ mu)
    hess = 0.5 * (X_sym.T * w_diag) @ X_sym + prior_prec
    try:
        cov = np.linalg.inv(hess)
    except np.linalg.LinAlgError:
        cov = np.linalg.pinv(hess)

    post_vars = np.maximum(1e-9, np.diag(cov))
    post_stds = np.sqrt(post_vars)
    # Confidence = relative uncertainty reduction vs. prior (0 = uninformative, 1 = very certain)
    confidence = np.clip(1.0 - (post_stds / prior_std), 0.0, 1.0)
    return mu, post_stds, confidence


def _train_bayesian_model(
    pairs: list[tuple[dict[str, float], dict[str, float]]],
    keys: list[str],
    default_weights: dict[str, float],
    prior_std: float = 0.50,
) -> tuple[dict[str, float], dict[str, float], dict[str, float], float]:
    """Return (posterior_mean, posterior_std, confidence, avg_confidence)."""
    prior_mean = np.array([float(default_weights.get(k, 0.0)) for k in keys], dtype=np.float64)

    if len(pairs) < 3:
        return (
            {k: round(float(prior_mean[i]), 4) for i, k in enumerate(keys)},
            {k: round(prior_std, 4) for k in keys},
            {k: 0.0 for k in keys},
            0.0,
        )

    rows = [
        [float(w_f.get(k, 0.0)) - float(l_f.get(k, 0.0)) for k in keys]
        for w_f, l_f in pairs
    ]
    deltas = np.asarray(rows, dtype=np.float64)

    mu, stds, conf = _fit_bayesian_bradley_terry(deltas, prior_mean, prior_std=prior_std)
    mean_dict = {k: round(float(mu[i]), 4) for i, k in enumerate(keys)}
    std_dict = {k: round(float(stds[i]), 4) for i, k in enumerate(keys)}
    conf_dict = {k: round(float(conf[i]), 3) for i, k in enumerate(keys)}
    avg_conf = round(float(np.mean(conf)), 3)
    return mean_dict, std_dict, conf_dict, avg_conf


def train_preferences_from_db(
    db_path: Path | str,
    prefs_path: Path | str = DEFAULT_PREFS_PATH,
) -> dict[str, Any]:
    """Update split Bayesian Bradley-Terry posteriors from SQLite preference_decisions."""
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

    universal_keys = list(
        dict.fromkeys(
            list(UNIVERSAL_DEFAULT_WEIGHTS.keys())
            + [
                "center_bias_x",
                "left_third_affinity",
                "right_third_affinity",
                "rule_of_thirds_y",
                "warmth_wb_bias",
            ]
        )
    )
    portrait_keys = list(PORTRAIT_DEFAULT_WEIGHTS.keys())

    u_mu, u_std, u_conf, u_avg_conf = _train_bayesian_model(
        all_pairs, universal_keys, UNIVERSAL_DEFAULT_WEIGHTS
    )
    p_mu, p_std, p_conf, p_avg_conf = _train_bayesian_model(
        portrait_pairs, portrait_keys, PORTRAIT_DEFAULT_WEIGHTS
    )

    payload: dict[str, Any] = {
        "method": "bayesian_bradley_terry_laplace",
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "total_decisions": len(all_pairs),
        "portrait_decisions": len(portrait_pairs),
        "non_portrait_decisions": len(all_pairs) - len(portrait_pairs),
        # Compatibility with existing UI display
        "universal_alpha": u_avg_conf,
        "portrait_alpha": p_avg_conf,
        "universal_learned": u_mu,
        "universal_blended": u_mu,
        "universal_std": u_std,
        "universal_confidence": u_conf,
        "portrait_learned": p_mu,
        "portrait_blended": p_mu,
        "portrait_std": p_std,
        "portrait_confidence": p_conf,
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
    """Return posterior mean weights (automatically regularized toward prior defaults)."""
    prefs = load_preferences(prefs_path)
    if not prefs:
        return dict(UNIVERSAL_DEFAULT_WEIGHTS), dict(PORTRAIT_DEFAULT_WEIGHTS)
    u = prefs.get("universal_blended") or prefs.get("universal_learned") or dict(UNIVERSAL_DEFAULT_WEIGHTS)
    p = prefs.get("portrait_blended") or prefs.get("portrait_learned") or dict(PORTRAIT_DEFAULT_WEIGHTS)
    return u, p


def reset_preferences(prefs_path: Path | str = DEFAULT_PREFS_PATH) -> None:
    target = Path(prefs_path).expanduser()
    if target.is_file():
        target.unlink()
