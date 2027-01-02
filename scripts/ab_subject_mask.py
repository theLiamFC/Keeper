"""A/B experiment: Global DINOv2 vs. Apple Vision Foreground-Masked DINOv2.

Evaluates pairwise similarity on labeled ground-truth groups in experiments/subject_ab/labels.json.
Saves subject-cutout previews to experiments/subject_ab/_masks/ so masks can be inspected visually.

Usage:
    PYTHONPATH=src .venv/bin/python scripts/ab_subject_mask.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from photodeclutter.embeddings import create_embedder

ROOT = Path("experiments/subject_ab")
LABELS_PATH = ROOT / "labels.json"
MASKS_DIR = ROOT / "_masks"


def _apply_vision_foreground_mask(
    img_path: Path,
    bg_rgb: tuple[int, int, int] = (128, 128, 128),
    pad_frac: float = 0.08,
    max_side: int = 768,
) -> tuple[Image.Image, Image.Image, bool]:
    """Use Apple Vision VNGenerateForegroundInstanceMaskRequest (macOS 14+) to isolate the subject(s).

    Downscales to `max_side` before masking so processing is ~10-20x faster with identical
    quality for DINOv2 embeddings. Returns (global_rgb, masked_rgb, mask_ok).
    """
    import io
    import Quartz
    import Vision
    from Foundation import NSData

    with Image.open(img_path) as raw:
        img = ImageOps.exif_transpose(raw).convert("RGB")
        img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        w, h = img.size

    buf_io = io.BytesIO()
    img.save(buf_io, format="JPEG", quality=90)
    raw_bytes = buf_io.getvalue()
    ns_data = NSData.dataWithBytes_length_(raw_bytes, len(raw_bytes))

    handler = Vision.VNImageRequestHandler.alloc().initWithData_options_(ns_data, None)
    req = Vision.VNGenerateForegroundInstanceMaskRequest.alloc().init()
    ok, err = handler.performRequests_error_([req], None)
    results = req.results() if ok else None
    if not results:
        return img, img, False

    obs = results[0]
    instances = obs.allInstances()
    if instances is None or instances.count() == 0:
        return img, img, False

    mask_buf, merr = obs.generateScaledMaskForImageForInstances_fromRequestHandler_error_(instances, handler, None)
    if mask_buf is None or merr is not None:
        return img, img, False

    # Lock CVPixelBuffer (read-only flag = 1) and extract float32 alpha mask.
    Quartz.CVPixelBufferLockBaseAddress(mask_buf, 1)
    try:
        mw = int(Quartz.CVPixelBufferGetWidth(mask_buf))
        mh = int(Quartz.CVPixelBufferGetHeight(mask_buf))
        bpr = int(Quartz.CVPixelBufferGetBytesPerRow(mask_buf))
        base = Quartz.CVPixelBufferGetBaseAddress(mask_buf)
        buf = np.frombuffer(base.as_buffer(bpr * mh), dtype=np.uint8)
        row_floats = bpr // 4
        mask = buf.view(np.float32).reshape((mh, row_floats))[:, :mw].copy()
    finally:
        Quartz.CVPixelBufferUnlockBaseAddress(mask_buf, 1)

    mask = np.clip(mask, 0.0, 1.0)
    if mask.shape != (h, w):
        mask_img = Image.fromarray((mask * 255).astype(np.uint8), mode="L").resize((w, h), Image.Resampling.BILINEAR)
        mask = np.asarray(mask_img, dtype=np.float32) / 255.0

    # Composite foreground onto neutral gray background.
    arr = np.asarray(img, dtype=np.float32)
    bg = np.array(bg_rgb, dtype=np.float32)[None, None, :]
    alpha = mask[:, :, None]
    comp = np.clip(arr * alpha + bg * (1.0 - alpha), 0, 255).astype(np.uint8)

    # Crop tightly to foreground bbox with padding (preserves hair/edges/full silhouette).
    ys, xs = np.where(mask > 0.25)
    if len(xs) > 0 and len(ys) > 0:
        x0, x1 = int(xs.min()), int(xs.max())
        y0, y1 = int(ys.min()), int(ys.max())
        bw, bh = x1 - x0, y1 - y0
        px = int(bw * pad_frac)
        py = int(bh * pad_frac)
        x0, x1 = max(0, x0 - px), min(w, x1 + px)
        y0, y1 = max(0, y0 - py), min(h, y1 + py)
        comp = comp[y0:y1, x0:x1]

    return img, Image.fromarray(comp, mode="RGB"), True


def _eval_pairs(
    pairs: list[tuple[str, str, bool, str]],
    sims: list[float],
    threshold: float,
) -> tuple[float, float, float, int, int, int, int]:
    tp = fp = fn = tn = 0
    for (_, _, same, _), s in zip(pairs, sims):
        pred = s >= threshold
        if same and pred:
            tp += 1
        elif not same and pred:
            fp += 1
        elif same and not pred:
            fn += 1
        else:
            tn += 1
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return prec, rec, f1, tp, fp, fn, tn


def _embed_pil_list(embedder, images: list[Image.Image], batch_size: int = 8) -> list[np.ndarray]:
    import torch
    from photodeclutter.embeddings.base import l2_normalize

    embedder._lazy_load()
    outputs: list[np.ndarray] = []
    for start in range(0, len(images), batch_size):
        batch = images[start : start + batch_size]
        inputs = embedder._processor(images=batch, return_tensors="pt")
        inputs = {k: v.to(embedder.device) for k, v in inputs.items()}
        with torch.inference_mode():
            result = embedder._model(**inputs)
            feats = result.pooler_output if getattr(result, "pooler_output", None) is not None else result.last_hidden_state[:, 0]
            vecs = feats.float().cpu().numpy()
        normed = l2_normalize(vecs)
        outputs.extend(normed[i] for i in range(normed.shape[0]))
    return outputs


def main() -> int:
    if not LABELS_PATH.is_file():
        print(f"Missing {LABELS_PATH}. Generate it first and label your ground-truth groups.")
        return 1

    labels: dict[str, str] = json.loads(LABELS_PATH.read_text(encoding="utf-8"))
    items = [(rel, lbl) for rel, lbl in labels.items() if (ROOT / rel).is_file()]
    if len(items) < 2:
        print("Need at least 2 labeled images.")
        return 1

    MASKS_DIR.mkdir(parents=True, exist_ok=True)
    rels = [r for r, _ in items]
    paths = [ROOT / r for r in rels]

    print(f"Loaded {len(items)} labeled photos.")
    print("Generating Apple Vision foreground masks...")
    global_imgs: list[Image.Image] = []
    masked_imgs: list[Image.Image] = []
    mask_hits = 0
    t_mask_start = time.perf_counter()
    for idx, (rel, p) in enumerate(zip(rels, paths), start=1):
        print(f"  [{idx}/{len(items)}] {p.name}", flush=True)
        gimg, mimg, ok = _apply_vision_foreground_mask(p)
        global_imgs.append(gimg)
        masked_imgs.append(mimg)
        if ok:
            mask_hits += 1
        out_path = MASKS_DIR / (rel.replace("/", "__") + ".jpg")
        mimg.save(out_path, quality=85)
    t_mask = time.perf_counter() - t_mask_start
    print(f"Masks succeeded on {mask_hits}/{len(items)} photos (saved previews to {MASKS_DIR}/).")

    print("Computing dinov2-small embeddings (global + subject-masked)...")
    embedder = create_embedder("dinov2-small", device="mps")
    embedder._lazy_load()  # exclude one-time model load from per-photo runtime
    t_g_start = time.perf_counter()
    g_vecs = dict(zip(rels, _embed_pil_list(embedder, global_imgs)))
    t_g = time.perf_counter() - t_g_start
    t_m_start = time.perf_counter()
    m_vecs = dict(zip(rels, _embed_pil_list(embedder, masked_imgs)))
    t_m = time.perf_counter() - t_m_start

    n = len(items)
    print("\n=== Runtime Breakdown (excludes one-time model load) ===")
    print(f"  Global DINOv2 only       : {t_g:6.2f}s  ({t_g / n * 1000:5.1f} ms/photo)")
    print(f"  Apple Vision mask (768px): {t_mask:6.2f}s  ({t_mask / n * 1000:5.1f} ms/photo)")
    print(f"  Subject DINOv2 only      : {t_m:6.2f}s  ({t_m / n * 1000:5.1f} ms/photo)")
    t_prop = t_g + t_mask + t_m
    print(f"  PROPOSED TOTAL (G+M+S)   : {t_prop:6.2f}s  ({t_prop / n * 1000:5.1f} ms/photo, {t_prop / max(t_g, 1e-6):.1f}x vs Global)")

    # Build pairwise comparisons within each top-level folder (so different cases stay clean).
    pairs: list[tuple[str, str, bool, str]] = []
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            r1, l1 = items[i]
            r2, l2 = items[j]
            c1 = r1.split("/")[0]
            c2 = r2.split("/")[0]
            if c1 != c2:
                continue
            pairs.append((r1, r2, l1 == l2, c1))

    if not pairs:
        print("No within-folder pairs found.")
        return 1

    g_sims = [float(np.dot(g_vecs[r1], g_vecs[r2])) for r1, r2, _, _ in pairs]
    m_sims = [float(np.dot(m_vecs[r1], m_vecs[r2])) for r1, r2, _, _ in pairs]

    pos_g = [s for (_, _, same, _), s in zip(pairs, g_sims) if same]
    neg_g = [s for (_, _, same, _), s in zip(pairs, g_sims) if not same]
    pos_m = [s for (_, _, same, _), s in zip(pairs, m_sims) if same]
    neg_m = [s for (_, _, same, _), s in zip(pairs, m_sims) if not same]

    print(f"\nPairs: {len(pairs)} total ({len(pos_g)} same-group, {len(neg_g)} diff-group)")
    if pos_g and neg_g:
        print(f"  Global  avg | same={np.mean(pos_g):.3f}  diff={np.mean(neg_g):.3f}  gap={np.mean(pos_g) - np.mean(neg_g):+.3f}")
        print(f"  Subject avg | same={np.mean(pos_m):.3f}  diff={np.mean(neg_m):.3f}  gap={np.mean(pos_m) - np.mean(neg_m):+.3f}")

    print("\n=== Threshold Sweep (ALL CASES combined) ===")
    for alpha in (1.0, 0.75, 0.5, 0.25, 0.0):
        blended = [alpha * gs + (1.0 - alpha) * ms for gs, ms in zip(g_sims, m_sims)]
        best = None
        for thr in np.arange(0.60, 0.96, 0.01):
            prec, rec, f1, tp, fp, fn, tn = _eval_pairs(pairs, blended, float(thr))
            if best is None or f1 > best[0]:
                best = (f1, float(thr), prec, rec, tp, fp, fn, tn)
        f1, thr, prec, rec, tp, fp, fn, tn = best
        tag = "GLOBAL ONLY" if alpha == 1.0 else "SUBJECT ONLY" if alpha == 0.0 else f"BLEND {alpha:.2f}g/{1-alpha:.2f}s"
        print(f"  {tag:<16} | best_thr={thr:.2f} | F1={f1:.3f}  P={prec:.3f}  R={rec:.3f}  (TP={tp} FP={fp} FN={fn} TN={tn})")

    cases = sorted({c for _, _, _, c in pairs})
    for case in cases:
        idxs = [i for i, (_, _, _, c) in enumerate(pairs) if c == case]
        c_pairs = [pairs[i] for i in idxs]
        c_g = [g_sims[i] for i in idxs]
        c_m = [m_sims[i] for i in idxs]
        cp_g = [s for (_, _, same, _), s in zip(c_pairs, c_g) if same]
        cn_g = [s for (_, _, same, _), s in zip(c_pairs, c_g) if not same]
        cp_m = [s for (_, _, same, _), s in zip(c_pairs, c_m) if same]
        cn_m = [s for (_, _, same, _), s in zip(c_pairs, c_m) if not same]
        print(f"\n=== Case: {case} ({len(c_pairs)} pairs: {len(cp_g)} same, {len(cn_g)} diff) ===")
        if cp_g:
            print(f"  Global  avg | same={np.mean(cp_g):.3f}" + (f"  diff={np.mean(cn_g):.3f}  gap={np.mean(cp_g)-np.mean(cn_g):+.3f}" if cn_g else ""))
            print(f"  Subject avg | same={np.mean(cp_m):.3f}" + (f"  diff={np.mean(cn_m):.3f}  gap={np.mean(cp_m)-np.mean(cn_m):+.3f}" if cn_m else ""))
        for alpha in (1.0, 0.5, 0.25, 0.0):
            blended = [alpha * gs + (1.0 - alpha) * ms for gs, ms in zip(c_g, c_m)]
            best = None
            for thr in np.arange(0.50, 0.96, 0.01):
                prec, rec, f1, tp, fp, fn, tn = _eval_pairs(c_pairs, blended, float(thr))
                if best is None or f1 > best[0]:
                    best = (f1, float(thr), prec, rec, tp, fp, fn, tn)
            f1, thr, prec, rec, tp, fp, fn, tn = best
            tag = "GLOBAL ONLY" if alpha == 1.0 else "SUBJECT ONLY" if alpha == 0.0 else f"BLEND {alpha:.2f}g/{1-alpha:.2f}s"
            print(f"  {tag:<16} | best_thr={thr:.2f} | F1={f1:.3f}  P={prec:.3f}  R={rec:.3f}  (TP={tp} FP={fp} FN={fn} TN={tn})")

    print("\n=== Hardest Pairs (sorted by biggest global->subject drop on diff, or lowest subject on same) ===")
    diff_rows = sorted(
        [(r1, r2, c, gs, ms) for (r1, r2, same, c), gs, ms in zip(pairs, g_sims, m_sims) if not same],
        key=lambda x: x[4] - x[3],
    )
    if diff_rows:
        print("  Diff-group pairs (biggest separation gains):")
        for r1, r2, c, gs, ms in diff_rows[:8]:
            print(f"    [{c}] g={gs:.3f} -> s={ms:.3f} (Δ={ms-gs:+.3f}) | {Path(r1).name} vs {Path(r2).name}")

    same_rows = sorted(
        [(r1, r2, c, gs, ms) for (r1, r2, same, c), gs, ms in zip(pairs, g_sims, m_sims) if same],
        key=lambda x: x[4],
    )
    if same_rows:
        print("  Same-group pairs (lowest subject similarity — check head turns!):")
        for r1, r2, c, gs, ms in same_rows[:8]:
            print(f"    [{c}] g={gs:.3f} -> s={ms:.3f} (Δ={ms-gs:+.3f}) | {Path(r1).name} vs {Path(r2).name}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
