"""Optimization sweep for Apple Vision foreground masking + DINOv2 on experiments/subject_ab/.

Tests three levers:
  1. Resolution sweep (max_side: 256, 384, 512, 768) -> ms/photo vs F1
  2. Global-similarity gating (skip masking above high_thr) -> % photos saved vs F1
  3. Time-separation burst bypass (skip masking pairs <= dt seconds apart using EXIF timestamps)

Usage:
    PYTHONPATH=src .venv/bin/python scripts/ab_subject_optimize.py
"""

from __future__ import annotations

import io
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from photodeclutter.embeddings import create_embedder

ROOT = Path("experiments/subject_ab")
LABELS_PATH = ROOT / "labels.json"


def _read_exif_timestamp(path: Path) -> float | None:
    try:
        with Image.open(path) as img:
            exif = img.getexif()
            # 36867 = DateTimeOriginal, 306 = DateTime
            raw = exif.get(36867) or exif.get(306)
            if not raw:
                sub = exif.get_ifd(0x8769)
                raw = sub.get(36867) if sub else None
            if raw:
                return datetime.strptime(str(raw), "%Y:%m:%d %H:%M:%S").timestamp()
    except Exception:
        pass
    return None


def _mask_image(img_rgb: Image.Image, max_side: int, bg_rgb: tuple[int, int, int] = (128, 128, 128), pad_frac: float = 0.08) -> Image.Image:
    import Quartz
    import Vision
    from Foundation import NSData

    work = img_rgb.copy()
    work.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    w, h = work.size

    buf_io = io.BytesIO()
    work.save(buf_io, format="JPEG", quality=88)
    raw_bytes = buf_io.getvalue()
    ns_data = NSData.dataWithBytes_length_(raw_bytes, len(raw_bytes))

    handler = Vision.VNImageRequestHandler.alloc().initWithData_options_(ns_data, None)
    req = Vision.VNGenerateForegroundInstanceMaskRequest.alloc().init()
    ok, _err = handler.performRequests_error_([req], None)
    results = req.results() if ok else None
    if not results:
        return work
    obs = results[0]
    instances = obs.allInstances()
    if instances is None or instances.count() == 0:
        return work
    mask_buf, merr = obs.generateScaledMaskForImageForInstances_fromRequestHandler_error_(instances, handler, None)
    if mask_buf is None or merr is not None:
        return work

    Quartz.CVPixelBufferLockBaseAddress(mask_buf, 1)
    try:
        mw = int(Quartz.CVPixelBufferGetWidth(mask_buf))
        mh = int(Quartz.CVPixelBufferGetHeight(mask_buf))
        bpr = int(Quartz.CVPixelBufferGetBytesPerRow(mask_buf))
        base = Quartz.CVPixelBufferGetBaseAddress(mask_buf)
        buf = np.frombuffer(base.as_buffer(bpr * mh), dtype=np.uint8)
        mask = buf.view(np.float32).reshape((mh, bpr // 4))[:, :mw].copy()
    finally:
        Quartz.CVPixelBufferUnlockBaseAddress(mask_buf, 1)

    mask = np.clip(mask, 0.0, 1.0)
    if mask.shape != (h, w):
        mask_img = Image.fromarray((mask * 255).astype(np.uint8), mode="L").resize((w, h), Image.Resampling.BILINEAR)
        mask = np.asarray(mask_img, dtype=np.float32) / 255.0

    arr = np.asarray(work, dtype=np.float32)
    bg = np.array(bg_rgb, dtype=np.float32)[None, None, :]
    comp = np.clip(arr * mask[:, :, None] + bg * (1.0 - mask[:, :, None]), 0, 255).astype(np.uint8)

    ys, xs = np.where(mask > 0.25)
    if len(xs) > 0 and len(ys) > 0:
        x0, x1 = int(xs.min()), int(xs.max())
        y0, y1 = int(ys.min()), int(ys.max())
        px, py = int((x1 - x0) * pad_frac), int((y1 - y0) * pad_frac)
        comp = comp[max(0, y0 - py) : min(h, y1 + py), max(0, x0 - px) : min(w, x1 + px)]
    return Image.fromarray(comp, mode="RGB")


def _embed_pil(embedder, images: list[Image.Image], batch_size: int = 8) -> list[np.ndarray]:
    import torch
    from photodeclutter.embeddings.base import l2_normalize

    out: list[np.ndarray] = []
    for start in range(0, len(images), batch_size):
        batch = images[start : start + batch_size]
        inputs = embedder._processor(images=batch, return_tensors="pt")
        inputs = {k: v.to(embedder.device) for k, v in inputs.items()}
        with torch.inference_mode():
            res = embedder._model(**inputs)
            feats = res.pooler_output if getattr(res, "pooler_output", None) is not None else res.last_hidden_state[:, 0]
            vecs = feats.float().cpu().numpy()
        normed = l2_normalize(vecs)
        out.extend(normed[i] for i in range(normed.shape[0]))
    return out


def _best_f1(same_flags: list[bool], sims: list[float]) -> tuple[float, float, float, float, int]:
    best = (0.0, 0.0, 0.0, 0.0, 0)
    for thr in np.arange(0.50, 0.96, 0.01):
        tp = fp = fn = 0
        for same, s in zip(same_flags, sims):
            pred = s >= thr
            if same and pred:
                tp += 1
            elif not same and pred:
                fp += 1
            elif same and not pred:
                fn += 1
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        if f1 > best[0]:
            best = (f1, float(thr), prec, rec, fp)
    return best


def main() -> int:
    labels: dict[str, str] = json.loads(LABELS_PATH.read_text(encoding="utf-8"))
    items = [(r, l) for r, l in labels.items() if (ROOT / r).is_file()]
    rels = [r for r, _ in items]
    paths = [ROOT / r for r in rels]

    print(f"Pre-loading {len(items)} images & EXIF timestamps...")
    base_imgs: list[Image.Image] = []
    timestamps: dict[str, float | None] = {}
    for rel, p in zip(rels, paths):
        with Image.open(p) as raw:
            im = ImageOps.exif_transpose(raw).convert("RGB")
            im.thumbnail((768, 768), Image.Resampling.LANCZOS)
            base_imgs.append(im)
        timestamps[rel] = _read_exif_timestamp(p)
    has_ts = sum(1 for v in timestamps.values() if v is not None)
    print(f"Loaded {len(items)} images ({has_ts}/{len(items)} have EXIF timestamps).")

    embedder = create_embedder("dinov2-small", device="mps")
    embedder._lazy_load()
    t0 = time.perf_counter()
    g_vecs = dict(zip(rels, _embed_pil(embedder, base_imgs)))
    t_global = time.perf_counter() - t0
    print(f"Global DINOv2: {t_global:.2f}s ({t_global / len(items) * 1000:.1f} ms/photo)")

    # Build pairs within top-level case folder
    pairs: list[tuple[str, str, bool, str, float, float | None]] = []
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            r1, l1 = items[i]
            r2, l2 = items[j]
            c1 = r1.split("/")[0]
            if c1 != r2.split("/")[0]:
                continue
            gs = float(np.dot(g_vecs[r1], g_vecs[r2]))
            t1, t2 = timestamps[r1], timestamps[r2]
            dt = abs(t1 - t2) if (t1 is not None and t2 is not None) else None
            pairs.append((r1, r2, l1 == l2, c1, gs, dt))

    same_all = [p[2] for p in pairs]
    g_all = [p[4] for p in pairs]
    sbg_idx = [i for i, p in enumerate(pairs) if p[3] == "diff_sb_same_bg"]
    ht_idx = [i for i, p in enumerate(pairs) if p[3] == "head_turn"]

    # 1. Resolution sweep
    print("\n=== 1. Resolution Sweep (BLEND 0.50g/0.50s and 0.25g/0.75s) ===")
    m_sims_512: list[float] | None = None
    for max_side in (256, 384, 512, 768):
        tm = time.perf_counter()
        masked = [_mask_image(im, max_side=max_side) for im in base_imgs]
        t_mask = time.perf_counter() - tm
        te = time.perf_counter()
        m_vecs = dict(zip(rels, _embed_pil(embedder, masked)))
        t_emb = time.perf_counter() - te
        m_all = [float(np.dot(m_vecs[r1], m_vecs[r2])) for r1, r2, *_ in pairs]
        if max_side == 512:
            m_sims_512 = m_all

        b50 = [0.5 * g + 0.5 * m for g, m in zip(g_all, m_all)]
        b25 = [0.25 * g + 0.75 * m for g, m in zip(g_all, m_all)]
        f1_50, thr50, p50, r50, fp50 = _best_f1([same_all[i] for i in sbg_idx], [b50[i] for i in sbg_idx])
        f1_25, thr25, p25, r25, fp25 = _best_f1([same_all[i] for i in sbg_idx], [b25[i] for i in sbg_idx])
        ht_f1_50 = _best_f1([same_all[i] for i in ht_idx], [b50[i] for i in ht_idx])[0] if ht_idx else 0.0
        ht_f1_25 = _best_f1([same_all[i] for i in ht_idx], [b25[i] for i in ht_idx])[0] if ht_idx else 0.0
        ms = (t_mask + t_emb) / len(items) * 1000
        print(
            f"  res={max_side:>3}px | mask={t_mask:5.2f}s emb={t_emb:4.2f}s ({ms:5.1f} ms/photo) | "
            f"50/50: sbg_F1={f1_50:.3f} FP={fp50:4d} ht_F1={ht_f1_50:.3f} | "
            f"25/75: sbg_F1={f1_25:.3f} FP={fp25:4d} ht_F1={ht_f1_25:.3f}"
        )

    assert m_sims_512 is not None
    m_ref = m_sims_512

    # 2. Global-similarity gating (skip masking pairs outside [lo, hi], using 512px masks)
    print("\n=== 2. Global-Sim Ambiguous Band Gating (512px, 0.25g/0.75s blend inside band) ===")
    print("  (Photos only need masking if they participate in ANY pair with lo <= g_sim < hi)")
    lo = 0.50
    for hi in (1.01, 0.92, 0.90, 0.85, 0.80, 0.75):
        needed_photos = set()
        gated_scores = []
        for (r1, r2, _same, _c, gs, _dt), ms in zip(pairs, m_ref):
            if lo <= gs < hi:
                needed_photos.add(r1)
                needed_photos.add(r2)
                gated_scores.append(0.25 * gs + 0.75 * ms)
            else:
                gated_scores.append(gs)
        f1_sbg, thr, prec, rec, fp = _best_f1([same_all[i] for i in sbg_idx], [gated_scores[i] for i in sbg_idx])
        ht_f1 = _best_f1([same_all[i] for i in ht_idx], [gated_scores[i] for i in ht_idx])[0] if ht_idx else 0.0
        pct_masked = len(needed_photos) / len(items) * 100
        print(
            f"  band=[{lo:.2f}, {hi:.2f}) | masked_photos={len(needed_photos):3d}/{len(items)} ({pct_masked:5.1f}%) | "
            f"sbg_F1={f1_sbg:.3f} P={prec:.3f} R={rec:.3f} FP={fp:4d} | ht_F1={ht_f1:.3f}"
        )

    # 3. Time-separation burst bypass
    print("\n=== 3. Time-Separation Burst Bypass (EXIF dt <= thr -> skip masking & keep if g>=0.55) ===")
    for dt_thr in (0.0, 1.0, 2.0, 3.0, 5.0, 10.0):
        bypassed_same = bypassed_diff = 0
        needed_photos = set()
        scores = []
        for (r1, r2, same, _c, gs, dt), ms in zip(pairs, m_ref):
            if dt is not None and dt <= dt_thr and gs >= 0.55:
                scores.append(gs)
                if same:
                    bypassed_same += 1
                else:
                    bypassed_diff += 1
            else:
                if 0.50 <= gs < 0.95:
                    needed_photos.add(r1)
                    needed_photos.add(r2)
                scores.append(0.25 * gs + 0.75 * ms)
        f1_sbg, _thr, prec, rec, fp = _best_f1([same_all[i] for i in sbg_idx], [scores[i] for i in sbg_idx])
        ht_f1 = _best_f1([same_all[i] for i in ht_idx], [scores[i] for i in ht_idx])[0] if ht_idx else 0.0
        print(
            f"  dt<={dt_thr:4.1f}s | bypass={bypassed_same:4d} same / {bypassed_diff:4d} diff | "
            f"sbg_F1={f1_sbg:.3f} P={prec:.3f} R={rec:.3f} FP={fp:4d} | ht_F1={ht_f1:.3f}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
