"""Apple Vision foreground subject masking for subject-only DINOv2 embeddings.

Uses macOS 14+ VNGenerateForegroundInstanceMaskRequest (same Neural Engine model behind
"Lift Subject from Background") downscaled to 256px for ~50 ms/photo combined runtime.
100% local, zero extra downloads; gracefully falls back to global images if unavailable.
"""

from __future__ import annotations

import io
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from photodeclutter.embeddings.base import l2_normalize


def extract_subject_masked_image(
    img_path: Path,
    max_side: int = 256,
    bg_rgb: tuple[int, int, int] = (128, 128, 128),
    pad_frac: float = 0.08,
) -> tuple[Image.Image, bool]:
    """Return (subject_masked_rgb_pil, mask_succeeded) downscaled to `max_side`."""
    with Image.open(img_path) as raw:
        img = ImageOps.exif_transpose(raw).convert("RGB")
        img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        w, h = img.size

    try:
        import Quartz
        import Vision
        from Foundation import NSData
    except Exception:
        return img, False

    if not hasattr(Vision, "VNGenerateForegroundInstanceMaskRequest"):
        return img, False

    try:
        buf_io = io.BytesIO()
        img.save(buf_io, format="JPEG", quality=88)
        raw_bytes = buf_io.getvalue()
        ns_data = NSData.dataWithBytes_length_(raw_bytes, len(raw_bytes))

        handler = Vision.VNImageRequestHandler.alloc().initWithData_options_(ns_data, None)

        # Fast gate (~3-5 ms): only run the heavier foreground instance mask on photos
        # that actually contain people/faces; landscapes & non-human shots skip straight
        # to global DINOv2 similarity.
        face_req = Vision.VNDetectFaceRectanglesRequest.alloc().init()
        ok_f, _err_f = handler.performRequests_error_([face_req], None)
        if not ok_f or not face_req.results():
            return img, False

        req = Vision.VNGenerateForegroundInstanceMaskRequest.alloc().init()
        ok, _err = handler.performRequests_error_([req], None)
        results = req.results() if ok else None
        if not results:
            return img, False

        obs = results[0]
        instances = obs.allInstances()
        if instances is None or instances.count() == 0:
            return img, False

        mask_buf, merr = obs.generateScaledMaskForImageForInstances_fromRequestHandler_error_(
            instances, handler, None
        )
        if mask_buf is None or merr is not None:
            return img, False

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
            mask_img = Image.fromarray((mask * 255).astype(np.uint8), mode="L").resize(
                (w, h), Image.Resampling.BILINEAR
            )
            mask = np.asarray(mask_img, dtype=np.float32) / 255.0

        arr = np.asarray(img, dtype=np.float32)
        bg = np.array(bg_rgb, dtype=np.float32)[None, None, :]
        comp = np.clip(arr * mask[:, :, None] + bg * (1.0 - mask[:, :, None]), 0, 255).astype(np.uint8)

        ys, xs = np.where(mask > 0.25)
        if len(xs) > 0 and len(ys) > 0:
            x0, x1 = int(xs.min()), int(xs.max())
            y0, y1 = int(ys.min()), int(ys.max())
            px, py = int((x1 - x0) * pad_frac), int((y1 - y0) * pad_frac)
            comp = comp[max(0, y0 - py) : min(h, y1 + py), max(0, x0 - px) : min(w, x1 + px)]

        return Image.fromarray(comp, mode="RGB"), True
    except Exception:
        return img, False


def embed_subject_paths(
    embedder,
    paths: Sequence[Path],
    batch_size: int = 16,
    max_side: int = 256,
) -> dict[int, np.ndarray]:
    """Compute L2-normalized DINOv2 CLS embeddings ONLY for photos with a detected subject.

    Returns a mapping `{original_index: embedding}` so landscapes / mask-less photos skip
    the second DINOv2 forward pass entirely and fall back cleanly to global similarity.
    """
    if not paths:
        return {}
    import torch

    embedder._lazy_load()
    valid_indices: list[int] = []
    masked_images: list[Image.Image] = []
    for idx, p in enumerate(paths):
        mimg, ok = extract_subject_masked_image(p, max_side=max_side)
        if ok:
            valid_indices.append(idx)
            masked_images.append(mimg)

    if not masked_images:
        return {}

    outputs: dict[int, np.ndarray] = {}
    for start in range(0, len(masked_images), batch_size):
        batch = masked_images[start : start + batch_size]
        batch_idxs = valid_indices[start : start + batch_size]
        inputs = embedder._processor(images=batch, return_tensors="pt")
        inputs = {k: v.to(embedder.device) for k, v in inputs.items()}
        with torch.inference_mode():
            result = embedder._model(**inputs)
            feats = (
                result.pooler_output
                if getattr(result, "pooler_output", None) is not None
                else result.last_hidden_state[:, 0]
            )
            vecs = feats.float().cpu().numpy()
        normed = l2_normalize(vecs)
        for bi, vec in zip(batch_idxs, normed):
            outputs[bi] = vec
    return outputs
