# Keeper — Roadmap

Planned features and improvements for future versions.  
**Ease rating:** `5/5` = quick win (~10–30 min) · `1/5` = major lift (multi-day / rewrite).

## Completed in `v0.9.0`

- [x] **Review Group type filter (`All` / `Portraits` / `Other`)** — Ease: `5/5`
- [x] **GitHub Actions Node 24 bump** (`checkout@v5`, `setup-python@v6`, `action-gh-release@v3`) — Ease: `5/5`
- [x] **Persistent UI settings in `data/settings.json`** (survives port changes) — Ease: `4/5`
- [x] **Library scan progress (`% scanned` bar + `X / Y photos scanned`)** — Ease: `4/5`
- [x] **One-click in-app update check** (checks GitHub Releases against `__version__`) — Ease: `4/5`

## Remaining

- [x] **Bug: batch boundary can split a burst across scans** — **Ease: `4/5`** *(fixed with `extend_for_time_gap_seconds` in `apple_photos.py`, capped at `+50` photos)*

- **Reduce application size** — **Ease: `2/5`**
  - The current PyInstaller DMG bundles all of PyTorch + `transformers` (making it large). Replacing PyTorch/transformers inference with an **ONNX Runtime** or **CoreML** export of `dinov2-small` (or pruning unused PyTorch/CUDA/test files from the bundle) can shrink the download dramatically.

- **Code signing & notarization** — **Ease: `2/5`**
  - Full Apple Developer signing (\$99/yr) + notarization to remove the one-time Gatekeeper *"Open Anyway"* prompt for friends & family.

- **Native SwiftUI + CoreML rewrite (long-term)** — **Ease: `1/5`**
  - Apple Vision, PhotoKit, SwiftUI, and SQLite are already native on macOS; converting `dinov2-small` to CoreML eliminates Python completely for a tiny, instant-launch Mac app.
