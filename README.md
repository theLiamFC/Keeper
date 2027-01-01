<p align="center">
  <img src="assets/keeper-icon.svg" alt="Keeper icon" width="88" height="88" />
</p>

<h1 align="center">Keeper</h1>

100% local, zero-cost macOS app (optimized for Apple Silicon M1–M4) that groups visually similar photos, ranks each group using native Vision & aesthetic signals, lets you review keepers cleanly in a native Mac window, safely moves rejects to **Recently Deleted**, and learns your personal taste over time **without storing raw photos**.

## Features

- **100% Local & Free**: Runs entirely on your Mac using PyTorch MPS (Apple Silicon GPU) and Apple's built-in Vision framework (Neural Engine). Zero cloud calls or subscriptions.
- **Smart Grouping**: Combines metadata time-bucketing (`day` / `hour`), orientation matching (horizontal vs. vertical), and visual similarity embeddings to find near-duplicates and similar shots.
- **Quality & Portrait Ranking**: Evaluates sharpness, eye-openness/blinks, smiles, framing (rule of thirds, headroom, edge clearance), exposure, noise, aesthetics, and Apple Photos metadata (`Favorite`, `Edited`, `Burst pick`).
- **Two-Stage Safe Deletion**:
  - **Review Groups** — keyboard-first (`1–9`, `Space`, `Enter`, `A`, `D`, `S`) with Auto multi-keep and a preview size slider.
  - **Final Verification** — big keeper(s) on the left (with contact-sheet flipper squares & `←`/`→` arrows), compact delete thumbnails on the right, **Move to Delete**, **Keep**, and **Back to Review**, then official **PhotoKit** deletion straight to **Recently Deleted** (30-day undo).
- **Privacy-Preserving Taste Learning**: Learns split universal + portrait preferences strictly from anonymized feature vectors (`-100` to `+100`). Zero raw images stored.
- **Lifetime Savings Tracker**: Tracks all-time keepers, deleted photos, and storage freed in `data/lifetime_stats.json` (ignored by Git).
- **Native macOS Window**: Runs standalone via `pywebview` (`WKWebView`) with automatic macOS Light & Dark Mode.

## Requirements

- macOS 14+ (macOS 15+ recommended for native aesthetic scoring)
- Apple Silicon Mac (M1–M4 recommended; CPU fallback works on Intel)
- Python 3.11+

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[phase3,desktop,dev]"
```

Launch the desktop app:

```bash
python -m photodeclutter.desktop
```

Or run the browser server / CLI:

```bash
python -m photodeclutter.cli serve --port 8766 --open
python -m photodeclutter.cli scan ~/Pictures/Photos\ Library.photoslibrary --limit 500
python -m photodeclutter.cli rank
```

Run tests:

```bash
pytest -v
```

## macOS Permissions

Because **Keeper** reads your Photos library directly (read-only) and moves verified rejects to **Recently Deleted** via PhotoKit:
1. Grant **Full Disk Access** to Terminal (or `Keeper.app`) in **System Settings → Privacy & Security → Full Disk Access**.
2. Click **Allow** when macOS asks for **Photos** access.

> **Safety:** Keeper never modifies files inside `.photoslibrary/originals/` or mutates `Photos.sqlite`. Deletions always go through Apple's PhotoKit API into **Recently Deleted**.
