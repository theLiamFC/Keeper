<p align="center">
  <img src="assets/keeper-icon.svg" alt="Keeper icon" width="88" height="88" />
</p>

<h1 align="center">Keeper</h1>

<p align="center">
  100% local, zero-cost macOS app for picking the best photos, clearing out duplicates and junk, and freeing up storage — without sending your photos to the cloud.
</p>

## Download & Install (Mac — No Terminal Needed)

1. **[Download Keeper.dmg](https://github.com/theLiamFC/Keeper/releases/latest/download/Keeper.dmg)** *(Apple Silicon M1–M4, macOS 14+)*
2. Open **`Keeper.dmg`** and drag **`Keeper.app`** into **Applications**.
3. Open **Keeper** from Applications.
   - *First time only:* if macOS says it can't verify the developer, go to **System Settings → Privacy & Security → Open Anyway** (or right-click `Keeper.app` → **Open**).
4. Grant the two one-time macOS permissions:
   - **Full Disk Access** (so Keeper can read your Photos library read-only)
   - **Photos** (so Keeper can heart favorites and move verified rejects to **Recently Deleted**)

> **Safety:** Keeper never modifies files inside `.photoslibrary/originals/` or mutates `Photos.sqlite`. Deletions always go through Apple's official PhotoKit API into **Recently Deleted** (30-day undo).

## Features

- **100% Local & Zero Cost**: Runs entirely on your Mac's GPU and Neural Engine. No cloud APIs, accounts, or subscriptions.
- **Similar Groups Mode**: Finds near-duplicates and close variations using time proximity, orientation matching (keeps horizontal & vertical separate), and visual similarity — with **auto-advancing batches** so quiet stretches never get stuck.
- **Junk Mode**: Scans your library for **screenshots**, **receipts**, **documents**, and **utility clutter**, posing them all for quick deletion while letting you rescue anything important.
- **Smart Quality & Portrait Ranking**: Evaluates sharpness, eye openness/blinks, smiles, **laughter**, candid expressions, framing (rule of thirds, headroom, edge clearance), exposure, noise, aesthetics, and Apple Photos metadata (`Favorite`, `Edited`, `Burst pick`).
- **Auto Multi-Keep**: Statistically pre-selects close runner-ups and visually distinct shots (even when face counts differ), while always suggesting at least the lowest-ranked photo to delete.
- **Two-Stage Safe Deletion**:
  - **Review Groups**: keyboard-first (`1–9` toggle, `F` favorite in Apple Photos, `Space` enlarge, `Enter` accept keepers, `A` keep all, `D` delete all, `S` skip) with a preview size slider and zero-flash toggles.
  - **Final Verification**: big keeper(s) on the left (with contact-sheet square switcher & `←`/`→` arrows), compact delete thumbnails on the right, **Move to Delete**, **Keep**, and **Back to Review**, then single-dialog **PhotoKit** deletion to **Recently Deleted**.
- **Privacy-Preserving Taste Learning**: Uses a robust **Bayesian Bradley-Terry** learner with outlier and mislabel tolerance to adapt to your personal taste (`-100` to `+100` bars with visual confidence shading) strictly from anonymized feature vectors — **zero raw photos are ever stored**.
- **Native macOS Experience**: Runs in its own standalone window (`WKWebView`), remembers reviewed/skipped photos across scans, tracks **all-time keepers, deleted photos, and storage saved**, and follows macOS **Light / Dark Mode**.
- **Smart Library Handling**: Includes a real **Apple Photos album picker** (`All Photos`, `Imports`, and all user albums), supports personal & editable **iCloud Shared Library** photos, and automatically skips read-only Shared Albums and Messages syndicated items.

## Requirements

- macOS 14+ (macOS 15+ recommended for native aesthetic & utility clutter scoring)
- Apple Silicon Mac (M1–M4 recommended; CPU fallback works when running from source on Intel)

## Run From Source (Developers)

```bash
git clone https://github.com/theLiamFC/Keeper.git
cd Keeper
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[phase3,desktop,dev]"
python -m photodeclutter.desktop
```

Run tests:

```bash
PYTHONPATH=src pytest -v
```

Build `dist/Keeper.dmg` locally:

```bash
./scripts/build_dmg.sh
```

> Pushing a `v*` tag automatically runs tests, builds **`Keeper.dmg`** on GitHub Actions (`macos-14`), and attaches it to the GitHub Release.

## License

Keeper is licensed under the **GNU General Public License v3.0 (GPLv3)** — see [LICENSE](LICENSE) for details.
