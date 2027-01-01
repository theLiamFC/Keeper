# Keeper — Roadmap

Planned features and improvements for future versions.

## Planned

- **Library scan progress (`% scanned`)**
  - Track and display what percentage of the selected library (or album) has already been scanned/reviewed, so you know when you've gone through the whole thing and don't keep trying to scan.
  - Include a subtle progress bar and `X / Y photos scanned` readout inside **Scan Library**.

- **Review Group type filter (`All` / `Portraits` / `Non-portraits`)**
  - Filter pending groups in **Review Groups** by photo type so you can focus on people shots or scenery separately.

- **Move UI settings to `data/settings.json`**
  - Store Settings toggles (`Auto multi-keep`, strictness, max time between shots, theme, preview size) on disk instead of `localStorage` so they persist even if the local port changes.

- **One-click in-app update check**
  - Check GitHub Releases against `__version__` and show a quiet notice when a newer `Keeper.dmg` is available.

- **GitHub Actions cleanup**
  - Bump `actions/checkout`, `actions/setup-python`, and `softprops/action-gh-release` to remove the Node.js 20 deprecation warning.

- **Optional future: Code signing & notarization / Native Swift + CoreML**
  - Full Apple Developer signing + notarization to remove the one-time Gatekeeper *"Open Anyway"* prompt for friends & family.
  - Long-term option: port `dinov2-small` to CoreML and wrap in native SwiftUI for a much smaller, instant-launch `.app`.
