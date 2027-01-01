"""Generate Keeper.icns (3x3 contact sheet with green center frame)."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw

size = 1024
img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
draw = ImageDraw.Draw(img)
draw.rounded_rectangle(
    [32, 32, size - 32, size - 32],
    radius=180,
    fill=(251, 251, 250, 255),
    outline=(208, 208, 204, 255),
    width=14,
)

n, pad, gap = 3, 156, 48
cell = (size - pad * 2 - gap * (n - 1)) // n
for r in range(n):
    for c in range(n):
        x0 = pad + c * (cell + gap)
        y0 = pad + r * (cell + gap)
        color = (54, 135, 84, 255) if (r == 1 and c == 1) else (180, 180, 176, 255)
        draw.rounded_rectangle([x0, y0, x0 + cell, y0 + cell], radius=22, fill=color)

iconset = Path("/tmp/Keeper.iconset")
if iconset.exists():
    shutil.rmtree(iconset)
iconset.mkdir()

for sz in (16, 32, 128, 256, 512):
    img.resize((sz, sz), Image.Resampling.LANCZOS).save(iconset / f"icon_{sz}x{sz}.png")
    img.resize((sz * 2, sz * 2), Image.Resampling.LANCZOS).save(iconset / f"icon_{sz}x{sz}@2x.png")

out_icns = Path(__file__).resolve().parent.parent / "Keeper.app" / "Contents" / "Resources" / "Keeper.icns"
out_icns.parent.mkdir(parents=True, exist_ok=True)
subprocess.run(["iconutil", "-c", "icns", str(iconset), "-o", str(out_icns)], check=True)
shutil.rmtree(iconset)
print(f"Created {out_icns}")
