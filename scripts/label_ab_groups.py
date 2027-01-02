"""Tiny visual group labeler for experiments/subject_ab/labels.json.

Reuses FastAPI + PIL + Keeper's matte UI style. Auto-saves every change straight to labels.json.

Usage:
    PYTHONPATH=src .venv/bin/python scripts/label_ab_groups.py
"""

from __future__ import annotations

import io
import json
import webbrowser
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, Response
from PIL import Image, ImageOps
from pydantic import BaseModel

ROOT = Path("experiments/subject_ab")
LABELS_PATH = ROOT / "labels.json"
EXTS = {".jpg", ".jpeg", ".png", ".heic", ".webp", ".tif", ".tiff"}

try:
    from pillow_heif import register_heif_opener

    register_heif_opener()
except Exception:
    pass

app = FastAPI(title="Keeper A/B Labeler")


def _load_labels() -> dict[str, str]:
    if LABELS_PATH.is_file():
        return json.loads(LABELS_PATH.read_text(encoding="utf-8"))
    labels: dict[str, str] = {}
    for p in sorted(ROOT.rglob("*")):
        if p.is_file() and "_masks" not in p.parts and p.suffix.lower() in EXTS:
            rel = p.relative_to(ROOT).as_posix()
            labels[rel] = rel.split("/")[0] + "_g1"
    return labels


def _save_labels(labels: dict[str, str]) -> None:
    LABELS_PATH.parent.mkdir(parents=True, exist_ok=True)
    LABELS_PATH.write_text(json.dumps(dict(sorted(labels.items())), indent=2) + "\n", encoding="utf-8")


class SaveLabelsBody(BaseModel):
    labels: dict[str, str]


@app.get("/api/labels")
def api_get_labels() -> dict[str, str]:
    return _load_labels()


@app.post("/api/labels")
def api_save_labels(body: SaveLabelsBody) -> dict[str, bool]:
    _save_labels(body.labels)
    return {"ok": True}


@app.get("/api/img/{rel_path:path}")
def api_img(rel_path: str) -> Response:
    target = (ROOT / rel_path).resolve()
    if not str(target).startswith(str(ROOT.resolve())) or not target.is_file():
        raise HTTPException(status_code=404, detail="Image not found")
    with Image.open(target) as img:
        oriented = ImageOps.exif_transpose(img).convert("RGB")
        oriented.thumbnail((600, 600), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        oriented.save(buf, format="JPEG", quality=84)
    return Response(content=buf.getvalue(), media_type="image/jpeg", headers={"Cache-Control": "public, max-age=3600"})


HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Keeper A/B Labeler</title>
<style>
  :root {
    --bg: #f4f4f2; --surface: #fbfbfa; --surface-2: #efefec; --border: #d9d9d4;
    --text: #1c1c1a; --muted: #666662; --green: #368754; --accent: #3d6386;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: "Helvetica Neue", Arial, sans-serif; background: var(--bg); color: var(--text); font-size: 13px; }
  header {
    position: sticky; top: 0; z-index: 20; background: var(--surface); border-bottom: 1px solid var(--border);
    padding: 10px 18px; display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap;
  }
  .btn {
    background: var(--surface-2); color: var(--text); border: 1px solid var(--border);
    padding: 5px 10px; border-radius: 2px; font-size: 12px; font-weight: 600; cursor: pointer;
  }
  .btn:hover { filter: brightness(0.96); }
  .btn-primary { background: var(--green); border-color: var(--green); color: #fff; }
  .select, .input {
    background: var(--surface-2); color: var(--text); border: 1px solid var(--border);
    padding: 5px 8px; border-radius: 2px; font-family: "Helvetica Neue", Arial, sans-serif; font-size: 12px;
  }
  main { padding: 16px 18px 60px; max-width: 1400px; margin: 0 auto; }
  .case-head { font-size: 12px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); margin: 18px 0 8px; }
  .group {
    background: var(--surface); border: 1px solid var(--border); border-radius: 2px;
    padding: 10px 12px; margin-bottom: 12px;
  }
  .group-head { display: flex; align-items: center; justify-content: space-between; gap: 8px; margin-bottom: 8px; flex-wrap: wrap; }
  .grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(165px, 1fr)); gap: 8px; }
  .card {
    background: var(--surface-2); border: 3px solid transparent; border-radius: 2px;
    overflow: hidden; cursor: pointer; user-select: none;
  }
  .card.selected { border-color: var(--green); }
  .card img { width: 100%; height: 155px; object-fit: contain; background: #1c1c1e; display: block; }
  .card .fn { padding: 4px 6px; font-size: 10.5px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; color: var(--muted); }
  #toast {
    position: fixed; bottom: 16px; right: 16px; background: #1c1c1a; color: #fff;
    padding: 7px 12px; border-radius: 2px; font-size: 12px; font-weight: 600; display: none;
  }
</style>
</head>
<body>
<header>
  <div style="display:flex; align-items:center; gap:10px;">
    <strong>A/B Group Labeler</strong>
    <span id="sel-count" style="color:var(--muted); font-size:12px;">Click photos to select</span>
  </div>
  <div style="display:flex; align-items:center; gap:6px; flex-wrap:wrap;">
    <button class="btn btn-primary" type="button" onclick="splitSelected()">Split Selected → New Group</button>
    <select id="move-target" class="select"></select>
    <button class="btn" type="button" onclick="moveSelected()">Move Selected</button>
    <button class="btn" type="button" onclick="clearSel()">Clear</button>
  </div>
</header>
<main id="app"></main>
<div id="toast"></div>
<script>
  let labels = {};
  let selected = new Set();

  function toast(msg) {
    const el = document.getElementById("toast");
    el.textContent = msg; el.style.display = "block";
    clearTimeout(window._t); window._t = setTimeout(() => el.style.display = "none", 2600);
  }

  async function save(msg = "Saved labels.json") {
    await fetch("/api/labels", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ labels })
    });
    toast(msg);
  }

  function nextGroupName(prefix) {
    const existing = new Set(Object.values(labels));
    let n = 1;
    while (existing.has(`${prefix}_g${n}`)) n++;
    return `${prefix}_g${n}`;
  }

  function clearSel() { selected.clear(); render(); }

  function toggle(rel) {
    if (selected.has(rel)) selected.delete(rel); else selected.add(rel);
    document.querySelectorAll(".card").forEach(c => c.classList.toggle("selected", selected.has(c.dataset.rel)));
    document.getElementById("sel-count").textContent = selected.size ? `${selected.size} selected` : "Click photos to select";
  }

  async function splitSelected() {
    if (!selected.size) return toast("Select 1+ photos first.");
    const first = Array.from(selected)[0];
    const prefix = first.split("/")[0];
    const name = nextGroupName(prefix);
    selected.forEach(r => { labels[r] = name; });
    selected.clear();
    await save(`Moved to ${name}`);
    render();
  }

  async function moveSelected() {
    if (!selected.size) return toast("Select 1+ photos first.");
    const target = document.getElementById("move-target").value;
    if (!target) return;
    selected.forEach(r => { labels[r] = target; });
    selected.clear();
    await save(`Moved to ${target}`);
    render();
  }

  async function renameGroup(oldName, newName) {
    newName = newName.trim();
    if (!newName || newName === oldName) return;
    Object.keys(labels).forEach(r => { if (labels[r] === oldName) labels[r] = newName; });
    await save(`Renamed → ${newName}`);
    render();
  }

  function render() {
    const cases = {};
    const allGroups = new Set();
    Object.entries(labels).forEach(([rel, grp]) => {
      const c = rel.split("/")[0];
      allGroups.add(grp);
      cases[c] = cases[c] || {};
      cases[c][grp] = cases[c][grp] || [];
      cases[c][grp].push(rel);
    });

    const moveSel = document.getElementById("move-target");
    moveSel.innerHTML = Array.from(allGroups).sort().map(g => `<option value="${g}">${g}</option>`).join("");
    document.getElementById("sel-count").textContent = selected.size ? `${selected.size} selected` : "Click photos to select";

    let html = "";
    Object.keys(cases).sort().forEach(c => {
      html += `<div class="case-head">${c}</div>`;
      Object.keys(cases[c]).sort().forEach(grp => {
        const items = cases[c][grp].sort();
        html += `<div class="group">
          <div class="group-head">
            <div style="display:flex; align-items:center; gap:8px;">
              <input class="input" value="${grp}" onchange="renameGroup('${grp}', this.value)" style="font-weight:700; width:240px;" />
              <span style="color:var(--muted); font-size:12px;">${items.length} photo${items.length === 1 ? "" : "s"}</span>
            </div>
            <button class="btn" type="button" onclick="selectGroup('${grp}')">Select group</button>
          </div>
          <div class="grid">
            ${items.map(rel => `
              <div class="card ${selected.has(rel) ? "selected" : ""}" data-rel="${rel}" onclick="toggle('${rel}')">
                <img src="/api/img/${encodeURI(rel)}" loading="lazy" />
                <div class="fn" title="${rel}">${rel.split("/").pop()}</div>
              </div>`).join("")}
          </div>
        </div>`;
      });
    });
    document.getElementById("app").innerHTML = html;
  }

  function selectGroup(grp) {
    Object.entries(labels).forEach(([r, g]) => { if (g === grp) selected.add(r); });
    render();
  }

  (async function() {
    labels = await (await fetch("/api/labels")).json();
    render();
  })();
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    return HTMLResponse(HTML)


if __name__ == "__main__":
    url = "http://127.0.0.1:8767"
    print(f"Opening A/B Group Labeler at {url} (editing {LABELS_PATH})")
    webbrowser.open(url)
    uvicorn.run(app, host="127.0.0.1", port=8767, log_level="warning")
