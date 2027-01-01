"""Persistent lifetime savings tracker stored separately from the cache database.

Survives DB wipes, library re-scans, and re-grouping.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_LIFETIME_PATH = Path("data/lifetime_stats.json")


def load_lifetime_stats(path: Path | str = DEFAULT_LIFETIME_PATH) -> dict[str, Any]:
    target = Path(path).expanduser()
    if not target.is_file():
        return {"total_deleted_photos": 0, "total_deleted_bytes": 0, "history": []}
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
        return {
            "total_deleted_photos": int(data.get("total_deleted_photos", 0)),
            "total_deleted_bytes": int(data.get("total_deleted_bytes", 0)),
            "history": list(data.get("history", [])),
        }
    except Exception:
        return {"total_deleted_photos": 0, "total_deleted_bytes": 0, "history": []}


def record_lifetime_deletion(
    count: int,
    freed_bytes: int,
    path: Path | str = DEFAULT_LIFETIME_PATH,
) -> dict[str, Any]:
    """Atomically add a completed deletion batch to the lifetime stats file."""
    if count <= 0:
        return load_lifetime_stats(path)
    target = Path(path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    stats = load_lifetime_stats(target)
    stats["total_deleted_photos"] += int(count)
    stats["total_deleted_bytes"] += max(0, int(freed_bytes))
    stats["history"].append(
        {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "deleted_photos": int(count),
            "freed_bytes": max(0, int(freed_bytes)),
        }
    )
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    tmp.replace(target)
    return stats
