"""SQLite storage for photo metadata, cached embeddings, burst groups, and preference vectors.

Never stores raw image bytes.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from photodeclutter.models import PhotoGroup, PhotoRecord

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS photos (
    uuid TEXT PRIMARY KEY,
    library_type TEXT NOT NULL,
    filename TEXT NOT NULL,
    timestamp TEXT,
    path TEXT,
    thumbnail_path TEXT,
    width INTEGER,
    height INTEGER,
    file_size INTEGER,
    is_favorite INTEGER NOT NULL DEFAULT 0,
    has_edits INTEGER NOT NULL DEFAULT 0,
    is_burst_keyframe INTEGER NOT NULL DEFAULT 0,
    in_user_albums INTEGER NOT NULL DEFAULT 0,
    is_raw INTEGER NOT NULL DEFAULT 0,
    is_original INTEGER NOT NULL DEFAULT 1,
    is_missing_local INTEGER NOT NULL DEFAULT 0,
    burst_id TEXT,
    iso INTEGER,
    metadata_json TEXT NOT NULL DEFAULT '{}'
);

CREATE INDEX IF NOT EXISTS idx_photos_timestamp ON photos(timestamp);

CREATE TABLE IF NOT EXISTS embeddings (
    photo_uuid TEXT NOT NULL,
    backend TEXT NOT NULL,
    dim INTEGER NOT NULL,
    vector BLOB NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (photo_uuid, backend),
    FOREIGN KEY (photo_uuid) REFERENCES photos(uuid) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS groups (
    group_id TEXT PRIMARY KEY,
    start_time TEXT,
    end_time TEXT,
    size INTEGER NOT NULL,
    avg_similarity REAL NOT NULL,
    min_similarity REAL NOT NULL,
    max_similarity REAL NOT NULL,
    photo_type TEXT NOT NULL DEFAULT 'unknown',
    status TEXT NOT NULL DEFAULT 'pending',
    estimated_reclaimable_bytes INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS group_members (
    group_id TEXT NOT NULL,
    photo_uuid TEXT NOT NULL,
    rank_index INTEGER,
    score REAL,
    badges_json TEXT NOT NULL DEFAULT '[]',
    PRIMARY KEY (group_id, photo_uuid),
    FOREIGN KEY (group_id) REFERENCES groups(group_id) ON DELETE CASCADE,
    FOREIGN KEY (photo_uuid) REFERENCES photos(uuid) ON DELETE CASCADE
);

-- Stores ONLY numerical feature vectors (no raw images) for Phase 2 ranking & Phase 4 learning.
CREATE TABLE IF NOT EXISTS photo_features (
    photo_uuid TEXT PRIMARY KEY,
    universal_json TEXT NOT NULL,
    portrait_json TEXT NOT NULL,
    face_count INTEGER NOT NULL DEFAULT 0,
    is_utility INTEGER NOT NULL DEFAULT 0,
    is_vertical INTEGER NOT NULL DEFAULT 0,
    width INTEGER NOT NULL DEFAULT 0,
    height INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (photo_uuid) REFERENCES photos(uuid) ON DELETE CASCADE
);

-- Stores ONLY numerical feature vectors (no raw photos or crops) for Phase 4 preference learning.
CREATE TABLE IF NOT EXISTS preference_decisions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    group_id TEXT NOT NULL,
    photo_type TEXT NOT NULL,
    is_vertical INTEGER,
    winner_features_json TEXT NOT NULL,
    loser_features_json TEXT NOT NULL,
    reason_tag TEXT,
    created_at TEXT NOT NULL
);

-- Tracks staged reject-vs-winner pairs for Phase 3 Side-by-Side Final Verification.
CREATE TABLE IF NOT EXISTS staged_decisions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    group_id TEXT NOT NULL,
    winner_uuid TEXT, -- NULL when user marks all photos in the group as bad ("Delete All")
    reject_uuid TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'staged', -- 'staged' | 'kept' | 'deleted'
    reason_tag TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE(group_id, reject_uuid),
    FOREIGN KEY (group_id) REFERENCES groups(group_id) ON DELETE CASCADE,
    FOREIGN KEY (winner_uuid) REFERENCES photos(uuid) ON DELETE CASCADE,
    FOREIGN KEY (reject_uuid) REFERENCES photos(uuid) ON DELETE CASCADE
);

-- Tracks individual photo UUIDs already reviewed (kept/skipped) so they never re-appear in new scans.
-- Survives re-scans and re-grouping.
CREATE TABLE IF NOT EXISTS reviewed_photos (
    photo_uuid TEXT PRIMARY KEY,
    outcome TEXT NOT NULL DEFAULT 'kept', -- 'kept' | 'skipped'
    updated_at TEXT NOT NULL
);
"""


def _dt_to_str(dt: datetime | None) -> str | None:
    return dt.isoformat() if dt is not None else None


def _str_to_dt(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None


class DeclutterStore:
    """Thin SQLite persistence layer for PhotoDeclutter."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path).expanduser()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path))
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON;")
        self.conn.execute("PRAGMA journal_mode = WAL;")
        self.conn.executescript(SCHEMA_SQL)
        # Safe schema migration for existing Phase 1 DBs missing badges_json
        cols = {row["name"] for row in self.conn.execute("PRAGMA table_info(group_members)").fetchall()}
        if "badges_json" not in cols:
            self.conn.execute("ALTER TABLE group_members ADD COLUMN badges_json TEXT NOT NULL DEFAULT '[]'")
        # Safe migration: allow NULL winner_uuid in staged_decisions for "Delete All"
        sd_info = self.conn.execute("PRAGMA table_info(staged_decisions)").fetchall()
        for col in sd_info:
            if col["name"] == "winner_uuid" and col["notnull"] == 1:
                self.conn.executescript(
                    """
                    CREATE TABLE staged_decisions_new (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        group_id TEXT NOT NULL,
                        winner_uuid TEXT,
                        reject_uuid TEXT NOT NULL,
                        status TEXT NOT NULL DEFAULT 'staged',
                        reason_tag TEXT,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL,
                        UNIQUE(group_id, reject_uuid),
                        FOREIGN KEY (group_id) REFERENCES groups(group_id) ON DELETE CASCADE,
                        FOREIGN KEY (winner_uuid) REFERENCES photos(uuid) ON DELETE CASCADE,
                        FOREIGN KEY (reject_uuid) REFERENCES photos(uuid) ON DELETE CASCADE
                    );
                    INSERT INTO staged_decisions_new
                        SELECT id, group_id, winner_uuid, reject_uuid, status, reason_tag, created_at, updated_at
                        FROM staged_decisions;
                    DROP TABLE staged_decisions;
                    ALTER TABLE staged_decisions_new RENAME TO staged_decisions;
                    """
                )
                break
        # Backfill reviewed_photos from existing winners/kept items so prior sessions are remembered.
        now = datetime.now(timezone.utc).isoformat()
        self.conn.execute(
            """
            INSERT OR IGNORE INTO reviewed_photos (photo_uuid, outcome, updated_at)
            SELECT DISTINCT winner_uuid, 'kept', ? FROM staged_decisions WHERE winner_uuid IS NOT NULL
            """,
            (now,),
        )
        self.conn.execute(
            """
            INSERT OR IGNORE INTO reviewed_photos (photo_uuid, outcome, updated_at)
            SELECT DISTINCT reject_uuid, 'kept', ? FROM staged_decisions WHERE status = 'kept'
            """,
            (now,),
        )
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> DeclutterStore:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def upsert_photos(self, records: list[PhotoRecord]) -> None:
        rows = [
            (
                r.uuid,
                r.library_type,
                r.filename,
                _dt_to_str(r.timestamp),
                str(r.path) if r.path else None,
                str(r.thumbnail_path) if r.thumbnail_path else None,
                r.width,
                r.height,
                r.file_size,
                int(r.is_favorite),
                int(r.has_edits),
                int(r.is_burst_keyframe),
                int(r.in_user_albums),
                int(r.is_raw),
                int(r.is_original),
                int(r.is_missing_local),
                r.burst_id,
                r.iso,
                json.dumps(r.metadata),
            )
            for r in records
        ]
        self.conn.executemany(
            """
            INSERT INTO photos (
                uuid, library_type, filename, timestamp, path, thumbnail_path,
                width, height, file_size, is_favorite, has_edits, is_burst_keyframe,
                in_user_albums, is_raw, is_original, is_missing_local, burst_id, iso, metadata_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(uuid) DO UPDATE SET
                filename=excluded.filename,
                timestamp=excluded.timestamp,
                path=excluded.path,
                thumbnail_path=excluded.thumbnail_path,
                width=excluded.width,
                height=excluded.height,
                file_size=excluded.file_size,
                is_favorite=excluded.is_favorite,
                has_edits=excluded.has_edits,
                is_burst_keyframe=excluded.is_burst_keyframe,
                in_user_albums=excluded.in_user_albums,
                is_raw=excluded.is_raw,
                is_original=excluded.is_original,
                is_missing_local=excluded.is_missing_local,
                burst_id=excluded.burst_id,
                iso=excluded.iso,
                metadata_json=excluded.metadata_json
            """,
            rows,
        )
        self.conn.commit()

    def load_photos(self) -> list[PhotoRecord]:
        cur = self.conn.execute("SELECT * FROM photos ORDER BY timestamp IS NULL, timestamp ASC, uuid ASC")
        out: list[PhotoRecord] = []
        for row in cur.fetchall():
            out.append(
                PhotoRecord(
                    uuid=row["uuid"],
                    library_type=row["library_type"],
                    filename=row["filename"],
                    timestamp=_str_to_dt(row["timestamp"]),
                    path=Path(row["path"]) if row["path"] else None,
                    thumbnail_path=Path(row["thumbnail_path"]) if row["thumbnail_path"] else None,
                    width=row["width"],
                    height=row["height"],
                    file_size=row["file_size"],
                    is_favorite=bool(row["is_favorite"]),
                    has_edits=bool(row["has_edits"]),
                    is_burst_keyframe=bool(row["is_burst_keyframe"]),
                    in_user_albums=bool(row["in_user_albums"]),
                    is_raw=bool(row["is_raw"]),
                    is_original=bool(row["is_original"]),
                    is_missing_local=bool(row["is_missing_local"]),
                    burst_id=row["burst_id"],
                    iso=row["iso"],
                    metadata=json.loads(row["metadata_json"] or "{}"),
                )
            )
        return out

    def get_existing_embedding_uuids(self, backend: str) -> set[str]:
        cur = self.conn.execute(
            "SELECT photo_uuid FROM embeddings WHERE backend = ?",
            (backend,),
        )
        return {row["photo_uuid"] for row in cur.fetchall()}

    def save_embeddings(self, backend: str, items: dict[str, np.ndarray]) -> None:
        if not items:
            return
        now = datetime.now(timezone.utc).isoformat()
        rows = []
        for uuid, vec in items.items():
            arr = np.asarray(vec, dtype=np.float32)
            rows.append((uuid, backend, int(arr.shape[0]), arr.tobytes(), now))
        self.conn.executemany(
            """
            INSERT INTO embeddings (photo_uuid, backend, dim, vector, created_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(photo_uuid, backend) DO UPDATE SET
                dim=excluded.dim,
                vector=excluded.vector,
                created_at=excluded.created_at
            """,
            rows,
        )
        self.conn.commit()

    def load_embeddings(self, backend: str) -> dict[str, np.ndarray]:
        cur = self.conn.execute(
            "SELECT photo_uuid, dim, vector FROM embeddings WHERE backend = ?",
            (backend,),
        )
        out: dict[str, np.ndarray] = {}
        for row in cur.fetchall():
            arr = np.frombuffer(row["vector"], dtype=np.float32, count=row["dim"]).copy()
            out[row["photo_uuid"]] = arr
        return out

    def replace_groups(self, groups: list[PhotoGroup]) -> None:
        now = datetime.now(timezone.utc).isoformat()
        self.conn.execute("DELETE FROM group_members")
        self.conn.execute("DELETE FROM groups")
        group_rows = [
            (
                g.group_id,
                _dt_to_str(g.start_time),
                _dt_to_str(g.end_time),
                g.size,
                float(g.avg_similarity),
                float(g.min_similarity),
                float(g.max_similarity),
                g.photo_type,
                g.status,
                int(g.estimated_reclaimable_bytes),
                now,
            )
            for g in groups
        ]
        self.conn.executemany(
            """
            INSERT INTO groups (
                group_id, start_time, end_time, size, avg_similarity,
                min_similarity, max_similarity, photo_type, status,
                estimated_reclaimable_bytes, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            group_rows,
        )
        member_rows = [
            (g.group_id, uuid, idx, None)
            for g in groups
            for idx, uuid in enumerate(g.photo_uuids)
        ]
        self.conn.executemany(
            """
            INSERT INTO group_members (group_id, photo_uuid, rank_index, score)
            VALUES (?, ?, ?, ?)
            """,
            member_rows,
        )
        self.conn.commit()

    def summary_stats(self) -> dict[str, Any]:
        photo_count = self.conn.execute("SELECT COUNT(*) FROM photos").fetchone()[0]
        missing_count = self.conn.execute(
            "SELECT COUNT(*) FROM photos WHERE is_missing_local = 1"
        ).fetchone()[0]
        group_count = self.conn.execute("SELECT COUNT(*) FROM groups").fetchone()[0]
        grouped_photos = self.conn.execute("SELECT COUNT(*) FROM group_members").fetchone()[0]
        reclaimable_bytes = self.conn.execute(
            "SELECT COALESCE(SUM(estimated_reclaimable_bytes), 0) FROM groups"
        ).fetchone()[0]
        emb_counts = {
            row["backend"]: row["cnt"]
            for row in self.conn.execute(
                "SELECT backend, COUNT(*) AS cnt FROM embeddings GROUP BY backend"
            ).fetchall()
        }
        return {
            "total_photos": int(photo_count),
            "missing_local_photos": int(missing_count),
            "group_count": int(group_count),
            "grouped_photos": int(grouped_photos),
            "candidate_deletes": max(0, int(grouped_photos) - int(group_count)),
            "estimated_reclaimable_bytes": int(reclaimable_bytes),
            "embeddings_by_backend": emb_counts,
        }

    def list_groups(self, limit: int = 20) -> list[dict[str, Any]]:
        cur = self.conn.execute(
            """
            SELECT g.*, GROUP_CONCAT(p.filename, ' | ') AS filenames
            FROM groups g
            LEFT JOIN group_members gm ON gm.group_id = g.group_id
            LEFT JOIN photos p ON p.uuid = gm.photo_uuid
            GROUP BY g.group_id
            ORDER BY g.size DESC, g.estimated_reclaimable_bytes DESC
            LIMIT ?
            """,
            (limit,),
        )
        return [dict(row) for row in cur.fetchall()]

    def load_grouped_photo_uuids(self) -> set[str]:
        cur = self.conn.execute("SELECT DISTINCT photo_uuid FROM group_members")
        return {row["photo_uuid"] for row in cur.fetchall()}

    def load_groups_with_members(self) -> list[tuple[dict[str, Any], list[str]]]:
        group_rows = self.conn.execute(
            "SELECT * FROM groups ORDER BY size DESC, estimated_reclaimable_bytes DESC"
        ).fetchall()
        out: list[tuple[dict[str, Any], list[str]]] = []
        for grow in group_rows:
            members = self.conn.execute(
                "SELECT photo_uuid FROM group_members WHERE group_id = ? ORDER BY rank_index IS NULL, rank_index ASC",
                (grow["group_id"],),
            ).fetchall()
            out.append((dict(grow), [m["photo_uuid"] for m in members]))
        return out

    def save_photo_features(self, items: list[Any]) -> None:
        if not items:
            return
        now = datetime.now(timezone.utc).isoformat()
        rows = [
            (
                it.photo_uuid,
                json.dumps(it.universal),
                json.dumps(it.portrait),
                int(it.face_count),
                int(it.is_utility),
                int(it.is_vertical),
                int(it.width),
                int(it.height),
                now,
            )
            for it in items
        ]
        self.conn.executemany(
            """
            INSERT INTO photo_features (
                photo_uuid, universal_json, portrait_json, face_count,
                is_utility, is_vertical, width, height, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(photo_uuid) DO UPDATE SET
                universal_json=excluded.universal_json,
                portrait_json=excluded.portrait_json,
                face_count=excluded.face_count,
                is_utility=excluded.is_utility,
                is_vertical=excluded.is_vertical,
                width=excluded.width,
                height=excluded.height,
                updated_at=excluded.updated_at
            """,
            rows,
        )
        self.conn.commit()

    def load_photo_features(self) -> dict[str, Any]:
        from photodeclutter.scoring.features import PhotoFeatures

        cur = self.conn.execute("SELECT * FROM photo_features")
        out: dict[str, PhotoFeatures] = {}
        for row in cur.fetchall():
            out[row["photo_uuid"]] = PhotoFeatures(
                photo_uuid=row["photo_uuid"],
                universal=json.loads(row["universal_json"]),
                portrait=json.loads(row["portrait_json"]),
                face_count=int(row["face_count"]),
                is_utility=bool(row["is_utility"]),
                is_vertical=bool(row["is_vertical"]),
                width=int(row["width"]),
                height=int(row["height"]),
            )
        return out

    def update_group_rankings(self, group_id: str, photo_type: str, ranked: list[Any]) -> None:
        self.conn.execute(
            "UPDATE groups SET photo_type = ? WHERE group_id = ?",
            (photo_type, group_id),
        )
        rows = [
            (r.rank_index, float(r.score), json.dumps(r.badges), group_id, r.photo_uuid)
            for r in ranked
        ]
        self.conn.executemany(
            """
            UPDATE group_members
            SET rank_index = ?, score = ?, badges_json = ?
            WHERE group_id = ? AND photo_uuid = ?
            """,
            rows,
        )
        self.conn.commit()

    def get_ui_stats(self) -> dict[str, Any]:
        total_groups = self.conn.execute("SELECT COUNT(*) FROM groups").fetchone()[0]
        pending_groups = self.conn.execute(
            "SELECT COUNT(*) FROM groups WHERE status = 'pending'"
        ).fetchone()[0]
        staged_groups = self.conn.execute(
            "SELECT COUNT(*) FROM groups WHERE status = 'staged'"
        ).fetchone()[0]
        skipped_groups = self.conn.execute(
            "SELECT COUNT(*) FROM groups WHERE status = 'skipped'"
        ).fetchone()[0]
        staged_rejects = self.conn.execute(
            "SELECT COUNT(*) FROM staged_decisions WHERE status = 'staged'"
        ).fetchone()[0]
        deleted_count = self.conn.execute(
            "SELECT COUNT(*) FROM staged_decisions WHERE status = 'deleted'"
        ).fetchone()[0]
        staged_bytes = self.conn.execute(
            """
            SELECT COALESCE(SUM(p.file_size), 0)
            FROM staged_decisions sd
            JOIN photos p ON p.uuid = sd.reject_uuid
            WHERE sd.status = 'staged'
            """
        ).fetchone()[0]
        deleted_bytes = self.conn.execute(
            """
            SELECT COALESCE(SUM(p.file_size), 0)
            FROM staged_decisions sd
            JOIN photos p ON p.uuid = sd.reject_uuid
            WHERE sd.status = 'deleted'
            """
        ).fetchone()[0]
        pref_count = self.conn.execute("SELECT COUNT(*) FROM preference_decisions").fetchone()[0]
        kept_count = self.conn.execute(
            "SELECT COUNT(*) FROM reviewed_photos WHERE outcome = 'kept'"
        ).fetchone()[0]
        return {
            "total_groups": int(total_groups),
            "pending_groups": int(pending_groups),
            "staged_groups": int(staged_groups),
            "skipped_groups": int(skipped_groups),
            "staged_rejects": int(staged_rejects),
            "deleted_count": int(deleted_count),
            "staged_bytes": int(staged_bytes),
            "deleted_bytes": int(deleted_bytes),
            "kept_count": int(kept_count),
            "preference_decisions": int(pref_count),
        }

    def list_groups_for_ui(self, status: str | None = None) -> list[dict[str, Any]]:
        if status and status != "all":
            rows = self.conn.execute(
                """
                SELECT * FROM groups
                WHERE status = ?
                ORDER BY size DESC, estimated_reclaimable_bytes DESC
                """,
                (status,),
            ).fetchall()
        else:
            rows = self.conn.execute(
                """
                SELECT * FROM groups
                ORDER BY
                    CASE status WHEN 'pending' THEN 0 WHEN 'staged' THEN 1 WHEN 'skipped' THEN 2 ELSE 3 END,
                    size DESC,
                    estimated_reclaimable_bytes DESC
                """
            ).fetchall()
        return [dict(r) for r in rows]

    def get_group_detail(self, group_id: str) -> dict[str, Any] | None:
        grow = self.conn.execute(
            "SELECT * FROM groups WHERE group_id = ?",
            (group_id,),
        ).fetchone()
        if grow is None:
            return None

        members = self.conn.execute(
            """
            SELECT p.*, gm.rank_index, gm.score, gm.badges_json,
                   pf.universal_json, pf.portrait_json, pf.face_count, pf.is_utility
            FROM group_members gm
            JOIN photos p ON p.uuid = gm.photo_uuid
            LEFT JOIN photo_features pf ON pf.photo_uuid = p.uuid
            WHERE gm.group_id = ?
            ORDER BY gm.rank_index IS NULL, gm.rank_index ASC
            """,
            (group_id,),
        ).fetchall()

        photos_out: list[dict[str, Any]] = []
        for m in members:
            universal = json.loads(m["universal_json"]) if m["universal_json"] else {}
            portrait = json.loads(m["portrait_json"]) if m["portrait_json"] else {}
            meta = json.loads(m["metadata_json"] or "{}")
            photos_out.append(
                {
                    "uuid": m["uuid"],
                    "filename": m["filename"],
                    "timestamp": m["timestamp"],
                    "location": meta.get("location"),
                    "width": m["width"],
                    "height": m["height"],
                    "file_size": m["file_size"],
                    "is_favorite": bool(m["is_favorite"]),
                    "has_edits": bool(m["has_edits"]),
                    "is_raw": bool(m["is_raw"]),
                    "is_missing_local": bool(m["is_missing_local"]),
                    "rank_index": m["rank_index"],
                    "score": m["score"],
                    "badges": json.loads(m["badges_json"] or "[]"),
                    "face_count": int(m["face_count"] or 0),
                    "is_utility": bool(m["is_utility"]),
                    "universal": universal,
                    "portrait": portrait,
                }
            )

        out = dict(grow)
        out["photos"] = photos_out

        # Compute statistical recommended_keepers using Bradley-Terry margin + DINO diversity
        # (and let lower DINO similarity override 'Missing face' when photos depict different people).
        # Junk groups are screenshots/receipts/utility clutter -> all pre-selected to delete!
        recommended: list[str] = []
        if photos_out and grow["photo_type"] != "junk":
            top = photos_out[0]
            recommended.append(top["uuid"])
            top_score = top["score"]
            if top_score is not None:
                # Load cached DINO embeddings for these members (any available backend)
                member_uuids = [p["uuid"] for p in photos_out]
                ph = ",".join("?" for _ in member_uuids)
                emb_rows = self.conn.execute(
                    f"SELECT photo_uuid, dim, vector FROM embeddings WHERE photo_uuid IN ({ph})",
                    member_uuids,
                ).fetchall()
                embs: dict[str, np.ndarray] = {}
                for er in emb_rows:
                    embs[er["photo_uuid"]] = np.frombuffer(er["vector"], dtype=np.float32, count=er["dim"]).copy()

                top_emb = embs.get(top["uuid"])
                # P(top beats p) = sigmoid(top_score - p_score) < 0.62 -> Δ <= ~0.49
                tossup_margin = 0.49

                for p in photos_out[1:]:
                    p_score = p["score"]
                    if p_score is None:
                        continue
                    badges_lower = " ".join(p.get("badges") or []).lower()
                    has_blink = "blink" in badges_lower
                    has_utility = "utility" in badges_lower
                    has_missing_face = "missing" in badges_lower

                    sim = None
                    if top_emb is not None and p["uuid"] in embs:
                        sim = float(np.dot(top_emb, embs[p["uuid"]]))

                    # If visually distinct enough (e.g., different person/pose), override 'Missing face'
                    likely_different_shot = sim is not None and sim < 0.94
                    near_identical_dup = sim is not None and sim >= 0.98

                    if has_blink or has_utility:
                        continue
                    if has_missing_face and not likely_different_shot:
                        continue
                    if near_identical_dup:
                        continue

                    delta = float(top_score) - float(p_score)
                    if delta <= tossup_margin or (has_missing_face and likely_different_shot):
                        recommended.append(p["uuid"])

                # Never suggest keeping EVERY photo in a group — always suggest at least
                # the lowest-ranked photo as a candidate to delete.
                if len(photos_out) >= 2 and len(recommended) >= len(photos_out):
                    lowest_uuid = photos_out[-1]["uuid"]
                    recommended = [u for u in recommended if u != lowest_uuid]

        out["recommended_keepers"] = recommended
        return out

    def _log_preference_pair(
        self,
        group_id: str,
        photo_type: str,
        winner_uuid: str,
        loser_uuid: str,
        reason_tag: str | None = None,
    ) -> None:
        if photo_type == "junk":
            return
        wf = self.conn.execute(
            "SELECT universal_json, portrait_json, is_vertical FROM photo_features WHERE photo_uuid = ?",
            (winner_uuid,),
        ).fetchone()
        lf = self.conn.execute(
            "SELECT universal_json, portrait_json FROM photo_features WHERE photo_uuid = ?",
            (loser_uuid,),
        ).fetchone()
        if wf is None or lf is None:
            return
        w_vec = {**json.loads(wf["universal_json"]), **json.loads(wf["portrait_json"])}
        l_vec = {**json.loads(lf["universal_json"]), **json.loads(lf["portrait_json"])}
        now = datetime.now(timezone.utc).isoformat()
        self.conn.execute(
            """
            INSERT INTO preference_decisions (
                group_id, photo_type, is_vertical, winner_features_json,
                loser_features_json, reason_tag, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                group_id,
                photo_type,
                int(wf["is_vertical"]),
                json.dumps(w_vec),
                json.dumps(l_vec),
                reason_tag,
                now,
            ),
        )

    def stage_group_decision(
        self,
        group_id: str,
        winner_uuids: list[str],
        reject_uuids: list[str],
        reason_tag: str | None = None,
    ) -> None:
        if not winner_uuids and not reject_uuids:
            raise ValueError("No photos specified for decision.")
        now = datetime.now(timezone.utc).isoformat()
        primary_winner: str | None = winner_uuids[0] if winner_uuids else None
        grow = self.conn.execute(
            "SELECT photo_type FROM groups WHERE group_id = ?",
            (group_id,),
        ).fetchone()
        photo_type = grow["photo_type"] if grow else "unknown"

        self.conn.execute("DELETE FROM staged_decisions WHERE group_id = ?", (group_id,))
        for r_uuid in reject_uuids:
            self.conn.execute(
                """
                INSERT INTO staged_decisions (
                    group_id, winner_uuid, reject_uuid, status, reason_tag, created_at, updated_at
                ) VALUES (?, ?, ?, 'staged', ?, ?, ?)
                """,
                (group_id, primary_winner, r_uuid, reason_tag, now, now),
            )
            if primary_winner is not None:
                self._log_preference_pair(group_id, photo_type, primary_winner, r_uuid, reason_tag)

        # Remember all kept winners permanently so they don't re-appear in future scans.
        for w_uuid in winner_uuids:
            self.conn.execute(
                """
                INSERT INTO reviewed_photos (photo_uuid, outcome, updated_at)
                VALUES (?, 'kept', ?)
                ON CONFLICT(photo_uuid) DO UPDATE SET outcome='kept', updated_at=excluded.updated_at
                """,
                (w_uuid, now),
            )

        new_status = "staged" if reject_uuids else "reviewed"
        self.conn.execute(
            "UPDATE groups SET status = ? WHERE group_id = ?",
            (new_status, group_id),
        )
        self.conn.commit()

    def skip_group(self, group_id: str) -> None:
        now = datetime.now(timezone.utc).isoformat()
        members = self.conn.execute(
            "SELECT photo_uuid FROM group_members WHERE group_id = ?",
            (group_id,),
        ).fetchall()
        for m in members:
            self.conn.execute(
                """
                INSERT INTO reviewed_photos (photo_uuid, outcome, updated_at)
                VALUES (?, 'skipped', ?)
                ON CONFLICT(photo_uuid) DO NOTHING
                """,
                (m["photo_uuid"], now),
            )
        self.conn.execute(
            "UPDATE groups SET status = 'skipped' WHERE group_id = ?",
            (group_id,),
        )
        self.conn.commit()

    def get_reviewed_uuids(self, include_skipped: bool = True) -> set[str]:
        if include_skipped:
            rows = self.conn.execute("SELECT photo_uuid FROM reviewed_photos").fetchall()
        else:
            rows = self.conn.execute(
                "SELECT photo_uuid FROM reviewed_photos WHERE outcome = 'kept'"
            ).fetchall()
        deleted_rows = self.conn.execute(
            "SELECT DISTINCT reject_uuid FROM staged_decisions WHERE status = 'deleted'"
        ).fetchall()
        return {r[0] for r in rows} | {r[0] for r in deleted_rows}

    def list_staged_pairs(self) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            """
            SELECT sd.id, sd.group_id, sd.winner_uuid, sd.reject_uuid, sd.status, sd.reason_tag,
                   g.photo_type,
                   wp.filename AS winner_filename, wp.file_size AS winner_size,
                   wp.timestamp AS winner_timestamp, wp.metadata_json AS winner_meta,
                   wm.score AS winner_score, wm.badges_json AS winner_badges,
                   rp.filename AS reject_filename, rp.file_size AS reject_size,
                   rp.timestamp AS reject_timestamp, rp.metadata_json AS reject_meta,
                   rm.score AS reject_score, rm.badges_json AS reject_badges
            FROM staged_decisions sd
            JOIN groups g ON g.group_id = sd.group_id
            LEFT JOIN photos wp ON wp.uuid = sd.winner_uuid
            JOIN photos rp ON rp.uuid = sd.reject_uuid
            LEFT JOIN group_members wm ON wm.group_id = sd.group_id AND wm.photo_uuid = sd.winner_uuid
            LEFT JOIN group_members rm ON rm.group_id = sd.group_id AND rm.photo_uuid = sd.reject_uuid
            WHERE sd.status = 'staged'
            ORDER BY sd.id ASC
            """
        ).fetchall()
        out = []
        keepers_cache: dict[str, list[dict[str, Any]]] = {}
        for r in rows:
            gid = r["group_id"]
            if gid not in keepers_cache:
                k_rows = self.conn.execute(
                    """
                    SELECT p.uuid, p.filename, p.file_size, p.timestamp, p.metadata_json,
                           gm.score, gm.badges_json
                    FROM group_members gm
                    JOIN photos p ON p.uuid = gm.photo_uuid
                    WHERE gm.group_id = ?
                      AND p.uuid NOT IN (
                          SELECT reject_uuid FROM staged_decisions
                          WHERE group_id = ? AND status IN ('staged', 'deleted')
                      )
                    ORDER BY gm.rank_index IS NULL, gm.rank_index ASC
                    """,
                    (gid, gid),
                ).fetchall()
                keepers_cache[gid] = [
                    {
                        "uuid": kr["uuid"],
                        "filename": kr["filename"],
                        "file_size": kr["file_size"],
                        "timestamp": kr["timestamp"],
                        "location": json.loads(kr["metadata_json"] or "{}").get("location"),
                        "score": kr["score"],
                        "badges": json.loads(kr["badges_json"] or "[]"),
                    }
                    for kr in k_rows
                ]

            w_meta = json.loads(r["winner_meta"] or "{}") if r["winner_uuid"] else {}
            r_meta = json.loads(r["reject_meta"] or "{}")
            winner_obj = (
                {
                    "uuid": r["winner_uuid"],
                    "filename": r["winner_filename"],
                    "file_size": r["winner_size"],
                    "timestamp": r["winner_timestamp"],
                    "location": w_meta.get("location"),
                    "score": r["winner_score"],
                    "badges": json.loads(r["winner_badges"] or "[]"),
                }
                if r["winner_uuid"]
                else None
            )
            out.append(
                {
                    "id": int(r["id"]),
                    "group_id": gid,
                    "photo_type": r["photo_type"],
                    "reason_tag": r["reason_tag"],
                    "winner": winner_obj,
                    "keepers": keepers_cache[gid] if winner_obj is not None else [],
                    "reject": {
                        "uuid": r["reject_uuid"],
                        "filename": r["reject_filename"],
                        "file_size": r["reject_size"],
                        "timestamp": r["reject_timestamp"],
                        "location": r_meta.get("location"),
                        "score": r["reject_score"],
                        "badges": json.loads(r["reject_badges"] or "[]"),
                    },
                }
            )
        return out

    def swap_staged_pair(self, pair_id: int, reason_tag: str | None = None) -> dict[str, Any] | None:
        row = self.conn.execute(
            """
            SELECT sd.*, g.photo_type
            FROM staged_decisions sd
            JOIN groups g ON g.group_id = sd.group_id
            WHERE sd.id = ?
            """,
            (pair_id,),
        ).fetchone()
        if row is None:
            return None
        old_winner = row["winner_uuid"]
        old_reject = row["reject_uuid"]
        now = datetime.now(timezone.utc).isoformat()
        self.conn.execute(
            """
            UPDATE staged_decisions
            SET winner_uuid = ?, reject_uuid = ?, reason_tag = ?, updated_at = ?
            WHERE id = ?
            """,
            (old_reject, old_winner, reason_tag, now, pair_id),
        )
        self._log_preference_pair(
            row["group_id"],
            row["photo_type"],
            old_reject,
            old_winner,
            reason_tag or "swap",
        )
        self.conn.commit()
        return {"id": pair_id, "winner_uuid": old_reject, "reject_uuid": old_winner}

    def keep_both_staged_pair(self, pair_id: int) -> bool:
        now = datetime.now(timezone.utc).isoformat()
        row = self.conn.execute(
            "SELECT reject_uuid FROM staged_decisions WHERE id = ?",
            (pair_id,),
        ).fetchone()
        cur = self.conn.execute(
            "UPDATE staged_decisions SET status = 'kept', updated_at = ? WHERE id = ?",
            (now, pair_id),
        )
        if row is not None:
            self.conn.execute(
                """
                INSERT INTO reviewed_photos (photo_uuid, outcome, updated_at)
                VALUES (?, 'kept', ?)
                ON CONFLICT(photo_uuid) DO UPDATE SET outcome='kept', updated_at=excluded.updated_at
                """,
                (row["reject_uuid"], now),
            )
        self.conn.commit()
        return cur.rowcount > 0

    def reopen_group_for_review(self, group_id: str) -> bool:
        """Move a staged, reviewed, or skipped group back to 'pending' inside Review Groups."""
        self.conn.execute(
            "DELETE FROM staged_decisions WHERE group_id = ? AND status = 'staged'",
            (group_id,),
        )
        self.conn.execute(
            """
            DELETE FROM reviewed_photos
            WHERE outcome IN ('kept', 'skipped')
              AND photo_uuid IN (SELECT photo_uuid FROM group_members WHERE group_id = ?)
            """,
            (group_id,),
        )
        cur = self.conn.execute(
            "UPDATE groups SET status = 'pending' WHERE group_id = ?",
            (group_id,),
        )
        self.conn.commit()
        return cur.rowcount > 0

    def move_keeper_to_staged(self, group_id: str, photo_uuid: str) -> bool:
        """Move a currently kept photo inside a staged group over to 'to delete'."""
        now = datetime.now(timezone.utc).isoformat()
        grow = self.conn.execute(
            "SELECT photo_type FROM groups WHERE group_id = ?",
            (group_id,),
        ).fetchone()
        if grow is None:
            return False

        # Find remaining keepers in this group (excluding this photo and staged/deleted items)
        other_row = self.conn.execute(
            """
            SELECT gm.photo_uuid
            FROM group_members gm
            WHERE gm.group_id = ?
              AND gm.photo_uuid != ?
              AND gm.photo_uuid NOT IN (
                  SELECT reject_uuid FROM staged_decisions
                  WHERE group_id = ? AND status IN ('staged', 'deleted')
              )
            ORDER BY gm.rank_index IS NULL, gm.rank_index ASC
            LIMIT 1
            """,
            (group_id, photo_uuid, group_id),
        ).fetchone()
        new_winner = other_row["photo_uuid"] if other_row is not None else None

        # Remove from reviewed_photos since user changed their mind
        self.conn.execute("DELETE FROM reviewed_photos WHERE photo_uuid = ?", (photo_uuid,))

        # Insert or flip back to 'staged'
        self.conn.execute(
            """
            INSERT INTO staged_decisions (
                group_id, winner_uuid, reject_uuid, status, reason_tag, created_at, updated_at
            ) VALUES (?, ?, ?, 'staged', NULL, ?, ?)
            ON CONFLICT(group_id, reject_uuid) DO UPDATE SET
                winner_uuid=excluded.winner_uuid,
                status='staged',
                updated_at=excluded.updated_at
            """,
            (group_id, new_winner, photo_uuid, now, now),
        )
        # Update any other staged rows in this group that pointed to the demoted winner
        self.conn.execute(
            "UPDATE staged_decisions SET winner_uuid = ?, updated_at = ? WHERE group_id = ? AND winner_uuid = ?",
            (new_winner, now, group_id, photo_uuid),
        )
        self.conn.execute(
            "UPDATE groups SET status = 'staged' WHERE group_id = ?",
            (group_id,),
        )
        if new_winner is not None:
            self._log_preference_pair(group_id, grow["photo_type"], new_winner, photo_uuid, "demote")
        self.conn.commit()
        return True

    def get_staged_photo_records(self) -> list[tuple[int, PhotoRecord]]:
        rows = self.conn.execute(
            """
            SELECT sd.id, p.*
            FROM staged_decisions sd
            JOIN photos p ON p.uuid = sd.reject_uuid
            WHERE sd.status = 'staged'
            ORDER BY sd.id ASC
            """
        ).fetchall()
        out: list[tuple[int, PhotoRecord]] = []
        for row in rows:
            out.append(
                (
                    int(row["id"]),
                    PhotoRecord(
                        uuid=row["uuid"],
                        library_type=row["library_type"],
                        filename=row["filename"],
                        timestamp=_str_to_dt(row["timestamp"]),
                        path=Path(row["path"]) if row["path"] else None,
                        thumbnail_path=Path(row["thumbnail_path"]) if row["thumbnail_path"] else None,
                        width=row["width"],
                        height=row["height"],
                        file_size=row["file_size"],
                        is_favorite=bool(row["is_favorite"]),
                        has_edits=bool(row["has_edits"]),
                        is_burst_keyframe=bool(row["is_burst_keyframe"]),
                        in_user_albums=bool(row["in_user_albums"]),
                        is_raw=bool(row["is_raw"]),
                        is_original=bool(row["is_original"]),
                        is_missing_local=bool(row["is_missing_local"]),
                        burst_id=row["burst_id"],
                        iso=row["iso"],
                        metadata=json.loads(row["metadata_json"] or "{}"),
                    ),
                )
            )
        return out

    def mark_staged_deleted(self, pair_ids: list[int]) -> None:
        if not pair_ids:
            return
        now = datetime.now(timezone.utc).isoformat()
        placeholders = ",".join("?" for _ in pair_ids)
        rows = self.conn.execute(
            f"SELECT DISTINCT reject_uuid FROM staged_decisions WHERE id IN ({placeholders})",
            pair_ids,
        ).fetchall()
        deleted_uuids = [r["reject_uuid"] for r in rows]

        self.conn.execute(
            f"UPDATE staged_decisions SET status = 'deleted', updated_at = ? WHERE id IN ({placeholders})",
            [now, *pair_ids],
        )
        # Drop cached embedding vectors (global + subject) and features for deleted photos.
        if deleted_uuids:
            u_ph = ",".join("?" for _ in deleted_uuids)
            self.conn.execute(f"DELETE FROM embeddings WHERE photo_uuid IN ({u_ph})", deleted_uuids)
            self.conn.execute(f"DELETE FROM photo_features WHERE photo_uuid IN ({u_ph})", deleted_uuids)

        self.conn.execute(
            """
            UPDATE groups
            SET status = 'deleted'
            WHERE status = 'staged'
              AND group_id NOT IN (
                  SELECT DISTINCT group_id FROM staged_decisions WHERE status = 'staged'
              )
            """
        )
        self.conn.commit()
