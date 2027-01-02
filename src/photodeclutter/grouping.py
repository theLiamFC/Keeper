"""Time-gated cosine-similarity burst and photoshoot grouping."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from datetime import datetime

import numpy as np

from photodeclutter.models import PhotoGroup, PhotoRecord


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


def _pair_stats(mat: np.ndarray, indices: list[int]) -> tuple[float, float, float]:
    """Compute (avg, min, max) pairwise cosine similarity within a component."""
    if len(indices) < 2:
        return 1.0, 1.0, 1.0
    sub = mat[indices]
    sims = sub @ sub.T
    tri = np.triu_indices(len(indices), k=1)
    vals = sims[tri]
    return float(vals.mean()), float(vals.min()), float(vals.max())


def _split_chained_component(
    indices: list[int],
    mat: np.ndarray,
    base_threshold: float,
    max_group_size: int,
) -> list[list[int]]:
    """Prevent transitive chaining in huge shoots by tightening threshold slightly."""
    if len(indices) <= max_group_size:
        return [indices]

    # Greedy centroid-based sub-clustering using a slightly tighter threshold
    tight_thresh = min(0.97, base_threshold + 0.04)
    clusters: list[list[int]] = []
    centroids: list[np.ndarray] = []

    for idx in indices:
        vec = mat[idx]
        best_c = -1
        best_sim = -1.0
        for ci, c in enumerate(centroids):
            sim = float(np.dot(vec, c))
            if sim > best_sim:
                best_sim = sim
                best_c = ci
        if best_c >= 0 and best_sim >= tight_thresh and len(clusters[best_c]) < max_group_size:
            clusters[best_c].append(idx)
            updated = mat[clusters[best_c]].mean(axis=0)
            norm = float(np.linalg.norm(updated))
            centroids[best_c] = updated / norm if norm > 0 else updated
        else:
            clusters.append([idx])
            centroids.append(vec.copy())

    return [c for c in clusters if len(c) >= 2]


def bucket_key(photo: PhotoRecord, bucket_by: str) -> str | None:
    """Return metadata time-bucket key for fast pre-filtering ('day', 'hour', or 'none')."""
    mode = bucket_by.lower().strip()
    if mode == "none":
        return "__all__"
    if photo.timestamp is None:
        return None
    if mode == "day":
        return photo.timestamp.strftime("%Y-%m-%d")
    if mode == "hour":
        return photo.timestamp.strftime("%Y-%m-%dT%H")
    raise ValueError(f"Unknown bucket_by '{bucket_by}'. Use day|hour|none.")


def filter_candidate_photos_for_embedding(
    photos: list[PhotoRecord],
    bucket_by: str = "day",
    max_time_gap_seconds: float = 120.0,
) -> list[PhotoRecord]:
    """Skip singleton photos that have no same-day / same-hour / same-burst neighbor.

    Avoids running DINO/SigLIP inference on standalone shots that can never form a group.
    """
    if len(photos) < 2:
        return []

    mode = bucket_by.lower().strip()
    if mode not in {"day", "hour", "none"}:
        raise ValueError(f"Unknown bucket_by '{bucket_by}'. Use day|hour|none.")

    # Always keep photos sharing a native burst_id
    burst_counts: dict[str, int] = defaultdict(int)
    for p in photos:
        if p.burst_id:
            burst_counts[p.burst_id] += 1

    keep_uuids: set[str] = {p.uuid for p in photos if p.burst_id and burst_counts[p.burst_id] >= 2}

    if mode in {"day", "hour"}:
        buckets: dict[str | None, list[PhotoRecord]] = defaultdict(list)
        for p in photos:
            buckets[bucket_key(p, mode)].append(p)
        for bkey, items in buckets.items():
            if bkey is None or len(items) < 2:
                continue
            # Within the bucket, further check if any neighbor is within max_time_gap_seconds
            sorted_items = sorted(items, key=lambda x: x.timestamp or datetime.min)
            for i, cur in enumerate(sorted_items):
                if cur.timestamp is None:
                    continue
                has_prev = (
                    i > 0
                    and sorted_items[i - 1].timestamp is not None
                    and (cur.timestamp - sorted_items[i - 1].timestamp).total_seconds() <= max_time_gap_seconds
                )
                has_next = (
                    i + 1 < len(sorted_items)
                    and sorted_items[i + 1].timestamp is not None
                    and (sorted_items[i + 1].timestamp - cur.timestamp).total_seconds() <= max_time_gap_seconds
                )
                if has_prev or has_next:
                    keep_uuids.add(cur.uuid)
    else:
        sorted_items = sorted(
            [p for p in photos if p.timestamp is not None],
            key=lambda x: x.timestamp or datetime.min,
        )
        for i, cur in enumerate(sorted_items):
            assert cur.timestamp is not None
            has_prev = (
                i > 0
                and sorted_items[i - 1].timestamp is not None
                and (cur.timestamp - sorted_items[i - 1].timestamp).total_seconds() <= max_time_gap_seconds
            )
            has_next = (
                i + 1 < len(sorted_items)
                and sorted_items[i + 1].timestamp is not None
                and (sorted_items[i + 1].timestamp - cur.timestamp).total_seconds() <= max_time_gap_seconds
            )
            if has_prev or has_next:
                keep_uuids.add(cur.uuid)

    return [p for p in photos if p.uuid in keep_uuids]


def group_similar_photos(
    photos: list[PhotoRecord],
    embeddings: dict[str, np.ndarray],
    max_time_gap_seconds: float = 120.0,
    similarity_threshold: float = 0.87,
    max_group_size_before_split: int = 40,
    bucket_by: str = "day",
    match_orientation: bool = True,
    subject_embeddings: dict[str, np.ndarray] | None = None,
    subject_blend_alpha: float = 0.50,
    burst_bypass_seconds: float = 3.0,
    ambiguous_band: tuple[float, float] = (0.50, 0.96),
) -> list[PhotoGroup]:
    """Cluster near-duplicate burst photos using capture time gating + cosine similarity.

    When `subject_embeddings` are provided (foreground-masked DINOv2 vectors), pairs inside
    `ambiguous_band` whose capture gap exceeds `burst_bypass_seconds` use a blended score:
        subject_blend_alpha * global_sim + (1 - subject_blend_alpha) * subject_sim
    Assumes embeddings are L2-normalized float32 vectors.
    """
    candidates = [p for p in photos if p.uuid in embeddings]
    if len(candidates) < 2:
        return []

    # Sort chronologically; photos without timestamps are grouped together at the end
    candidates.sort(key=lambda p: (p.timestamp is None, p.timestamp or datetime.min, p.uuid))
    n = len(candidates)
    mat = np.vstack([embeddings[p.uuid] for p in candidates]).astype(np.float32)
    bkeys = [bucket_key(p, bucket_by) for p in candidates]

    uf = _UnionFind(n)

    # Sliding time window keeps comparison fast even for huge libraries
    for i in range(n):
        ti = candidates[i].timestamp
        vi = mat[i]
        bi = candidates[i].burst_id
        ki = bkeys[i]

        for j in range(i + 1, n):
            tj = candidates[j].timestamp
            bj = candidates[j].burst_id
            kj = bkeys[j]

            same_native_burst = bool(bi and bj and bi == bj)

            gap_sec: float | None = None
            if not same_native_burst:
                if (
                    match_orientation
                    and candidates[i].is_vertical is not None
                    and candidates[j].is_vertical is not None
                    and candidates[i].is_vertical != candidates[j].is_vertical
                ):
                    continue
                if bucket_by != "none" and (ki is None or kj is None or ki != kj):
                    if ti is not None and tj is not None and (tj - ti).total_seconds() > max_time_gap_seconds:
                        break
                    continue
                if ti is not None and tj is not None:
                    gap_sec = (tj - ti).total_seconds()
                    if gap_sec > max_time_gap_seconds:
                        # Sorted by timestamp, so no later photo can fit in the window
                        break
                elif ti != tj:
                    # One has a timestamp and the other doesn't — skip cross-matching
                    continue

            sim = float(np.dot(vi, mat[j]))
            if (
                not same_native_burst
                and subject_embeddings is not None
                and ambiguous_band[0] <= sim < ambiguous_band[1]
                and (gap_sec is None or gap_sec > burst_bypass_seconds)
            ):
                si = subject_embeddings.get(candidates[i].uuid)
                sj = subject_embeddings.get(candidates[j].uuid)
                if si is not None and sj is not None:
                    subj_sim = float(np.dot(si, sj))
                    sim = subject_blend_alpha * sim + (1.0 - subject_blend_alpha) * subj_sim
            if same_native_burst or sim >= similarity_threshold:
                uf.union(i, j)

    components: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        components[uf.find(i)].append(i)

    groups: list[PhotoGroup] = []
    for comp in components.values():
        if len(comp) < 2:
            continue

        sub_clusters = _split_chained_component(
            comp, mat, similarity_threshold, max_group_size_before_split
        )
        for cluster in sub_clusters:
            uuids = [candidates[idx].uuid for idx in cluster]
            times = [candidates[idx].timestamp for idx in cluster if candidates[idx].timestamp is not None]
            sizes = [candidates[idx].file_size or 0 for idx in cluster]
            # Reclaimable estimate = total bytes minus the largest single file (conservative winner keep)
            reclaimable = max(0, sum(sizes) - (max(sizes) if sizes else 0))
            avg_sim, min_sim, max_sim = _pair_stats(mat, cluster)

            gid_seed = "|".join(sorted(uuids))
            group_id = f"grp-{hashlib.sha1(gid_seed.encode()).hexdigest()[:16]}"

            groups.append(
                PhotoGroup(
                    group_id=group_id,
                    photo_uuids=uuids,
                    start_time=min(times) if times else None,
                    end_time=max(times) if times else None,
                    avg_similarity=avg_sim,
                    min_similarity=min_sim,
                    max_similarity=max_sim,
                    estimated_reclaimable_bytes=reclaimable,
                )
            )

    groups.sort(key=lambda g: (g.size, g.estimated_reclaimable_bytes), reverse=True)
    return groups
