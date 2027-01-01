"""Command-line interface for PhotoDeclutter Phase 1 MVP."""

from __future__ import annotations

import argparse
from pathlib import Path

from photodeclutter.adapters import open_library
from photodeclutter.config import AppConfig
from photodeclutter.embeddings import AVAILABLE_BACKENDS, create_embedder
from photodeclutter.grouping import filter_candidate_photos_for_embedding, group_similar_photos
from photodeclutter.scoring.features import extract_photo_features
from photodeclutter.scoring.preferences import load_blended_weights
from photodeclutter.scoring.ranker import rank_group
from photodeclutter.storage import DeclutterStore


def _fmt_bytes(num_bytes: int) -> str:
    value = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024 or unit == "TB":
            return f"{value:.1f} {unit}"
        value /= 1024.0
    return f"{num_bytes} B"


def _cmd_scan(args: argparse.Namespace) -> int:
    cfg = AppConfig(
        db_path=Path(args.db),
        embedding_backend=args.backend,
        device=args.device,
        batch_size=args.batch_size,
        max_time_gap_seconds=args.time_window,
        bucket_by=args.bucket,
        similarity_threshold=args.threshold,
    )
    resolved_device = cfg.resolved_device()
    adapter = open_library(args.library, library_type=args.library_type)
    print(f"Scanning [{adapter.library_type}] library: {adapter.library_path}")
    print(f"Using backend={cfg.embedding_backend} on device={resolved_device}")

    if adapter.library_type == "apple_photos":
        photos = list(
            adapter.iter_photos(
                limit=args.limit,
                exclude_shared=not args.include_shared,
                camera_filter=args.camera,
                filename_prefix=args.prefix,
                min_size_mb=args.min_size_mb,
                sort_order=args.order,
            )
        )
    else:
        photos = list(adapter.iter_photos(limit=args.limit))
    print(f"Indexed {len(photos)} photos (read-only).")

    with DeclutterStore(cfg.db_path) as store:
        store.upsert_photos(photos)

        # Pre-filter by day/hour bucket + time window so standalone shots skip GPU embedding entirely
        candidates = filter_candidate_photos_for_embedding(
            photos,
            bucket_by=cfg.bucket_by,
            max_time_gap_seconds=cfg.max_time_gap_seconds,
        )
        skipped_singletons = len(photos) - len(candidates)

        existing = store.get_existing_embedding_uuids(cfg.embedding_backend)
        to_embed = [
            p
            for p in candidates
            if p.uuid not in existing and p.best_preview_path is not None
        ]
        skipped_missing = sum(1 for p in candidates if p.best_preview_path is None)

        print(
            f"Bucket={cfg.bucket_by} (window={cfg.max_time_gap_seconds:.0f}s) | "
            f"Candidates: {len(candidates)} | Skipped singletons: {skipped_singletons}"
        )
        print(
            f"Embeddings cached: {len(existing)} | To compute: {len(to_embed)} "
            f"| Skipped (no local file): {skipped_missing}"
        )

        if to_embed:
            embedder = create_embedder(cfg.embedding_backend, device=resolved_device)
            paths = [p.best_preview_path for p in to_embed if p.best_preview_path is not None]
            uuids = [p.uuid for p in to_embed if p.best_preview_path is not None]
            vectors = embedder.embed_paths(paths, batch_size=cfg.batch_size)
            store.save_embeddings(cfg.embedding_backend, dict(zip(uuids, vectors)))
            print(f"Saved {len(vectors)} new embeddings to {cfg.db_path}.")

        embeddings = store.load_embeddings(cfg.embedding_backend)
        groups = group_similar_photos(
            photos,
            embeddings,
            max_time_gap_seconds=cfg.max_time_gap_seconds,
            similarity_threshold=cfg.similarity_threshold,
            max_group_size_before_split=cfg.max_group_size_before_split,
            bucket_by=cfg.bucket_by,
            match_orientation=not args.allow_mixed_orientation,
        )
        store.replace_groups(groups)

        _print_summary(store, show_top=args.top)

    return 0


def _cmd_group(args: argparse.Namespace) -> int:
    """Re-run grouping with new threshold/time window using cached embeddings (instant)."""
    with DeclutterStore(args.db) as store:
        photos = store.load_photos()
        embeddings = store.load_embeddings(args.backend)
        if not embeddings:
            print(f"No cached embeddings found for backend '{args.backend}'. Run 'scan' first.")
            return 1
        groups = group_similar_photos(
            photos,
            embeddings,
            max_time_gap_seconds=args.time_window,
            similarity_threshold=args.threshold,
            bucket_by=args.bucket,
            match_orientation=not args.allow_mixed_orientation,
        )
        store.replace_groups(groups)
        print(
            f"Re-grouped {len(photos)} photos (bucket={args.bucket}, "
            f"window={args.time_window}s, threshold={args.threshold:.2f}, "
            f"match_orientation={not args.allow_mixed_orientation})."
        )
        _print_summary(store, show_top=args.top)
    return 0


def _cmd_summary(args: argparse.Namespace) -> int:
    with DeclutterStore(args.db) as store:
        _print_summary(store, show_top=args.top)
    return 0


def _cmd_rank(args: argparse.Namespace) -> int:
    """Compute local quality/composition/portrait features and rank every burst group."""
    with DeclutterStore(args.db) as store:
        photos_by_uuid = {p.uuid: p for p in store.load_photos()}
        grouped_uuids = store.load_grouped_photo_uuids()
        if not grouped_uuids:
            print("No burst groups found. Run 'photodeclutter scan' first.")
            return 1

        existing_feats = store.load_photo_features()
        to_score = [
            photos_by_uuid[u]
            for u in sorted(grouped_uuids)
            if u in photos_by_uuid and (args.recompute or u not in existing_feats)
        ]

        print(
            f"Grouped photos: {len(grouped_uuids)} | Cached features: {len(existing_feats)} "
            f"| To score: {len(to_score)} | Apple Vision: {not args.no_vision}"
        )

        batch = []
        for idx, photo in enumerate(to_score, start=1):
            feats = extract_photo_features(photo, use_vision=not args.no_vision)
            batch.append(feats)
            if len(batch) >= 20 or idx == len(to_score):
                store.save_photo_features(batch)
                batch.clear()

        all_feats = store.load_photo_features()
        groups_with_members = store.load_groups_with_members()
        u_weights, p_weights = load_blended_weights(Path(args.db).parent / "learned_preferences.json")

        portrait_count = 0
        non_portrait_count = 0
        print(f"\nRanked {len(groups_with_members)} groups:")
        for g_idx, (gdict, member_uuids) in enumerate(groups_with_members):
            member_photos = [photos_by_uuid[u] for u in member_uuids if u in photos_by_uuid]
            photo_type, ranked = rank_group(
                member_photos,
                all_feats,
                universal_weights=u_weights,
                portrait_weights=p_weights,
            )
            store.update_group_rankings(gdict["group_id"], photo_type, ranked)
            if photo_type == "portrait":
                portrait_count += 1
            elif photo_type == "non_portrait":
                non_portrait_count += 1

            if g_idx < args.top and ranked:
                print(
                    f"\n  [{photo_type}] {gdict['group_id']} ({len(ranked)} photos):"
                )
                for r in ranked:
                    p = photos_by_uuid[r.photo_uuid]
                    tag = "WINNER" if r.rank_index == 0 else f"#{r.rank_index + 1}    "
                    badges = ", ".join(r.badges) if r.badges else "-"
                    print(f"    {tag} {p.filename:<18} score={r.score:+.3f}  [{badges}]")

        print(
            f"\nDone. Portrait groups: {portrait_count} | Non-portrait groups: {non_portrait_count}"
        )
    return 0


def _print_summary(store: DeclutterStore, show_top: int = 10) -> None:
    stats = store.summary_stats()
    print("\n=== PhotoDeclutter Summary ===")
    print(f"Total indexed photos : {stats['total_photos']}")
    print(f"Missing locally      : {stats['missing_local_photos']}")
    print(f"Burst groups found   : {stats['group_count']}")
    print(f"Photos inside groups : {stats['grouped_photos']}")
    print(f"Candidate rejects    : {stats['candidate_deletes']}")
    print(f"Est. reclaimable     : {_fmt_bytes(stats['estimated_reclaimable_bytes'])}")
    if stats["embeddings_by_backend"]:
        print(f"Cached embeddings    : {stats['embeddings_by_backend']}")

    top_groups = store.list_groups(limit=show_top)
    if top_groups:
        print(f"\nTop {len(top_groups)} groups:")
        for g in top_groups:
            names = g["filenames"] or ""
            if len(names) > 90:
                names = names[:87] + "..."
            print(
                f"  - {g['group_id']} | {g['size']} photos | "
                f"avg_sim={g['avg_similarity']:.3f} | "
                f"est_save={_fmt_bytes(g['estimated_reclaimable_bytes'])} | {names}"
            )


def _cmd_serve(args: argparse.Namespace) -> int:
    """Launch the local FastAPI review & side-by-side verification web app."""
    import webbrowser
    import uvicorn

    from photodeclutter.web.app import create_app

    app = create_app(db_path=args.db)
    url = f"http://{args.host}:{args.port}"
    print(f"PhotoDeclutter web UI running at {url} (DB: {args.db})")
    if args.open:
        webbrowser.open(url)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="photodeclutter",
        description="Local, zero-cost photoshoot burst grouping for Apple Photos & iPhoto.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_scan = sub.add_parser("scan", help="Read library, cache embeddings, and group bursts.")
    p_scan.add_argument("library", help="Path to .photoslibrary, iPhoto .photolibrary, or folder.")
    p_scan.add_argument(
        "--library-type",
        default="auto",
        choices=["auto", "apple_photos", "iphoto", "folder"],
    )
    p_scan.add_argument("--db", default="data/photodeclutter.db", help="Path to SQLite cache DB.")
    p_scan.add_argument("--backend", default="dinov2-small", choices=list(AVAILABLE_BACKENDS))
    p_scan.add_argument("--device", default="auto", choices=["auto", "mps", "cpu", "cuda"])
    p_scan.add_argument("--batch-size", type=int, default=16)
    p_scan.add_argument(
        "--bucket",
        default="day",
        choices=["day", "hour", "none"],
        help="Metadata time bucket filter to skip singleton shots before embedding.",
    )
    p_scan.add_argument("--time-window", type=float, default=120.0, help="Max gap in seconds.")
    p_scan.add_argument(
        "--allow-mixed-orientation",
        action="store_true",
        help="Allow grouping horizontal (landscape) and vertical (portrait) shots together.",
    )
    p_scan.add_argument("--threshold", type=float, default=0.87, help="Cosine similarity threshold.")
    p_scan.add_argument("--limit", type=int, default=500, help="Max photos to scan per chunk (default: 500).")
    p_scan.add_argument(
        "--order",
        default="newest",
        choices=["newest", "oldest", "default"],
        help="Order to scan photos before applying --limit (default: newest first).",
    )
    p_scan.add_argument(
        "--include-shared",
        action="store_true",
        help="Include Shared Album photos (excluded by default since PhotoKit cannot delete them).",
    )
    p_scan.add_argument(
        "--camera",
        default=None,
        help="Filter by camera make/model substring (e.g. 'Sony', 'Canon', 'Fuji').",
    )
    p_scan.add_argument(
        "--prefix",
        default=None,
        help="Filter by filename prefix (e.g. 'DSC' for Sony mirrorless imports).",
    )
    p_scan.add_argument(
        "--min-size-mb",
        type=float,
        default=0.0,
        help="Only include photos at least this many MB (great for high-res mirrorless shots).",
    )
    p_scan.add_argument("--top", type=int, default=10, help="Number of top groups to print.")
    p_scan.set_defaults(func=_cmd_scan)

    p_group = sub.add_parser("group", help="Re-run burst grouping using cached embeddings.")
    p_group.add_argument("--db", default="data/photodeclutter.db")
    p_group.add_argument("--backend", default="dinov2-small", choices=list(AVAILABLE_BACKENDS))
    p_group.add_argument(
        "--bucket",
        default="day",
        choices=["day", "hour", "none"],
    )
    p_group.add_argument("--time-window", type=float, default=120.0)
    p_group.add_argument(
        "--allow-mixed-orientation",
        action="store_true",
        help="Allow grouping horizontal (landscape) and vertical (portrait) shots together.",
    )
    p_group.add_argument("--threshold", type=float, default=0.87)
    p_group.add_argument("--top", type=int, default=10)
    p_group.set_defaults(func=_cmd_group)

    p_sum = sub.add_parser("summary", help="Show summary from local SQLite cache.")
    p_sum.add_argument("--db", default="data/photodeclutter.db")
    p_sum.add_argument("--top", type=int, default=10)
    p_sum.set_defaults(func=_cmd_summary)

    p_rank = sub.add_parser("rank", help="Score and rank all burst groups locally (Phase 2).")
    p_rank.add_argument("--db", default="data/photodeclutter.db")
    p_rank.add_argument("--top", type=int, default=10, help="Number of ranked groups to print.")
    p_rank.add_argument("--recompute", action="store_true", help="Re-extract cached photo features.")
    p_rank.add_argument("--no-vision", action="store_true", help="Skip Apple Vision (faster debug).")
    p_rank.set_defaults(func=_cmd_rank)

    p_serve = sub.add_parser("serve", help="Start the local review & verification web app (Phase 3).")
    p_serve.add_argument("--db", default="data/photodeclutter.db")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8765)
    p_serve.add_argument("--open", action="store_true", help="Open browser automatically.")
    p_serve.set_defaults(func=_cmd_serve)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
