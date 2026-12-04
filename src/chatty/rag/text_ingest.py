"""Commit LitKit's normal text rows and checkpoints before embeddings are available."""

from __future__ import annotations

import os
import sys
from contextlib import closing
from pathlib import Path


def import_text(workspace: Path, manifest: Path) -> None:
    from litkit import cli
    from litkit.build.ingest_loop import process_tar_files
    from litkit.concurrent.locking import LockManager
    from litkit.config.paths import WorkspacePaths
    from litkit.db.schema import init_db
    from litkit.ingest.ingest import iter_tar_paths

    paths = WorkspacePaths.from_env_or_default(workspace_override=workspace)
    paths.ensure_directories(quiet=True)
    guard = LockManager.from_paths(paths)
    guard.create_writer_guard_or_exit(faiss_writer=True)
    try:
        with closing(init_db(paths.db_path)) as conn:
            # The engine's non-writer path commits the same rows, ordinals and
            # checkpoint as a vector build. No embedder or FAISS index is used.
            process_tar_files(
                tar_paths=list(iter_tar_paths(manifest.parent, manifest)),
                conn=conn,
                paper_embedder=None,
                chunk_embedder=None,
                paper_index=None,
                chunk_index=None,
                paper_seg_writer=None,
                chunk_seg_writer=None,
                ckpt_path=paths.ckpt_path,
                ckpt_lock=paths.ckpt_lock,
                faiss_lock=paths.faiss_lock,
                db_lock=paths.db_lock,
                paper_index_path=paths.paper_index_path,
                chunk_index_path=paths.chunk_index_path,
                sqlite_dir=paths.sqlite_dir,
                FileLock=cli.FileLock,
                rebuild=False,
                embed_producer=False,
                faiss_writer=False,
                strict_ingest=True,
                paper_batch=cli.PAPER_BATCH,
                chunk_batch=cli.CHUNK_BATCH,
                ckpt_every=cli.CKPT_EVERY,
                paper_embed_bs=1,
                chunk_embed_bs=1,
                chunk_target_chars=cli.CHUNK_TARGET_CHARS,
                chunk_min_chars=cli.BODY_MIN_CHARS,
                chunk_overlap=cli.CHUNK_OVERLAP_CHARS,
                ckpt_shard_id=None,
                parse_workers=1,
                include_tables=os.environ.get("LITKIT_INCLUDE_TABLES", "1").lower()
                not in {"0", "false", "no", "off"},
            )
    finally:
        guard.cleanup_writer_guard()


if __name__ == "__main__":
    import_text(Path(sys.argv[1]), Path(sys.argv[2]))
