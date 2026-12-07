#!/usr/bin/env python3
"""Embed the dataset texts, or find the datasets closest to a question.

backend/services/indexing/text_embeddings.py does the work; which texts:
backend/vocabulary/text_search/text_sources.py (EMBEDDED_TEXT, the title and the LLM's
README profile). Nothing in the search uses the embeddings yet: this script
is for trying them by hand before a benchmark decides whether they help.

    python ingest/backfill/embed_texts.py embed                      # what is missing or changed
    python ingest/backfill/embed_texts.py embed --accessions ds000171 --force
    python ingest/backfill/embed_texts.py query "memory problems in old age" --k 10

Needs sentence-transformers (pip install -e "backend[embeddings]"; the
backend image does not have it) and the database at migration 0009 or newer.
The model is downloaded on first use. Database connection: DATABASE_URL, or
the METADATA_DB_* variables.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import sys
import time
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
for _path in (_REPO / "backend", _REPO / "backend" / "llm", _REPO / "backend" / "vocabulary"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from sqlalchemy import text  # noqa: E402
from sqlalchemy.ext.asyncio import create_async_engine  # noqa: E402

from services.indexing import text_embeddings as te  # noqa: E402
from services.schema.check import MissingSchemaError  # noqa: E402

log = logging.getLogger("embed_texts")


def _database_url() -> str:
    url = os.getenv("DATABASE_URL")
    if url:
        if url.startswith("postgresql://"):
            url = "postgresql+asyncpg://" + url[len("postgresql://"):]
        return url
    try:
        return (
            "postgresql+asyncpg://"
            f"{os.environ['METADATA_DB_USER']}:{os.environ['METADATA_DB_PASSWORD']}"
            f"@{os.environ['METADATA_DB_HOST']}:{os.environ.get('METADATA_DB_PORT', '5432')}"
            f"/{os.environ['METADATA_DB_NAME']}"
        )
    except KeyError as exc:
        raise SystemExit(
            f"Database settings missing ({exc}). Set DATABASE_URL or the METADATA_DB_* variables."
        ) from None


async def _embed(engine, embedder: te.Embedder, args: argparse.Namespace) -> int:
    accessions = [a.strip() for a in args.accessions.split(",") if a.strip()]
    started = time.monotonic()
    async with engine.begin() as conn:
        stats = await te.run(conn, embedder, accessions, force=args.force)
    log.info("Done: %d embedded, %d unchanged, %d empty, %d removed, %.0f s",
             stats["embedded"], stats["unchanged"], stats["empty"], stats["removed"],
             time.monotonic() - started)
    return 0


async def _query(engine, embedder: te.Embedder, args: argparse.Namespace) -> int:
    async with engine.connect() as conn:
        index = await te.EmbeddingIndex.load(conn, embedder.model)
        if not len(index):
            log.error("No embeddings of model %s: run the embed command first", embedder.model)
            return 2
        matches = index.nearest(embedder.embed([args.question])[0], k=args.k)
        names = dict((await conn.execute(
            text("SELECT id, accession_id || '  ' || coalesce(name, '') FROM bids_datasets "
                 "WHERE id = ANY(:ids)"), {"ids": [m.dataset_id for m in matches]})).all())
    for match in matches:
        print(f"{match.score:.3f}  {match.source.shown_as:<15} {names.get(match.dataset_id, '?')}")
    return 0


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", default=te.DEFAULT_MODEL, help="sentence-transformers model")
    commands = parser.add_subparsers(dest="command", required=True)
    embed = commands.add_parser("embed", help="embed the texts that are missing or changed")
    embed.add_argument("--accessions", default="", help="comma-separated accession ids")
    embed.add_argument("--force", action="store_true", help="embed texts that are up to date too")
    query = commands.add_parser("query", help="the datasets closest to a question")
    query.add_argument("question")
    query.add_argument("--k", type=int, default=10, help="how many datasets")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    try:
        embedder = te.SentenceTransformerEmbedder(args.model)
    except ImportError:
        log.error('sentence-transformers is not installed: pip install -e "backend[embeddings]"')
        return 2
    engine = create_async_engine(_database_url())
    try:
        return await (_embed if args.command == "embed" else _query)(engine, embedder, args)
    except MissingSchemaError as exc:
        log.error("%s", exc)
        return 2
    finally:
        await engine.dispose()


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
