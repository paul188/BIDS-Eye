"""
benchmarks/recall/eval_recall.py
--------------------------------
Measure search recall against the judged query set.

Two steps, because the search needs the LLM keys and the database while the
scoring needs only files:

1. run — inside a backend container (it imports the backend code):

       docker compose -f docker-compose-prod.yml run --rm --no-deps \\
           -v /home/BIDS-Eye:/repo:ro -v /tmp/bidseye_recall:/out backend \\
           python /repo/benchmarks/recall/eval_recall.py run --out /out/run.json

   Every question goes through the same path as a user's request: intent
   extraction, vocabulary lookup, SQL generation and rewriting, the COUNT with
   self-correction (and fallback), and the ranked page query. The full ranked
   result list is kept, not only the first page. Nothing is written to the
   database: no user_queries row, no rate-limit row, read-only transactions.

2. score — anywhere:

       python benchmarks/recall/eval_recall.py score run.json

   Prints per-query and average recall, precision, F1 and F2 (precision
   and recall as one figure; F2 counts recall more), recall@20 and
   precision@20 (the first page a user sees), nDCG@10 (are the best datasets
   at the top) and average precision (how early the relevant ones come in
   the whole list; its mean is MAP), and
   lists returned datasets that nobody judged, so the pool can be widened.

   The questions in held_out_questions.txt are set aside: `run` skips them and
   `score` leaves them out. When a change is finished, check it once:

       ... eval_recall.py run --split held-out --out /out/held_out.json
       python benchmarks/recall/eval_recall.py score held_out.json --held-out

   The score prints their averages only, never single questions. Read the
   rules at the top of held_out_questions.txt before using it.
"""

from __future__ import annotations

import argparse
import asyncio
import inspect
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

HERE = Path(__file__).resolve().parent
PAGE = 20
NDCG_DEPTH = 10
HELD_OUT_FILE = HERE / "held_out_questions.txt"


def load_held_out(path: Path = HELD_OUT_FILE) -> set:
    """Ids of the questions set aside for checking finished changes."""
    if not path.exists():
        return set()
    lines = (line.strip() for line in path.read_text().splitlines())
    return {line for line in lines if line and not line.startswith("#")}


def ndcg(returned: List[str], relevant: set, partial: set, depth: int = NDCG_DEPTH) -> Optional[float]:
    """Normalised discounted cumulative gain of the first `depth` results.

    A relevant dataset gains 1, a partially relevant one 0.5, anything else
    (judged not relevant, unsure or never judged) 0. Each gain is divided by
    log2(position + 1), and the sum by the best sum any ordering could reach.
    """
    if not relevant:
        return None
    gains = [1.0 if a in relevant else 0.5 if a in partial else 0.0 for a in returned[:depth]]
    ideal = ([1.0] * len(relevant) + [0.5] * len(partial))[:depth]
    dcg = sum(g / math.log2(i + 2) for i, g in enumerate(gains))
    return dcg / sum(g / math.log2(i + 2) for i, g in enumerate(ideal))


def average_precision(returned: List[str], relevant: set) -> Optional[float]:
    """How early the relevant datasets come in the whole list.

    The precision at the position of each relevant dataset, averaged over all
    relevant datasets; one that was not returned adds 0. Anything not judged
    relevant counts as wrong, as in ndcg. The mean over questions is MAP.
    """
    if not relevant:
        return None
    found = 0
    total = 0.0
    for position, acc in enumerate(returned, 1):
        if acc in relevant:
            found += 1
            total += found / position
    return total / len(relevant)


def precision_at_page(returned: List[str], relevant: set, judged: Optional[set]) -> Optional[float]:
    """Share of the first page's judged datasets that are relevant.

    `judged` None means every dataset counts as judged (answers decided by a
    rule on recorded facts). A page with nothing judged on it has no precision.
    """
    page = [a for a in returned[:PAGE] if judged is None or a in judged]
    return len([a for a in page if a in relevant]) / len(page) if page else None


def f_score(precision: Optional[float], recall: Optional[float], beta: float = 1.0) -> Optional[float]:
    """Precision and recall as one figure: their weighted harmonic mean.

    beta 1 weighs both alike (F1); beta 2 counts recall more (F2). A question
    with no relevant dataset has no F. One that returned nothing judged has
    no precision and found nothing, so its F is 0.
    """
    if recall is None:
        return None
    if not precision or not recall:
        return 0.0
    return (1 + beta ** 2) * precision * recall / (beta ** 2 * precision + recall)


# ── run ───────────────────────────────────────────────────────────────────────

async def _run(questions: List[dict], out: Path, backend_dir: str, label: str,
               extra_meta: Optional[Dict[str, Any]] = None) -> None:
    sys.path.insert(0, backend_dir)
    from services_layout import use_either_layout  # older backends: flat services/
    use_either_layout()
    import main  # noqa: F401  — sets up import paths exactly as the app does
    from settings import settings_obj
    from sqlalchemy import text
    from db.db import async_session_maker, engine
    from services_layout import open_search_parts
    open_search_type, open_search_store = open_search_parts()
    try:
        from search_pipeline.compile.sql_rewriter import FALLBACK_SQL
    except ImportError:  # before search_pipeline/compile/
        from services.translate.sql_rewriter import FALLBACK_SQL
    from rank_compat import page_sql_builder, rerank_kwargs, reranked
    build_page_sql = page_sql_builder()
    try:
        from search_pipeline.compile.text_to_sql import text_to_sql
    except ImportError:  # before search_pipeline/compile/
        from services.translate.text_to_sql import text_to_sql
    try:
        from services.database_stats.database_stats import database_stats
        start_catalogue = database_stats.start
    except ImportError:  # backend before the rename to database_stats.py
        try:
            from services.catalogue.catalogue import catalogue
            start_catalogue = catalogue.start
        except ImportError:  # backend before catalogue.py
            from services.catalogue.schema_capabilities import refresh_available_columns as start_catalogue
    # Optional pieces: present only in newer versions of the search code. The
    # harness must also run against older versions (e.g. the live one) to
    # measure them on the same questions.
    try:
        from services.fulltext import word_frequencies
    except ImportError:
        word_frequencies = None
    try:
        from services.catalogue.schema_capabilities import has_fts
    except ImportError:  # since catalogue.py the full-text column is required
        has_fts = (lambda: word_frequencies is not None)
    try:
        try:
            from vocabulary.lookup import institution_index
        except ImportError:  # before the vocabulary folders
            import institution_index
    except ImportError:
        institution_index = None
    try:
        try:
            from search_pipeline.retrieve import search_runner as runner
        except ImportError:  # before search_pipeline/retrieve/
            try:
                from services.search import search_runner as runner
            except ImportError:  # before services/search/ was a folder
                from services import search_runner as runner  # type: ignore[no-redef]
        count_with_base_correction = runner.count_with_base_correction
        rerank_once = runner.rerank_once
    except ImportError:
        # Search code before the router split: these lived in routers/query.py.
        import routers.query as runner
        count_with_base_correction = runner._count_with_base_correction
        rerank_once = getattr(runner, "_rerank_once", None)
    rerank_settings = getattr(runner, "rerank_settings", None)

    page_params = inspect.signature(build_page_sql).parameters
    results: List[Dict[str, Any]] = []
    # Recorded with the results so a run can never be mistaken for another:
    # which code (label, e.g. the commits in the image) against which database.
    meta = {
        "label": label,
        "database": f"{settings_obj.METADATA_DB_HOST}:{settings_obj.METADATA_DB_PORT}/{settings_obj.METADATA_DB_NAME}",
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "rerank_enabled": bool(rerank_settings and rerank_settings()["enabled"]),
        **(extra_meta or {}),
    }
    meta["database_state"] = await _database_state(engine)
    print(f"label={label!r} database={meta['database']}", file=sys.stderr, flush=True)
    # Warm up the same read-only capabilities as app startup without calling
    # main.lifespan().
    await start_catalogue(engine)
    # Since database_stats.py the start above reads the institution names too.
    if institution_index is not None and hasattr(institution_index, "refresh_from_db"):
        await institution_index.refresh_from_db(engine)
    try:
        try:
            from database import worker as worker_db
        except ImportError:  # backend before database/
            import worker_db
    except ImportError:  # backend before worker_db.py
        if has_fts() and word_frequencies is not None:
            word_frequencies.set_frequency_lookup(
                word_frequencies.make_frequency_lookup(engine, asyncio.get_running_loop()))
    else:
        worker_db.install(worker_db.PooledWorkerDb(engine, asyncio.get_running_loop()))

    for number, q in enumerate(questions, 1):
        started = time.time()
        record: Dict[str, Any] = {"id": q["id"], "question": q["question"]}
        try:
            translation = await text_to_sql(q["question"])
            cached = open_search_type(
                base_sql=translation.sql,
                params=translation.params,
                scored_filters=translation.scored_filters,
                apply_relevance=translation.apply_relevance,
                explanation=translation.explanation,
                self_corrected=translation.self_corrected,
            )
            # Newer versions carry more: ranking input, and the query the chips,
            # match reasons and re-ranker read (filter_sql), as the live search sets it.
            for name in ("rank_query", "rank_tsquery", "relaxed_sql", "filter_sql"):
                if hasattr(translation, name) and hasattr(cached, name):
                    setattr(cached, name, getattr(translation, name))
            query_id = open_search_store.put(cached)
            async with async_session_maker() as session:
                await session.execute(text("SET TRANSACTION READ ONLY"))
                total = await count_with_base_correction(
                    session, query_id, cached, q["question"]
                )
                if rerank_once is not None:
                    await rerank_once(session, query_id, cached, q["question"], total)
                kwargs = dict(
                    base_sql=cached.base_sql,
                    scored_filters=cached.scored_filters,
                    apply_relevance=cached.apply_relevance,
                    limit=max(total, 1),
                    offset=0,
                )
                for name in ("rank_query", "rank_tsquery"):  # rank_tsquery before RankQuery
                    if name in page_params:
                        kwargs[name] = getattr(cached, name, None)
                kwargs.update(rerank_kwargs(build_page_sql, cached))
                page_sql, extra = build_page_sql(**kwargs)
                # The count set the search's per-transaction limits
                # (services/query_guard.py). This fetches the whole ranked list,
                # not one page, to measure recall, so it gets more time; the
                # site serves a page unranked when ranking is too slow.
                await session.execute(text("SET LOCAL statement_timeout = '600s'"))
                rows = (await session.execute(text(page_sql), {**cached.params, **extra})).mappings().all()
                await session.rollback()
            record.update(
                total=total,
                returned=[r["accession_id"] or str(r["id"]) for r in rows],
                # The uncertain tier of each returned dataset (services/uncertain/tier.py).
                levels=[r.get("uncertain_level") for r in rows],
                fallback=cached.base_sql == FALLBACK_SQL,
                self_corrected=bool(cached.self_corrected),
                relaxed=bool(getattr(cached, "relaxed", False)),
                reranked=reranked(cached),
                explanation=translation.explanation,
                sql=cached.base_sql,
            )
        except Exception as exc:  # one failing question must not stop the run
            record.update(error=f"{type(exc).__name__}: {exc}"[:500], returned=[])
        record["seconds"] = round(time.time() - started, 1)
        results.append(record)
        print(f"[{number:2d}/{len(questions)}] {q['id']:28} total={record.get('total')} "
              f"fallback={record.get('fallback')} reranked={record.get('reranked', 0)} "
              f"{record['seconds']}s", file=sys.stderr, flush=True)
        out.write_text(json.dumps({"meta": meta, "results": results}, indent=1))
    print(f"wrote {out}", file=sys.stderr)


async def _database_state(engine) -> Optional[Dict[str, Any]]:
    """Which catalogue the run searched (benchmarks/tracking/state.py), so a
    new crawl is not mistaken for a code change. None when it cannot be read."""
    from dataclasses import asdict
    sys.path.insert(0, str(HERE.parent))
    try:
        from tracking.state import StateError, database_state
        async with engine.connect() as conn:
            return asdict(await conn.run_sync(database_state))
    except (ImportError, StateError) as exc:
        print(f"database state not recorded: {exc}", file=sys.stderr)
        return None


# ── score ─────────────────────────────────────────────────────────────────────

def _load_truth(truth_path: Path) -> Dict[str, dict]:
    return json.loads(truth_path.read_text())["queries"]


def load_catalogue(truth_path: Path) -> Optional[set]:
    """The datasets a truth file covers, when it names them (the demand gold does)."""
    names = json.loads(truth_path.read_text()).get("catalogue")
    return set(names) if names else None


def decided(truth: dict, catalogue: Optional[set] = None) -> Optional[set]:
    """The datasets whose label for this question is known; None = every dataset.

    Judged questions: the datasets on one of the four label lists. Structural
    questions: rules decide every dataset of the catalogue the truth covers
    (all datasets when the truth file names no catalogue). A returned dataset
    outside is unread: precision leaves it out, nDCG counts it as not relevant.
    """
    if truth.get("method") == "structural":
        return catalogue
    return (set(truth["relevant"]) | set(truth.get("partially_relevant", []))
            | set(truth.get("not_relevant", [])) | set(truth.get("unsure", [])))


def _score(run_path: Path, truth_path: Path, show_unjudged: int,
           held_out: bool = False, held_out_path: Path = HELD_OUT_FILE) -> None:
    truth = _load_truth(truth_path)
    catalogue = load_catalogue(truth_path)
    held_ids = load_held_out(held_out_path)
    unknown = sorted(held_ids - set(truth))
    if unknown:
        sys.exit(f"{held_out_path.name} names questions that are not in {truth_path.name}: {', '.join(unknown)}")
    data = json.loads(run_path.read_text())
    meta = data.get("meta") or {}
    if meta:
        print(f"run: {meta.get('label') or '(no label)'} | database {meta.get('database')} | {meta.get('started')}\n")
    run = {r["id"]: r for r in data["results"]}
    rows = []
    for qid, t in truth.items():
        r = run.get(qid)
        if r is None or (qid in held_ids) != held_out:
            continue
        relevant = set(t["relevant"])
        partial = set(t.get("partially_relevant", []))
        judged = decided(t, catalogue)
        returned = r.get("returned") or []
        hit = [a for a in returned if a in relevant]
        first_page = set(returned[:PAGE])
        judged_returned = [a for a in returned if judged is None or a in judged]
        lenient = relevant | partial
        recall = len(hit) / len(relevant) if relevant else None
        precision = (len(hit) / len(judged_returned)) if judged_returned else None
        rows.append({
            "id": qid,
            "group": _group(t),
            "n_relevant": len(relevant),
            "returned": len(returned),
            "recall": recall,
            # relevant + partially relevant both count as found
            "recall_lenient": len([a for a in returned if a in lenient]) / len(lenient) if lenient else None,
            "recall_at_20": len(first_page & relevant) / min(len(relevant), PAGE) if relevant else None,
            "ndcg": ndcg(returned, relevant, partial),
            "ap": average_precision(returned, relevant),
            "precision": precision,
            "precision_at_20": precision_at_page(returned, relevant, judged),
            "f1": f_score(precision, recall),
            "f2": f_score(precision, recall, beta=2),
            "unjudged": [a for a in returned if judged is not None and a not in judged],
            "fallback": r.get("fallback"),
            "error": r.get("error"),
        })

    def fmt(x: Optional[float]) -> str:
        return "   —" if x is None else f"{x:4.0%}"

    n_held = len(held_ids & set(run))
    if held_out and not rows:
        sys.exit(f"This run contains none of the held-out questions. Run them with: run --split held-out")
    if held_out:
        # Averages only: a per-question table would invite tuning on them.
        print(f"HELD-OUT SET: {len(rows)} questions, averages only. Use it to check a finished change, "
              f"not to develop one ({held_out_path.name}).")
    else:
        if held_ids:
            left_out = (f" {n_held} held-out question(s) in this run are left out; score them with "
                        f"--held-out when the change is finished.") if n_held else ""
            print(f"DEVELOPMENT SET: {len(rows)} questions.{left_out}\n")
        print(f"{'query':30} {'rel':>4} {'ret':>5} {'recall':>6} {'lenient':>7} {'R@20':>5} {'P@20':>5} {'nDCG':>5} {'AP':>5} {'prec':>5} {'F1':>5} {'F2':>5} {'unjdg':>5}  note")
        for row in rows:
            note = "FALLBACK SAMPLE" if row["fallback"] else (row["error"] or "")
            print(f"{row['id']:30} {row['n_relevant']:4d} {row['returned']:5d} {fmt(row['recall']):>6} "
                  f"{fmt(row['recall_lenient']):>7} {fmt(row['recall_at_20']):>5} "
                  f"{fmt(row['precision_at_20']):>5} {fmt(row['ndcg']):>5} {fmt(row['ap']):>5} "
                  f"{fmt(row['precision']):>5} {fmt(row['f1']):>5} {fmt(row['f2']):>5} "
                  f"{len(row['unjudged']):5d}  {note[:50]}")

    def summary(subset: List[dict], label: str) -> None:
        scored = [row for row in subset if row["recall"] is not None]
        if not scored:
            return
        def avg(key: str) -> str:
            vals = [row[key] for row in scored if row[key] is not None]
            return f"{sum(vals) / len(vals):4.0%}" if vals else "   —"
        print(f"{label:22} {len(scored):4d} {avg('recall'):>7} {avg('recall_lenient'):>8} "
              f"{avg('recall_at_20'):>6} {avg('precision_at_20'):>6} {avg('ndcg'):>8} {avg('ap'):>5} "
              f"{avg('precision'):>6} "
              f"{avg('f1'):>5} {avg('f2'):>5} "
              f"{sum(row['recall'] == 0 for row in scored):>9}")

    print(f"\n{'group':22} {'n':>4} {'recall':>7} {'lenient':>8} {'R@20':>6} {'P@20':>6} {'nDCG@' + str(NDCG_DEPTH):>8} {'MAP':>5} {'prec':>6} {'F1':>5} {'F2':>5} {'found none':>9}")
    for group in sorted({row["group"] for row in rows}):
        summary([row for row in rows if row["group"] == group], group)
    summary(rows, "ALL HELD-OUT" if held_out else "ALL DEVELOPMENT" if held_ids else "ALL")
    fallbacks = sum(bool(row["fallback"]) for row in rows)
    if fallbacks:
        print(f"\n{fallbacks} question(s) fell back to the 200-dataset sample.")
    if held_out:
        unjudged = sum(len(row["unjudged"]) for row in rows)
        if unjudged:
            print(f"{unjudged} returned dataset(s) were never judged: nDCG counts them as not relevant, "
                  f"precision leaves them out.")
        return
    for row in rows:
        if row["recall"] is None:
            print(f"No relevant dataset exists for {row['id']}: returned {row['returned']} (all false positives)")
    if show_unjudged:
        print("\nReturned but never read for the question (read them before trusting precision):")
        for row in rows:
            if row["unjudged"]:
                print(f"  {row['id']}: {', '.join(row['unjudged'][:show_unjudged])}"
                      + (f" … (+{len(row['unjudged']) - show_unjudged})" if len(row["unjudged"]) > show_unjudged else ""))


def _group(t: dict) -> str:
    """Reporting group: logic questions by operator, the rest by source."""
    qtype = t.get("type") or ""
    if qtype.startswith("logic_"):
        return qtype.replace("_", " ").upper().replace("LOGIC ", "logic: ")
    return {"user_log": "real user questions", "probe": "probes", "generated_readme": "generated from READMEs",
            "paper": "from paper abstracts", "biocaddie_style": "bioCADDIE-style"}.get(t.get("source") or "", "other")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run")
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--queries", type=Path, default=HERE / "queries.yaml")
    run.add_argument("--only", default="", help="comma-separated query ids")
    run.add_argument("--split", choices=("development", "held-out", "all"), default="development",
                     help="which questions to run: 'development' (default) skips those in "
                          "held_out_questions.txt, 'held-out' runs only those")
    run.add_argument("--backend-dir", default="/app/backend")
    run.add_argument("--label", default="", help="what is being measured, e.g. the commits in the image")
    run.add_argument("--no-rerank", action="store_true", help="measure SQL retrieval without the LLM re-ranker")
    score = sub.add_parser("score")
    score.add_argument("run", type=Path)
    score.add_argument("--truth", type=Path, default=HERE / "ground_truth.json")
    score.add_argument("--show-unjudged", type=int, default=8)
    score.add_argument("--held-out", action="store_true",
                       help="score the held-out questions (averages only) instead of the development questions")
    score.add_argument("--held-out-file", type=Path, default=HELD_OUT_FILE)
    args = parser.parse_args()

    if args.command == "run":
        import yaml
        if args.no_rerank:
            import os
            os.environ["RERANK_ENABLED"] = "false"
        questions = yaml.safe_load(args.queries.read_text())["queries"]
        if args.only:
            wanted = set(args.only.split(","))
            questions = [q for q in questions if q["id"] in wanted]
        if args.split != "all" and not args.only:
            held_ids = load_held_out()
            questions = [q for q in questions if (q["id"] in held_ids) == (args.split == "held-out")]
        asyncio.run(_run(questions, args.out, args.backend_dir, args.label))
    else:
        _score(args.run, args.truth, args.show_unjudged, args.held_out, args.held_out_file)


if __name__ == "__main__":
    main()
