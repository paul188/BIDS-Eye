"""Time recorded searches with and without the per-dataset summaries.

Runs the SQL a search executes (build_count_sql, build_page_sql) of a recorded
run against a copy of the production tables, once per variant:

  none          bids_objects only
  facets        bids_dataset_facets
  counts        n_subjects
  both          both, as live
  participants  both, plus bids_participant_facets: the distinct (dataset,
                diagnosis, sex, handedness) of bids_participants, read by the
                subqueries that look only at those columns (not in the app)

Every variant must return the same count and the same page; differences are
reported. Text rank is left out of the ranking score (no variant changes it).

    PYTHONPATH=BIDS-SQL:backend/vocabulary:backend/llm:backend python3 \
        benchmarks/summaries/measure_summaries.py RUN.json --dsn DSN \
        [--recording RECORDING.json] [--variants none both] --out OUT.json
"""
from __future__ import annotations

import argparse
import json
import statistics
import time

import psycopg2
import sqlglot
from sqlglot import exp

from services.database_stats.database_stats import Summaries, database_stats
from services.translate.sql_rewriter import build_count_sql, build_page_sql

TIMEOUT_MS = 60_000
PARTICIPANT_FACETS = "bids_participant_facets"
PARTICIPANT_COLUMNS = {"dataset_id", "diagnosis", "sex", "handedness"}
FLAGS = {"none": (False, False), "facets": (True, False), "counts": (False, True),
         "both": (True, True), "participants": (True, True)}


def use_participant_facets(sql: str) -> str:
    """The rules of sql_rewriter._facet_table, for bids_participants."""
    tree = sqlglot.parse_one(sql, read="postgres")
    changed = False
    for select in list(tree.find_all(exp.Select)):
        source = select.args.get("from") or select.args.get("from_")
        table = source.this if source is not None else None
        if not isinstance(table, exp.Table) or table.name.lower() != "bids_participants":
            continue
        if any(select.args.get(k) for k in ("joins", "group", "having", "limit", "order", "distinct")):
            continue
        parent = select.parent
        listed = (isinstance(parent, exp.Subquery) and isinstance(parent.parent, exp.In)
                  and len(select.expressions) == 1 and isinstance(select.expressions[0], exp.Column)
                  and select.expressions[0].name.lower() == "dataset_id")
        if not (isinstance(parent, exp.Exists) or listed):
            continue
        alias = table.alias_or_name
        if any((c.table == alias or not c.table) and c.name.lower() not in PARTICIPANT_COLUMNS
               for c in select.find_all(exp.Column)) or select.find(exp.Star):
            continue
        table.set("this", exp.to_identifier(PARTICIPANT_FACETS))
        if not table.alias:
            table.set("alias", exp.TableAlias(this=exp.to_identifier("bids_participants")))
        changed = True
    return tree.sql(dialect="postgres") if changed else sql


def statements(variant: str, base_sql: str, scored: list) -> dict[str, str]:
    facets, counts = FLAGS[variant]
    database_stats.summaries = Summaries(facets=facets, subject_counts=counts)
    count = build_count_sql(base_sql)
    page, _ = build_page_sql(base_sql, scored, bool(scored), 20, 0)
    page = page.replace(":_limit", "20").replace(":_offset", "0")
    if variant == "participants":
        count, page = use_participant_facets(count), use_participant_facets(page)
    return {"count": count, "page": page}


def run(cur, sql: str):
    start = time.perf_counter()
    try:
        cur.execute(sql)
        rows = cur.fetchall()
    except psycopg2.Error as e:
        cur.connection.rollback()
        timed_out = isinstance(e, psycopg2.errors.QueryCanceled)
        return (TIMEOUT_MS if timed_out else None), ("timeout" if timed_out else f"error: {e}"[:160])
    return (time.perf_counter() - start) * 1000, rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--recording")
    ap.add_argument("--dsn", required=True)
    ap.add_argument("--variants", nargs="+", default=list(FLAGS), choices=list(FLAGS))
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--jit", choices=("on", "off"), default="on")
    ap.add_argument("--random-page-cost", type=float, default=4.0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    results = json.load(open(args.run))["results"]
    recording = json.load(open(args.recording)) if args.recording else {}
    seen, cases = set(), []
    for r in results:
        sql = r.get("sql")
        if not sql or r.get("fallback") or sql in seen:
            continue
        seen.add(sql)
        scored = (recording.get(r["question"]) or {}).get("scored_filters") or []
        cases.append((r["id"], sql, scored))

    conn = psycopg2.connect(args.dsn)
    conn.autocommit = True
    cur = conn.cursor()
    cur.execute(f"SET statement_timeout = {TIMEOUT_MS}; SET work_mem = '64MB'; "
                f"SET jit = {args.jit}; SET random_page_cost = {args.random_page_cost}; SET default_transaction_read_only = on")
    out = []
    for i, (cid, base, scored) in enumerate(cases):
        # Rotated, so no variant always runs on the cache the one before it filled.
        order = args.variants[i % len(args.variants):] + args.variants[:i % len(args.variants)]
        row = {"id": cid, "ranked": bool(scored), "variants": {}}
        built = {}
        for v in order:
            built[v] = statements(v, base, scored)
        for v in order:
            rec = {}
            for kind, sql in built[v].items():
                times, answer = [], None
                for rep in range(args.reps + 1):  # the first one warms the cache
                    ms, answer = run(cur, sql)
                    if ms is None or ms >= TIMEOUT_MS:
                        times = [ms]
                        break
                    if rep:
                        times.append(ms)
                rec[kind] = {"ms": times[0] if times[0] is None else statistics.median(times),
                             "answer": answer if isinstance(answer, str) else
                             ([str(x[0]) for x in answer])}
            row["variants"][v] = rec
        out.append(row)
        print(i + 1, "/", len(cases), cid, {v: [round(k["ms"]) if k["ms"] is not None else "ERR" for k in r.values()]
              for v, r in row["variants"].items()}, flush=True)
    json.dump({"run": args.run, "variants": args.variants, "cases": out}, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
