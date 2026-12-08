#!/usr/bin/env python3
"""Repeat a recorded run with the current search code and no model call.

Takes the recording of record_run.py. The two model stages answer from the
recording; everything after them (plan compiler, SQL rewriter, text search,
uncertain tier, ranking) is the code under --backend-dir, run against its
database read-only. The output has the format of a normal run and is scored
the same way:

    python replay_run.py --backend-dir /app/backend --recording recording.json --out replay.json
    python ../recall/eval_recall.py score replay.json \
        --truth gold/requests_truth.json --held-out-file <empty file>

A question fails with "not recorded" when the current code needs the SQL
model for a plan that was compiled when it was recorded.

With --rerun-pipeline only the plan model answers from the recording: the
recorded plan goes through the current preprocessing again (relation words,
topics, vocabulary lookup, augmentation), so a change there is measured too.
Compare such a replay with one of the same flag on the old code: the recorded
plan was already preprocessed once.

How much the SQL model's few-shot examples matter (sql_examples/README.md):
the plans still come from the recording, the SQL model is called (--sql live)
and sees the examples of one level of sql_examples/ladder.yaml:

    python replay_run.py --backend-dir /app/backend --recording recording.json \
        --sql live --examples exact --out exact.json

Each result then also carries the model's SQL and the examples it saw. A
failing SQL is not repaired by a second model call in that mode: the run
measures the SQL as the examples made it.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "recall"))
sys.path.insert(0, str(HERE / "sql_examples"))
import example_ladder  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--backend-dir", default="/app/backend")
    parser.add_argument("--recording", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--queries", type=Path, default=HERE / "demand_first_run.yaml")
    parser.add_argument("--prefix", default="qf,qx,qp")
    parser.add_argument("--label", default="")
    parser.add_argument("--sql", choices=("replayed", "live"), default="replayed",
                        help="live: the SQL model writes the SQL again (plans stay recorded)")
    parser.add_argument("--examples", choices=example_ladder.LEVELS,
                        help="the few-shot examples the SQL model sees (sql_examples/example_ladder.py); "
                             "runs only the requests of the ladder")
    parser.add_argument("--ladder", type=Path, default=example_ladder.LADDER)
    parser.add_argument("--rerun-pipeline", action="store_true",
                        help="replay only the plan model; run the preprocessing again")
    args = parser.parse_args()
    if args.examples and args.examples != "reference" and args.sql != "live":
        parser.error("--examples needs --sql live (except reference, which calls no model)")
    ladder = example_ladder.load(args.ladder) if args.examples else {}

    sys.path.insert(0, args.backend_dir)
    from services_layout import use_either_layout  # older backends: flat services/
    use_either_layout()
    import os
    os.environ.setdefault("GEMINI_API_KEY", "replay-no-model-call")
    import main as _app  # noqa: F401
    import eval_recall
    import preprocess
    from record_run import code_commit, load_questions
    try:
        from search_pipeline.compile import text_to_sql as t2s
    except ImportError:  # before search_pipeline/compile/
        from services.translate import text_to_sql as t2s

    recording = json.loads(args.recording.read_text())
    current: dict = {}
    live = args.sql == "live" and args.examples != "reference"
    # Per question: the SQL the model (or the ladder) gave, the examples shown, the models called.
    model_sql: dict = {}
    shown: dict = {}
    usage: dict = {}

    def replay_pipeline(query, *a, **k):
        if query not in recording:
            raise LookupError("not recorded: no plan for this question")
        current["question"] = query
        if live:
            import llm_client
            usage[query] = llm_client.start_usage_collection()   # same thread as the SQL call
        saved = {k: v for k, v in recording[query].items() if k not in ("model_sql", "corrected_sql", "usage", "code_commit")}
        return preprocess.AugmentedQueryPlan.model_validate(saved)

    def replay_generate(*a, **k):
        sql = recording.get(current.get("question"), {}).get("model_sql")
        if not sql:
            raise LookupError("not recorded: this plan was compiled when it was recorded")
        return sql

    generate_name = "_generate_sql" if hasattr(t2s, "_generate_sql") else "_gemini_sql_generation"
    generate = getattr(t2s, generate_name)

    def live_generate(*a, **k):
        question = current.get("question")
        if args.examples == "reference":
            sql = ladder[ids[question]]["reference_sql"]
        else:
            sql = generate(*a, **k)
        model_sql[question] = sql
        return sql

    if args.examples:
        pick = t2s._examples.pick_examples

        def ladder_examples(pool, families, n=5, seed="", resolved_codes=None):
            def today(p, f):
                return pick(p, f, n=n, seed=seed, resolved_codes=resolved_codes)
            question = current.get("question")
            examples = example_ladder.examples_for(args.examples, ladder.get(ids.get(question)),
                                                   pool, families, today)
            shown[question] = [e["question"] for e in examples]
            return examples
        t2s._examples.pick_examples = ladder_examples

    if args.rerun_pipeline:
        pipeline = sys.modules[preprocess.run_pipeline.__module__]
        run_pipeline = preprocess.run_pipeline

        def recorded_plan(query, *a, **k):
            if query not in recording:
                raise LookupError("not recorded: no plan for this question")
            return preprocess.PlanAnswer.model_validate(recording[query]["plan"])

        def recorded_forms(stems, *_kept_forms):
            if not stems.counts:
                return {}
            return dict(recording.get(current.get("question"), {}).get("allowed_forms") or {})

        def rerun_pipeline(query, *a, **k):
            current["question"] = query
            if live:
                import llm_client
                usage[query] = llm_client.start_usage_collection()
            return run_pipeline(query, *a, **k)

        if hasattr(pipeline, "plan_with_kept_forms"):   # since the kept forms are returned
            pipeline.plan_with_kept_forms = lambda query, *a, **k: (recorded_plan(query), [])
        else:
            pipeline.create_query_plan = recorded_plan
        pipeline.StemCollisions.decide = recorded_forms
        preprocess.run_pipeline = rerun_pipeline
    else:
        preprocess.run_pipeline = replay_pipeline
    # The names before llm_client's profiles (2026-11-27) carried "gemini".
    setattr(t2s, generate_name, live_generate if (live or args.examples) else replay_generate)
    # No model repairs SQL here either; the search runner holds its own reference.
    try:
        try:
            from search_pipeline.retrieve import search_runner as runner
        except ImportError:  # before search_pipeline/retrieve/
            try:
                from services.search import search_runner as runner
            except ImportError:  # before services/search/ was a folder
                from services import search_runner as runner  # type: ignore[no-redef]
    except ImportError:
        # Search code before the router split: these lived in routers/query.py.
        import routers.query as runner
    # The recorded repair, when there is one; otherwise the SQL stays as it is.
    correct_name = "_correct_sql" if hasattr(runner, "_correct_sql") else "_correct_sql_with_gemini"

    def replay_correct(sql, *a, **k):
        if live or args.examples:
            return sql   # the recorded repair belongs to the recorded SQL
        return recording.get(current.get("question"), {}).get("corrected_sql") or sql
    setattr(t2s, correct_name, replay_correct)
    setattr(runner, correct_name, replay_correct)
    questions = [q for q in load_questions(args.queries, args.prefix) if q["question"] in recording]
    if args.examples:
        questions = [q for q in questions if q["id"] in ladder]
    ids = {q["question"]: q["id"] for q in questions}
    import hashlib
    models = sorted({u["model"] for entry in recording.values() for u in entry.get("usage") or []
                     if u.get("model")})
    meta = {"code_commit": code_commit(Path(args.backend_dir).parent),
            "llm_mode": "live" if live else "replayed",
            "models": [] if live else models,
            "recording": {"path": args.recording.name,
                          "sha256": hashlib.sha256(args.recording.read_bytes()).hexdigest()}}
    if os.environ.get("FILTER_REFS", "").strip().lower() == "true":
        # The SQL model named the filter lines (backend switch FILTER_REFS).
        meta["filter_refs"] = True
    if args.examples:
        meta["examples"] = args.examples
        meta["ladder_sha256"] = hashlib.sha256(args.ladder.read_bytes()).hexdigest()
    asyncio.run(eval_recall._run(questions, args.out, args.backend_dir,
                                 args.label or f"replay of {args.recording.name}", meta))
    if live or args.examples:
        _add_sql_details(args.out, model_sql, shown, usage)


def _add_sql_details(out: Path, model_sql: dict, shown: dict, usage: dict) -> None:
    """Each result gets the SQL the model wrote and the examples it saw;
    meta.models the models that answered."""
    data = json.loads(out.read_text())
    models = set()
    for result in data["results"]:
        question = result["question"]
        result["sql_path"] = "model" if question in model_sql else "compiled"
        result["model_sql"] = model_sql.get(question)
        result["examples_shown"] = shown.get(question, [])
        calls = [u for u in usage.get(question, []) if u.get("model")]
        result["llm_calls"] = [{"model": u["model"], "purpose": u.get("purpose"),
                                "input_tokens": u.get("input_tokens")} for u in calls]
        models |= {u["model"] for u in calls}
    if models:
        data["meta"]["models"] = sorted(models)
    out.write_text(json.dumps(data, indent=1))


if __name__ == "__main__":
    main()
