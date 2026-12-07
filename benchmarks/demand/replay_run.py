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
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "recall"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--backend-dir", default="/app/backend")
    parser.add_argument("--recording", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--queries", type=Path, default=HERE / "demand_first_run.yaml")
    parser.add_argument("--prefix", default="qf,qx,qp")
    parser.add_argument("--label", default="")
    parser.add_argument("--rerun-pipeline", action="store_true",
                        help="replay only the plan model; run the preprocessing again")
    args = parser.parse_args()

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

    def replay_pipeline(query, *a, **k):
        if query not in recording:
            raise LookupError("not recorded: no plan for this question")
        current["question"] = query
        saved = {k: v for k, v in recording[query].items() if k not in ("model_sql", "corrected_sql", "usage", "code_commit")}
        return preprocess.AugmentedQueryPlan.model_validate(saved)

    def replay_generate(*a, **k):
        sql = recording.get(current.get("question"), {}).get("model_sql")
        if not sql:
            raise LookupError("not recorded: this plan was compiled when it was recorded")
        return sql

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
    setattr(t2s, "_generate_sql" if hasattr(t2s, "_generate_sql") else "_gemini_sql_generation",
            replay_generate)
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
        return recording.get(current.get("question"), {}).get("corrected_sql") or sql
    setattr(t2s, correct_name, replay_correct)
    setattr(runner, correct_name, replay_correct)
    questions = [q for q in load_questions(args.queries, args.prefix) if q["question"] in recording]
    import hashlib
    models = sorted({u["model"] for entry in recording.values() for u in entry.get("usage") or []
                     if u.get("model")})
    meta = {"code_commit": code_commit(Path(args.backend_dir).parent), "llm_mode": "replayed",
            "models": models,
            "recording": {"path": args.recording.name,
                          "sha256": hashlib.sha256(args.recording.read_bytes()).hexdigest()}}
    asyncio.run(eval_recall._run(questions, args.out, args.backend_dir,
                                 args.label or f"replay of {args.recording.name}", meta))


if __name__ == "__main__":
    main()
