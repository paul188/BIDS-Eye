#!/usr/bin/env python3
"""Measure a change between the planner and the SQL model with the planner's answers fixed.

replay_run.py repeats the whole augmented plan from a recording, so a change
to how the augmented question is built (backend/llm/preprocess/augment.py,
word_pairs.py) never reaches it. This script fixes only the planner's answer
(create_query_plan, the model call) and runs everything after it with the
code under --backend-dir: vocabulary lookup, augmentation, SQL, search.

    # 1. Code A (e.g. main): a normal live run that also keeps the raw plans.
    python plan_replay.py record --backend-dir /app/backend \\
        --out a.json --recording a_recording.json --plans plans.json
    # 2. Code B: the same plans. Where B builds the same augmented question as
    #    A, A's SQL is reused (no model call, no noise); where it differs, the
    #    SQL model writes new SQL (live).
    python plan_replay.py replay --backend-dir /app/backend \\
        --plans plans.json --recording a_recording.json --out b.json
    # Score both with ../recall/eval_recall.py score.

Each result of a replay carries "augmented": "same" or "changed".
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "recall"))
sys.path.insert(0, str(HERE))


def _setup(backend_dir: str):
    sys.path.insert(0, backend_dir)
    from services_layout import use_either_layout
    use_either_layout()
    import os
    os.environ.setdefault("GEMINI_API_KEY", "replay-no-model-call")
    import main as _app  # noqa: F401 — sets up the import paths as the app does
    from preprocess import pipeline
    return pipeline


def record(args) -> None:
    pipeline = _setup(args.backend_dir)
    create = pipeline.create_query_plan
    plans: dict = {}

    def recording_create(query, stem_counts=None, same_meaning=None):
        plan = create(query, stem_counts=stem_counts, same_meaning=same_meaning)
        plans[query] = {"plan": plan.model_dump(mode="json"),
                        "same_meaning": [list(x) for x in (same_meaning or [])]}
        args.plans.write_text(json.dumps(plans, indent=1))
        return plan

    pipeline.create_query_plan = recording_create
    import record_run
    sys.argv = ["record_run.py", "--backend-dir", args.backend_dir, "--out", str(args.out),
                "--recording", str(args.recording), "--queries", str(args.queries),
                "--prefix", args.prefix, "--label", args.label]
    record_run.main()


def replay(args) -> None:
    pipeline = _setup(args.backend_dir)
    import eval_recall
    import preprocess
    from preprocess.plan import QueryPlan
    from record_run import code_commit, load_questions
    from services.translate import text_to_sql as t2s
    try:
        from services.search import search_runner as runner
    except ImportError:
        from services import search_runner as runner

    plans = json.loads(args.plans.read_text())
    recording = json.loads(args.recording.read_text())
    current: dict = {}
    states: dict = {}

    def replay_create(query, stem_counts=None, same_meaning=None):
        if query not in plans:
            raise LookupError("not recorded: no plan for this question")
        if same_meaning is not None:
            same_meaning.extend((word, list(forms)) for word, forms in plans[query]["same_meaning"])
        return QueryPlan.model_validate(plans[query]["plan"])

    run_pipeline = preprocess.run_pipeline

    def tracking_pipeline(query, *a, **k):
        result = run_pipeline(query, *a, **k)
        before = recording.get(query, {}).get("augmented_question")
        current["question"] = query
        current["same"] = before is not None and before == result.augmented_question
        states[query] = "same" if current["same"] else "changed"
        return result

    generate = t2s._generate_sql
    correct = getattr(runner, "_correct_sql", None) or t2s._correct_sql

    def replay_generate(*a, **k):
        recorded = recording.get(current.get("question"), {}).get("model_sql")
        if current.get("same") and recorded:
            return recorded
        return generate(*a, **k)

    def replay_correct(sql, *a, **k):
        recorded = recording.get(current.get("question"), {}).get("corrected_sql")
        if current.get("same") and recorded:
            return recorded
        return correct(sql, *a, **k)

    pipeline.create_query_plan = replay_create
    preprocess.run_pipeline = tracking_pipeline
    t2s._generate_sql = replay_generate
    for module in (t2s, runner):
        if hasattr(module, "_correct_sql"):
            module._correct_sql = replay_correct

    questions = [q for q in load_questions(args.queries, args.prefix) if q["question"] in plans]
    meta = {"code_commit": code_commit(Path(args.backend_dir).parent),
            "llm_mode": "planner replayed, SQL model live where the augmented question changed",
            "plans": args.plans.name, "recording": args.recording.name}
    asyncio.run(eval_recall._run(questions, args.out, args.backend_dir,
                                 args.label or f"plan replay of {args.plans.name}", meta))
    run = json.loads(args.out.read_text())
    for result in run.get("results", []):
        result["augmented"] = states.get(result.get("question"), "not run")
    args.out.write_text(json.dumps(run, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("mode", choices=("record", "replay"))
    parser.add_argument("--backend-dir", default="/app/backend")
    parser.add_argument("--plans", type=Path, required=True)
    parser.add_argument("--recording", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--queries", type=Path, default=HERE / "demand_first_run.yaml")
    parser.add_argument("--prefix", default="qf,qx,qp")
    parser.add_argument("--label", default="")
    args = parser.parse_args()
    (record if args.mode == "record" else replay)(args)


if __name__ == "__main__":
    main()
