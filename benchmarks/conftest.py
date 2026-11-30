"""pytest options for benchmarks/.

Plain tests here (the scorers' own tests) always run. Tests marked

    bench   score a component on a gold set (seconds to hours)
    llm     call a language model (costs money, needs the LLM settings)

are skipped unless asked for:

    python -m pytest benchmarks                          # scorer tests only
    python -m pytest benchmarks --bench                  # + benchmarks without a model
    python -m pytest benchmarks --bench --llm            # + benchmarks that call a model
    python -m pytest benchmarks --bench --record         # log each run to benchmarks/runs/
    python -m pytest benchmarks --bench --split validation

A benchmark test takes the ``record`` fixture (tracking/recorder.py): it picks
the split's cases, compares the item rows with the latest logged run of the
same component, split, switches and model, and fails on a case that was right
there and is wrong now, or scores lower. The comparison of each run is printed at the end.
"""

from __future__ import annotations

from pathlib import Path
from typing import List

import pytest

from tracking import HashSplit, Recorder, Split

_RECORDERS = pytest.StashKey[List[Recorder]]()


def pytest_addoption(parser: pytest.Parser) -> None:
    group = parser.getgroup("benchmarks")
    group.addoption("--bench", action="store_true", help="run tests marked bench")
    group.addoption("--llm", action="store_true", help="run tests marked llm (they call a model)")
    group.addoption("--split", choices=[s.value for s in Split], default=Split.DEV.value,
                    help="which split a benchmark scores (default dev)")
    group.addoption("--record", action="store_true",
                    help="append each benchmark run to benchmarks/runs/")
    group.addoption("--label", help="a short name stored with each logged run")
    group.addoption("--demand-run", type=Path,
                    help="a finished replay_run.py (or record_run.py) result for the demand benchmark")


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "bench: scores a component on a gold set (needs --bench)")
    config.addinivalue_line("markers", "llm: calls a language model (needs --llm)")
    config.stash[_RECORDERS] = []


def pytest_collection_modifyitems(config: pytest.Config, items: List[pytest.Item]) -> None:
    for item in items:
        if "bench" in item.keywords and not config.getoption("--bench"):
            item.add_marker(pytest.mark.skip(reason="benchmark: run with --bench"))
        if "llm" in item.keywords and not config.getoption("--llm"):
            item.add_marker(pytest.mark.skip(reason="calls a model: run with --llm"))


@pytest.fixture
def record(request: pytest.FixtureRequest):
    """record(component, data=<gold file>, splitter=HashSplit(...), **run fields) -> Recorder."""
    config = request.config

    def make(component: str, *, data: Path, splitter: HashSplit, **kwargs) -> Recorder:
        recorder = Recorder(component, data=data, splitter=splitter,
                            split=Split(config.getoption("--split")),
                            keep=config.getoption("--record"), label=config.getoption("--label"),
                            **kwargs)
        config.stash[_RECORDERS].append(recorder)
        return recorder

    return make


def pytest_terminal_summary(terminalreporter, config: pytest.Config) -> None:
    finished = [r for r in config.stash.get(_RECORDERS, []) if r.outcome is not None]
    if not finished:
        return
    terminalreporter.section("benchmark runs")
    for recorder in finished:
        run, comparison = recorder.outcome.run, recorder.outcome.comparison
        metrics = ", ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}"
                            for k, v in run.metrics.items())
        logged = f"logged {run.run_id}" if recorder.outcome.logged else "not logged (--record)"
        terminalreporter.write_line(
            f"{run.component} [{run.data.split.value}] {run.items_ok}/{run.items} ok; {metrics}; {logged}")
        terminalreporter.write_line(f"    {comparison.summary()}")
