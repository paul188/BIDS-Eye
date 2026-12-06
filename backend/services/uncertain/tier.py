"""
services/uncertain/tier.py
-----------------------------------
Keep datasets that a filter cannot check, and show them after the confirmed
results.

Some filters fail only because a dataset does not record the field at all:
about half the datasets have no participant ages, most have no coded
diagnosis. Some text filters fail because a dataset uses only some of the
words ("MRI data of 3-12 year old children" for "young & children"). On the
167-question recall benchmark these exclusions are most of what the search
misses (benchmarks/recall/work/failure_analysis/).

Each top-level AND condition of the generated SQL gets one of four states for
a dataset (services/evidence/base.py, Strength). The condition lists its
evidence in the order it counts (conditions.ClauseEvidence), and the first
that holds for the dataset gives the state:

    0  confirmed     the condition holds
    1  probable      a weaker form holds: some of the search words, the words
                     only in a paper the dataset names (with TEXT_SEARCH_PAPERS
                     on), or, for a missing field, the README names the asked
                     group ("children" for an age filter up to 12)
    2  possible      the field is not recorded and nothing hints either way
    3  contradicted  the dataset records the field and it does not fit

Only conditions on fields that can be missing (ages, diagnosis, sex, the
field strength and scanner make or model in the sidecars) or on text can be
uncertain. For each, the dataset's own text naming the asked value is the
probable form: "women", "all-female", "7T", "Siemens". Modality, file
types, size, subject counts and the other sidecar values come from the
files themselves and stay hard filters, as does anything negated.

"At least N participants with a diagnosis" is its own case (classify.py):
confirmed when that many are coded or labelled with it, probable when the
dataset does not record who has the diagnosis, contradicted when its
participant rows show fewer.

A dataset is kept when
  - no condition is contradicted,
  - at most MAX_UNSURE conditions are not confirmed, and
  - at least one uncertain-able condition is confirmed or probable: a dataset
    that only matches the modality while everything else is unknown is not
    evidence of anything.

The result gets two columns: uncertain_level (0, 1 or 2: the weakest state)
and uncertain_reasons (why, for the result card), uncertain_level_<kind> for
each kind of condition the search has (the weakest state among those), and
evidence_score (0 to 1: the product of the scores of the conditions, each the
score of the piece of evidence that decided it; conditions.QueryEvidence). The page query orders by
uncertain_level first (services/translate/sql_rewriter.py). Datasets that confirm every
condition are exactly the rows the original query returned.

Switched on with UNCERTAIN_TIER=true; the benchmark compares both from one
translation (benchmarks/recall/paired_uncertain_run.py).

This module does the rewrite (apply). The parts it uses:
  classify.py    the evidence each condition can have
  text.py        weaker forms of a text search
  fields/        the fields a dataset may not record, scanner/ among them
                 (field strength, vendor and model in the text)
  conditions.py  ClauseEvidence, QueryEvidence (the conditions combined: kept
                 or not, the weakest state, the card text) and what the
                 others share
"""

from __future__ import annotations

import re
from typing import Any, List, Optional

import sqlglot
from sqlglot import exp

from config.settings import settings_obj
from services import sql_tree
from services.uncertain.conditions import QueryEvidence, ClauseEvidence
from services.uncertain.fields.sex.conditions import keep_only_sex_pairs
from services.uncertain.classify import classify
from services.fulltext.text_search import Clause, read_clauses, text_searches
from services.fulltext.vectors import TS_CONFIGS
from services.schema.tables import datasets as _datasets
from services.switches import Switch


# Conditions per dataset that may be unconfirmed.
MAX_UNSURE = settings_obj.UNCERTAIN_MAX_UNSURE


def hoist_terms_enabled() -> bool:
    """Name each tsquery once in a one-row CTE instead of repeating its literal.

    Off unless UNCERTAIN_HOIST_TERMS=true. It shortens cohort SQL by a third,
    but the planner no longer sees the tsquery as a constant: on the live
    database (2026-11-15, ten query shapes) two text-led shapes ran 4x faster
    and one age shape 2x slower; without it every shape ran as before.
    """
    return Switch.UNCERTAIN_HOIST_TERMS.is_on()


LEVEL_COLUMN = "uncertain_level"
SCORE_COLUMN = "evidence_score"
CORROBORATION_COLUMN = "corroboration"
# The score of the "at least N participants" conditions alone: among the
# unsure, what the text says about the asked ages orders them
# (classify.AgeText; results/rankers.py).
COUNT_SCORE_COLUMN = "count_evidence_score"
REASONS_COLUMN = "uncertain_reasons"


# uncertain_level of the conditions of one kind: uncertain_level_age, …
_KIND_LEVEL_RE = re.compile(rf" AS ({LEVEL_COLUMN}_([a-z_]+))\b")


def kind_level_column(kind: str) -> str:
    """The column with the weakest state among the conditions of *kind*
    (ClauseEvidence.kind: "age", "diagnosis", "text", …)."""
    if not re.fullmatch(r"[a-z_]+", kind):
        raise ValueError(f"not a column name: {kind!r}")
    return f"{LEVEL_COLUMN}_{kind}"


def kind_level_columns(tiered_sql: str) -> dict[str, str]:
    """kind → its column, for the kinds of condition a tiered query has."""
    return {kind: column for column, kind in _KIND_LEVEL_RE.findall(tiered_sql)}


def enabled() -> bool:
    """True when UNCERTAIN_TIER is on. Read on every call."""
    return Switch.UNCERTAIN_TIER.is_on()


def _dataset_alias(select) -> Optional[str]:
    source = select.args.get("from") or select.args.get("from_")
    table = getattr(source, "this", None)
    if isinstance(table, exp.Table) and table.name == _datasets.name:
        return table.alias_or_name
    return None


def _hoist_tsqueries(trees: List[Any], table: str) -> List[str]:
    """Replace each to_tsquery(<config>, '<query>') in *trees* by a
    column of *table*, one per distinct call; returns the CTE's select items
    ("TO_TSQUERY('bidseye_english', '...') AS q0", ...)."""
    columns: dict[tuple[str, str], str] = {}
    values: List[str] = []
    for tree in trees:
        for search in text_searches(tree):
            arguments = search.call.expressions
            if (len(arguments) != 2 or not all(isinstance(a, exp.Literal) and a.is_string for a in arguments)
                    or arguments[0].this.lower() not in TS_CONFIGS):
                continue
            key = (arguments[0].this.lower(), search.query)
            if key not in columns:
                columns[key] = f"q{len(columns)}"
                values.append(f"{search.call.sql(dialect='postgres')} AS {columns[key]}")
            search.call.replace(exp.column(columns[key], table=table))
    return values


def apply(sql: str, papers: Optional[bool] = None, hoist_terms: Optional[bool] = None) -> str:
    """The query with uncertain conditions softened and the two tier columns.

    *papers*: let paper text serve as evidence (default: TEXT_SEARCH_PAPERS
    and the column exist). Returns *sql* unchanged when it has nothing that
    can be uncertain, or when it cannot be parsed.
    """
    if papers is None:
        from services.fulltext import vectors
        papers = vectors.papers_enabled()
    if hoist_terms is None:
        hoist_terms = hoist_terms_enabled()
    if LEVEL_COLUMN in sql:
        return sql
    tree = sql_tree.parse_select(sql)
    if tree is None:
        return sql
    # A top-N or ordered question ("the 10 largest …") keeps its own order and
    # limit; softening the filter inside them would let rows the tier later
    # drops fill the limit and push confirmed results out.
    if tree.args.get("limit") or tree.args.get("order") or tree.args.get("offset"):
        return sql
    alias = _dataset_alias(tree)
    if alias is None or tree.args.get("where") is None:
        return sql
    clauses = [clause for clause in read_clauses(tree) if clause.in_where]
    of_node = {id(clause.node): clause for clause in clauses}

    hard: List[str] = []
    soft: List[ClauseEvidence] = []
    for node in keep_only_sex_pairs([clause.node for clause in clauses]):
        # classify fails only through a bug (sqlglot and regex work on a tree
        # that parsed); it ran without one on the 1,972 conditions of the
        # benchmark runs' SQL (2026-11-19). A failure here is a bug: raised,
        # not turned silently into a hard filter as it used to be.
        # A sex pair is joined from copies: its searches are read again.
        clause = of_node.get(id(node)) or Clause.read(node)
        condition = classify(clause, alias, papers=papers)
        if condition is None:
            hard.append(node.sql(dialect="postgres"))
        else:
            soft.append(condition)
    if not soft:
        return sql

    # Keep the indexed candidate filter, then calculate each evidence channel
    # once for those candidates. The old wrapper copied the same full-text
    # expression into the candidate WHERE, the tier CASE, and the paper flag.
    inner = tree.copy()
    keep = " AND ".join([*(f"({h})" for h in hard), *(c.keep_sql() for c in soft)])
    inner.set("where", exp.Where(this=sqlglot.parse_one(keep, read="postgres")))
    inner_sql = inner.sql(dialect="postgres")

    reserved = sql.lower()
    def unique_cte_name(base: str) -> str:
        candidate = base
        suffix = 2
        while re.search(rf"\b{re.escape(candidate)}\b", reserved):
            candidate = f"{base}_{suffix}"
            suffix += 1
        return candidate.lower()

    terms_name = unique_cte_name("_qf_tier_terms")
    terms_alias = unique_cte_name("_qf_q")

    # One row per candidate: whether the condition as asked, some weaker
    # evidence and the record hold, and which weaker evidence it was where
    # the card text depends on it.
    evidence_columns = [f"{alias}.id"]
    state_cases = []
    flag_columns = []
    query = QueryEvidence(tuple(soft))
    for i, condition in enumerate(soft):
        confirmed = f"confirmed_{i}"
        probable = f"probable_{i}"
        known = f"known_{i}"
        flags = query.flag_columns(i)
        evidence_columns.append(f"({condition.sql}) AS {confirmed}")
        if flags:
            # Several weaker pieces: each is evaluated once, under its own name.
            weak = "(" + " OR ".join(f"ev.{flag}" for flag in flags) + ")"
        else:
            weak = f"ev.{probable}"
            evidence_columns.append(f"({condition.probable}) AS {probable}" if condition.probable
                                    else f"FALSE AS {probable}")
        evidence_columns.append(f"({condition.known}) AS {known}" if condition.known
                                else f"TRUE AS {known}")
        for piece, flag in zip(condition.weaker, flags):
            evidence_columns.append(f"({piece.sql()}) AS {flag}")
            flag_columns.append(f"ev.{flag}")
        for column, pieces in query.witness_columns(i).items():
            holds = " OR ".join(f"({piece.sql()})" for piece in pieces)
            evidence_columns.append(f"COALESCE({holds}, FALSE) AS {column}")
            flag_columns.append(f"ev.{column}")
        if query.recorded_column(i):
            flag_columns.append(f"ev.{known}")
        if condition.diagnosis_alone_open:
            column = query.diagnosis_alone_column(i)
            evidence_columns.append(f"({condition.diagnosis_alone_open}) AS {column}")
            flag_columns.append(f"ev.{column}")
        state = condition.state_sql(f"ev.{confirmed}", weak, f"ev.{known}")
        state_cases.append(f"{state} AS {query.state_column(i)}")

    raw_sql = (
        f"SELECT {', '.join(evidence_columns)}\n"
        f"FROM {_datasets.name} AS {alias}"
    )
    # Evidence is looked up per candidate row (LATERAL). Two CTEs joined on id
    # read the same, but the planner then sorts every file row of the
    # candidates instead of hashing them: 3 s became 5 s on the live database.
    raw_where = f"\nWHERE {alias}.id = tier_base.id"

    # Full-text predicates are used in the candidate filter and again to label
    # their evidence level. Hoist identical tsquery values into a one-row CTE;
    # both stages refer to q.qN instead of copying long synonym lists.
    terms_cte = None
    if hoist_terms:
        raw_tree = sqlglot.parse_one(raw_sql, read="postgres")
        values = _hoist_tsqueries([inner, raw_tree], terms_alias)
        if values:
            terms_cte = f"{terms_name} AS (SELECT {', '.join(values)})"
            # The query CTE is one row; joining it makes its named tsquery values
            # visible to the indexed candidate WHERE and the evidence expressions.
            for hoisted in (inner, raw_tree):
                query_table = exp.Table(
                    this=exp.to_identifier(terms_name),
                    alias=exp.TableAlias(this=exp.to_identifier(terms_alias)),
                )
                joins = list(hoisted.args.get("joins") or [])
                joins.append(exp.Join(this=query_table, kind="CROSS"))
                hoisted.set("joins", joins)
            inner_sql = inner.sql(dialect="postgres")
            raw_sql = raw_tree.sql(dialect="postgres")
    raw_sql += raw_where

    # OFFSET 0 keeps the planner from merging these subqueries into the outer
    # query, which would evaluate the evidence again for every column that
    # reads a state (a scanner model on the live database: 25 s, 15 s with it).
    state_sql = (
        f"SELECT ev.id, {', '.join(state_cases)}"
        + (f", {', '.join(flag_columns)}" if flag_columns else "")
        + f"\nFROM (\n{raw_sql}\nOFFSET 0\n) AS ev\nOFFSET 0"
    )

    level = query.strength_sql()
    # The same per kind of condition, for a ranker that tells them apart.
    kind_levels = "".join(f", {strength} AS {kind_level_column(kind)}"
                          for kind, strength in query.strength_by_kind_sql().items())

    corroboration = query.corroboration_sql()
    corroborated = f", {corroboration} AS {CORROBORATION_COLUMN}" if corroboration else ""
    count_score = query.kind_score_sql("patient_count")
    if count_score:
        corroborated += f", {count_score} AS {COUNT_SCORE_COLUMN}"

    ctes = [f"{name} AS MATERIALIZED ({select})"
            for name, select in dict.fromkeys(cte for c in soft for cte in c.ctes)]
    if terms_cte:
        ctes.insert(0, terms_cte)
    with_sql = f"WITH {', '.join(ctes)}\n" if ctes else ""
    return (
        f"{with_sql}"
        f"SELECT tier_base.*, {level} AS {LEVEL_COLUMN}, "
        f"{query.reason_sql()} AS {REASONS_COLUMN}{kind_levels}, "
        f"{query.score_sql()} AS {SCORE_COLUMN}{corroborated}\n"
        f"FROM (\n{inner_sql}\n) AS tier_base\n"
        f"CROSS JOIN LATERAL (\n{state_sql}\n) AS {query.row}\n"
        f"WHERE {query.kept_sql(MAX_UNSURE)}"
    )
