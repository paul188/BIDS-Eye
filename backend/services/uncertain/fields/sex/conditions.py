"""
services/uncertain/fields/sex/conditions.py
-----------------------------------------------
How a sex condition of the generated SQL reads: whether it asks that all
participants have the sex, and the repair of an "only female participants"
condition split in two (keep_only_sex_pairs). Which sex a condition asks
for: services/asked.py.
"""

from __future__ import annotations

try:  # sqlglot is a backend dependency; keep the module importable without it
    from sqlglot import exp
except ImportError:  # pragma: no cover
    exp = None  # type: ignore[assignment]

from services import asked
from services.schema.tables import participants as _participants


def only_one_sex(node) -> bool:
    """The condition requires every participant row to have the sex
    (preprocess.resolve.rag._participant_conditions: NOT EXISTS a row without it)."""
    for not_node in node.find_all(exp.Not):
        inner = not_node.this
        if isinstance(inner, exp.Exists) and any(
                c.name.lower() == "sex" for c in inner.find_all(exp.Column)):
            return True
    return False


def _reads_participant_sex(node) -> bool:
    return any(t.name.lower() == _participants.name for t in node.find_all(exp.Table)) and any(
        c.name.lower() == "sex" for c in node.find_all(exp.Column))


def keep_only_sex_pairs(nodes: list) -> list:
    """"Only female participants" as one condition again.

    preprocess writes it as EXISTS(a female row) AND NOT EXISTS(a row that is
    not female); flattening the ANDs made two conditions, so the tier never
    saw "only" (the README text for any female counted), and the NOT EXISTS
    alone held for a dataset with no participant rows at all.
    """
    rest = []
    pairs: dict[str, exp.Expression] = {}
    for node in nodes:
        bare = node.this if isinstance(node, exp.Paren) else node
        if isinstance(bare, exp.Not) and isinstance(bare.this, exp.Exists) and _reads_participant_sex(bare):
            pairs.setdefault("not", node)
        else:
            rest.append(node)
    if "not" not in pairs:
        return nodes
    partner = next((n for n in rest if not isinstance(n, exp.Not) and _reads_participant_sex(n)
                    and asked.sex(n)), None)
    if partner is None:
        return nodes
    joined = exp.Paren(this=exp.And(this=partner.copy(), expression=pairs["not"].copy()))
    return [joined if n is partner else n for n in rest]
