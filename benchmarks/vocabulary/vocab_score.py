"""Score the vocabulary lookup of one term against its expected codes (JUDGING.md)."""

from __future__ import annotations

from typing import Dict, List, Mapping

from tracking import Item


def score_term(case: Mapping, returned: Mapping[str, List[str]]) -> Item:
    """One term: per column, the `must` codes it missed and the `must_not`
    codes it returned. ok when neither happened; score = must codes found /
    (must codes + must_not codes returned), 1.0 when nothing is asked and
    nothing wrong comes back."""
    result: Dict[str, dict] = {}
    found = asked = wrong_total = 0
    for column, expect in case["expect"].items():
        got = returned.get(column, [])
        must, may, must_not = (set(expect.get(k, [])) for k in ("must", "may", "must_not"))
        missed = sorted(must - set(got))
        wrong = [c for c in got if c in must_not]
        unjudged = [c for c in got if c not in must | may | must_not]
        found += len(must) - len(missed)
        asked += len(must)
        wrong_total += len(wrong)
        if missed or wrong or unjudged:
            result[column] = {k: v for k, v in (("missed", missed), ("wrong", wrong),
                                                ("unjudged", unjudged[:20])) if v}
            if len(unjudged) > 20:
                result[column]["unjudged_count"] = len(unjudged)
    ok = all(not r.get("missed") and not r.get("wrong") for r in result.values())
    denominator = asked + wrong_total
    return Item(case["id"], ok=ok, result=result, expected=case["expect"],
                score=found / denominator if denominator else 1.0)


def metrics(items: List[Item], cases: Mapping[str, Mapping]) -> Dict[str, float]:
    if not items:
        return {}
    must = sum(len(e.get("must", [])) for i in items for e in cases[i.id]["expect"].values())
    missed = sum(len(r.get("missed", [])) for i in items for r in i.result.values())
    with_wrong = sum(any(r.get("wrong") for r in i.result.values()) for i in items)
    with_missed = sum(any(r.get("missed") for r in i.result.values()) for i in items)
    out = {"ok": sum(i.ok for i in items) / len(items),
           "mean_score": sum(i.score for i in items) / len(items),
           "terms_with_wrong_code": with_wrong / len(items),
           "terms_missing_a_code": with_missed / len(items)}
    if must:
        out["must_codes_found"] = (must - missed) / must
    return out
