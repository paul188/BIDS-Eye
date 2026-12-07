#!/usr/bin/env python3
"""How far the second judge agrees with the gold labels.

    python3 agreement.py judged_<model>.jsonl [--write-disagreements]

Compares the second judge's labels with ../judgments.jsonl on the pairs both
have. Prints the table of labels, the kappa statistic (pooled marginals, as
in Manning et al., section 8.5) for the four labels and for the two yes/no
readings the scorer uses (strict: relevant; lenient: relevant or partially
relevant), agreement per request, and the two bounds of the answer lists:
"both judges say relevant" and "either judge says relevant".

--write-disagreements writes disagreements_<model>.jsonl: every pair with
different labels, both reasons side by side, for the deciding pass.
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
LABELS = ["relevant", "partially_relevant", "not_relevant", "unsure"]
SHORT = {"relevant": "rel", "partially_relevant": "part", "not_relevant": "not", "unsure": "unsure"}


def kappa(pairs: list[tuple[str, str]]) -> float | None:
    """Agreement beyond chance; chance from the two judges' pooled label shares."""
    n = len(pairs)
    if n == 0:
        return None
    agreed = sum(a == b for a, b in pairs) / n
    pooled = Counter(a for a, _ in pairs) + Counter(b for _, b in pairs)
    chance = sum((count / (2 * n)) ** 2 for count in pooled.values())
    return None if chance == 1 else (agreed - chance) / (1 - chance)


def _fmt(value: float | None) -> str:
    return "  n/a" if value is None else f"{value:5.2f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("judged", type=Path)
    ap.add_argument("--write-disagreements", action="store_true")
    args = ap.parse_args()

    gold = {(r["query"], r["acc"]): r for r in map(json.loads, (HERE.parent / "judgments.jsonl").open())}
    second = {(r["query"], r["acc"]): r for r in map(json.loads, args.judged.open())}
    keys = sorted(k for k in second if k in gold)
    pairs = [(gold[k]["label"], second[k]["label"]) for k in keys]
    n = len(pairs)
    print(f"{n} pairs, model {second[keys[0]]['model']}\n")

    table = Counter(pairs)
    print("first judge (rows) against second judge (columns)")
    print(f"{'':8}" + "".join(f"{SHORT[b]:>8}" for b in LABELS) + f"{'total':>8}")
    for a in LABELS:
        row = [table[(a, b)] for b in LABELS]
        print(f"{SHORT[a]:8}" + "".join(f"{v:8d}" for v in row) + f"{sum(row):8d}")
    print(f"{'total':8}" + "".join(f"{sum(table[(a, b)] for a in LABELS):8d}" for b in LABELS) + "\n")

    def binary(positive: set[str], drop_unsure: bool) -> list[tuple[str, str]]:
        kept = [(a, b) for a, b in pairs if not (drop_unsure and "unsure" in (a, b))]
        return [("y" if a in positive else "n", "y" if b in positive else "n") for a, b in kept]

    strict = binary({"relevant"}, False)
    lenient = binary({"relevant", "partially_relevant"}, False)
    decided = binary({"relevant"}, True)
    print("reading                               pairs  agree  kappa")
    for name, rows in (("four labels", pairs),
                       ("relevant or not (strict)", strict),
                       ("relevant or partial, or not (lenient)", lenient),
                       ("strict, without pairs either calls unsure", decided)):
        agree = sum(a == b for a, b in rows) / len(rows)
        print(f"{name:42}{len(rows):5d}  {agree:5.0%}  {_fmt(kappa(rows))}")
    print("kappa above 0.8 good, 0.67 to 0.8 fair, below 0.67 dubious (Manning et al., 8.5)\n")

    by_request: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for (query, _), pair in zip(keys, pairs):
        by_request[query].append(pair)
    print("per request, fewest agreements first (kappa on so few pairs is only a hint)")
    print(f"{'request':46}{'pairs':>6}{'agree':>7}{'kappa':>7}")
    for query, rows in sorted(by_request.items(), key=lambda kv: sum(a == b for a, b in kv[1]) / len(kv[1])):
        agree = sum(a == b for a, b in rows)
        print(f"{query:46}{len(rows):6d}{agree:4d}/{len(rows):<2d}{_fmt(kappa(rows)):>7}")

    both = sum(a == b == "relevant" for a, b in pairs)
    either = sum("relevant" in (a, b) for a, b in pairs)
    first = sum(a == "relevant" for a, _ in pairs)
    print(f"\nrelevant in the sample: first judge {first}, both judges {both}, either judge {either}")

    if args.write_disagreements:
        out_path = HERE / f"disagreements_{second[keys[0]]['model']}.jsonl"
        with out_path.open("w") as out:
            for k in keys:
                if gold[k]["label"] != second[k]["label"]:
                    out.write(json.dumps({
                        "query": k[0], "acc": k[1],
                        "first": {"label": gold[k]["label"], "source": gold[k]["source"],
                                  "reason": gold[k]["reason"]},
                        "second": {"label": second[k]["label"], "reason": second[k]["reason"]},
                    }, ensure_ascii=False) + "\n")
        print(f"disagreements -> {out_path.name}")


if __name__ == "__main__":
    main()
