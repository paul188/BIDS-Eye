import json, collections
from syn_sets import SYN
D = "benchmarks/demand/"
truth = json.load(open(D + "gold/requests_truth.json"))["queries"]
runs = [{r["id"]: r for r in json.load(open(D + f"results/2026-11-17_livemerge{x}_4f49468.json"))["results"]} for x in "ab"]
gap = json.load(open("gap.json"))
hits = collections.defaultdict(set)
for l in open("syn_hits.tsv"):
    q, a = l.rstrip("\n").split("\t"); hits[q].add(a)
T = collections.Counter()
print(f"{'request':44}{'rel':>4}{'missed':>7}{'gap':>5}{'recov':>6} | added  rel part  not unsure | recall    | precision of all returned")
for q in SYN:
    v = truth[q]; rel = set(v["relevant"]); part = set(v["partially_relevant"]); unsure = set(v["unsure"])
    ret = set(runs[0][q]["returned"])
    missed = rel - ret; g = set(gap.get(q, []))
    added = hits[q] - ret
    lab = collections.Counter("rel" if a in rel else "part" if a in part else "unsure" if a in unsure else "not" for a in added)
    new = ret | hits[q]
    rb, ra = len(rel & ret) / len(rel), len(rel & new) / len(rel)
    pb = len((rel | part) & ret) / max(len(ret), 1); pa = len((rel | part) & new) / max(len(new), 1)
    print(f"{q:44}{len(rel):4}{len(missed):7}{len(g):5}{len(missed & hits[q]):6} | {len(added):5}{lab['rel']:5}{lab['part']:5}{lab['not']:5}{lab['unsure']:7} | {rb:3.0%}→{ra:4.0%} | {pb:3.0%}→{pa:4.0%} ({len(ret)}→{len(new)})")
    T["rel"] += len(rel); T["hit_b"] += len(rel & ret); T["hit_a"] += len(rel & new)
    T["gap"] += len(g); T["gaprec"] += len(g & hits[q]); T["added"] += len(added)
    for k, n in lab.items(): T["added_" + k] += n
print(dict(T))
print(f"recall over these {len(SYN)} requests: {T['hit_b']/T['rel']:.0%} -> {T['hit_a']/T['rel']:.0%}; gap misses recovered {T['gaprec']}/{T['gap']}")
