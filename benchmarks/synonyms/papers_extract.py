"""Terms and their relations from the full-text papers (spaCy parses).

Input: papers.parsed.jsonl.gz from ~/.cache/bidseye_grammar (one sentence per
line: [paper, part, tokens], token = [text, lemma, pos, dep, head, space_after]).

Output (JSON):
  vocab     term key -> {"surface": most common written form, "papers": n}
            Terms are noun phrases of 1-3 words ending in a noun; the key folds
            plurals through the noun lemma ("oddball paradigms" -> "oddball paradigm").
  hearst    broader key -> narrower key -> papers, from lists after "such as",
            "including", "e.g." and before "and other" / "or other".
  cooc      key -> [[term key, pmi, windows]], terms that occur in the same
            3-sentence window far more often than chance.

Usage: python3 papers_extract.py PARSED_GZ OUT_JSON
"""
from __future__ import annotations

import gzip
import json
import re
import sys
from collections import Counter, defaultdict

import numpy as np
from scipy import sparse

NOUNISH = {"NOUN", "PROPN"}
CHUNK_POS = {"ADJ", "NOUN", "PROPN"}
MIN_PAPERS = 5
# Heads that only name the kind of thing: "oddball task" is also looked up as "oddball".
GENERIC_HEADS = {"task", "paradigm", "design", "component", "stimulus", "measure", "data", "approach",
                 "method", "condition", "protocol", "experiment", "procedure", "test", "datum", "type",
                 "category", "process", "state", "response", "activity", "signal", "technique"}
JUNK = re.compile(r"^(?:\d+(?:\.\d+)?|[a-z]|et|al|fig|figure|table|supplementary|ref|vs|i\.e\.|e\.g\.)$")
WORD = re.compile(r"^[a-z0-9][a-z0-9\-']*$")


def norm(tok) -> str:
    text, lemma, pos = tok[0].lower(), tok[1].lower(), tok[2]
    return lemma if pos in NOUNISH and WORD.match(lemma) else text


def chunks(toks):
    """Maximal runs of adjectives and nouns (hyphen-joined words kept whole), ending in a noun.

    Yields (start, end, words) with words = [(key, surface, pos)].
    """
    words, start, i = [], None, 0
    n = len(toks)
    out = []

    def close(end):
        nonlocal words, start
        while words and words[-1][2] not in NOUNISH:
            words.pop()
        if words:
            out.append((start, end, words))
        words, start = [], None

    while i < n:
        tok = toks[i]
        if tok[2] in CHUNK_POS and WORD.match(tok[0].lower()) and not JUNK.match(tok[0].lower()):
            key, surf, pos = norm(tok), tok[0].lower(), tok[2]
            # "event - related": join across a hyphen written without spaces
            while (i + 2 < n and toks[i + 1][0] == "-" and tok[5] == 0 and toks[i + 1][5] == 0
                   and WORD.match(toks[i + 2][0].lower())):
                nxt = toks[i + 2]
                key = f"{surf}-{norm(nxt)}" if nxt[2] in NOUNISH else f"{surf}-{nxt[0].lower()}"
                surf = f"{surf}-{nxt[0].lower()}"
                pos = nxt[2] if nxt[2] in CHUNK_POS else "ADJ"
                tok = nxt
                i += 2
            if start is None:
                start = i
            words.append((key, surf, pos))
            i += 1
            continue
        close(i)
        i += 1
    close(n)
    return out


def ngrams(words):
    """Every 1-3 word span of a chunk that ends in a noun: (key, surface)."""
    for end in range(len(words)):
        if words[end][2] not in NOUNISH:
            continue
        for size in (1, 2, 3):
            begin = end - size + 1
            if begin < 0:
                break
            span = words[begin:end + 1]
            if span[0][2] == "ADJ" and span[0][0] in {"other", "such", "several", "many", "various", "different",
                                                     "same", "first", "second", "previous", "present", "new"}:
                continue
            yield " ".join(w[0] for w in span), " ".join(w[1] for w in span)


def tail_key(words):
    """Key of a chunk as a list item or broader term: its last 1-3 words."""
    span = words[-3:]
    while span and span[0][0] in {"other", "such", "several", "many", "various", "different"}:
        span = span[1:]
    return " ".join(w[0] for w in span), " ".join(w[1] for w in span)


def list_after(toks, i, chunk_at):
    """Chunks of a list that starts at token i: A, B(,) and/or C."""
    items = []
    while i in chunk_at:
        start, end, words = chunk_at[i]
        items.append(words)
        j = end
        if j < len(toks) and toks[j][0] == ",":
            j += 1
        if j < len(toks) and toks[j][1] in ("and", "or"):
            j += 1
        if j == end:
            break
        i = j
    return items


def main(src: str, dst: str) -> None:
    papers_of = defaultdict(set)
    surface = defaultdict(Counter)
    hearst = defaultdict(lambda: defaultdict(set))
    windows: list = []          # one list of keys per sentence, in order
    sent_paper: list = []
    for line in gzip.open(src, "rt"):
        paper, part, toks = json.loads(line)
        found = chunks(toks)
        keys = set()
        chunk_at = {}
        for start, end, words in found:
            chunk_at[start] = (start, end, words)
            for key, surf in ngrams(words):
                keys.add(key)
                surface[key][surf] += 1
        for key in keys:
            papers_of[key].add(paper)
        windows.append(keys)
        sent_paper.append(paper)
        # Lists: "K such as A, B and C", "K, including A", "K (e.g., A, B)"
        lower = [t[0].lower() for t in toks]
        ends = {end: words for _, end, words in found}
        for idx in range(len(toks)):
            begin_list = None
            if lower[idx] == "such" and idx + 1 < len(toks) and lower[idx + 1] == "as":
                begin_list = idx + 2
            elif lower[idx] in ("including", "e.g.", "e.g"):
                begin_list = idx + 1
                if begin_list < len(toks) and lower[begin_list] in (",", ":"):
                    begin_list += 1
            if begin_list is None:
                continue
            k = idx
            while k > 0 and lower[k - 1] in (",", "(", "of"):
                k -= 1
                if lower[k] == "of":   # "types of K such as" -> K
                    break
            broader = ends.get(k)
            if broader is None:
                continue
            bkey, _ = tail_key(broader)
            for words in list_after(toks, begin_list, chunk_at):
                nkey, nsurf = tail_key(words)
                if nkey and nkey != bkey:
                    hearst[bkey][nkey].add(paper)
                    surface[nkey][nsurf] += 0
        # "A, B and other K"
        for start, end, words in found:
            if words[0][0] == "other" and start >= 2 and lower[start - 1] in ("and", "or"):
                bkey, _ = tail_key(words)
                j = start - 2
                while j >= 0:
                    prev = ends.get(j + 1)
                    if prev is None:
                        break
                    nkey, _ = tail_key(prev)
                    if nkey != bkey:
                        hearst[bkey][nkey].add(paper)
                    first = [s for s, e, w in found if e == j + 1][0]
                    j = first - 1
                    if j >= 0 and lower[j] == ",":
                        j -= 1
                    else:
                        break

    vocab = {k: {"surface": surface[k].most_common(1)[0][0], "papers": len(p)}
             for k, p in papers_of.items() if len(p) >= MIN_PAPERS}
    print("vocab", len(vocab), file=sys.stderr)

    # Co-occurrence in windows of 3 sentences of the same paper.
    index = {k: i for i, k in enumerate(vocab)}
    rows, cols = [], []
    for s in range(len(windows)):
        keys = set()
        for t in (s - 1, s, s + 1):
            if 0 <= t < len(windows) and sent_paper[t] == sent_paper[s]:
                keys |= windows[t]
        for k in keys:
            j = index.get(k)
            if j is not None:
                rows.append(s)
                cols.append(j)
    X = sparse.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)),
                          shape=(len(windows), len(index)))
    X.data[:] = 1
    n_win = X.shape[0]
    df = np.asarray(X.sum(axis=0)).ravel()
    names = list(index)
    order = np.argsort(-df)
    keys_for_pmi = [j for j in order if vocab[names[j]]["papers"] >= 20][:6000]
    cooc = {}
    Xc = X.tocsc()
    for block in range(0, len(keys_for_pmi), 500):
        idx = keys_for_pmi[block:block + 500]
        C = (Xc[:, idx].T @ X).toarray()       # len(idx) x vocab
        for r, j in enumerate(idx):
            row = C[r]
            cand = np.where(row >= 5)[0]
            if not len(cand):
                continue
            pmi = np.log2(row[cand] * n_win / (df[j] * df[cand]))
            best = sorted(((float(p), int(c)) for p, c in zip(pmi, cand) if c != j and p >= 3.0), reverse=True)[:15]
            cooc[names[j]] = [[names[c], round(p, 2), int(row[c])] for p, c in best]
    out = {
        "vocab": vocab,
        "hearst": {b: {n: len(p) for n, p in ns.items()} for b, ns in hearst.items()},
        "cooc": cooc,
        "surface_extra": {k: c.most_common(1)[0][0] for k, c in surface.items() if k not in vocab and c},
    }
    json.dump(out, open(dst, "w"))
    print("hearst broader terms", len(out["hearst"]), "pairs", sum(len(v) for v in out["hearst"].values()),
          "cooc keys", len(cooc), file=sys.stderr)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
