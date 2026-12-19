"""Control: original TokenSAR and SAR on complete, untruncated opening paragraphs."""
from itertools import combinations

import numpy as np

from longform_prepare import ROOT, compact, infer, read, select


def paragraph_pairs(data, rows):
    docs = {item["index"]: item["responses"] for item in data}
    keys, pairs = {}, []

    def pair(left, right):
        if (left, right) not in keys:
            keys[left, right] = len(pairs)
            pairs.append((left, right))
        return keys[left, right]

    plans, groups = [], {}
    for i, (q, j, entity, parts) in enumerate(rows):
        a = docs[q][j]
        first = a["response"].split("\n\n")[0]
        ends = np.cumsum([len(compact(s["text"])) for s in a["statements"]])
        k = list(ends).index(len(compact(first))) + 1
        tokens = [t for ts, _ in parts[:k] for t in ts]
        nll = np.concatenate([ll for _, ll in parts[:k]])
        full = "".join(tokens)
        # Keep the newline(s) sharing a token with the last punctuation.
        assert full.rstrip() == first.rstrip() and a["response"].startswith(full)
        prefix = entity + " "
        left = prefix + full
        groups.setdefault(q, []).append((i, left))
        remove = [pair(left, prefix + full.replace(t, "")) for t in tokens]
        # Positional deletion is an extra ablation, separate from the official implementation.
        single = [pair(left, prefix + "".join(tokens[:u]+tokens[u+1:])) for u in range(len(tokens))]
        plans.append((q, j, k, nll, remove, single))
    cross = [(i, j, pair(a, b)) for group in groups.values()
             for (i, a), (j, b) in combinations(group, 2)]
    return pairs, plans, cross


def main():
    data = read()
    rows, _ = select(data)
    pairs, plans, cross = paragraph_pairs(data, rows)
    sim = infer(pairs, "paragraph")
    g = np.zeros((len(rows), len(rows)))
    for i, j, pos in cross:
        g[i, j] = g[j, i] = sim[pos]
    features = []
    for q, j, k, nll, remove, single in plans:
        rw, sw = 1 - sim[remove].astype(float), 1 - sim[single].astype(float)
        features.append([q, j, k, len(nll), nll.mean(), np.average(nll, weights=rw),
                         np.average(nll, weights=sw), np.sum(rw != sw)])
    np.savez_compressed(ROOT / "paragraph_features.npz", features=np.array(features), g=g)
    print(len(plans), "paragraphs", flush=True)


if __name__ == "__main__":
    main()
