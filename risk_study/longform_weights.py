"""Audit normalized weight shares. Needs the local similarity caches to avoid GPU recomputation."""
import json

import numpy as np

from longform_prepare import ROOT, build_pairs, infer, read, select
from paragraph_prepare import paragraph_pairs


FUNCTION = set(("a an the and or but if when because while although that this these those "
                "of in on at for by from to with as about into during through after before "
                "is are was were be been being has have had do does did").split())
NAMES = ["format_punctuation", "function_list", "digits", "other"]


def category(token):
    s = token.strip().casefold()
    if not any(c.isalnum() for c in s):
        return 0
    if s in FUNCTION:
        return 1
    if s.isdecimal():
        return 2
    return 3


def shares(tokens, weights):
    vals = np.bincount([category(t) for t in tokens], weights=weights, minlength=len(NAMES))
    return vals/vals.sum()


def main():
    data = read()
    rows, _ = select(data)
    pairs, mapping, _ = build_pairs(rows)
    bio = infer(pairs, "biography")
    pairs, plans, _ = paragraph_pairs(data, rows)
    para = infer(pairs, "paragraph")
    ref = np.load(ROOT/"paragraph_features.npz")["features"]
    seg = np.load(ROOT/"biography_features.npz")["segments"]
    groups = {k: [] for k in ("full_uniform", "full_segmented", "paragraph_uniform",
                             "paragraph_TokenSAR", "paragraph_position")}
    for i, ((_, _, _, parts), (_, _, _, nll, remove, single)) in enumerate(zip(rows, plans)):
        tok = [t for ts, _ in parts for t in ts]
        losses = np.concatenate([x for _, x in parts])
        w = 1 - bio[np.concatenate(mapping[i])].astype(float)
        local = seg[seg[:, 0] == i]
        np.testing.assert_allclose(np.average(losses, weights=w), np.average(local[:, 6], weights=local[:, 7]))
        groups["full_uniform"].append(shares(tok, None))
        groups["full_segmented"].append(shares(tok, w))
        opening = tok[:len(nll)]
        groups["paragraph_uniform"].append(shares(opening, None))
        for kind, ids, col in [("paragraph_TokenSAR", remove, 5), ("paragraph_position", single, 6)]:
            w = 1 - para[ids].astype(float)
            np.testing.assert_allclose(np.average(nll, weights=w), ref[i, col])
            groups[kind].append(shares(opening, w))
    result = {k: dict(zip(NAMES, np.mean(a, axis=0))) for k, a in groups.items()}
    result["function_list"] = sorted(FUNCTION)
    print(json.dumps(result, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
