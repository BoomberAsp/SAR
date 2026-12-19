"""Derive evaluation labels and recurrence flags from SegmentScore. No score is used."""
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
FSBIO_HASH = "be99aafa545bb4e2c731cbdc0f22b333ddd7565f4a768f3cc09e59fa17489a28"


def representation(s):
    text = s["text"]
    seq = tuple(re.findall(r"\w+", text.casefold()))
    assert s["class"] in ("False", "True")
    return seq, Counter(seq), tuple(re.findall(r"\d+", text)), int(s["class"] == "False")


def recurrence(focus, others):
    """At most one vote from each other biography. Choose by text only; ties use order."""
    seq, bag, nums, label = focus
    n = len(seq)
    n80, n90, exact, agree, matches = 0, 0, 0, 0, 0
    for doc in others:
        best, error = -1, None
        same = False
        for words, counts, digits, err in doc:
            if nums != digits or 3*n < 2*len(words) or 2*n > 3*len(words):
                continue
            same |= seq == words
            f1 = 2*sum(min(counts[t], c) for t, c in bag.items()) / (n + len(words))
            if f1 > best:
                best, error = f1, err
        exact += int(same)
        if best >= .8:
            n80 += 1
            n90 += int(best >= .9)
            agree += int(error == label)
            matches += int(error)
    return [label, n80, n90, exact, agree, matches]


def first_paragraph_loss(a):
    target = "".join(a["response"].split("\n\n")[0].split())
    text, errors = "", []
    for s in a["statements"]:
        text += "".join(s["text"].split())
        errors.append(s["class"] == "False")
        if text == target:
            return np.mean(errors)
    return np.nan


def build_labels(segments, path):
    with path.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == FSBIO_HASH
    with path.open(encoding="utf8") as f:
        items = {a["index"]: a["responses"] for a in map(json.loads, f)}
    cache, heldout, flags, words, front = {}, [], [], [], []
    for i, topic, j, k in segments[:, :4].astype(int):
        if topic not in cache:
            cache[topic] = [[representation(x) for x in ans["statements"]] for ans in items[topic]]
        pool = cache[topic]
        if k == 0:
            assert i == len(heldout)
            heldout.append([np.mean([x[3] for x in doc]) for doc in pool[:2]])
            front.append([first_paragraph_loss(a) for a in items[topic][:2]])
            words.append(len(items[topic][j]["response"].split()))
        flags.append(recurrence(pool[j][k], pool[:j]+pool[j+1:]))
    return dict(key=segments[:, :4].astype(int), flags=np.array(flags), paragraph_heldout=np.array(front),
                heldout=np.array(heldout), words=np.array(words))


def main():
    with np.load(ROOT/"biography_features.npz") as arr:
        segments = arr["segments"]
    path = ROOT/"cache"/"fsbio.jsonl"
    if not path.exists():
        from prepare import public_dataset
        path = public_dataset()
    result = build_labels(segments, path)
    np.savez_compressed(ROOT/"longform_labels.npz", **result)
    print(len(result["flags"]), "labels", int(result["flags"][:, 0].sum()), "False")


if __name__ == "__main__":
    main()
