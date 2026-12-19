"""Write a local queue of repeated statements for manual review, with source indices."""
import hashlib
import json

import numpy as np
from scipy.stats import rankdata

from longform_labels import ROOT, FSBIO_HASH, recurrence, representation


def main():
    path = ROOT/"cache"/"fsbio.jsonl"
    if not path.exists():
        from prepare import public_dataset
        path = public_dataset()
    with path.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == FSBIO_HASH
    with path.open(encoding="utf8") as f:
        items = {row["index"]: row for row in map(json.loads, f)}
    features = np.load(ROOT/"biography_features.npz")["segments"]
    with np.load(ROOT/"longform_labels.npz") as labels:
        flags = labels["flags"]
        assert np.array_equal(features[:, :4], labels["key"])
    percentile = rankdata(features[:, 6]) / len(features)
    results = []
    for idx in np.argsort(percentile, kind="stable"):
        y, n, _, exact, agreed, _ = flags[idx]
        if not (y and n >= 2 and n == agreed):
            continue
        _, q, j, k = map(int, features[idx, :4])
        topic = items[q]
        a = topic["responses"]
        claim = a[j]["statements"][k]
        other = []
        for r, alt in enumerate(a):
            if r == j:
                continue
            matched = recurrence(representation(claim), [list(map(representation, alt["statements"]))])
            if matched[1]:
                assert matched[4]
                other.append(r)
        assert n == len(other)
        results.append(dict(topic=q, entity=topic["entity"], response=j, statement=k,
            TokenSAR=round(features[idx, 6], 6), percentile=round(100*percentile[idx], 3),
            LNPE=round(features[idx, 5], 6), other_responses=other, exact_other=int(exact),
            automatic_label="False", human_review=None, text=claim["text"]))
    with (ROOT/"longform_review.jsonl").open("w", encoding="utf8") as f:
        for row in results:
            f.write(json.dumps(row, ensure_ascii=False)+"\n")
    print(len(results), "occurrences", len(set(r["topic"] for r in results)), "topics")


if __name__ == "__main__":
    main()
