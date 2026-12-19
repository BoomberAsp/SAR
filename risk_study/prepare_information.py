"""Create compact risk inputs from local logs only. No paid API requests."""
from decimal import Decimal
from itertools import combinations
import hashlib
import json
from pathlib import Path
import re

import numpy as np

import verify_candidates as verifier
from evaluate import scores

ROOT = Path(__file__).resolve().parent


def numbers():
    records, questions, reviews = verifier.read_cache(), verifier.questions(), verifier.load()
    data = dict(np.load(ROOT/"deepseek_features.npz", allow_pickle=False))
    ids = data["ids"]
    # 2..9 score the question. 10,11 are the equal-call control. All other
    # generations are withheld from every predictor and from the verifier.
    test = [0, 1, 12, 13, 14, 15, 16, 17]
    assert len(reviews) == 2 * len(ids)
    result = dict(ids=ids)
    for k in (2, 4, 8, 10):
        result.update({f"{name}{k}": v for name, v in scores(data, k).items()})
    labels, features, usage = [], [], np.zeros(3, dtype=int)
    for pos, q in enumerate(ids):
        item = questions[q]
        aux = [records[q, j] for j in range(2, 12)]
        np.testing.assert_allclose([-np.mean(r["logs"]) for r in aux], data["lnpe"][pos, :10])
        num = [Decimal(r["text"]) for r in aux[:8]]
        candidate = verifier.candidate(records, q)
        vote, mass = [], []
        for flip in (False, True):
            r = reviews[q, flip]
            assert r["sha256"] == verifier.job(int(q), item["problem"], candidate, flip)[2]
            assert all(a["fingerprint"] == r["fingerprint"] for a in aux)
            vote.append(verifier.score(r))
            mass.append(r["a"]+r["b"])
            u = r["usage"]
            usage += [u["prompt_cache_miss_tokens"], u["prompt_cache_hit_tokens"], u["completion_tokens"]]
        freq = np.array(list(verifier.Counter(num).values()))/8
        text = item["problem"]
        features.append([1-freq.max(), -freq @ np.log(freq), int(bool(re.search(r"\byear\b", text, re.I))),
                         len(text.split()), np.std(data["token"][pos, :8]), *vote, np.mean(vote), min(mass)])
        labels.append([int(Decimal(records[q,j]["text"]) != Decimal(item["answer"])) for j in test])
    result["y"] = np.array(labels)
    np.testing.assert_array_equal(result["y"][:, :2], data["errors"])
    for name, v in zip(("disagree", "H", "year", "words", "spread", "check0", "check1",
                        "check", "min_mass"), np.array(features).T):
        result[name] = v
    result["usage"] = usage
    print("Verifier tokens (miss/hit/output)", usage, "minimum A+B", min(result["min_mass"]))
    return result


def biographies():
    bio = dict(np.load(ROOT/"biography_features.npz", allow_pickle=False))
    lab = dict(np.load(ROOT/"longform_labels.npz", allow_pickle=False))
    f = bio["segments"]
    np.testing.assert_array_equal(f[:, :4], lab["key"])
    doc, person, j, s = lab["key"].T
    owner, answer = person[s==0], j[s==0]
    n, loss, t, mass = f[:, 4:8].T
    ids = np.array([i for i in np.unique(owner) if np.sum(owner == i) == 3])
    blocks = np.array([np.where(owner==i)[0] for i in ids])
    assert np.min(answer) >= 2
    y = (lab["heldout"][blocks[:, 0]] > .5).astype(int)
    tokens = np.bincount(doc, n)
    lnpe = np.bincount(doc, n*loss)/tokens
    weighted = np.bincount(doc, mass*t)/np.bincount(doc, mass)
    mat = bio["g"][blocks[:, :, None], blocks[:, None, :]]
    base = dict(token=weighted[blocks], pe=(lnpe*tokens)[blocks], lnpe=lnpe[blocks], similarity=mat)
    result = dict(ids=ids, y=y, length=tokens[blocks].mean(1), spread=weighted[blocks].std(1))
    for k in (2, 3):
        result.update({f"{name}{k}": v for name, v in scores(base,k).items()})

    # Agreement of literal four-digit years across the three auxiliary biographies.
    from longform_labels import FSBIO_HASH
    path = ROOT/"cache"/"fsbio.jsonl"
    if not path.exists():
        from prepare import public_dataset
        path = public_dataset()
    with path.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == FSBIO_HASH
    with path.open(encoding="utf8") as f:
        items = {r["index"]: r["responses"] for r in map(json.loads, f)}
    years, diff = [], []
    for who, group in zip(ids, blocks):
        sets = [set(re.findall(r"\b[12][0-9]{3}\b", items[who][answer[i]]["response"])) for i in group]
        years.append(np.mean(list(map(len, sets))))
        diff.append(np.mean([len(a ^ b)/max(1, len(a | b)) for a,b in combinations(sets,2)]))
    result.update(years=years, year_diff=diff)
    return result


if __name__ == "__main__":
    for name, extract in [("numbers", numbers), ("biographies", biographies)]:
        data = extract()
        print(name, data["y"].shape, "error rate", data["y"].mean(), flush=True)
        np.savez_compressed(ROOT/f"information_{name}.npz", **data)
