"""Compute full-biography scores using local GPT logprobs and RoBERTa."""
import hashlib
import json
import re
import time
from collections import Counter
from itertools import combinations

import numpy as np
import torch

from prepare import (AutoModelForSequenceClassification, AutoTokenizer, CACHE, ROOT,
                     encoder_path, public_dataset, tokenizer)


def compact(s):
    return "".join(s.split())


def split_answer(a):
    """Partition original tokens by non-whitespace offsets, without re-encoding sentences."""
    logs = a["logprobs"]
    if any(not (-9999 < v <= 0) for v in logs):
        return "logprob"
    text = a["response"]
    ids = tokenizer().encode_ordinary(text)
    tokens = [tokenizer().decode([t]) for t in ids]
    if len(ids) != len(logs) or "".join(tokens) != text:
        return "alignment"
    parts = [compact(s["text"]) for s in a["statements"]]
    if "".join(parts) != compact(text) or not all(parts):
        return "segments"
    ends = np.cumsum([len(compact(t)) for t in tokens])
    desired = np.cumsum(list(map(len, parts)))
    cuts = np.searchsorted(ends, desired)
    if not np.array_equal(ends[cuts], desired):
        return "crossing"
    cuts[-1] = len(tokens) - 1
    out, start = [], 0
    for end, part in zip(cuts+1, parts):
        tok = tokens[start:end]
        assert compact("".join(tok)) == part
        out.append((tok, -np.array(logs[start:end])))
        start = end
    assert sum(len(t) for t, _ in out) == len(logs)
    return out


def read():
    with public_dataset().open(encoding="utf8") as f:
        return [json.loads(s) for s in f]


def select(data):
    rows, counts = [], Counter()
    for topic in data:
        assert len(topic["responses"]) == 10
        used = 0
        for j, a in enumerate(topic["responses"][2:], 2):
            parts = split_answer(a)
            if isinstance(parts, str):
                counts[parts] += 1
                continue
            if used == 3:
                counts["above_cap"] += 1
                continue
            rows.append((topic["index"], j, topic["entity"], parts))
            used += 1
    counts["used"] = len(rows)
    return rows, dict(counts)


def signature(text):
    return Counter(re.findall(r"\w+", text.casefold()))


def overlap(a, b):
    return 2 * sum(min(v, b[k]) for k, v in a.items()) / max(1, a.total()+b.total())


def build_pairs(rows):
    lookup, pairs, mapping, groups = {}, [], [], {}

    def add(a, b):
        key = a, b
        if key not in lookup:
            lookup[key] = len(pairs)
            pairs.append(key)
        return lookup[key]

    for i, (topic, _, entity, parts) in enumerate(rows):
        prefix = entity + " "
        texts = ["".join(tokens) for tokens, _ in parts]
        # Follow the original string replacement within each scoring unit.
        mapping.append([[add(prefix+s, prefix+s.replace(t, "")) for t in tokens]
                        for s, (tokens, _) in zip(texts, parts)])
        groups.setdefault(topic, []).append((i, [(prefix+t, signature(t)) for t in texts]))
    between = []
    for docs in groups.values():
        for (i, a), (j, b) in combinations(docs, 2):
            f = np.array([[overlap(x, y) for _, y in b] for _, x in a])
            ab = [add(a[u][0], b[v][0]) for u, v in enumerate(f.argmax(axis=1))]
            ba = [add(b[v][0], a[u][0]) for v, u in enumerate(f.argmax(axis=0))]
            between.append((i, j, ab, ba))
    return pairs, mapping, between


@torch.inference_mode()
def infer(pairs, name):
    stamp = hashlib.sha256()
    for x, y in pairs:
        stamp.update((x + "\0" + y + "\0").encode())
    dest = CACHE / (name + "_" + stamp.hexdigest()[:20] + ".npy")
    CACHE.mkdir(exist_ok=True)
    values = np.load(dest) if dest.exists() else np.full(len(pairs), np.nan, dtype=np.float32)
    if np.isfinite(values).all():
        return values
    device = "cuda" if torch.cuda.is_available() else "cpu"
    path = encoder_path()
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        path, local_files_only=True, use_safetensors=True,
        dtype=torch.float16 if device == "cuda" else torch.float32).eval().to(device)
    order = sorted(np.flatnonzero(np.isnan(values)), key=lambda z: len(pairs[z][0])+len(pairs[z][1]))
    print("Scoring", len(order), "on", device, flush=True)
    block = 128 if device == "cuda" else 8
    start = time.perf_counter()
    for pos in range(0, len(order), block):
        indices = order[pos:pos+block]
        left, right = zip(*(pairs[i] for i in indices))
        batch = tok(list(left), list(right), padding=True, pad_to_multiple_of=8, return_tensors="pt")
        if batch.input_ids.shape[1] > 512:
            raise ValueError("STS limit exceeded")
        logits = model(**batch.to(device)).logits.flatten().float()
        values[indices] = torch.sigmoid(logits).cpu().numpy()
        if (pos+block) % 12800 == 0 or pos+block >= len(order):
            tmp = dest.with_suffix(".part.npy")
            np.save(tmp, values)
            tmp.replace(dest)
            print(min(len(order), pos+block), "/", len(order), round(time.perf_counter()-start, 1),
                  "seconds", flush=True)
    assert np.isfinite(values).all()
    return values


def main():
    rows, counts = select(read())
    print(counts, flush=True)
    pairs, mapping, between = build_pairs(rows)
    sim = infer(pairs, "biography")
    g = np.zeros((len(rows), len(rows)))
    for i, j, a, b in between:
        g[i, j] = g[j, i] = (sim[a].mean() + sim[b].mean()) / 2
    features = []
    for i, ((topic, answer, _, parts), maps) in enumerate(zip(rows, mapping)):
        for p, ((tokens, nll), idx) in enumerate(zip(parts, maps)):
            w = 1 - sim[idx].astype(float)
            assert w.sum() > 0 and len(w) == len(nll)
            features.append([i, topic, answer, p, len(nll), nll.mean(),
                             np.average(nll, weights=w), w.sum(), (w @ w)])
    np.savez_compressed(ROOT / "biography_features.npz", segments=np.array(features), g=g,
                        exclusions=json.dumps(counts))
    print("Segments", len(features), flush=True)


if __name__ == "__main__":
    main()
