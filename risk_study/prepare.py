"""Compute SAR features from locally cached responses. No inference API calls."""
import argparse
import hashlib
import json
import os
from collections import Counter
from decimal import Decimal
from functools import cache
from itertools import combinations
from pathlib import Path
import re

import numpy as np
import torch

os.environ.setdefault("USE_TF", "0")
from transformers import AutoModelForSequenceClassification, AutoTokenizer


ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "cache"
DATA = "data/fsbio/seg_score_wc500_c182_k10_openai_gpt-4.1-mini.jsonl"
DATA_REVISION = "6de08112ad635d51f59ff44f7900f88a80db4518"
ENCODER_REVISION = "2b12c2c0088918e76151fd5937b7bba986ef1f98"


def public_dataset():
    from huggingface_hub import hf_hub_download

    dataset = CACHE / "fsbio.jsonl"
    if not dataset.exists():
        dataset = Path(hf_hub_download("dhrupadb/SegmentScore", DATA, repo_type="dataset",
                                       revision=DATA_REVISION, cache_dir=CACHE))
    with dataset.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != "be99aafa545bb4e2c731cbdc0f22b333ddd7565f4a768f3cc09e59fa17489a28":
        raise ValueError("Unexpected FS-BIO data revision")
    return dataset


def encoder_path():
    from huggingface_hub import snapshot_download

    encoder = CACHE
    if not (encoder / "model.safetensors").exists():
        encoder = Path(snapshot_download("cross-encoder/stsb-roberta-large", cache_dir=CACHE,
                        revision=ENCODER_REVISION, allow_patterns=["*.json", "*.txt", "model.safetensors"]))
    with (encoder / "model.safetensors").open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != "613af2a4f0a5deb23b07c71649c50a1e1cd76470697f3104e11a7859d80ca832":
        raise ValueError("Unexpected similarity model weights")
    return encoder


@cache
def tokenizer():
    import tiktoken
    return tiktoken.get_encoding("o200k_base")


def prefix(response):
    """Require an exact prefix ending on a token boundary, with usable logprobs."""
    text = response["statements"][0]["text"]
    token_ids = tokenizer().encode_ordinary(response["response"])
    count = len(tokenizer().encode_ordinary(text))
    logs = response["logprobs"]
    if not text or len(logs) != len(token_ids) or tokenizer().decode(token_ids[:count]) != text:
        return None, "alignment"
    if not all(np.isfinite(v) and -9999 < v <= 0 for v in logs[:count]):
        return None, "missing_logprob"
    tokens = [tokenizer().decode([token]) for token in token_ids[:count]]
    if "".join(tokens) != text:
        return None, "byte_boundary"
    return (text, tokens, -np.asarray(logs[:count], dtype=float)), None


def load_topics(dataset):
    excluded = Counter()
    topics = []
    with dataset.open(encoding="utf-8") as stream:
        for line in stream:
            item = json.loads(line)
            answers = item["responses"]
            if len(answers) != 10:
                raise ValueError("Expected 10 answers per topic")
            # No labels from the feature pool enter fitting or evaluation.
            candidates = [prefix(a) for a in answers[2:]]
            errors = [err for _, err in candidates if err]
            excluded.update(errors)
            if errors:
                continue
            labels = [a["statements"][0]["class"] for a in answers[:2]]
            if not set(labels) <= {"True", "False"}:
                raise ValueError("Missing held-out label")
            topics.append((item["index"], item["entity"], [int(y == "False") for y in labels],
                           [s for s, _ in candidates]))
    print("Excluded response counts", dict(excluded), "retained topics", len(topics), flush=True)
    return topics


def number(text):
    value = text.strip()
    if re.fullmatch(r"[+-]?(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:\.[0-9]*)?", value):
        return Decimal(value.replace(",", ""))
    return None


def deepseek_topics():
    from collect import COUNT, questions, read_cache

    records = read_cache()
    topics, excluded = [], []
    for qid, row in questions().items():
        answers = [records[qid, j] for j in range(COUNT)]
        reference = number(row["answer"])
        assert reference is not None
        labels = [int(number(a["text"]) != reference) for a in answers[:2]]
        samples = []
        for a in answers[2:]:
            if (a["finish"] != "stop" or not a["tokens"] or "".join(a["tokens"]) != a["text"]
                    or not all(-9999 < v <= 0 for v in a["logs"])):
                excluded.append(qid)
                break
            samples.append((a["text"], a["tokens"], -np.array(a["logs"], dtype=float)))
        else:
            topics.append((qid, row["problem"], labels, samples))
    print("Excluded IDs", excluded, "retained questions", len(topics), flush=True)
    return topics


def prepare_pairs(topics):
    pairs, lookup, rows = [], {}, []

    def pair_index(a, b):
        pair = (a, b)
        if pair not in lookup:
            lookup[pair] = len(pairs)
            pairs.append(pair)
        return lookup[pair]

    for _, entity, _, samples in topics:
        texts = [entity + " " + sample[0] for sample in samples]
        # Match the public SAR implementation's string replacement convention.
        removed = [[pair_index(texts[i], entity + " " + text.replace(token, ""))
                    for token in tokens] for i, (text, tokens, _) in enumerate(samples)]
        between = [(i, j, pair_index(texts[i], texts[j])) for i, j in combinations(range(len(texts)), 2)]
        rows.append((removed, between))
    return pairs, rows


@torch.inference_mode()
def similarities(pairs, encoder):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(encoder, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        encoder, local_files_only=True, use_safetensors=True
    ).eval().to(device)
    values = np.empty(len(pairs), dtype=float)
    order = sorted(range(len(pairs)), key=lambda i: len(pairs[i][0]) + len(pairs[i][1]))
    batch_size = 48 if device == "cuda" else 8
    print("Scoring", len(pairs), "unique pairs on", device, flush=True)
    for offset in range(0, len(order), batch_size):
        ids = order[offset:offset + batch_size]
        left, right = zip(*(pairs[i] for i in ids))
        batch = tokenizer(list(left), list(right), padding=True, return_tensors="pt")
        if batch.input_ids.shape[1] > 512:
            raise ValueError("Input too long for the similarity model")
        logits = model(**batch.to(device)).logits.flatten()
        values[ids] = torch.sigmoid(logits.double()).cpu().numpy()
        if offset % (100 * batch_size) == 0:
            print(offset, "/", len(order), flush=True)
    return values


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=["fsbio", "deepseek"], nargs="?", default="fsbio")
    dataset = parser.parse_args().dataset
    topics = deepseek_topics() if dataset == "deepseek" else load_topics(public_dataset())
    n = len(topics[0][3])
    pairs, rows = prepare_pairs(topics)
    sim = similarities(pairs, encoder_path())
    matrix = np.zeros((len(topics), n, n))
    token = np.zeros((len(topics), n))
    pe = np.zeros_like(token)
    lnpe = np.zeros_like(token)
    for row, ((_, _, _, samples), (removed, between)) in enumerate(zip(topics, rows)):
        for i, j, idx in between:
            matrix[row, i, j] = matrix[row, j, i] = sim[idx]
        for i, (_, _, losses) in enumerate(samples):
            weights = 1.0 - sim[removed[i]]
            if not weights.sum() > 0:
                raise ValueError("Undefined TokenSAR weights")
            token[row, i] = np.average(losses, weights=weights)
            pe[row, i] = losses.sum()
            lnpe[row, i] = losses.mean()
    np.savez_compressed(ROOT / f"{dataset}_features.npz", ids=[r[0] for r in topics],
                        errors=[r[2] for r in topics], similarity=matrix, token=token,
                        pe=pe, lnpe=lnpe)
    print("Completed", len(topics), "topics", flush=True)


if __name__ == "__main__":
    main()
