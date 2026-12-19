"""Opt-in, blinded candidate verification. No gold answers or test samples in requests."""
import argparse
import hashlib
import json
import math
import os
import random
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from pathlib import Path

import requests

from collect import CACHE, PARAMS, questions, read_cache

FILE = CACHE / "deepseek_verifier.jsonl"
SETTINGS = dict(PARAMS, max_tokens=1, top_logprobs=20)
TEMPLATE = """Judge a proposed numeric answer to a factual question. Check the fact independently.
Question: {question}
Proposed answer: {candidate}
A. {a}
B. {b}
Reply with one letter only, A or B."""
YES = "The proposed answer is correct."
NO = "The proposed answer is incorrect."


def candidate(answers, q):
    # Auxiliary indices 2:10 only. Counter breaks ties by earliest occurrence.
    numbers = [Decimal(answers[q, j]["text"]) for j in range(2, 10)]
    return str(Counter(numbers).most_common(1)[0][0])


def job(q, question, number, flip):
    a, b = (NO, YES) if flip else (YES, NO)
    prompt = TEMPLATE.format(question=question, candidate=number, a=a, b=b)
    body = dict(SETTINGS, messages=[{"role": "user", "content": prompt}])
    digest = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
    return q, flip, digest, body


def load():
    rows = {}
    if FILE.exists():
        with FILE.open(encoding="utf8") as f:
            for line in f:
                row = json.loads(line)
                k = row["qid"], row["flip"]
                if k in rows:
                    raise ValueError("Duplicate verifier record")
                rows[k] = row
    return rows


def fetch(task, key):
    q, flip, digest, body = task
    for pause in (1, 2, 4):
        try:
            r = requests.post("https://api.deepseek.com/chat/completions", timeout=30,
                              allow_redirects=False, headers={"Authorization": "Bearer " + key},
                              json=body)
            if r.status_code == 200:
                data = r.json()
                top = data["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
                probs = [sum(math.exp(t["logprob"]) for t in top if t["token"].strip() == z)
                         for z in ("A", "B")]
                return dict(qid=q, flip=flip, sha256=digest, a=probs[0], b=probs[1],
                            model=data["model"], fingerprint=data.get("system_fingerprint"),
                            time=data["created"], usage=data["usage"])
            if r.status_code not in (429, 500, 502, 503, 504):
                raise RuntimeError(f"Verifier HTTP status {r.status_code}")
        except requests.RequestException:
            pass
        time.sleep(pause)
    return None


def score(row):
    mass = row["a"] + row["b"]
    if mass < .9:
        raise ValueError("A/B token mass below 90%")
    return row["a" if row["flip"] else "b"] / mass


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--settings", type=Path)
    cli.add_argument("--run", action="store_true", help="Pay for missing verifier requests")
    args = cli.parse_args()
    answers, done = read_cache(), load()
    tasks = []
    for q, row in questions().items():
        for flip in (False, True):
            task = job(q, row["problem"], candidate(answers, q), flip)
            if (q, flip) not in done:
                tasks.append(task)
            elif done[q, flip]["sha256"] != task[2]:
                raise ValueError("Verifier inputs changed")
    print(len(tasks), "pending", flush=True)
    if not tasks or not args.run:
        return
    if args.settings:
        key, = re.findall(r'"DEEPSEEK_API_KEY"\s*:\s*"(sk-[a-zA-Z0-9_-]{14,})"',
                          args.settings.read_text(encoding="utf-8-sig"))
    else:
        key = os.environ["DEEPSEEK_API_KEY"]
    random.Random(230701379).shuffle(tasks)
    with ThreadPoolExecutor(max_workers=6) as pool, FILE.open("a", encoding="utf8") as out:
        for start in range(0, len(tasks), 48):
            for row in pool.map(lambda t: fetch(t, key), tasks[start:start+48]):
                if row is not None:
                    out.write(json.dumps(row)+"\n")
                    out.flush()
            print(len(load()), "saved", flush=True)


if __name__ == "__main__":
    main()
