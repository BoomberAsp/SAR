"""Opt-in, resumable DeepSeek requests for a numeric SimpleQA Verified subset."""
import argparse
import csv
import hashlib
import json
import os
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests


CACHE = Path(__file__).resolve().parent / "cache"
DATA = CACHE / "simpleqa_verified.csv"
OUTPUT = CACHE / "deepseek_flash.jsonl"
COUNT = 18
INSTRUCTION = ("Answer with just one number in digits. For year questions give only the year. "
               "No units or explanation. Make your best guess.\n")
PARAMS = dict(model="deepseek-flash", thinking={"type": "disabled"}, temperature=1,
              top_p=1, logprobs=True, max_tokens=8)
CONFIG = hashlib.sha256((INSTRUCTION + json.dumps(PARAMS, sort_keys=True)).encode()).hexdigest()
local = threading.local()


def questions():
    if hashlib.sha256(DATA.read_bytes()).hexdigest() != (
            "b5db21155444763543fe31b67e7cf28ce2bb225742a5b889421c5f182e2f92f5"):
        raise ValueError("Check the revision of google/simpleqa-verified")
    with DATA.open(encoding="utf-8-sig", newline="") as stream:
        return {int(r["original_index"]): r for r in csv.DictReader(stream)
                if r["answer_type"] in ("Date", "Number")
                and re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", r["answer"].strip())}


def read_cache():
    records = {}
    if OUTPUT.exists():
        with OUTPUT.open(encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                key = row["qid"], row["sample"]
                if row["config"] != CONFIG or key in records:
                    raise ValueError("Mismatched or duplicate request")
                records[key] = row
    return records


def collect(task, api_key):
    qid, sample, question = task
    if not hasattr(local, "session"):
        local.session = requests.Session()
    for attempt in range(3):
        try:
            reply = local.session.post(
                "https://api.deepseek.com/chat/completions", allow_redirects=False, timeout=35,
                headers={"Authorization": "Bearer " + api_key},
                json=dict(PARAMS, messages=[{"role": "user", "content": INSTRUCTION + question}]))
            if reply.status_code == 200:
                result = reply.json()
                c = result["choices"][0]
                tokens = (c.get("logprobs") or {}).get("content") or []
                return dict(qid=qid, sample=sample, config=CONFIG, model=result["model"],
                            fingerprint=result.get("system_fingerprint"), created=result["created"],
                            finish=c["finish_reason"], text=c["message"]["content"],
                            tokens=[t["token"] for t in tokens], logs=[t["logprob"] for t in tokens],
                            usage=result["usage"])
            if reply.status_code not in (429, 500, 502, 503, 504):
                raise RuntimeError(f"DeepSeek status {reply.status_code}")
        except requests.RequestException:
            pass
        time.sleep(2 ** attempt)
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="store_true", help="Submit paid calls for missing records")
    parser.add_argument("--settings", type=Path, help="File containing the DEEPSEEK_API_KEY field")
    args = parser.parse_args()
    items = questions()
    assert len(items) == 176
    done = read_cache()
    tasks = [(i, j, row["problem"]) for i, row in items.items() for j in range(COUNT)
             if (i, j) not in done]
    print(len(tasks), "pending of", COUNT * len(items), flush=True)
    if not args.run or not tasks:
        return
    if args.settings:
        # Accept a trailing comma in the settings file. Never use another provider's token.
        api_key, = re.findall(r'"DEEPSEEK_API_KEY"\s*:\s*"(sk-[a-zA-Z0-9_-]{14,})"',
                              args.settings.read_text(encoding="utf-8-sig"))
    else:
        api_key = os.environ["DEEPSEEK_API_KEY"]
    random.Random(230701379).shuffle(tasks)
    # Bound outstanding calls and persist completed samples independently of later batches.
    with ThreadPoolExecutor(max_workers=8) as pool, OUTPUT.open("a", encoding="utf-8") as f:
        for start in range(0, len(tasks), 96):
            for row in pool.map(lambda task: collect(task, api_key), tasks[start:start + 96]):
                if row is not None:
                    f.write(json.dumps(row, ensure_ascii=True) + "\n")
                    f.flush()
            print(min(start + 96, len(tasks)), "/", len(tasks), flush=True)
    print("Saved", len(read_cache()), flush=True)


if __name__ == "__main__":
    main()
