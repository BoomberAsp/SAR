"""Follow-up controls for year/length effects and verification order. Runs offline."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import numpy as np
from scipy.special import expit, logit

from risk_information import ROOT, SEED, FOLDS, crossfit, moments, forecasts, REPS


FILES = {
    "gpt": ("fsbio.jsonl", "be99aafa545bb4e2c731cbdc0f22b333ddd7565f4a768f3cc09e59fa17489a28"),
    "llama": ("fsbio_llama.jsonl", "ac512eb167751e3fe46ec31b001c3aa6499c388caf439b21d8dc4b2886fc2b2c"),
    "phi": ("fsbio_phi.jsonl", "204d9cfeb356d91b201c67febeb8aeb9ebf79f9bd4ae15b030863ea184739a6c")
}


def texts(rows):
    s = [r["response"] for r in rows]
    years = [set(re.findall(r"\b[12][0-9]{3}\b", t)) for t in s]
    diff = [len(a^b)/max(1,len(a|b)) for i,a in enumerate(years) for b in years[:i]]
    return [np.mean([len(r["logprobs"]) for r in rows]), np.mean([len(t.split()) for t in s]),
            np.mean(list(map(len, years))), np.mean(diff)], set.union(*years)


def prepare():
    pools, saved = {}, {}
    for name, (fname, expected) in FILES.items():
        p = ROOT/"cache"/fname
        with p.open("rb") as f:
            assert hashlib.file_digest(f,"sha256").hexdigest()==expected
        with p.open(encoding="utf8") as f:
            pool = {r["index"]:r for r in map(json.loads, f)}
        pools[name] = pool
        assert set(pool)==set(range(182))
        x, y, frac = [], [], []
        for q in range(182):
            assert pool[q]["entity"]==pools["gpt"][q]["entity"]
            a = pool[q]["responses"]
            assert len(a)==10
            x.append(texts(a[2:5])[0])
            f = [np.mean([s["class"]=="False" for s in r["statements"]])
                 for r in a[:2]+a[5:]]
            y.append(np.array(f)>.5)
            frac.append(f)
        saved[name+"_x"] = np.array(x)
        saved[name+"_y"] = np.array(y).astype(int)
        saved[name+"_frac"] = np.array(frac)
    key = np.load(ROOT/"longform_labels.npz")["key"]
    d = dict(np.load(ROOT/"information_biographies.npz"))
    extra = []
    for q in d["ids"]:
        samples = key[(key[:,1]==q) & (key[:,3]==0), 2]
        assert len(samples)==3 and np.all(samples>=2)
        v, base = texts([pools["gpt"][q]["responses"][j] for j in samples])
        checks = []
        for provider in ("llama","phi"):
            _, other = texts(pools[provider][q]["responses"][2:5])
            checks.append(len(base & other) / max(1,len(base)))
        extra.append(v+[np.mean(checks)])
    saved["selected"] = np.array(extra)
    np.testing.assert_allclose(saved["selected"][:,[0,2,3]],
                               np.column_stack([d["length"],d["years"],d["year_diff"]]))
    np.savez_compressed(ROOT/"information_controls.npz", **saved)


def evaluate():
    ar = dict(np.load(ROOT/"information_controls.npz"))
    d = dict(np.load(ROOT/"information_biographies.npz"))
    s, t = d["SAR3"], d["T3"]
    v = ar["selected"]
    lean = v[:, [0,2,3]]
    models = {"SAR": s[:,None], "T": t[:,None], "length": v[:,[0]], "words": v[:,[1]],
              "years": v[:,[2]], "diff": v[:,[3]], "lean":lean,
              "S_len":np.c_[s,v[:,0]], "S_words":np.c_[s,v[:,1]], "S_dates":np.c_[s,v[:,2]],
              "S_diff":np.c_[s,v[:,3]], "S_len_count":np.c_[s,v[:,0],v[:,2]],
              "S_all": np.c_[s,lean], "T_all":np.c_[t,lean],
              "S_cross": np.c_[s,v[:,4]], "S_all_cross":np.c_[s,lean,v[:,4]]}
    pairs = [("SAR","S_all"), ("T","T_all"), ("lean","S_all"), ("S_len","S_all"),
             ("S_len_count","S_all"), ("SAR","S_words"), ("SAR","S_cross"), ("S_all","S_all_cross")]
    result = {"selection":crossfit(d["y"],models,pairs)[0], "seed": SEED, "reps": REPS}
    # Use two raw year features and no year labels; rerun 30 fixed-size fold assignments.
    z, v_noise = moments(d["y"])
    errors = []
    for seed in range(SEED, SEED+30):
        fold = np.random.default_rng(seed).permutation(len(z))%FOLDS
        errors.append([np.mean((forecasts(models[k], z, fold, np.ones(len(z)), k)-z)**2-v_noise)
                       for k in ("SAR","S_all")])
    result["selection"]["split_range_reduction"] = np.percentile(
        np.array(errors)[:,0]-np.array(errors)[:,1],[0,50,100]).tolist()
    numeric = dict(np.load(ROOT/"information_numbers.npz"))
    l = (logit(numeric["check0"])+logit(numeric["check1"]))/2
    result["check_control"] = crossfit(numeric["y"],
        {"SAR8":numeric["SAR8"][:,None],"SAR8_odds":np.c_[numeric["SAR8"],expit(l)]},
        [("SAR8","SAR8_odds")])[0]
    result["check_control"]["flips"] = int(((numeric["check0"]>.5)!=(numeric["check1"]>.5)).sum())
    for name in FILES:
        x = ar[name+"_x"]
        y = ar[name+"_y"]
        models = {"constant":np.empty((len(x),0)), "tok":x[:,[0]], "words":x[:,[1]],
                  "years":x[:,[2]], "diff":x[:,[3]], "all":x[:,[0,2,3]]}
        pairs = [("constant","tok"),("tok","all"),("constant","all")]
        result[name] = crossfit(y, models, pairs)[0]
        result[name]["mean_error"] = y.mean()
        result[name]["length_correlation"] = np.corrcoef(y.mean(1),x[:,0])[0,1]
        # Same predictor formula refit separately within each model on matched entity folds.
        result[name]["mean_error_by_length"] = [y[idx].mean() for idx in np.array_split(np.argsort(x[:,0]),4)]
        result[name]["threshold_sensitivity"] = {}
        for cut in (.25,.75):
            z, noise = moments((ar[name+"_frac"]>cut).astype(int))
            fold=np.random.default_rng(SEED).permutation(len(z))%FOLDS
            result[name]["threshold_sensitivity"][cut] = {
                k: np.mean((forecasts(xi,z,fold,np.ones(len(z)),k)-z)**2-noise)
                for k,xi in models.items()}
        print(name, result[name]["mean_error"], result[name]["length_correlation"],flush=True)
    (ROOT/"information_controls.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",
                                                 encoding="utf8")


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--prepare", action="store_true")
    if cli.parse_args().prepare:
        prepare()
    evaluate()
