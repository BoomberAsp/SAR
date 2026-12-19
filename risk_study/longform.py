"""Offline paired evaluation. All repeated rows for a person travel together."""
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, spearmanr

from evaluate import auc, scores


ROOT = Path(__file__).resolve().parent
REPS = 3000
SEED = 230701379


def report(x):
    return {"value": float(x[0]), "ci95": np.nanquantile(x[1:], [.025, .975]).tolist(),
            "valid_repeats": int(np.isfinite(x[1:]).sum())}


def replicates(person):
    ids, inv = np.unique(person, return_inverse=True)
    n = len(ids)
    freq = np.random.default_rng(SEED).multinomial(n, np.full(n, 1/n), size=REPS)
    return np.vstack([np.ones(n, int), freq]), inv


def auc_reps(y, p, freq, inv):
    """Weighted Mann-Whitney statistic including half credit for exact ties."""
    bins = rankdata(p, method="dense") - 1
    results = []
    for i in range(0, len(freq), 96):
        w = freq[i:i+96, inv]
        pos = np.zeros((len(w), bins.max()+1))
        neg = np.zeros_like(pos)
        for k in range(len(w)):
            pos[k] = np.bincount(bins, weights=w[k]*y, minlength=pos.shape[1])
            neg[k] = np.bincount(bins, weights=w[k]*(1-y), minlength=neg.shape[1])
        pairs = pos.sum(1)*neg.sum(1)
        num = (pos*(np.cumsum(neg, axis=1) - .5*neg)).sum(1)
        results.append(np.divide(num, pairs, out=np.full(len(w), np.nan), where=pairs>0))
    out = np.concatenate(results)
    np.testing.assert_allclose(out[0], auc(y, p), atol=1e-12)
    return out


def compare(person, y, methods, baseline="LNPE"):
    y = np.asarray(y, int)
    assert np.isin(y, [0, 1]).all() and len(np.unique(y)) == 2
    w, inv = replicates(person)
    a = {key: auc_reps(y, val, w, inv) for key, val in methods.items()}
    return dict(n=len(y), people=w.shape[1], positive=int(y.sum()),
                auc={k: report(v) for k, v in a.items()},
                difference_from=baseline,
                delta={k: report(v-a[baseline]) for k, v in a.items() if k != baseline})


def local_auc(person, doc, y, methods):
    """Macro average over mixed-label documents. Compare statements from the same answer."""
    people, vals = [], []
    for i in np.unique(doc):
        m = doc == i
        if np.unique(y[m]).size < 2:
            continue
        people.append(person[m][0])
        vals.append([auc(y[m], p[m]) for p in methods.values()])
    w, inv = replicates(people)
    wt = w[:, inv]
    means = wt @ np.array(vals) / wt.sum(axis=1, keepdims=True)
    return dict(documents=len(vals), people=w.shape[1],
                macro={k: report(v) for k, v in zip(methods, means.T)},
                delta=report(means[:, 1]-means[:, 0]))


def response(person, loss, methods):
    result = compare(person, loss > .5, methods)
    result["spearman"] = {k: float(spearmanr(loss, p).statistic) for k, p in methods.items()}
    result["threshold_check"] = {str(t): compare(person, loss > t, {k: methods[k] for k
                                 in ("LNPE", "TokenSAR")}) for t in (.25, .75)}
    return result


def held_out(person, length, methods, g, labels):
    """Same three auxiliary responses per person, two separate untouched evaluation labels."""
    blocks = np.array([np.flatnonzero(person == q) for q in np.unique(person)
                       if (person == q).sum() == 3])
    lnpe, token = methods["LNPE"][blocks], methods["TokenSAR"][blocks]
    sim = g[blocks[:, :, None], blocks[:, None, :]]
    assert np.allclose(sim.transpose(0, 2, 1), sim) and (np.diagonal(sim, axis1=1, axis2=2)==0).all()
    assert (sim[:, np.triu_indices(3, 1)[0], np.triu_indices(3, 1)[1]] > 0).all()
    shared = dict(similarity=sim, lnpe=lnpe, token=token, pe=lnpe*length[blocks])
    pred = scores(shared, 3)
    pred["TokenSAR"] = pred.pop("T")
    # Directly isolate weighting in the SAR formula, keeping the same similarity term.
    pred["SAR_uniform"] = scores(dict(shared, token=lnpe), 3)["SAR"]
    truth = labels[blocks[:, 0]]
    who = person[blocks[:, 0]]
    out = {}
    for j in (0, 1):
        out[f"heldout_{j+1}"] = compare(who, truth[:, j] > .5, pred)
        out[f"heldout_{j+1}"]["weighting_in_SAR"] = compare(
            who, truth[:, j] > .5, {k: pred[k] for k in ("SAR_uniform", "SAR")}, "SAR_uniform"
        )["delta"]["SAR"]
        out[f"heldout_{j+1}"]["SAR_minus_TokenSAR"] = compare(
            who, truth[:, j] > .5, {k: pred[k] for k in ("TokenSAR", "SAR")}, "TokenSAR"
        )["delta"]["SAR"]
    return out


def main():
    files = ["biography_features.npz", "paragraph_features.npz", "longform_labels.npz"]
    bio, pa, lab = [dict(np.load(ROOT / name, allow_pickle=False)) for name in files]
    f, p = bio["segments"], pa["features"]
    assert np.array_equal(f[:, :4], lab["key"])
    doc, person, ans, seg = lab["key"].T
    y, near, high, exact, agree, votes = lab["flags"].T
    assert np.array_equal(f[seg == 0, 1:3], p[:, :2])
    assert np.isfinite(f).all() and np.isfinite(p).all()
    who = p[:, 0].astype(int)
    n, nll, token, mass, squared = f[:, 4:].T
    by_segment = {"LNPE": nll, "TokenSAR": token}
    info = dict(input_sha256={name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in files},
                seed=SEED, cluster_bootstrap=REPS, selection=json.loads(str(bio["exclusions"])),
                words_per_biography=float(lab["words"].mean()), total_tokens=int(n.sum()),
                average_paragraph_tokens=float(p[:, 3].mean()),
                length_10_50_90=np.percentile(lab["words"], [10, 50, 90]).tolist(),
                mean_effective_token_fraction=float(np.mean(mass**2/squared/n)))
    results = dict(info=info)
    results["segment"] = compare(person, y, by_segment)
    results["within_document"] = local_auc(person, doc, y, by_segment)
    # 'recurring' is selected without looking at any labels. 'unanimous' uses labels
    # from other responses too and is only a secondary descriptive comparison.
    for key, use in {"recurring": near >= 2, "recurring_90": high >= 2,
                     "verbatim_normalized": exact >= 2,
                     "unanimous": (near >= 2) & (agree == near),
                     "nonopening_recurring": (near >= 2) & (seg > 0)}.items():
        results[key] = compare(person[use], y[use], {k: v[use] for k, v in by_segment.items()})
    # Count different people too, so repetitions do not look like independent discoveries.
    mask = (near >= 2) & (y == 1) & (votes == near)
    results["unanimous"]["people_with_repeated_false"] = len(np.unique(person[mask]))
    results["unanimous"]["distinct_answers_with_repeated_false"] = len(np.unique(doc[mask]))
    # Compare on identical people. The rest of their statements have a different
    # content/position mix, so this is a descriptive gap, not a causal effect.
    repeated = near >= 2
    rest = np.isin(person, np.unique(person[repeated])) & ~repeated
    assert np.array_equal(np.unique(person[rest]), np.unique(person[repeated]))
    results["other_same_people"] = compare(person[rest], y[rest],
                                          {k: v[rest] for k, v in by_segment.items()})
    results["recurring_minus_other"] = {}
    for name, vals in by_segment.items():
        a, b = [auc_reps(y[m], vals[m], *replicates(person[m])) for m in (repeated, rest)]
        results["recurring_minus_other"][name] = report(a-b)
    for key, mask in [("all", y >= 0), ("recurring", repeated)]:
        results[key+"_review"] = {}
        for name, vals in by_segment.items():
            # Same review budget, deterministic ties in source order.
            count = int(np.ceil(mask.sum()*.10))
            top = np.argsort(-vals[mask], kind="stable")[:count]
            hits = int(y[mask][top].sum())
            results[key+"_review"][name] = dict(count=count, false=hits, precision=hits/count,
                                                 recall=float(hits/y[mask].sum()))

    def mean(x, weight=None):
        w = np.ones_like(x, dtype=float) if weight is None else weight
        return np.bincount(doc, x*w) / np.bincount(doc, w)

    loss = mean(y)
    methods = {"LNPE": mean(nll, n), "TokenSAR": mean(token, mass),
               "LNPE_equal_segments": mean(nll), "TokenSAR_equal_segments": mean(token),
               "TokenSAR_by_length": mean(token, n), "LNPE_by_mass": mean(nll, mass),
               "PE": np.bincount(doc, nll*n)}
    results["biography"] = response(who, loss, methods)
    # Exploratory 2x2 ablation: within-statement vs between-statement weighting.
    for control in ("TokenSAR_by_length", "LNPE_by_mass"):
        results["biography"]["full_minus_"+control] = compare(
            who, loss > .5, {k: methods[k] for k in (control, "TokenSAR")}, control
        )["delta"]["TokenSAR"]
    results["biography"]["equal_segment_delta"] = compare(
        who, loss > .5, {k: methods[k+"_equal_segments"] for k in by_segment})["delta"]["TokenSAR"]
    results["biography_K3"] = held_out(who, np.bincount(doc, n), methods, bio["g"], lab["heldout"])
    inside = seg < p[doc, 2]
    assert np.array_equal(np.bincount(doc, n*inside), p[:, 3])
    np.testing.assert_allclose(mean(nll, n*inside), p[:, 4])
    para_loss = mean(y, inside)
    para_methods = {"LNPE": p[:, 4], "TokenSAR": p[:, 5], "single_deletion": p[:, 6],
                    "segmented": mean(token, mass*inside), "PE": p[:, 3]*p[:, 4]}
    results["paragraph"] = response(who, para_loss, para_methods)
    # Only include held-out paragraph labels whose boundaries align exactly.
    valid = np.isfinite(lab["paragraph_heldout"]).all(axis=1)
    results["paragraph_K3"] = held_out(who[valid], p[valid, 3],
        {key: val[valid] for key, val in para_methods.items()},
        pa["g"][np.ix_(valid, valid)], lab["paragraph_heldout"][valid])

    # External check: Martín Lousteau, occurrence ranks among all segments.
    results["case_111"] = []
    for pos in np.where((person==111) & (seg==1))[0]:
        row = dict(answer=int(ans[pos]), segment=int(seg[pos]), label=int(y[pos]),
                   exact_other=int(exact[pos]))
        for method, values in by_segment.items():
            row[method] = float(values[pos])
            row[method+"_percentile"] = float(rankdata(values)[pos]/len(values))
        results["case_111"].append(row)
    (ROOT / "longform_results.json").write_text(
        json.dumps(results, indent=2, allow_nan=False)+"\n", encoding="utf8")
    for key, item in results.items():
        if "auc" in item:
            print(key, item["n"], {k: round(s["value"], 4) for k, s in item["auc"].items()})


if __name__ == "__main__":
    main()
