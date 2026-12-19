"""Risk information experiments. All response labels are from held-out generations."""
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import isotonic_regression
from scipy.stats import rankdata

from evaluate import SEED, FOLDS, predict

ROOT = Path(__file__).resolve().parent
REPS = 2000
# Eight monotone bounds and eight refinements, each in both split directions.
FAMILY = 16


def moments(y):
    """Mean of m independent labels and an unbiased estimate of its variance per item."""
    assert y.ndim == 2 and y.shape[1] >= 2 and np.isin(y, [0, 1]).all()
    return y.mean(1), y.var(1, ddof=1)/y.shape[1]


def fixed_floor(mean, noise, bin_id):
    """Noise-corrected empirical within-cell variance, uniform over these items."""
    _, inv, counts = np.unique(bin_id, return_inverse=True, return_counts=True)
    centers = np.bincount(inv, mean)/counts
    return float(np.mean((mean-centers[inv])**2 - (1-1/counts[inv])*noise))


def neighbor_floor(mean, noise, u, size):
    """Average sample variance within consecutive, equally sized score neighborhoods."""
    assert len(u) % size == 0 and size >= 2
    order = np.argsort(u, kind="stable")
    return float(np.var(mean[order].reshape(-1, size), axis=1, ddof=1).mean() - noise.mean())


def groups(u, b):
    return np.floor(b*(rankdata(u, method="average")-.5)/len(u)).astype(int)


def iso_knots(u, z, weights):
    """Fit an increasing curve. Equal scores necessarily receive equal values."""
    use = weights > 0
    x, inv = np.unique(u[use], return_inverse=True)
    w = np.bincount(inv, weights[use])
    y = np.bincount(inv, (weights*z)[use])/w
    return x, isotonic_regression(y, weights=w).x


def monotone_bound(y, u, alpha=.05/FAMILY):
    """Conditional, finite-design lower confidence bound for the optimal increasing map.

    For v = z - projection_C(z), v is polar to the monotone cone C. The
    validation labels are independent of v. Hoeffding bounds v' (z_test-r).
    Bonferroni covers both directions and all predeclared primary scores.
    """
    n, m = y.shape
    assert m % 2 == 0
    parts = np.split(y, 2, axis=1)
    margin = np.sqrt(np.log(2/alpha)/(2*n*(m//2)))
    distances = []
    for a, b in (parts, parts[::-1]):
        z = a.mean(1)
        x, p = iso_knots(u, z, np.ones(n))
        v = z - np.interp(u, x, p)
        norm = np.linalg.norm(v)
        d = v @ b.mean(1)/(norm*np.sqrt(n)) if norm > 1e-12 else 0.
        distances.append(float(d))
    return dict(signed_distances=distances, margin=margin,
                lower_mse=max(0., max(distances)-margin)**2)


def gain_bound(y, coarse, fine, alpha=.05/FAMILY):
    """One-sided lower bound on the empirical oracle gain of a nested split."""
    def fitted(z, index):
        _, inv, counts = np.unique(index, return_inverse=True, return_counts=True)
        return (np.bincount(inv, z)/counts)[inv]

    n, m = y.shape
    assert m % 2 == 0
    assert all(len(set(coarse[fine == h])) == 1 for h in np.unique(fine))
    parts = np.split(y, 2, axis=1)
    margin = np.sqrt(np.log(2/alpha)/(n*m))
    distances = []
    for a,b in (parts,parts[::-1]):
        z = a.mean(1)
        v = fitted(z, fine) - fitted(z, coarse)
        norm = np.linalg.norm(v)
        d = v @ b.mean(1)/(norm*np.sqrt(n)) if norm > 1e-12 else 0.
        distances.append(float(d))
    return dict(signed_distances=distances, margin=margin,
                lower_gain=max(0., max(distances)-margin)**2)


def resolution(y, data, primary, other, additional):
    z, noise = moments(y)
    finite = fixed_floor(z, noise, np.zeros(len(z)))
    total = z.var(ddof=1) - noise.mean()
    summary = dict(mean=z.mean(), label_noise=noise.mean(), empirical_variance=finite,
                   population_variance=total, by_score={})
    for name in primary+other:
        u = data[name]
        distinct = len(np.unique(u))
        row = dict(distinct=distinct)
        if distinct == len(z):
            row["neighborhood"] = {
                size: dict(mse=(mse := neighbor_floor(z, noise, u, size)),
                           fraction=1-mse/total) for size in [2, 4, 8]}
        else:
            row["exact_discrete_floor"] = fixed_floor(z, noise, u)
        if name in primary:
            row["monotone"] = monotone_bound(y, u)
        row["binned"] = {}
        for b in (5, 10, 20):
            g = groups(u, b)
            floor = fixed_floor(z, noise, g)
            row["binned"][b] = dict(mse=floor, fraction=1-floor/finite,
                                    sizes=np.bincount(g).tolist())
        summary["by_score"][name] = row
    # Nested partitions with score cutoffs or covariates independent of the test labels.
    base = groups(data[primary[2]], 5)
    summary["refine_SAR_quintiles"] = {}
    for name, split in additional.items():
        cardinality = int(np.max(split))+1
        joint = base*cardinality + split.astype(int)
        v = fixed_floor(z, noise, joint)
        summary["refine_SAR_quintiles"][name] = dict(
            mse=v, gain=fixed_floor(z, noise, base)-v,
            sizes=np.bincount(joint,minlength=5*cardinality).tolist(),
            certificate=gain_bound(y, base, joint))
    return summary


def forecasts(x, z, fold, w, method):
    if method == "constant":
        return np.array([np.average(z[fold!=j], weights=w[fold!=j]) for j in range(FOLDS)])[fold]
    if method.startswith("iso_"):
        p = np.empty_like(z)
        for j in range(FOLDS):
            mask = fold == j
            v, y = iso_knots(x[:, 0], z, w*(~mask))
            p[mask] = np.interp(x[mask, 0], v, y)
        return p
    return predict(x, None, z, fold, w)[0]


def crossfit(y, models, comparisons):
    z, noise = moments(y)
    n = len(z)
    fold = np.random.default_rng(SEED).permutation(n) % FOLDS
    w = np.ones(n)
    predictions = {k: forecasts(x, z, fold, w, k) for k,x in models.items()}
    total = z.var(ddof=1) - noise.mean()
    out = {}
    for name, p in predictions.items():
        mse = np.mean((z-p)**2 - noise)
        out[name] = dict(risk_mse=mse, fraction=1-mse/total,
                         brier=np.mean((p[:, None]-y)**2), predicted=p.mean())
    # Refit each learner for each paired resample. Copies always remain in their original fold.
    needed = sorted(set(k for pair in comparisons for k in pair))
    losses = {k: np.empty(REPS) for k in needed}
    rng = np.random.default_rng(SEED+31)
    for i, weight in enumerate(rng.multinomial(n, np.full(n, 1/n), size=REPS)):
        for k in needed:
            p = forecasts(models[k], z, fold, weight, k)
            losses[k][i] = weight @ ((z-p)**2 - noise)/n
    pairs = {}
    for base, new in comparisons:
        pairs[base+" -> "+new] = dict(
            reduction=out[base]["risk_mse"]-out[new]["risk_mse"],
            ci95=np.quantile(losses[base]-losses[new], [.025, .975]).tolist())
    return dict(models=out, paired=pairs), predictions, fold


def run(name):
    path = ROOT/f"information_{name}.npz"
    with np.load(path, allow_pickle=False) as f:
        d = dict(f)
    y = d["y"]
    numeric = name == "numbers"
    k = "8" if numeric else "3"
    primary = [m+k for m in ["LNPE", "T", "SAR", "D"]]
    other = ["PE"+k, "SentSAR"+k, "T2", "SAR2"]
    if numeric:
        other += ["T4", "SAR4", "T10", "SAR10", "H", "disagree", "check"]
        extra = dict(verify=d["check"]>=.5, divided=d["disagree"]>0,
                     asks_year=d["year"]==1)
    else:
        extra = dict(year_diff=d["year_diff"]>=np.median(d["year_diff"]),
                     years=d["years"]>=np.median(d["years"]),
                     length=d["length"]>=np.median(d["length"]),
                     semantic=d["D3"]>=np.median(d["D3"]))
        extra["three_bits"] = 4*extra["length"] + 2*extra["years"] + extra["year_diff"]
    analysis = resolution(y, d, primary, other, extra)
    models = {k: d[k][:, None] for k in primary + other}
    models["constant"] = np.empty((len(y), 0))
    models.update({"iso_"+a: models[a] for a in primary})
    a, t, s, g = primary
    models["TD"] = np.c_[d[t],d[g]]
    pairs = [(a,t), (t,s), (s,"TD"), (s,"iso_"+s)]
    if numeric:
        models.update({
            "SAR8+H": np.c_[d[s], d["H"]],
            "SAR8+prompt": np.c_[d[s], d["year"], d["words"]],
            "SAR8+check": np.c_[d[s], d["check"]],
            "T8+check": np.c_[d[t], d["check"]],
            "SAR8+H+check": np.c_[d[s], d["H"], d["check"]],
            "SAR8+check0": np.c_[d[s], d["check0"]],
            "SAR8+check1": np.c_[d[s], d["check1"]]})
        pairs += [(s,k) for k in ("SAR8+H","SAR8+prompt","SAR8+check","SAR10")]
        pairs += [("SAR10","SAR8+check"),("T8","T8+check"),
                  ("SAR8+H","SAR8+H+check"), ("check","SAR8+check")]
    else:
        models.update({
            "SAR3+years": np.c_[d[s], d["years"], d["year_diff"]],
            "SAR3+length": np.c_[d[s], d["length"]],
            "SAR3+D": np.c_[d[s], d[g]],
            "T3+years": np.c_[d[t], d["years"], d["year_diff"]]})
        pairs += [(s,j) for j in ("SAR3+years", "SAR3+length", "SAR3+D")] + [(t,"T3+years")]
    cv, pred, fold = crossfit(y, models, pairs)
    r = dict(n=len(y), replicates=y.shape[1], primary=primary, seed=SEED, folds=FOLDS,
             bound_family=FAMILY, family_alpha=.05,
             paired_bootstrap=REPS, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
             resolution=analysis, crossfit=cv)
    if numeric:
        stable = d["disagree"]==0
        z, noise = moments(y)
        r["verifier"] = dict(usage=d["usage"].tolist(), min_choice_mass=d["min_mass"].min(),
                             reverse_order_mean_abs_diff=np.abs(d["check0"]-d["check1"]).mean())
        r["unanimous_8"] = dict(n=int(stable.sum()), error_rate=z[stable].mean(),
            all_test_wrong=int(np.sum(z[stable]==1)), all_test_right=int(np.sum(z[stable]==0)),
            average_check_wrong=d["check"][stable & (z==1)].mean(),
            average_check_right=d["check"][stable & (z==0)].mean(),
            mse={k: np.mean(((z-pred[k])**2 - noise)[stable])
                 for k in ("SAR8","SAR10","SAR8+check","T8","T8+check")})
    np.savez_compressed(ROOT/f"oof_{name}.npz", ids=d["ids"], fold=fold, **pred)
    (ROOT/f"information_{name}.json").write_text(
        json.dumps(r, indent=2, allow_nan=False)+"\n",encoding="utf8")
    print(name, "risk variance", analysis["population_variance"], flush=True)


if __name__ == "__main__":
    for dataset in ("numbers", "biographies"):
        run(dataset)
