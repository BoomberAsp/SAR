"""Replay paired risk experiments. Only numpy, scipy and the feature files are needed."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.special import expit, logsumexp
from scipy.stats import rankdata


ROOT = Path(__file__).resolve().parent
SEED = 230701379
FOLDS = 5
TAU = .001


def scores(data, k, start=0):
    idx = slice(start, start + k)
    g = data["similarity"][:, idx, idx]
    t, pe = data["token"][:, idx], data["pe"][:, idx]
    # g has an empty diagonal. The diagonal coefficient in SAR is one.
    with np.errstate(divide="ignore"):
        log_coeff = np.log(np.eye(k) + g / TAU)

    def sar(surprisal):
        return -logsumexp(log_coeff - surprisal[:, None, :], axis=2).mean(axis=1)

    return {"PE": pe.mean(axis=1), "LNPE": data["lnpe"][:, idx].mean(axis=1),
            "T": t.mean(axis=1), "SentSAR": sar(pe), "SAR": sar(t),
            "D": 1 - g.sum(axis=(1, 2)) / (k * (k - 1))}


def auc(y, score):
    n_pos = y.sum()
    if n_pos == 0 or n_pos == len(y):
        raise ValueError("AUROC requires both labels")
    return float((rankdata(score) @ y - n_pos * (n_pos + 1) / 2) / (n_pos * (len(y) - n_pos)))


def within_pairs(y, fold):
    """Use only pairs whose two predictions are made by the same fitted model."""
    return np.where((y[:, None] > y[None, :]) & (fold[:, None] == fold[None, :]))


def within_auc(pairs, score, counts):
    pos, neg = pairs
    return np.average((score[pos] > score[neg]) + .5 * (score[pos] == score[neg]),
                      weights=counts[pos] * counts[neg])


def fit(x, y, w):
    """Newton steps for summed logistic loss + 0.5 * squared slope norm."""
    penalty = np.eye(x.shape[1])
    penalty[0, 0] = 0
    b = np.zeros(x.shape[1])
    for _ in range(40):
        z = x @ b
        p = expit(z)
        grad = x.T @ (w * (p - y)) + penalty @ b
        hess = (x.T * (w * p * (1 - p))) @ x + penalty
        step = np.linalg.solve(hess, grad)
        if np.max(abs(step)) < 1e-9:
            return b
        b -= step
    raise ArithmeticError("Logistic regression did not converge")


def predict(features, second, labels, fold, weight):
    """Both held-out replicas share a map trained on other questions' first blocks."""
    a = np.empty(len(labels))
    b = None if second is None else np.empty_like(a)
    for f in range(FOLDS):
        test = fold == f
        train = ~test
        w = weight[train]
        mu = np.average(features[train], axis=0, weights=w)
        sd = np.sqrt(np.average((features[train] - mu) ** 2, axis=0, weights=w))
        sd[sd < 1e-12] = 1
        x = np.column_stack((np.ones(len(labels)), (features - mu) / sd))
        beta = fit(x[train], labels[train], w)
        a[test] = expit(x[test] @ beta)
        if b is not None:
            b[test] = expit(beta[0] + ((second[test] - mu) / sd) @ beta[1:])
    return a, b


def diagnostics(y, p, other):
    bins = np.minimum((p * 5).astype(int), 4)
    groups = []
    ece = 0.
    for j in range(5):
        use = bins == j
        if use.any():
            obs, pred = y[use].mean(), p[use].mean()
            groups.append(dict(bin=j, n=int(use.sum()), observed=obs, predicted=pred))
            ece += use.mean() * abs(pred - obs)
    out = dict(auc=auc(y[:, 0], p), auc_label2=auc(y[:, 1], p), predicted=p.mean(),
               signed_bias=p.mean() - y.mean(), brier=((p[:, None] - y)**2).mean(),
               risk_mse=((p - y[:, 0]) * (p - y[:, 1])).mean(), ece5=ece, bins=groups)
    if other is not None:
        # For two disjoint score blocks, E[p_A p_B | x, train] = E[p_A | x, train]^2.
        b2 = ((p - y[:, 0]) * (other - y[:, 1]) + (p - y[:, 1]) * (other - y[:, 0])) / 2
        var = (p - other)**2 / 2
        out["two_blocks"] = dict(squared_bias=b2.mean(), variance=var.mean(),
                                 mean_risk_mse=(b2 + var).mean())
    return out


def intervals(s, y, fold, repeats, second):
    """Paired question bootstrap. Duplicate questions stay in the same fold."""
    rng = np.random.default_rng(SEED + 1)
    n = len(y)
    pairs = within_pairs(y[:, 0], fold)
    sample = []
    for _ in range(repeats):
        idx = rng.integers(n, size=n)
        w = np.bincount(idx, minlength=n)
        cal, _ = predict(s["SAR"][:, None], None, y.mean(axis=1), fold, w)
        new, other = predict(np.c_[s["D"], s["T"]], second, y.mean(axis=1), fold, w)
        err = y[idx, 0]
        a, b, c = [auc(err, r[idx]) for r in (s["SAR"], cal, new)]
        stats = dict(SAR=a, cal_SAR=b, DT=c, DT_minus_SAR=c-a, DT_minus_cal_SAR=c-b,
                     within_DT_minus_SAR=within_auc(pairs, new, w) - within_auc(pairs, s["SAR"], w),
                     DT_bias=new[idx].mean() - y[idx].mean(),
                     DT_risk_mse=((new[idx] - err) * (new[idx] - y[idx, 1])).mean(),
                     brier_diff=(((new[idx, None] - y[idx])**2
                                  - (cal[idx, None] - y[idx])**2)).mean())
        if other is not None:
            stats["DT_squared_bias"] = ((new[idx] - err) * (other[idx] - y[idx, 1])
                                        + (new[idx] - y[idx, 1]) * (other[idx] - err)).mean() / 2
        sample.append(stats)
    return {name: np.quantile([r[name] for r in sample], [.025, .975]).tolist() for name in sample[0]}


def run(dataset, repeats):
    path = ROOT / f"{dataset}_features.npz"
    with np.load(path, allow_pickle=False) as archive:
        data = dict(archive)
    y = data["errors"]
    n, count = data["token"].shape
    g = data["similarity"]
    assert len(set(data["ids"])) == n and y.shape == (n, 2) and np.isin(y, [0, 1]).all()
    assert g.shape == (n, count, count) and np.array_equal(g, g.transpose(0, 2, 1))
    assert not np.diagonal(g, axis1=1, axis2=2).any() and (g >= 0).all() and (g <= 1).all()
    fold = np.random.default_rng(SEED).permutation(n) % FOLDS
    pairs = within_pairs(y[:, 0], fold)
    weights = np.ones(n)
    report = dict(dataset=dataset, input_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  questions=n, error_counts=y.sum(axis=0).tolist(), error_rate=y.mean(),
                  score_samples=count, seed=SEED, folds=FOLDS, tau=TAU,
                  bootstrap_replicates=repeats, within_fold_pairs=len(pairs[0]), by_k={})
    for k in (2, 4, 8, 16):
        if k > count:
            break
        s = scores(data, k)
        t = scores(data, k, k) if 2 * k <= count else None
        raw = {key: dict(auc=auc(y[:, 0], a), auc_label2=auc(y[:, 1], a), mean=a.mean(),
                         within_auc=within_auc(pairs, a, weights))
               for key, a in s.items()}
        prob = {}
        for name, keys in [("constant", []), ("cal_SAR", ["SAR"]), ("cal_T", ["T"]),
                           ("cal_D", ["D"]), ("DT", ["D", "T"])]:
            def design(block):
                if not keys:
                    return np.empty((n, 0))
                return np.column_stack([block[key] for key in keys])
            p, q = predict(design(s), None if t is None else design(t), y.mean(1), fold, weights)
            prob[name] = diagnostics(y, p, q)
            prob[name]["within_auc"] = within_auc(pairs, p, weights)
        summary = dict(raw=raw, calibrated=prob)
        if repeats:
            second = None if t is None else np.c_[t["D"], t["T"]]
            summary["bootstrap95"] = intervals(s, y, fold, repeats, second)
        report["by_k"][k] = summary
        print(dataset, k, "AUROC (SAR, cal_SAR, DT)", raw["SAR"]["auc"],
              prob["cal_SAR"]["auc"], prob["DT"]["auc"], flush=True)
    (ROOT / f"{dataset}_results.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=["fsbio", "deepseek", "both"], nargs="?", default="both")
    parser.add_argument("--bootstrap", type=int, default=1000)
    args = parser.parse_args()
    for name in (["fsbio", "deepseek"] if args.dataset == "both" else [args.dataset]):
        run(name, args.bootstrap)
