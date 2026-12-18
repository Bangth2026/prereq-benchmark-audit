#!/usr/bin/env python3
"""v57 (JASIST revision): coverage of the two-way concept bootstrap on the real both-unseen pair structures.

Semi-synthetic simulation. The concept-pair structure and the labels are those of the pooled both-unseen test
rows of the released CPL-CD folds (387, 201 and 381 pairs). Scores are simulated with concept random effects:

    s(a, b) = y * (delta + r_a + r_b) + u_a + v_b + e,   u, v ~ N(0, tau2), r ~ N(0, rho2), e ~ N(0, 1)

For a positive and a negative pair with independent concepts, s+ - s- ~ N(delta, 2*rho2 + 4*tau2 + 2), so the
population AUC is Phi(delta / sqrt(2*rho2 + 4*tau2 + 2)); delta is set so that it equals TARGET (0.78). A second
scorer shares the concept effects u, v, r and has its own noise and delta2 (population AUC TARGET - 0.05), so
the population difference is known as well.

Interval methods compared (all 95%):
  twoway   percentile interval of the two-way concept bootstrap used in the paper (w(a) * w(b) weights)
  pair     percentile interval of an ordinary bootstrap over pairs (ignores shared concepts)
  fold_t   mean of the five per-fold AUCs +/- t(4) * SD / sqrt(5) (concept-group folds as released)
Writes results/v57/bootstrap_coverage.json and .csv.
"""
import os, json, glob, numpy as np, pandas as pd
from scipy.stats import norm, t as tdist

R = os.environ.get("AUDIT_WORK", "."); OUT = f"{R}/results/v57"; os.makedirs(OUT, exist_ok=True)
DS = ("University_Course", "LectureBank", "MOOC")
TARGET, GAP, NSIM, B = 0.78, 0.05, int(os.environ.get("NSIM", 500)), int(os.environ.get("NBOOT", 1000))
SETTINGS = [(0.0, 0.0), (0.25, 0.0), (1.0, 0.0), (0.25, 0.25), (1.0, 0.25)]   # (tau2, rho2)


def structure(ds):
    rows = []
    for f in sorted(glob.glob(f"{R}/data/cpl-cd-splits/{ds}/fold*/test.csv")):
        d = pd.read_csv(f); d = d[d.setting == "both_unseen"].assign(fold=int(f.split("fold")[-1][0])); rows.append(d)
    d = pd.concat(rows, ignore_index=True)
    C = np.array(sorted(set(d.start_concept) | set(d.end_concept))); ci = {c: i for i, c in enumerate(C)}
    return d.start_concept.map(ci).to_numpy(), d.end_concept.map(ci).to_numpy(), d.result.to_numpy(), d.fold.to_numpy(), len(C)


def wauc(s, y, W):
    """AUC of fixed scores s under row weights W (B x n); continuous scores, so no ties."""
    o = np.argsort(s, kind="stable"); y = y[o]; W = W[:, o]
    wn = W * (1 - y); wp = W * y
    below = np.cumsum(wn, axis=1) - wn
    return (wp * below).sum(1) / (wp.sum(1) * wn.sum(1))


def auc(s, y):
    return wauc(s, y, np.ones((1, len(y))))[0]


def run(ds, tau2, rho2, rng):
    ia, ib, y, fold, K = structure(ds); n = len(y)
    S = np.sqrt(2 * rho2 + 4 * tau2 + 2)
    d1, d2 = norm.ppf(TARGET) * S, norm.ppf(TARGET - GAP) * S
    truth1, truthd = TARGET, GAP
    cov = {m: {"auc": 0, "diff": 0, "width_auc": [], "width_diff": []} for m in ("twoway", "pair", "fold_t")}
    for _ in range(NSIM):
        u, v, r = rng.normal(0, np.sqrt(tau2), K), rng.normal(0, np.sqrt(tau2), K), rng.normal(0, np.sqrt(rho2), K)
        base = u[ia] + v[ib]; lab = y * (r[ia] + r[ib])
        s1 = y * d1 + lab + base + rng.normal(0, 1, n)
        s2 = y * d2 + lab + base + rng.normal(0, 1, n)
        # two-way concept bootstrap
        w = rng.multinomial(K, np.full(K, 1 / K), size=B); W = (w[:, ia] * w[:, ib]).astype(float)
        ok = ((W * y).sum(1) > 0) & ((W * (1 - y)).sum(1) > 0); W = W[ok]
        a1, a2 = wauc(s1, y, W), wauc(s2, y, W)
        # pair bootstrap
        Wp = rng.multinomial(n, np.full(n, 1 / n), size=B).astype(float)
        p1, p2 = wauc(s1, y, Wp), wauc(s2, y, Wp)
        for m, (x1, xd) in (("twoway", (a1, a1 - a2)), ("pair", (p1, p1 - p2))):
            lo, hi = np.quantile(x1, [.025, .975]); cov[m]["auc"] += lo <= truth1 <= hi; cov[m]["width_auc"].append(hi - lo)
            lo, hi = np.quantile(xd, [.025, .975]); cov[m]["diff"] += lo <= truthd <= hi; cov[m]["width_diff"].append(hi - lo)
        # fold-level t interval on the mean of per-fold AUCs
        f1, fd = [], []
        for k in range(5):
            m = fold == k
            if len(set(y[m])) == 2:
                f1.append(auc(s1[m], y[m])); fd.append(auc(s1[m], y[m]) - auc(s2[m], y[m]))
        for key, v_ in (("auc", np.array(f1)), ("diff", np.array(fd))):
            h = tdist.ppf(.975, len(v_) - 1) * v_.std(ddof=1) / np.sqrt(len(v_))
            tv = truth1 if key == "auc" else truthd
            cov["fold_t"][key] += (v_.mean() - h) <= tv <= (v_.mean() + h); cov["fold_t"]["width_" + key].append(2 * h)
    res = []
    for m, c in cov.items():
        res.append(dict(benchmark=ds, n_pairs=n, n_concepts=K, tau2=tau2, rho2=rho2, method=m,
                        coverage_auc=c["auc"] / NSIM, coverage_diff=c["diff"] / NSIM,
                        mean_width_auc=float(np.mean(c["width_auc"])), mean_width_diff=float(np.mean(c["width_diff"]))))
    return res


if __name__ == "__main__":
    rng = np.random.default_rng(57); out = []
    for ds in DS:
        for tau2, rho2 in SETTINGS:
            out += run(ds, tau2, rho2, rng)
            print(pd.DataFrame(out[-3:]).round(3).to_string(index=False), flush=True)
    D = pd.DataFrame(out); D.to_csv(f"{OUT}/bootstrap_coverage.csv", index=False)
    json.dump(dict(target_auc=TARGET, gap=GAP, nsim=NSIM, boot=B, settings=SETTINGS, rows=out), open(f"{OUT}/bootstrap_coverage.json", "w"), indent=1)
    print(D.groupby("method")[["coverage_auc", "coverage_diff"]].agg(["min", "mean", "max"]).round(3))
