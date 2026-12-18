#!/usr/bin/env python3
"""v58: coverage when the two scorers have only partly shared concept effects (reviewer N3).

Same semi-synthetic design as scripts/v57/bootstrap_coverage.py, except that the second scorer's concept effects
are u2 = k*u + sqrt(1-k^2)*u', v2 = k*v + sqrt(1-k^2)*v', r2 = k*r + sqrt(1-k^2)*r', with fresh u', v', r' of
the same variance. Marginal variances are unchanged, so the population AUCs (0.78, 0.73) and the population
difference (0.05) are as in v57. k = 1 reproduces the v57 design; k = 0.5 and k = 0 are the new scenarios.
Settings with concept effects only (tau2, rho2) in {(0.25, 0), (1, 0), (1, 0.25)}.
Writes results/v58/bootstrap_coverage_corr.csv and .json.
"""
import os, sys, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "v57"))
from bootstrap_coverage import structure, wauc, auc, TARGET, GAP
from scipy.stats import norm, t as tdist

R = os.environ.get("AUDIT_WORK", "."); OUT = f"{R}/results/v58"; os.makedirs(OUT, exist_ok=True)
NSIM, B = int(os.environ.get("NSIM", 1000)), int(os.environ.get("NBOOT", 1000))
DS = ("University_Course", "LectureBank", "MOOC")
SETTINGS = [(0.25, 0.0), (1.0, 0.0), (1.0, 0.25)]
KAPPAS = (1.0, 0.5, 0.0)


def run(ds, tau2, rho2, kap, rng):
    ia, ib, y, fold, K = structure(ds); n = len(y)
    S = np.sqrt(2 * rho2 + 4 * tau2 + 2)
    d1, d2 = norm.ppf(TARGET) * S, norm.ppf(TARGET - GAP) * S
    c = np.sqrt(1 - kap ** 2)
    cov = {m: {"auc": 0, "diff": 0, "wa": [], "wd": []} for m in ("twoway", "pair", "fold_t")}
    st, sr = np.sqrt(tau2), np.sqrt(rho2)
    for _ in range(NSIM):
        u, v, r = rng.normal(0, st, K), rng.normal(0, st, K), rng.normal(0, sr, K)
        u2 = kap * u + c * rng.normal(0, st, K); v2 = kap * v + c * rng.normal(0, st, K); r2 = kap * r + c * rng.normal(0, sr, K)
        s1 = y * (d1 + r[ia] + r[ib]) + u[ia] + v[ib] + rng.normal(0, 1, n)
        s2 = y * (d2 + r2[ia] + r2[ib]) + u2[ia] + v2[ib] + rng.normal(0, 1, n)
        w = rng.multinomial(K, np.full(K, 1 / K), size=B); W = (w[:, ia] * w[:, ib]).astype(float)
        ok = ((W * y).sum(1) > 0) & ((W * (1 - y)).sum(1) > 0); W = W[ok]
        a1, a2 = wauc(s1, y, W), wauc(s2, y, W)
        Wp = rng.multinomial(n, np.full(n, 1 / n), size=B).astype(float)
        p1, p2 = wauc(s1, y, Wp), wauc(s2, y, Wp)
        for m, (x1, xd) in (("twoway", (a1, a1 - a2)), ("pair", (p1, p1 - p2))):
            lo, hi = np.quantile(x1, [.025, .975]); cov[m]["auc"] += lo <= TARGET <= hi; cov[m]["wa"].append(hi - lo)
            lo, hi = np.quantile(xd, [.025, .975]); cov[m]["diff"] += lo <= GAP <= hi; cov[m]["wd"].append(hi - lo)
        f1, fd = [], []
        for k in range(5):
            m = fold == k
            if len(set(y[m])) == 2:
                x = auc(s1[m], y[m]); f1.append(x); fd.append(x - auc(s2[m], y[m]))
        for key, tv, vv in (("auc", TARGET, np.array(f1)), ("diff", GAP, np.array(fd))):
            h = tdist.ppf(.975, len(vv) - 1) * vv.std(ddof=1) / np.sqrt(len(vv))
            cov["fold_t"][key] += (vv.mean() - h) <= tv <= (vv.mean() + h); cov["fold_t"]["wa" if key == "auc" else "wd"].append(2 * h)
    return [dict(benchmark=ds, n_pairs=n, n_concepts=K, tau2=tau2, rho2=rho2, kappa=kap, method=m,
                 coverage_auc=c_["auc"] / NSIM, coverage_diff=c_["diff"] / NSIM,
                 mean_width_auc=float(np.mean(c_["wa"])), mean_width_diff=float(np.mean(c_["wd"]))) for m, c_ in cov.items()]


if __name__ == "__main__":
    dss = sys.argv[1:] or DS
    rng = np.random.default_rng(58 + sum(map(ord, "".join(dss)))); out = []
    for ds in dss:
        for kap in KAPPAS:
            for tau2, rho2 in SETTINGS:
                out += run(ds, tau2, rho2, kap, rng)
                print(pd.DataFrame(out[-3:]).round(3).to_string(index=False), flush=True)
    tag = "_".join(dss) if sys.argv[1:] else "all"
    pd.DataFrame(out).to_csv(f"{OUT}/bootstrap_coverage_corr_{tag}.csv", index=False)
    json.dump(dict(target_auc=TARGET, gap=GAP, nsim=NSIM, boot=B, settings=SETTINGS, kappas=KAPPAS, rows=out),
              open(f"{OUT}/bootstrap_coverage_corr_{tag}.json", "w"), indent=1)
