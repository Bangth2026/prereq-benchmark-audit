"""Core functions of pairaudit. Complexity: every audit statistic is O(n_train + n_test) with hash lookups;
member_folds is O(n); one bootstrap replicate is O(n log n) (AUC sort), so B replicates cost O(B n log n)."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score


def _check(df: pd.DataFrame) -> pd.DataFrame:
    missing = {"a", "b", "y"} - set(df.columns)
    if missing:
        raise ValueError(f"missing columns {missing}; expected a, b, y")
    return df


def reverse_rule_scores(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """Score 1 - y(b, a) when the reverse pair is labelled in training, 0.5 otherwise (no learning)."""
    lab = {(a, b): y for a, b, y in _check(train)[["a", "b", "y"]].itertuples(index=False)}
    return np.array([1 - lab[(b, a)] if (b, a) in lab else 0.5 for a, b in _check(test)[["a", "b"]].itertuples(index=False)], float)


def reverse_rule_auc_bound(alpha: float, beta: float) -> float:
    """Proposition 1: AUC of the reverse rule when it is right on every leaked pair.
    alpha, beta: shares of positive and negative test pairs whose reverse is labelled in training."""
    return 1.0 - 0.5 * (1.0 - alpha) * (1.0 - beta)


def label_count_features(train: pd.DataFrame):
    """Five content-free features per pair from the training labels: r(a), s(a), r(b), s(b), r(a)-r(b), with
    r(c) = (n_pre - n_post) / (n_pre + n_post + 1) and s(c) = (n_pre + n_post) / (deg + 1)."""
    pre, post, deg = {}, {}, {}
    for a, b, y in _check(train)[["a", "b", "y"]].itertuples(index=False):
        deg[a] = deg.get(a, 0) + 1; deg[b] = deg.get(b, 0) + 1
        if y == 1:
            pre[a] = pre.get(a, 0) + 1; post[b] = post.get(b, 0) + 1

    def f(c):
        p, q, d = pre.get(c, 0), post.get(c, 0), deg.get(c, 0)
        return (p - q) / (p + q + 1), (p + q) / (d + 1)

    def F(df):
        out = []
        for a, b in df[["a", "b"]].itertuples(index=False):
            ra, sa = f(a); rb, sb = f(b); out.append([ra, sa, rb, sb, ra - rb])
        return np.array(out, float)
    return F


def label_count_auc(train: pd.DataFrame, test: pd.DataFrame, C: float = 1.0) -> float:
    """AUC of a logistic regression on the label-count features: what member identity alone buys."""
    F = label_count_features(train)
    m = LogisticRegression(C=C, max_iter=5000).fit(F(train), train["y"].to_numpy())
    return float(roc_auc_score(test["y"], m.predict_proba(F(test))[:, 1]))


def audit_split(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    """Leakage descriptors of a published split and what they are worth.

    Returns the number of test rows that repeat a training row exactly (same pair, same label) and of duplicated
    training rows, the share of test pairs with both / at least one member in training, the share with their reverse
    labelled in training (overall, among positives = alpha, among negatives = beta), the accuracy of the reverse
    rule on leaked pairs, its empirical AUC, the closed-form value of Proposition 1, and the label-count AUC."""
    train, test = _check(train), _check(test)
    seen = set(train.a) | set(train.b)
    lab = {(a, b): y for a, b, y in train[["a", "b", "y"]].itertuples(index=False)}
    rev = np.array([(b, a) in lab for a, b in test[["a", "b"]].itertuples(index=False)])
    y = test["y"].to_numpy()
    right = [lab[(b, a)] == 1 - t for (a, b), t, r in zip(test[["a", "b"]].itertuples(index=False), y, rev) if r]
    alpha = float(rev[y == 1].mean()) if (y == 1).any() else float("nan")
    beta = float(rev[y == 0].mean()) if (y == 0).any() else float("nan")
    s = reverse_rule_scores(train, test)
    rows = set(train[["a", "b", "y"]].itertuples(index=False, name=None))
    dup_test = int(sum(r in rows for r in test[["a", "b", "y"]].itertuples(index=False, name=None)))
    return {
        "n_train": len(train), "n_test": len(test),
        "test_rows_in_train": dup_test, "duplicate_train_rows": int(train.duplicated(["a", "b", "y"]).sum()),
        "both_members_seen": float(np.mean([(a in seen) and (b in seen) for a, b in test[["a", "b"]].itertuples(index=False)])),
        "any_member_seen": float(np.mean([(a in seen) or (b in seen) for a, b in test[["a", "b"]].itertuples(index=False)])),
        "reverse_in_train": float(rev.mean()), "alpha": alpha, "beta": beta,
        "reverse_rule_correct": f"{int(sum(right))}/{len(right)}",
        "reverse_rule_auc": float(roc_auc_score(y, s)) if len(set(y)) == 2 else float("nan"),
        "reverse_rule_auc_bound": reverse_rule_auc_bound(alpha, beta),
        "label_count_auc": label_count_auc(train, test) if train["y"].nunique() == 2 and len(set(y)) == 2 else float("nan"),
    }


def member_folds(pairs: pd.DataFrame, k: int = 5, seed: int = 100):
    """Yield (fold, train, test) with members (not pairs) split into k groups by a seeded permutation.
    A test pair has at least one member of group `fold`; `setting` is 'one_unseen' or 'both_unseen'.
    No training pair contains a withheld member, so no test pair has its reverse in training."""
    pairs = _check(pairs).drop_duplicates().reset_index(drop=True)
    M = np.array(sorted(set(pairs.a) | set(pairs.b), key=str))
    g = dict(zip(M, np.random.default_rng(seed).permutation(len(M)) % k))
    ga, gb = pairs.a.map(g).to_numpy(), pairs.b.map(g).to_numpy()
    for f in range(k):
        te = (ga == f) | (gb == f)
        test = pairs[te].copy(); test["setting"] = np.where((ga[te] == f) & (gb[te] == f), "both_unseen", "one_unseen")
        yield f, pairs[~te].copy(), test


def two_way_bootstrap(df: pd.DataFrame, cols, B: int = 2000, seed: int = 0) -> dict:
    """Two-way member bootstrap of AUC: each member gets a multinomial weight w and pair (a, b) enters a replicate
    w(a) * w(b) times (a symmetric pigeonhole bootstrap, Owen 2007). Returns replicate AUCs per score column;
    differences between columns should be taken replicate by replicate."""
    rng = np.random.default_rng(seed)
    M = np.array(sorted(set(df.a) | set(df.b), key=str)); idx = {m: i for i, m in enumerate(M)}
    ia, ib = df.a.map(idx).to_numpy(), df.b.map(idx).to_numpy(); y = df.y.to_numpy()
    out = {c: [] for c in cols}
    for _ in range(B):
        w = np.bincount(rng.integers(0, len(M), len(M)), minlength=len(M))
        rows = np.repeat(np.arange(len(df)), w[ia] * w[ib])
        if len(set(y[rows])) < 2:
            continue
        for c in cols:
            out[c].append(roc_auc_score(y[rows], df[c].to_numpy()[rows]))
    return {c: np.array(v) for c, v in out.items()}


def bootstrap_p(diff_replicates: np.ndarray) -> float:
    """Two-sided bootstrap p-value for a difference: 2 * min(P(d <= 0), P(d >= 0)), floored at 1/(B+1)."""
    d = np.asarray(diff_replicates); B = len(d)
    p = 2 * min((d <= 0).mean(), (d >= 0).mean())
    return float(max(min(p, 1.0), 1.0 / (B + 1)))


def order_structure_features(train: pd.DataFrame):
    """Return f(df, own=False) -> (n, 4) array of order-structure indicators computed from training labels only:
    reverse pair is a training positive; reverse is a training negative; a path of training positives a->...->b
    (with own=True the path must not start with the edge (a, b) itself); a path b->...->a. No member names are used."""
    import networkx as nx
    tr = _check(train); lab = {(a, b): y for a, b, y in tr[["a", "b", "y"]].itertuples(index=False)}
    H = nx.DiGraph(); H.add_edges_from(p for p, v in lab.items() if v == 1)
    desc = {u: nx.descendants(H, u) for u in H}
    path = lambda u, v: u in desc and v in desc[u]
    path_wo = lambda u, v: u in H and any(m != v and v in desc[m] for m in H.successors(u))
    def f(df: pd.DataFrame, own: bool = False) -> np.ndarray:
        return np.array([[lab.get((b, a)) == 1, lab.get((b, a)) == 0, path_wo(a, b) if own else path(a, b), path(b, a)]
                         for a, b in _check(df)[["a", "b"]].itertuples(index=False)], float)
    return f


def order_structure_scores(train: pd.DataFrame, test: pd.DataFrame, C: float = 0.5) -> np.ndarray:
    """Semantics-free scorer of Section 5.9: logistic regression on the four order-structure indicators."""
    f = order_structure_features(train)
    return LogisticRegression(C=C, max_iter=2000).fit(f(train, own=True), _check(train)["y"]).predict_proba(f(test))[:, 1]
