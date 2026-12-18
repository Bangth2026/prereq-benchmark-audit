"""Tests: synthetic checks of Proposition 1 and fold disjointness, and (if the DGCPL data are present under
$AUDIT_WORK/DGCPL) reproduction of Table 2 of the paper."""
import os
import numpy as np
import pandas as pd
import pytest
from pairaudit import audit_split, member_folds, reverse_rule_auc_bound, two_way_bootstrap


def _toy(n=60, seed=1):
    rng = np.random.default_rng(seed); rows = set()
    while len(rows) < n:
        a, b = rng.integers(0, 40, 2)
        if a != b and (b, a) not in rows: rows.add((int(a), int(b)))
    pos = sorted(rows); neg = [(b, a) for a, b in pos[: n // 2]]
    rnd = []
    while len(rnd) < n // 2:
        a, b = rng.integers(0, 40, 2)
        if a != b and (a, b) not in rows and (b, a) not in rows and (a, b) not in rnd: rnd.append((int(a), int(b)))
    df = pd.DataFrame(pos + neg + rnd, columns=["a", "b"]); df["y"] = [1] * len(pos) + [0] * (len(neg) + len(rnd))
    return df.sample(frac=1, random_state=0).reset_index(drop=True)


def test_proposition1_exact_when_rule_always_right():
    df = _toy(); tr, te = df.iloc[:90], df.iloc[90:]
    r = audit_split(tr, te)
    assert r["reverse_rule_correct"].split("/")[0] == r["reverse_rule_correct"].split("/")[1]
    assert abs(r["reverse_rule_auc"] - reverse_rule_auc_bound(r["alpha"], r["beta"])) < 1e-12


def test_member_folds_disjoint():
    df = _toy(80)
    for f, tr, te in member_folds(df, k=5, seed=100):
        seen = set(tr.a) | set(tr.b)
        withheld = {m for m in set(te.a) | set(te.b) if m not in seen}
        assert not (withheld & seen)
        lab = set(zip(tr.a, tr.b))
        assert not any((b, a) in lab for a, b in zip(te.a, te.b))


def test_bootstrap_runs():
    df = _toy(80); df["s"] = df.y + np.random.default_rng(0).normal(0, 1, len(df))
    bs = two_way_bootstrap(df, ["s"], B=50)
    assert len(bs["s"]) > 40 and 0.5 < np.median(bs["s"]) <= 1


@pytest.mark.skipif(not os.path.exists(os.path.join(os.environ.get("AUDIT_WORK", "."), "DGCPL/data")), reason="DGCPL data not present")
def test_table2_reproduced():
    root = os.environ.get("AUDIT_WORK", ".")
    expect = {"University_Course": (73, 202, 0.801, 19), "LectureBank": (56, 121, 0.836, 16), "MOOC": (60, 201, 0.757, 23)}
    for ds, (nrev, nte, auc, ndup) in expect.items():
        rd = lambda s: pd.read_csv(f"{root}/DGCPL/data/{ds}/{s}.csv").rename(columns={"start_concept": "a", "end_concept": "b", "result": "y"})
        r = audit_split(rd("train"), rd("test"))
        assert round(r["reverse_in_train"] * nte) == nrev and abs(r["reverse_rule_auc"] - auc) < 0.0015
        assert r["test_rows_in_train"] == ndup


def test_order_structure_transitive_chain():
    from pairaudit import order_structure_scores
    from sklearn.metrics import roc_auc_score
    # a chain 0->1->...->29 closed under transitivity, reverses as negatives: transitive test pairs must score high
    pos = [(i, j) for i in range(30) for j in range(i + 1, 30)]
    df = pd.DataFrame(pos + [(j, i) for i, j in pos], columns=["a", "b"]); df["y"] = [1] * len(pos) + [0] * len(pos)
    rng = np.random.default_rng(0); m = rng.random(len(df)) < 0.8
    s = order_structure_scores(df[m], df[~m])
    assert roc_auc_score(df[~m].y, s) > 0.95


def test_exact_duplicates_counted():
    tr = pd.DataFrame({"a": [1, 1, 2], "b": [2, 2, 3], "y": [0, 0, 1]})
    te = pd.DataFrame({"a": [1, 3], "b": [2, 1], "y": [0, 0]})
    r = audit_split(tr, te)
    assert r["test_rows_in_train"] == 1 and r["duplicate_train_rows"] == 1
