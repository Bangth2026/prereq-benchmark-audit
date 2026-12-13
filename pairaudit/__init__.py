"""pairaudit: leakage audit and concept-disjoint evaluation for pair-input benchmarks.

A labelled pair-input benchmark is a set of ordered pairs (a, b) with binary labels. The functions here
(1) describe what a published train/test split leaks about the test labels, (2) bound what that leakage is worth,
(3) build member-disjoint folds and (4) give two-way member-bootstrap intervals for AUC and AUC differences.

    from pairaudit import audit_split, member_folds, two_way_bootstrap
    report = audit_split(train, test)        # DataFrames with columns a, b, y

All functions take pandas DataFrames with columns a, b (member ids, any hashable type) and y (0/1).
"""
from .core import (audit_split, reverse_rule_scores, reverse_rule_auc_bound, label_count_features,
                   label_count_auc, member_folds, two_way_bootstrap, bootstrap_p,
                   order_structure_features, order_structure_scores)

__all__ = ["audit_split", "reverse_rule_scores", "reverse_rule_auc_bound", "label_count_features",
           "label_count_auc", "member_folds", "two_way_bootstrap", "bootstrap_p",
           "order_structure_features", "order_structure_scores"]
__version__ = "1.3.0"
