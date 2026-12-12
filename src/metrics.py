"""Point, interval and paired seed-level evaluation."""

import numpy as np
import pandas as pd
from scipy.stats import permutation_test


def interval_metrics(y, point, bounds, level, ess, local_window=100):
    lower, upper = bounds.T
    covered = (y >= lower) & (y <= upper)
    width = upper - lower
    winkler = width + 2 / (1 - level) * (
        np.maximum(lower - y, 0) + np.maximum(y - upper, 0)
    )
    error = y - point
    local = pd.Series(covered).rolling(local_window, min_periods=1).mean().to_numpy()
    return {
        "coverage": covered.mean(),
        "coverage_gap_pp": 100 * (covered.mean() - level),
        "mean_width": width.mean(),
        "winkler": winkler.mean(),
        "mean_ess": ess.mean(),
        "mae": np.abs(error).mean(),
        "rmse": np.sqrt(np.mean(error ** 2)),
        "unbounded_fraction": np.isinf(width).mean(),
    }, {
        "covered": covered,
        "width": width,
        "local_coverage": local,
        "winkler": winkler,
    }


def paired_tests(rows, comparisons, group_columns):
    """Two-sided paired sign-flip tests with Holm correction within each experiment."""
    results = []
    for keys, group in rows.groupby(group_columns):
        family = []
        for first, second in comparisons:
            for metric in ("coverage", "mean_width", "winkler"):
                table = group.pivot(index="seed", columns="method", values=metric)
                if first not in table or second not in table:
                    continue
                delta = (table[first] - table[second]).to_numpy()
                if len(delta) < 2 or not np.isfinite(delta).all():
                    continue
                p = permutation_test(
                    (delta,), np.mean, permutation_type="samples",
                    n_resamples=9999, random_state=0,
                ).pvalue
                family.append({
                    **dict(zip(group_columns, keys)),
                    "method": first, "reference": second, "metric": metric,
                    "n_seeds": len(delta), "mean_paired_difference": delta.mean(),
                    "p_value": p,
                })
        largest = 0
        for rank, row in enumerate(sorted(family, key=lambda item: item["p_value"])):
            largest = max(largest, min(1.0, row["p_value"] * (len(family) - rank)))
            row["p_holm"] = largest
        results.extend(family)
    columns = [*group_columns, "method", "reference", "metric", "n_seeds",
               "mean_paired_difference", "p_value", "p_holm"]
    return pd.DataFrame(results, columns=columns)
