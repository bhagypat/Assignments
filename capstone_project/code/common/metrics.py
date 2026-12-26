"""Shared scoring helpers: precision and recall per class, each with a 95% confidence interval (notebook section 17).

Precision = of the bookings we flag, how many really had that outcome   (interval depends on how many we flagged)
Recall    = of the real cases, how many we flagged                      (interval depends on how many real cases exist)
"""
import numpy as np
import pandas as pd


def wilson(hits, n, z=1.96):
    """95% Wilson confidence interval for a proportion hits / n. Returns (low, high)."""
    if n == 0:
        return np.nan, np.nan
    p = hits / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def precision_recall_ci(actual, flagged):
    """actual, flagged: True/False arrays over the same bookings. Returns a dict of counts, scores and intervals."""
    actual, flagged = np.asarray(actual, dtype=bool), np.asarray(flagged, dtype=bool)
    hits, n_flag, n_actual = int((actual & flagged).sum()), int(flagged.sum()), int(actual.sum())
    p_lo, p_hi = wilson(hits, n_flag)
    r_lo, r_hi = wilson(hits, n_actual)
    return {"real_cases": n_actual, "base_rate": n_actual / len(actual), "flagged": n_flag, "flagged_and_correct": hits,
            "precision": hits / n_flag if n_flag else np.nan, "precision_low": p_lo, "precision_high": p_hi,
            "recall": hits / n_actual if n_actual else np.nan, "recall_low": r_lo, "recall_high": r_hi}


def report_by_class(y_true, y_pred, classes=("Cancelled", "No-show")):
    """y_true, y_pred: outcome labels ('Completed', 'Cancelled', 'No-show') for the same bookings.
    One row per class, so cancellations and no-shows are scored separately."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    rows = {c: precision_recall_ci(y_true == c, y_pred == c) for c in classes}
    return pd.DataFrame(rows).T.rename_axis("class")


def pretty(report):
    """Text version of report_by_class, e.g. '38% (34% to 42%)'."""
    def fmt(s, lo, hi):
        return f"{s:.0%} ({lo:.0%} to {hi:.0%})"
    out = pd.DataFrame({"real cases": report["real_cases"].astype(int), "base rate": report["base_rate"].map("{:.1%}".format),
                        "flagged": report["flagged"].astype(int)})
    out["precision (95% interval)"] = [fmt(r.precision, r.precision_low, r.precision_high) for r in report.itertuples()]
    out["recall (95% interval)"] = [fmt(r.recall, r.recall_low, r.recall_high) for r in report.itertuples()]
    return out


if __name__ == "__main__":      # quick self-check: python code/common/metrics.py
    lo, hi = wilson(489, 978)
    assert round(lo, 2) == 0.47 and round(hi, 2) == 0.53, "cancellation interval changed"
    lo, hi = wilson(72, 144)
    assert round(lo, 2) == 0.42 and round(hi, 2) == 0.58, "no-show interval changed"
    r = precision_recall_ci([1] * 978 + [0] * 3369, [1] * 700 + [0] * 278 + [1] * 300 + [0] * 3069)
    assert round(r["precision"], 2) == 0.70 and round(r["recall"], 2) == 0.72, "worked example changed"
    print("metrics.py self-check passed")
