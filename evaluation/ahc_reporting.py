"""Display the pinned 150-case AHC scores without changing search units."""

import math


PUBLIC_CASE_COUNT = 150


def total_from_mean(mean):
    if mean is None:
        return None
    value = float(mean)
    if not math.isfinite(value):
        return None
    # Official case scores are integers; remove mean-to-total rounding noise.
    return round(value * PUBLIC_CASE_COUNT)


def format_score(mean):
    total = total_from_mean(mean)
    if total is None:
        return f"avg=unavailable | sum=unavailable | cases={PUBLIC_CASE_COUNT}"
    return f"avg={float(mean):,.9f} | sum={total:,} | cases={PUBLIC_CASE_COUNT}"


def step_totals(summary):
    return {
        "ahc_case_count": PUBLIC_CASE_COUNT,
        "step_best_sum_score": total_from_mean(summary.get("step_best_raw_score")),
        "best_seen_sum_score": total_from_mean(summary.get("best_seen_raw_score")),
    }
