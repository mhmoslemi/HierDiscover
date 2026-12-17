"""Display the pinned 150-case AHC scores without changing search units."""

import math


PUBLIC_CASE_COUNT = 150
MESSAGE_LIMIT = 1000  # characters kept from one case's judge message


def case_records(cases):
    """Upstream case results as plain data, with each judge message bounded.

    A failed compile gives every one of the 150 cases the compiler's whole
    error output. One long error (540 KB) made a single result 81 MB, over the
    evaluator's 64 MiB message limit, which stopped the run. Verdicts and
    scores are unchanged.
    """
    records = []
    for case in cases:
        record = case.model_dump(mode="json", exclude={"input_str", "output_str", "error_str"})
        message = record.get("message") or ""
        if len(message) > MESSAGE_LIMIT:
            record["message"] = (message[:MESSAGE_LIMIT]
                                 + f"\n... [{len(message) - MESSAGE_LIMIT} more characters omitted]")
        records.append(record)
    return records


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
