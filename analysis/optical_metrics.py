"""Read optical reporting values from structured metrics or older rollout logs."""

import math
import re


def read_optical_metrics(metadata=None, *, stdout=None):
    metadata = metadata or {}
    text = stdout if stdout is not None else metadata.get("sandbox_stdout", "")
    values = {}
    # The evaluator appends its authoritative measurements after candidate output.
    for label, loss, homer in re.findall(
        r"^band_(1530|1570):\s*loss_dB_km=([^,\s]+),\s*HOMER_dB=([^,\s]+)",
        text or "", re.MULTILINE,
    ):
        values[f"band_{label}_loss_dB_km"] = loss
        values[f"band_{label}_hom_extinction_ratio_dB"] = homer
    try:
        for label in ("1530", "1570"):
            for name in ("loss_dB_km", "hom_extinction_ratio_dB"):
                key = f"band_{label}_{name}"
                values[key] = float(metadata[key] if key in metadata else values[key])
                if not math.isfinite(values[key]):
                    return {}
    except (KeyError, TypeError, ValueError, OverflowError):
        return {}
    values["worst_loss_dB_km"] = max(values[f"band_{label}_loss_dB_km"] for label in ("1530", "1570"))
    values["worst_hom_extinction_ratio_dB"] = min(values[f"band_{label}_hom_extinction_ratio_dB"] for label in ("1530", "1570"))
    return values


def optical_metric_rows(metrics):
    return [
        (f"{label} nm", metrics[f"band_{label}_loss_dB_km"], metrics[f"band_{label}_hom_extinction_ratio_dB"])
        for label in ("1530", "1570")
    ] + [("Worst", metrics["worst_loss_dB_km"], metrics["worst_hom_extinction_ratio_dB"])]
