"""Read optical reporting values from structured metrics or older rollout logs."""

import math
import re


OPTIONAL_FIELDS = {
    "CL": "confinement_loss_dB_km", "SSL": "surface_scattering_loss_dB_km",
    "dofs": "final_dofs", "converged": "adaptive_converged",
    "refinement_limited": "mesh_budget_exhausted_at_iter0",
}


def read_optical_metrics(metadata=None, *, stdout=None):
    metadata = metadata or {}
    text = stdout if stdout is not None else metadata.get("sandbox_stdout", "")
    values = {}
    # The evaluator appends its authoritative measurements after candidate output.
    for label, loss, homer in re.findall(
        r"^band_(1530|1570):\s*loss_dB_km=([^,;\s]+),\s*HOMER_dB=([^,;\s]+)",
        text or "", re.MULTILINE,
    ):
        values[f"band_{label}_loss_dB_km"] = loss
        values[f"band_{label}_hom_extinction_ratio_dB"] = homer
    extras = {}
    for label, line in re.findall(r"^band_(1530|1570):([^\n]*)", text or "", re.MULTILINE):
        # Reset each band's extras at the last authoritative feedback line.
        extras[label] = dict(re.findall(r";\s*(\w+)=([^;\s]+)", line))
    try:
        for label in ("1530", "1570"):
            for name in ("loss_dB_km", "hom_extinction_ratio_dB"):
                key = f"band_{label}_{name}"
                values[key] = float(metadata[key] if key in metadata else values[key])
                if not math.isfinite(values[key]):
                    return {}
    except (KeyError, TypeError, ValueError, OverflowError):
        return {}
    for label in ("1530", "1570"):
        for alias, name in OPTIONAL_FIELDS.items():
            key = f"band_{label}_{name}"
            value = metadata.get(key, extras.get(label, {}).get(alias))
            if alias in {"converged", "refinement_limited"}:
                if isinstance(value, bool):
                    values[key] = value
                elif value in ("true", "false"):
                    values[key] = value == "true"
            else:
                try:
                    value = float(value)
                    if math.isfinite(value):
                        values[key] = value
                except (TypeError, ValueError, OverflowError):
                    pass
    values["worst_loss_dB_km"] = max(values[f"band_{label}_loss_dB_km"] for label in ("1530", "1570"))
    values["worst_hom_extinction_ratio_dB"] = min(values[f"band_{label}_hom_extinction_ratio_dB"] for label in ("1530", "1570"))
    return values


def optical_state_metrics(state):
    if state is None or getattr(state, "raw_score", None) is None:
        return {}
    return read_optical_metrics(getattr(state, "metrics", {}),
                                stdout=getattr(state, "observation", ""))


def optical_report_lines(metrics):
    if not metrics:
        return ["no evaluated result"]
    lines = []
    for label, loss, homer in optical_metric_rows(metrics):
        line = f"{label}: loss={loss:.6g} dB/km; HOMER={homer:.6g} dB"
        band = label.split()[0]
        if band in {"1530", "1570"}:
            for alias, name in OPTIONAL_FIELDS.items():
                value = metrics.get(f"band_{band}_{name}")
                if value is None:
                    shown = "unavailable"
                elif isinstance(value, bool):
                    shown = str(value).lower()
                else:
                    shown = f"{value:.6g}"
                line += f"; {alias}={shown}"
        lines.append(line)
    return lines


def optical_metric_rows(metrics):
    return [
        (f"{label} nm", metrics[f"band_{label}_loss_dB_km"], metrics[f"band_{label}_hom_extinction_ratio_dB"])
        for label in ("1530", "1570")
    ] + [("Worst", metrics["worst_loss_dB_km"], metrics["worst_hom_extinction_ratio_dB"])]
