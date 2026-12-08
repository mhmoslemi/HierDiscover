"""The band-key naming convention. FIXED FILE — do not fork this per variant.

=============================================================================
WHY THIS FILE EXISTS

A multi-band task measures the SAME physical quantities at several wavelengths,
so ``loss_dB_km`` alone is ambiguous: two bands writing it into one metrics dict
means the second silently overwrites the first, and a flat parse of the
evaluation log recovers only the last band. That failure is invisible — the
score is still printed, the lineage report still renders, and one of the two
windows has simply vanished from the record.

The fix is to make the band part of the metric NAME:

    band_1015_loss_dB_km        band_1550_loss_dB_km

This module is the single source of truth for that spelling. ``solver_backend``
builds ``PROVIDED_METRICS`` from it, ``score_func`` builds ``REQUIRED_METRICS``
from it, and ``hcf_evaluate`` groups the printed log by it — so a fork cannot
spell a band two different ways, and a band the solver forgot shows up as a
missing key in the metrics seam check BEFORE any solve is paid for.

=============================================================================
THE KEY FORMAT IS A PUBLIC CONTRACT

``band_<label>_<metric>`` is consumed downstream by
``scripts/dev/gen_lineage_dualband.py``, which recovers per-band metrics per
stage out of ``tmp/eval.txt``. Two properties make that work and must not be
weakened:

1. **Every key is a valid Python identifier.** The lineage parsers match
   ``^\\s+([A-Za-z_]\\w*):\\s+(-?\\d[\\d.eE+-]*)\\s*$`` against the evaluation
   log, so a key may not start with a digit and may not contain ``.``. Hence the
   ``band_`` prefix, and hence a fractional wavelength encodes its decimal point
   as ``p`` (1550.5 nm -> ``band_1550p5_loss_dB_km``).
2. **The label round-trips.** ``split_band_key(band_key(w, m)) == (band_label(w), m)``
   for every wavelength and metric name, so the consumer recovers the band from
   the key alone without being told the band list.

=============================================================================
CLI:  python dataset/band_metrics.py [--labels]   -> resolved bands, exit 0
"""

from __future__ import annotations

import os
import re
import sys
from collections.abc import Iterable, Mapping


# The bands the design agent is asked to satisfy simultaneously. Two by default;
# a fork may declare more (see wavelengths_from_env).
DEFAULT_WAVELENGTHS_NM: tuple[float, ...] = (1530.0, 1570.0)

# Env var read by BOTH swap points. They must resolve the same list, or the
# metrics seam check in hcf_evaluate.py refuses to run the task.
WAVELENGTHS_ENV_VAR = "HCF_WAVELENGTHS_NM"
DISP_N_POINTS_ENV_VAR = "HCF_DISP_N_POINTS"

BAND_PREFIX = "band_"

# Inverse of band_key(). The label is digits with an optional "p"-encoded
# decimal part; the metric name is whatever follows, dots excluded by
# construction.
_BAND_KEY_RE = re.compile(r"^" + BAND_PREFIX + r"(\d+(?:p\d+)?)_(.+)$")


def band_label(wavelength_nm: float) -> str:
    """Identifier-safe label for a band, e.g. ``1015`` or ``1550p5``.

    ``%g`` keeps an integral wavelength free of a trailing ``.0``; a genuine
    decimal point becomes ``p`` so the label can be embedded in a metric name
    without breaking the ``[A-Za-z_]\\w*`` shape the log parsers require.
    """
    value = float(wavelength_nm)
    if value <= 0:
        raise ValueError(f"wavelength must be positive (got {wavelength_nm!r})")
    text = f"{value:g}"
    if "e" in text or "E" in text:  # %g goes exponential outside ~[1e-4, 1e6)
        text = f"{value:.6f}".rstrip("0").rstrip(".")
    if text.startswith("-"):
        raise ValueError(f"wavelength must be positive (got {wavelength_nm!r})")
    return text.replace(".", "p")


def band_key(wavelength_nm: float, metric: str) -> str:
    """The metric name *metric* as measured in the band at *wavelength_nm*."""
    name = str(metric)
    if not name:
        raise ValueError("metric name must not be empty")
    if not re.fullmatch(r"[A-Za-z_]\w*", name):
        raise ValueError(
            f"metric name {name!r} is not a valid identifier — the evaluation-log "
            f"parsers match ^\\s+([A-Za-z_]\\w*): <number>$, so a name with a dot, "
            f"a space or a leading digit would be dropped from the lineage report"
        )
    return f"{BAND_PREFIX}{band_label(wavelength_nm)}_{name}"


def split_band_key(key: str) -> tuple[str, str] | None:
    """``("1015", "loss_dB_km")`` for a band key, or None if *key* is unbanded."""
    match = _BAND_KEY_RE.match(str(key))
    if not match:
        return None
    return match.group(1), match.group(2)


def band_keys(
    wavelengths_nm: Iterable[float], metrics: Iterable[str]
) -> tuple[str, ...]:
    """Every ``band_<label>_<metric>`` for these bands, band-major.

    Band-major (all of band 1, then all of band 2) so the declared order matches
    the order the evaluation log prints its per-band blocks in.
    """
    out: list[str] = []
    names = tuple(metrics)
    for wavelength in wavelengths_nm:
        for name in names:
            out.append(band_key(wavelength, name))
    return tuple(out)


def group_by_band(
    metrics: Mapping, labels: Iterable[str] | None = None
) -> tuple[dict[str, dict], dict]:
    """Split a flat metrics dict into ``(per-band groups, unbanded leftovers)``.

    The groups are keyed by band label and their inner keys have the band prefix
    STRIPPED, so a score function can treat one band exactly like a single-band
    task. *labels* pins the band order and, when given, also pins which bands
    appear at all (a declared band with no metrics still gets an empty group, so
    a silently missing band is visible rather than absent).
    """
    order: list[str] = list(labels) if labels is not None else []
    groups: dict[str, dict] = {label: {} for label in order}
    leftovers: dict = {}
    for key, value in metrics.items():
        parsed = split_band_key(key)
        if parsed is None:
            leftovers[key] = value
            continue
        label, name = parsed
        if label not in groups:
            # A band the caller did not declare: keep it visible at the end
            # rather than dropping it on the floor.
            groups[label] = {}
            order.append(label)
        groups[label][name] = value
    return {label: groups[label] for label in order}, leftovers


def sort_labels(labels: Iterable[str]) -> tuple[str, ...]:
    """Band labels in ascending wavelength order."""

    def as_number(label: str) -> float:
        try:
            return float(str(label).replace("p", "."))
        except ValueError:
            return float("inf")

    return tuple(sorted(labels, key=lambda label: (as_number(label), str(label))))


def _expand_wavelength_part(part: str, *, raw: str, source: str) -> list[float]:
    """One comma-separated item: a number ``"1550"`` or a range ``"start:step:stop"``.

    A range is inclusive of *stop* when it lies on the grid, e.g.
    ``"980:20:1040"`` -> 980, 1000, 1020, 1040. Grid points are rounded to
    1e-9 nm so a fractional step does not leak float noise into band labels.
    """
    if ":" not in part:
        try:
            return [float(part)]
        except ValueError as exc:
            raise ValueError(
                f"{source} must be comma-separated wavelengths in nm or "
                f"start:step:stop ranges (got {raw!r}; {part!r} is not a number)"
            ) from exc
    pieces = [piece.strip() for piece in part.split(":")]
    if len(pieces) != 3:
        raise ValueError(
            f"{source} range {part!r} must be start:step:stop (got {raw!r})"
        )
    try:
        start, step, stop = (float(piece) for piece in pieces)
    except ValueError as exc:
        raise ValueError(
            f"{source} range {part!r} must be three numbers start:step:stop "
            f"(got {raw!r})"
        ) from exc
    if not step > 0:
        raise ValueError(f"{source} range {part!r} needs a positive step (got {raw!r})")
    if stop < start:
        raise ValueError(
            f"{source} range {part!r} needs stop >= start (got {raw!r})"
        )
    count = int((stop - start) / step + 1e-9) + 1
    return [round(start + index * step, 9) for index in range(count)]


def parse_wavelengths(raw: str, *, minimum: int = 2, source: str = "value") -> tuple[float, ...]:
    """Parse ``"1015,1550"`` into ``(1015.0, 1550.0)``, ascending.

    Items may also be inclusive ``start:step:stop`` ranges, mixed freely with
    single values: ``"980:20:1200,1400:100:1800"`` expands to 980, 1000, ...,
    1200, 1400, 1500, ..., 1800.

    Raises ValueError with an actionable message on anything a multi-band task
    cannot run with: a non-number, fewer than *minimum* bands, a duplicate, or a
    non-positive wavelength.
    """
    parts = [part.strip() for part in str(raw).split(",")]
    parts = [part for part in parts if part]
    values: list[float] = []
    for part in parts:
        values.extend(_expand_wavelength_part(part, raw=raw, source=source))
    if len(values) < minimum:
        raise ValueError(
            f"{source} must list at least {minimum} wavelengths for a multi-band "
            f"task (got {raw!r}). A single-band task belongs in "
            f"tasks/_hcf-task-template instead."
        )
    if any(value <= 0 for value in values):
        raise ValueError(f"{source} wavelengths must all be positive (got {raw!r})")
    labels = [band_label(value) for value in values]
    if len(set(labels)) != len(labels):
        raise ValueError(
            f"{source} wavelengths must be distinct (got {raw!r}) — two bands "
            f"sharing a label would collide in the metric namespace"
        )
    return tuple(sorted(values))


def wavelengths_from_env(
    var: str = WAVELENGTHS_ENV_VAR,
    default: Iterable[float] = DEFAULT_WAVELENGTHS_NM,
    *,
    minimum: int = 2,
) -> tuple[float, ...]:
    """The task's bands: ``$HCF_WAVELENGTHS_NM`` if set, else *default*.

    Both swap points call this so they cannot disagree about which bands the
    task has. Sorted ascending, so band order is deterministic across processes.

    An empty or whitespace-only value counts as unset and falls back to
    *default*: exporting an empty variable is how a wrapper script clears an
    override, and failing the whole task over it would be unhelpful.
    """
    raw = os.environ.get(var, "").strip()
    if not raw:
        return parse_wavelengths(
            ",".join(f"{float(w):g}" for w in default),
            minimum=minimum,
            source=f"the default band list for {var}",
        )
    return parse_wavelengths(raw, minimum=minimum, source=var)


def dispersion_points_from_env(default: int = 1) -> int:
    """Resolve the centre-only/dispersion protocol shared by solver and score.

    ``1`` means one centre solve per requested wavelength and no dispersion
    term. ``3`` and ``5`` retain the inherited finite-difference dispersion
    stencils. Keeping this parser here prevents the solver and objective from
    silently declaring different metric schemas.
    """
    raw = os.environ.get(DISP_N_POINTS_ENV_VAR, str(default)).strip()
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(
            f"{DISP_N_POINTS_ENV_VAR} must be 1, 3, or 5 (got {raw!r})"
        ) from exc
    if value not in (1, 3, 5):
        raise ValueError(
            f"{DISP_N_POINTS_ENV_VAR} must be 1, 3, or 5 (got {value!r}); "
            "use 1 to disable dispersion and solve only the requested centres"
        )
    return value


def describe() -> str:
    """Human-readable summary of the resolved bands and the key format."""
    wavelengths = wavelengths_from_env()
    labels = [band_label(w) for w in wavelengths]
    lines = [
        f"bands ({WAVELENGTHS_ENV_VAR}): "
        + ", ".join(f"{w:g} nm -> {label}" for w, label in zip(wavelengths, labels)),
        "",
        "Every per-band metric is named band_<label>_<metric>, e.g.",
    ]
    for label in labels:
        lines.append(f"  {BAND_PREFIX}{label}_loss_dB_km")
    lines += [
        "",
        "hcf_evaluate.py prints one '=== BAND RESULTS ===' block per band using "
        "these names, so both windows survive in the evaluation log and the "
        "lineage report can recover them separately.",
    ]
    return "\n".join(lines)


def main(argv: list[str]) -> int:
    if argv and argv[0] not in ("--labels",):
        print(__doc__)
        return 2
    try:
        print(describe())
    except ValueError as exc:
        print(f"band configuration is invalid: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
