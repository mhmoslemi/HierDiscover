"""Design-evaluation ledger shared by ``hcf_validate.py`` and ``hcf_evaluate.py``.

FIXED FILE — do not fork this per task variant. It has no knowledge of the
solver or of the objective, and nothing task-specific belongs here.

Purpose: stop the search from re-evaluating a geometry it has already evaluated.
``hcf_validate.py`` computes a *design key* — a hash of the generated geometry —
and ``assert_new()`` RAISES ``DuplicateDesignError`` when that key already
appears in ``tmp/past_runs.jsonl``. ``hcf_evaluate.py`` appends a record after
every successful evaluation.

The ledger is a duplicate check and nothing else: each record holds only the
design key and a timestamp. No score, metric, solver setting or score parameter
is ever written here.

Key properties:

* The key hashes the **generated geometry** (``fiber.elements`` serialized via
  each element's ``to_dict()``), not the source text — editing comments,
  docstrings, or refactoring code that emits the same shapes produces the SAME
  key and is rejected as a duplicate.
* Element order is preserved (material assignment is last-added-wins, so order
  is physically meaningful). Floats are rounded to 1e-6 um.
* **The geometry is the whole identity.** Solver settings and score parameters
  are deliberately NOT part of the key: re-running an unchanged geometry under a
  different solver configuration is a duplicate and is rejected.
* ``HCF_DEDUP=0`` disables the duplicate gate (deliberate re-runs).

The ledger lives in ``tmp/`` on purpose: LNR snapshots include ``tmp/``, so a
restored workspace carries the keys of its own past evaluations — an agent
re-evaluating the design it was just restored onto is told it is a duplicate
instead of silently burning a stage.
"""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
from datetime import datetime, timezone

LEDGER_PATH = pathlib.Path("tmp") / "past_runs.jsonl"

_ROUND_DECIMALS = 6  # um -> sub-nanometre; below any physical relevance


class DuplicateDesignError(RuntimeError):
    """Raised by :func:`assert_new` when a geometry was already evaluated.

    ``key`` is the design key and ``entry`` the previous ledger record.
    """

    def __init__(self, key: str, entry: dict):
        self.key = key
        self.entry = entry or {}
        super().__init__(
            f"this exact geometry was already evaluated (design key {key}). "
            f"Re-running it would reproduce the identical result and waste a stage. "
            f"Change parameter VALUES or the topology — comment/docstring edits do "
            f"not count, and neither does changing a solver setting. "
            f"(HCF_DEDUP=0 forces a re-run.)"
        )


def dedup_enabled() -> bool:
    return os.environ.get("HCF_DEDUP", "1").strip() != "0"


def _rounded(obj):
    if isinstance(obj, float):
        return round(obj, _ROUND_DECIMALS)
    if isinstance(obj, dict):
        return {k: _rounded(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_rounded(v) for v in obj]
    return obj


def _element_dict(el) -> dict:
    """Canonical dict for one geometry element.

    Prefers the element's own ``to_dict()`` (mandated by the GeometryElement
    ABC). Falls back to ``vars()`` with the class name so even an exotic
    object still hashes deterministically.
    """
    try:
        d = el.to_dict()
        if isinstance(d, dict):
            return {"__type__": type(el).__name__, **d}
    except Exception:
        pass
    plain = {}
    for k, v in sorted(getattr(el, "__dict__", {}).items()):
        if isinstance(v, (int, float, str, bool, tuple, list)) or v is None:
            plain[k] = v
        elif hasattr(v, "to_dict") or hasattr(v, "__dict__"):
            plain[k] = _element_dict(v)
    return {"__type__": type(el).__name__, **plain}


def canonical_fiber(fiber) -> dict:
    return _rounded(
        {
            "elements": [_element_dict(el) for el in fiber.elements],  # order kept
            "outer_radius": float(getattr(fiber, "outer_radius", 0.0) or 0.0),
            "core_radius": getattr(fiber, "core_radius", None),
            "core_index_delta": getattr(fiber, "core_index_delta", None),
        }
    )


def design_key(fiber) -> str:
    """Stable hash of the GEOMETRY alone — no solver or score inputs."""
    src = json.dumps(
        canonical_fiber(fiber),
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha1(src.encode("utf-8")).hexdigest()[:16]


def load_ledger() -> list:
    if not LEDGER_PATH.is_file():
        return []
    out = []
    for line in LEDGER_PATH.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(rec, dict):
            out.append(rec)
    return out


def find_entry(key: str):
    """Latest ledger record with this design key, or None."""
    hit = None
    for rec in load_ledger():
        if rec.get("key") == key:
            hit = rec
    return hit


def assert_new(key: str) -> None:
    """Raise :class:`DuplicateDesignError` if *key* is already in the ledger.

    No-op when ``HCF_DEDUP=0``.
    """
    if not dedup_enabled():
        return
    prev = find_entry(key)
    if prev is not None:
        raise DuplicateDesignError(key, prev)


def append_entry(key: str) -> None:
    """Record that the geometry with this design key has been evaluated.

    Only the key and a timestamp are written — never a score or metrics.
    """
    rec = {
        "key": key,
        "ts": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    LEDGER_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(LEDGER_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, sort_keys=True, default=str) + "\n")
