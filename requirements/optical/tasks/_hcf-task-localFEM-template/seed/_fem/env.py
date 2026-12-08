"""Environment plumbing for the local FEM backend. FIXED FILE.

``.env`` loading, carried over unchanged from the COMSOL template's
``_comsol/env.py`` (the COMSOL CLI lookup and GPU driver floor are dropped).
"""

from __future__ import annotations

import os
import pathlib
import re


def _dotenv_value(raw: str) -> str:
    value = raw.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
        return value[1:-1]
    return re.split(r"\s+#", value, maxsplit=1)[0].rstrip()


def load_environment() -> tuple:
    """Load nearby .env files without overriding exported shell variables."""
    here = pathlib.Path(__file__).resolve().parent
    candidates: list = []
    explicit = os.environ.get("HCF_ENV_FILE", "").strip()
    if explicit:
        candidates.append(pathlib.Path(explicit).expanduser())
    candidates.extend((pathlib.Path.cwd() / ".env", here / ".env",
                       here.parent / ".env", here.parent.parent / ".env"))

    loaded: list = []
    seen: set = set()
    for candidate in candidates:
        path = candidate.resolve()
        if path in seen or not path.is_file():
            continue
        seen.add(path)
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[7:].lstrip()
            if "=" not in line:
                continue
            name, raw_value = line.split("=", 1)
            name = name.strip()
            if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
                os.environ.setdefault(name, _dotenv_value(raw_value))
        loaded.append(path)
    return tuple(loaded)

