"""Field post-processing on raw body-fitted FEM modes: interface overlap and core fraction.

Surface-scattering loss (SSL) estimates need the normalized field intensity on the
air-glass interfaces. This module computes it from the raw mode context returned by
:attr:`hcf_fem.fem_bodyfitted.BodyFittedFEMSolver.last_raw_modes`, using the SAME
definition as the COMSOL SSL template (``_comsol/model.java.tmpl``)::

    F = oint_{air-glass} sqrt(eps0/mu0) |E|^2 dl  /  int_{air U glass} Re(Ex Hy* - Ey Hx*) dA

in um^-1. The impedance factors cancel, so with ``Z0 H = (curl E) / (i k0)``::

    F = oint |E|^2 dl / int Re(Ex conj(Z0 Hy) - Ey conj(Z0 Hx)) dA

Both integrals exclude the PML annulus. The normal component of E jumps across a
dielectric interface; the line integrand is the AVERAGE of the two one-sided
traces (air side and glass side).

Mixed VECTORIAL_FULL modes carry ``field_nodal`` = e_t = beta*E_t (edge DOFs) and
``field_ez`` = e_z = -i*E_z (Lagrange DOFs), hence ``E_t = e_t/beta`` and
``E_z = i*e_z``. Scalar modes fall back to the scalar-field ratio
``oint |psi|^2 dl / int |psi|^2 dA`` (no polarization information).

Normalization-independent: any overall scale of the eigenvector cancels in F.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import numpy as np

_AIR = 0
_GLASS = 1


def _interface_facets(mesh: Any, codes: np.ndarray, domain_r: float) -> np.ndarray:
    """Interior facets between an air element and a glass element inside the domain."""
    f2t = mesh.f2t
    interior = f2t[1] >= 0
    idx = np.nonzero(interior)[0]
    c0 = codes[f2t[0, idx]]
    c1 = codes[f2t[1, idx]]
    mixed = ((c0 == _AIR) & (c1 == _GLASS)) | ((c0 == _GLASS) & (c1 == _AIR))
    idx = idx[mixed]
    # Facet midpoints inside the physical domain (the PML is never air/glass-mixed in
    # practice, but the domain edge test keeps the definition explicit).
    mid = 0.5 * (mesh.p[:, mesh.facets[0, idx]] + mesh.p[:, mesh.facets[1, idx]])
    inside = np.hypot(mid[0], mid[1]) <= domain_r + 1e-9
    return idx[inside]


def _physical_elements(mesh: Any, domain_r: float) -> np.ndarray:
    centroids = mesh.p[:, mesh.t].mean(axis=1)
    return np.nonzero(np.hypot(centroids[0], centroids[1]) <= domain_r + 1e-9)[0]


def _z_element(mesh: Any, n_z: int) -> Any:
    """The Lagrange element the axial field was solved with (P2 for order 2, else P1)."""
    from skfem import Basis, ElementTriP1, ElementTriP2

    for elem in (ElementTriP2(), ElementTriP1()):
        if Basis(mesh, elem, intorder=1).N == n_z:
            return elem
    raise ValueError(f"cannot identify the axial element for {n_z} DOFs")


def _vectorial_overlap(raw: Dict[str, Any], wavelength_um: float) -> Tuple[float, int]:
    from skfem import Basis, InteriorFacetBasis

    mesh = raw["mesh"]
    regions = raw["regions"]
    codes = np.asarray(regions.material_of_element)
    dom = float(regions.domain_radius_um)
    et = np.asarray(raw["field_nodal"])
    ez = np.asarray(raw["field_ez"])
    elem_t = raw["basis"].elem
    elem_z = _z_element(mesh, ez.size)
    intorder = 6

    k0 = 2.0 * math.pi / wavelength_um
    beta = k0 * complex(raw["n_eff"])

    facets = _interface_facets(mesh, codes, dom)
    if facets.size == 0:
        raise ValueError("no air-glass interface facets inside the domain")

    line = 0.0
    for side in (0, 1):
        fb_t = InteriorFacetBasis(mesh, elem_t, facets=facets, side=side, intorder=intorder)
        fb_z = InteriorFacetBasis(mesh, elem_z, facets=facets, side=side, intorder=intorder)
        e_t = np.asarray(fb_t.interpolate(et).value) / beta
        e_z = 1j * np.asarray(fb_z.interpolate(ez).value)
        e2 = np.abs(e_t[0]) ** 2 + np.abs(e_t[1]) ** 2 + np.abs(e_z) ** 2
        line += 0.5 * float(np.sum(e2 * fb_t.dx))

    elements = _physical_elements(mesh, dom)
    cb_t = Basis(mesh, elem_t, elements=elements, intorder=intorder)
    cb_z = Basis(mesh, elem_z, elements=elements, intorder=intorder)
    e_t = np.asarray(cb_t.interpolate(et).value) / beta
    z = cb_z.interpolate(ez)
    e_z = 1j * np.asarray(z.value)
    g_z = 1j * np.asarray(z.grad)
    ex, ey = e_t[0], e_t[1]
    # Z0*H_t = (curl E)_t / (i k0) with d/dz -> i*beta.
    z0hx = (g_z[1] - 1j * beta * ey) / (1j * k0)
    z0hy = (1j * beta * ex - g_z[0]) / (1j * k0)
    sz = np.real(ex * np.conj(z0hy) - ey * np.conj(z0hx))
    power = float(np.sum(sz * cb_t.dx))

    if not (math.isfinite(line) and math.isfinite(power)) or abs(power) <= 0.0:
        raise ValueError(f"invalid interface integral ({line!r}) or power ({power!r})")
    return abs(line) / abs(power), int(facets.size)


def _scalar_overlap(raw: Dict[str, Any]) -> Tuple[float, int]:
    mesh = raw["mesh"]
    regions = raw["regions"]
    codes = np.asarray(regions.material_of_element)
    dom = float(regions.domain_radius_um)
    intensity = np.asarray(raw["intensity_nodal"], dtype=float)
    if intensity.shape[0] != mesh.p.shape[1]:
        raise ValueError("scalar overlap needs nodal intensity")
    facets = _interface_facets(mesh, codes, dom)
    if facets.size == 0:
        raise ValueError("no air-glass interface facets inside the domain")
    v0, v1 = mesh.facets[0, facets], mesh.facets[1, facets]
    seg = mesh.p[:, v1] - mesh.p[:, v0]
    line = float(np.sum(np.hypot(seg[0], seg[1]) * 0.5 * (intensity[v0] + intensity[v1])))
    tri = mesh.p[:, mesh.t]
    x, y = tri[0], tri[1]
    area = 0.5 * np.abs((x[1] - x[0]) * (y[2] - y[0]) - (x[2] - x[0]) * (y[1] - y[0]))
    elements = _physical_elements(mesh, dom)
    power = float(np.sum((intensity[mesh.t].mean(axis=0) * area)[elements]))
    if power <= 0.0:
        raise ValueError("field carries no in-domain power")
    return line / power, int(facets.size)


def compute_interface_overlap(raw: Dict[str, Any], wavelength_nm: float) -> Dict[str, Any]:
    """Normalized air-glass interface field intensity ``F`` (um^-1) of one raw mode.

    Args:
        raw: One entry of ``BodyFittedFEMSolver.last_raw_modes``.
        wavelength_nm: Wavelength the mode was solved at.

    Returns:
        ``{"surface_overlap_um_inv": F, "interface_facets": n, "method": ...}``.

    Raises:
        ValueError: No air-glass interface, or a non-finite / zero power integral.
    """
    if raw.get("field_ez") is not None:
        f, n = _vectorial_overlap(raw, wavelength_nm * 1e-3)
        method = "vectorial-ExH"
    else:
        f, n = _scalar_overlap(raw)
        method = "scalar-psi2"
    return {"surface_overlap_um_inv": f, "interface_facets": n, "method": method}


def core_power_fraction(raw: Dict[str, Any], core_radius_um: Optional[float]) -> float:
    """Fraction of the in-domain mode power inside ``r < core_radius_um``.

    Same measure the adaptive solver seeds its tracked core mode with
    (``BodyFittedFEMSolver._seed_core_mode``). Returns ``nan`` when no core radius is
    known or the field carries no power.
    """
    from hcf_fem.fem_bodyfitted import BodyFittedFEMSolver

    if not core_radius_um or core_radius_um <= 0:
        return float("nan")
    if raw.get("field_ez") is not None:
        inten, cent = BodyFittedFEMSolver._edge_field_intensity(
            raw["basis"], raw["mesh"], raw["field_nodal"]
        )
    else:
        inten, cent = BodyFittedFEMSolver._element_intensity_scalar(
            raw["basis"], raw["mesh"], raw["field_nodal"]
        )
    areas = BodyFittedFEMSolver._element_areas(raw["mesh"])
    r = np.hypot(cent[0], cent[1])
    p_el = np.asarray(inten) * areas
    total = float(p_el[r < raw["regions"].domain_radius_um].sum())
    if total <= 0:
        return float("nan")
    return float(p_el[r < core_radius_um].sum()) / total
