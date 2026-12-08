"""
Discovered topology algorithm — copy this to the workspace root and refine it.

    cp dataset/topology_algorithm.skeleton.py topology_algorithm.py

SWAP POINT: the fork author replaces the body below with a valid, deliberately
chosen baseline for this task variant. The design agent then iterates on its own
copy at the workspace root.

REQUIREMENTS (enforced — get these wrong and evaluation fails):
  - define ``class DiscoveredTopology`` inheriting from ``TopologyGenerator``;
  - implement ``generate(self) -> HollowCoreFiber``;
  - implement ``to_params(self) -> dict`` and ``from_params(cls, params)``. The
    abstract base requires them; ``{}`` / ``cls(**params)`` is fine. Omit them
    and the class cannot be instantiated at all.

WORKFLOW (run from the workspace root):
  python dataset/solver_backend.py --bands      # which wavelengths are scored
  python dataset/score_func.py --explain      # what you are optimising
  python dataset/hcf_validate.py --rules      # the constraints you must satisfy
  python dataset/fem_geometry.py --explain    # how your geometry becomes a FEM mesh
  python dataset/hcf_validate.py              # check this design (instant, no solve)
  python dataset/hcf_plot.py                  # look at it before paying for a solve
  python dataset/hcf_evaluate.py              # simulate -> Final Validation Score

BUILD ORDER MATTERS: unmarked space is GLASS. Add the air core FIRST, then punch
glass walls on top — later elements win where they overlap. Without an explicit
air core there is no guided mode and the evaluation fails.

GEOMETRY REACHES THE MESHER NATIVELY: a Circle stays an exact arc and a thin
Ring wall is resolved through its thickness by conforming sub-layers, so curved
walls are exact and cheap. Polygon vertices are sent literally and get no wall
layering, which makes them the expensive way to draw a membrane. Run
``python dataset/fem_geometry.py --explain`` before designing anything
non-circular, and ``--dump`` to see the mesh size of a design.
"""

import math

from hcf_geometry import Circle, HollowCoreFiber, Polygon, Ring, TopologyGenerator



class DiscoveredTopology(TopologyGenerator): 
    # TODO(variant): declare the design parameters.
    outer_radius: float = 0.0

    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)

    def generate(self) -> HollowCoreFiber:
        # TODO(variant): build the baseline fiber. Sketch of the contract:
        #     fiber = HollowCoreFiber(outer_radius=self.outer_radius)
        #     fiber.add_element(Circle(0, 0, clad_inner, material="air"))  # air FIRST
        #     ...  # then glass Ring / Polygon walls on top
        #     return fiber
        # The cladding from clad_inner out to outer_radius is glass by default —
        # do not add a separate jacket element.
        raise NotImplementedError("topology_algorithm skeleton is not implemented yet")

    def to_params(self):
        # TODO(variant): return the design parameters.
        return {"topology": "discovered", "params": {}}

    @classmethod
    def from_params(cls, params):
        return cls(**params)
