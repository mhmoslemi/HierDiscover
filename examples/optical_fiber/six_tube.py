"""Six-tube geometry example; optical performance has not been evaluated."""

import math
from hcf_geometry import Circle, HollowCoreFiber, Polygon, Ring, TopologyGenerator

# Circle(cx, cy, r, material="air" or "glass")
# Ring(cx, cy, r_inner, r_outer, material="glass")
# Polygon(vertices=[(x, y), ...], material="air" or "glass")
# Later elements overwrite earlier material where they overlap.
# Unpainted space is glass, including the outer jacket.
# This example shows a six-tube geometry; its physical score is not assumed.

class DiscoveredTopology(TopologyGenerator):
    def generate(self) -> HollowCoreFiber:
        fiber = HollowCoreFiber(outer_radius=40.0)
        fiber.add_element(Circle(0.0, 0.0, 34.75, material="air"))
        for index in range(6):
            angle = 2.0 * math.pi * index / 6
            fiber.add_element(Ring(
                24.58 * math.cos(angle), 24.58 * math.sin(angle),
                9.8, 10.17, material="glass",
            ))
        return fiber

    def to_params(self) -> dict:
        return {}

    @classmethod
    def from_params(cls, params):
        return cls(**params)
