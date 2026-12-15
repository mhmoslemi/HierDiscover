"""Circular fits to the SEM cross-section in Petrovich et al., Fig. 1a."""

from hcf_geometry import Circle, HollowCoreFiber, Ring, TopologyGenerator


# Native embedded SEM pixels. Tuples are center x, center y, wall centerline
# radius and apparent wall width. Each group is ordered outer to inner.
SEM_TUBES = (
    ((303.313, 94.498, 95.777, 2.7), (304.553, 80.679, 72.013, 2.6), (309.626, 30.447, 23.488, 2.3)),
    ((474.249, 237.535, 96.121, 2.6), (490.292, 244.276, 75.414, 2.4), (540.313, 227.000, 23.126, 2.2)),
    ((390.974, 444.813, 98.791, 2.6), (396.218, 457.476, 75.800, 2.4), (424.557, 501.011, 26.266, 2.0)),
    ((166.204, 427.576, 96.463, 2.9), (159.075, 440.074, 75.064, 2.6), (125.077, 479.286, 25.630, 2.2)),
    ((113.223, 214.839, 98.102, 2.9), (100.569, 209.370, 76.388, 2.6), (50.380, 188.807, 25.619, 2.3)),
)
SEM_JACKET = (289.815, 286.018, 271.834)
UM_PER_PIXEL = 0.16083
JACKET_MARGIN_UM = 7.5
# The SEM walls are only 2-3 pixels wide and read thin. Every SEM wall is scaled
# by one factor, which keeps the measured layer ratios. At 1.15 (outer ~0.51 um)
# S81 matched the second window, but its first-window CL minimum sat at ~1450 nm
# against the published ~1600 nm. The edge rise at 1250 nm matched the published
# curve at ~1370 nm. Both point to walls ~10% thicker: 1.26 gives outer ~0.55,
# middle ~0.51 and inner ~0.45 um, within the paper's "5-20%" spread around
# 500 nm. The cost: the second window's 840 nm cut-off moves red, out of range.
WALL_SCALE = 1.26


class DiscoveredTopology(TopologyGenerator):
    """Five unequal DNANF tube groups in the fitted air–jacket boundary."""

    wall_scale: float = WALL_SCALE

    def __init__(self, wall_scale: float = WALL_SCALE):
        self.wall_scale = wall_scale

    def to_params(self):
        return {"topology": "natphot2025_fig1_sem_dnanf",
                "params": {"wall_scale": self.wall_scale}}

    @classmethod
    def from_params(cls, params):
        values = params.get("params", params) if params else {}
        return cls(**values)

    def generate(self) -> HollowCoreFiber:
        origin_x, origin_y, jacket_pixels = SEM_JACKET
        jacket_radius = jacket_pixels * UM_PER_PIXEL
        fiber = HollowCoreFiber(outer_radius=jacket_radius + JACKET_MARGIN_UM)
        fiber.name = "Nature Photonics 2025 Fig. 1 DNANF (SEM estimate)"
        fiber.add_element(Circle(0.0, 0.0, jacket_radius, material="air"))
        for group in SEM_TUBES:
            for x, y, wall_center, width in group:
                width *= self.wall_scale
                fiber.add_element(Ring(
                    (x - origin_x) * UM_PER_PIXEL, (origin_y - y) * UM_PER_PIXEL,
                    (wall_center - width / 2) * UM_PER_PIXEL,
                    (wall_center + width / 2) * UM_PER_PIXEL,
                    material="glass",
                ))
        return fiber
