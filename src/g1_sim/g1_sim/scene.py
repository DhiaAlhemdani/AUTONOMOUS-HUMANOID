"""Known mapping scene geometry in the MuJoCo world/ground-truth odom frame.

Boxes are axis-aligned and described by center and half extents, in metres.
"""

MAPPING_BOXES = (
    ('mapping_box_left', (2.0, 0.65, 0.5), (0.3, 0.3, 0.5), (0.8, 0.2, 0.1, 1)),
    ('mapping_box_right', (2.5, -0.75, 0.7), (0.3, 0.3, 0.7), (0.1, 0.3, 0.8, 1)),
    ('mapping_wall', (4.0, 0.0, 1.0), (0.1, 3.0, 1.0), (0.65, 0.65, 0.65, 1)),
)
