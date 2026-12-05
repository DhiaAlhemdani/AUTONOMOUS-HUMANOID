"""Known mapping scene geometry in the MuJoCo world/ground-truth odom frame.

Boxes are axis-aligned and described by center and half extents, in metres.
"""

MAPPING_BOXES = (
    ('mapping_box_left', (2.0, 0.65, 0.5), (0.3, 0.3, 0.5), (0.8, 0.2, 0.1, 1)),
    ('mapping_box_right', (2.5, -0.75, 0.7), (0.3, 0.3, 0.7), (0.1, 0.3, 0.8, 1)),
    ('mapping_wall', (4.0, 0.0, 1.0), (0.1, 3.0, 1.0), (0.65, 0.65, 0.65, 1)),
)

# Opt-in synthetic high-contrast wall tiles for the SLAM fixture, not G1 hardware.
# They are thin, non-colliding visual/laser-visible geometry just in front of the
# existing wall; keep map-building and localization scenes identical.
SLAM_WALL_TILES = tuple(
    (f'slam_tile_{row}_{col}', (3.895, (col - 3.5) * 0.13, 0.85 + row * 0.13),
     (0.003, 0.065, 0.065),
     (0.92, 0.92, 0.92, 1) if ((row * 23 + col * 17 + row * col * 11) % 7 < 3) else (0.07, 0.07, 0.07, 1))
    for row in range(5) for col in range(8)
)
