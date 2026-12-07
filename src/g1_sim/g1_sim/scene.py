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


# Opt-in, fixed, collidable geometric landmarks for the GLIM observability
# experiment. Y-facing faces complement the floor and the existing X-facing
# wall. Asymmetric sizes/spacing avoid an intentionally repetitive pattern.
# They are simulation-only, not a claim about real-world infrastructure.
FEATURE_RICH_BOXES = (
    ('feature_rich_1', (8.9, -3.0, 0.9), (0.50, 0.25, 0.9), (0.25, 0.72, 0.30, 1)),
    ('feature_rich_2', (9.1, -0.35, 1.1), (0.60, 0.30, 1.1), (0.75, 0.60, 0.15, 1)),
    ('feature_rich_3', (8.9, 2.6, 0.8), (0.45, 0.25, 0.8), (0.35, 0.70, 0.70, 1)),
    ('feature_rich_4', (8.1, 5.75, 1.0), (0.65, 0.25, 1.0), (0.70, 0.35, 0.65, 1)),
    ('feature_rich_5', (3.5, -5.9, 0.9), (0.65, 0.25, 0.9), (0.75, 0.45, 0.25, 1)),
    ('feature_rich_6', (0.5, 5.8, 0.75), (0.50, 0.25, 0.75), (0.35, 0.45, 0.75, 1)),
)
