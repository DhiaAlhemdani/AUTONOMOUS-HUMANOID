"""Experimental new simulated scene; dimensions in metres."""

# Names for the first three objects retain compatibility with the LiDAR
# coverage diagnostic. Their positions and dimensions are different.
MAPPING_BOXES = (
    ('mapping_box_left', (2.5, 1.8, 0.65), (0.35, 0.55, 0.65), (0.8, 0.2, 0.1, 1)),
    ('mapping_box_right', (2.2, -2.0, 0.9), (0.55, 0.35, 0.9), (0.1, 0.3, 0.8, 1)),
    ('mapping_wall', (6.6, -0.7, 1.25), (0.12, 2.1, 1.25), (0.65, 0.65, 0.65, 1)),
    ('unseen_north_wall', (3.5, 4.6, 1.1), (2.2, 0.14, 1.1), (0.5, 0.7, 0.5, 1)),
    ('unseen_block_a', (7.7, 3.5, 0.85), (0.55, 0.42, 0.85), (0.7, 0.5, 0.2, 1)),
    ('unseen_block_b', (9.4, -3.8, 1.3), (0.35, 0.7, 1.3), (0.3, 0.6, 0.8, 1)),
    ('unseen_block_c', (-2.8, 3.2, 1.05), (0.55, 0.32, 1.05), (0.7, 0.3, 0.6, 1)),
    ('unseen_south_wall', (3.5, -5.3, 1.0), (1.5, 0.16, 1.0), (0.5, 0.6, 0.7, 1)),
)

SLAM_WALL_TILES = ()
FEATURE_RICH_BOXES = ()
