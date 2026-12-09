"""Make a display-only copy of a 2-D map at an approximate floor height."""
from copy import deepcopy
import math


def floor_display_copy(grid, offset_z):
    """Shift only display metadata; preserve the source and all occupancy cells.

    The caller supplies an assumed map-frame floor offset. This is not a floor
    estimate, a correction of SLAM, or a map suitable for navigation.
    """
    if grid.header.frame_id != 'map':
        raise ValueError('Expected occupancy grid in map frame')
    if not math.isfinite(offset_z) or not math.isfinite(grid.info.origin.position.z):
        raise ValueError('Grid display height must be finite')
    result = deepcopy(grid)
    result.info.origin.position.z += offset_z
    return result
