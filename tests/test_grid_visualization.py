"""Display-grid offset must not modify navigation data or the source message."""
from types import SimpleNamespace
import unittest

from g1_sim.grid_visualization import floor_display_copy


def grid(frame='map', z=0.):
    return SimpleNamespace(header=SimpleNamespace(frame_id=frame, stamp=123),
                           info=SimpleNamespace(origin=SimpleNamespace(position=SimpleNamespace(x=2., y=3., z=z),
                                                                       orientation=SimpleNamespace(w=1.)),
                                                resolution=.05, width=2, height=2),
                           data=[-1, 0, 20, 100])


class GridDisplayTest(unittest.TestCase):
    def test_copies_grid_without_modifying_source_or_occupancy(self):
        source = grid(z=.1)
        result = floor_display_copy(source, -.834)
        self.assertAlmostEqual(result.info.origin.position.z, -.734)
        self.assertEqual(source.info.origin.position.z, .1)
        self.assertEqual(result.data, source.data)
        self.assertEqual(result.header.frame_id, 'map')
        self.assertEqual(result.header.stamp, 123)
        self.assertEqual(result.info.origin.position.x, 2.)
        self.assertEqual(result.info.origin.position.y, 3.)
        result.data[0] = 99
        self.assertEqual(source.data[0], -1)

    def test_rejects_unknown_frame_and_nonfinite_values(self):
        for message, offset in [(grid(frame='odom'), -.8), (grid(z=float('nan')), -.8), (grid(), float('inf'))]:
            with self.assertRaises(ValueError):
                floor_display_copy(message, offset)


if __name__ == '__main__':
    unittest.main()
