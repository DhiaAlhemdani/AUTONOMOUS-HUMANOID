"""Validate the optional map viewer's config and installed resource."""

from pathlib import Path
import unittest

import yaml

SOURCE = Path(__file__).resolve().parent.parent / 'src/g1_sim/rviz/mapping.rviz'


class RvizConfigurationTest(unittest.TestCase):
    def test_map_viewer_topics_frames_and_qos(self):
        config = yaml.safe_load(SOURCE.read_text())
        manager = config['Visualization Manager']
        self.assertEqual(manager['Global Options']['Fixed Frame'], 'map')
        displays = {display['Name']: display for display in manager['Displays']}
        self.assertEqual(displays['Occupancy Grid']['Class'], 'rviz_default_plugins/Map')
        self.assertEqual(displays['Assembled Map Cloud']['Class'], 'rviz_default_plugins/PointCloud2')
        self.assertEqual(displays['G1 Visual Model']['Class'], 'rviz_default_plugins/MarkerArray')
        self.assertEqual(displays['Current Multi-LiDAR Scan']['Topic']['Value'], '/g1/lidar/combined')
        self.assertFalse(displays['Current Multi-LiDAR Scan']['Enabled'])
        for name, topic in [('Occupancy Grid', '/rtabmap/map'),
                            ('Assembled Map Cloud', '/rtabmap/cloud_map'),
                            ('G1 Visual Model', '/g1/visual_markers')]:
            display = displays[name]
            self.assertTrue(display['Enabled'])
            self.assertEqual(display['Topic']['Value'], topic)
            self.assertEqual(display['Topic']['Reliability Policy'], 'Reliable')
            self.assertEqual(display['Topic']['Durability Policy'], 'Transient Local')

    def test_config_is_installed_in_ros_workspace(self):
        try:
            from ament_index_python.packages import get_package_share_directory
        except ImportError:
            self.skipTest('ROS workspace not available')
        installed = Path(get_package_share_directory('g1_sim')) / 'rviz/mapping.rviz'
        self.assertTrue(installed.is_file(), f'RViz config missing: {installed}')
        self.assertEqual(yaml.safe_load(installed.read_text()), yaml.safe_load(SOURCE.read_text()))
