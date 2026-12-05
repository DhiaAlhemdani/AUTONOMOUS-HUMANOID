"""ICP loss transitions are reported without ROS or resetting odometry."""
import importlib.util
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import MagicMock, patch

from g1_sim.slam_status import SlamStatus
from g1_sim.icp_diagnostics import IcpDiagnostics
from g1_sim.kiss_diagnostics import KissDiagnostics


def module(**items):
    return types.SimpleNamespace(**items)


class SlamMonitorLogicTest(unittest.TestCase):
    def setUp(self):
        stubs = {'rclpy': module(), 'rclpy.node': module(Node=object),
                 'rclpy.qos': module(QoSProfile=object, DurabilityPolicy=object, ReliabilityPolicy=object),
                 'rtabmap_msgs': module(), 'rtabmap_msgs.msg': module(Info=object, MapGraph=object, OdomInfo=object),
                 'std_msgs': module(), 'std_msgs.msg': module(String=object),
                 'sensor_msgs': module(), 'sensor_msgs.msg': module(PointCloud2=object),
                 'nav_msgs': module(), 'nav_msgs.msg': module(Odometry=object),
                 'tf2_msgs': module(), 'tf2_msgs.msg': module(TFMessage=object)}
        self.patcher = patch.dict(sys.modules, stubs)
        self.patcher.start()
        path = Path(__file__).resolve().parents[1] / 'src/g1_sim/g1_sim/slam_monitor.py'
        spec = importlib.util.spec_from_file_location('g1_sim.slam_monitor_stub', path)
        self.module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.module)
        self.node = self.module.SlamMonitor.__new__(self.module.SlamMonitor)
        self.node.stats = SlamStatus('mapping', '/data/map.db', 'icp')
        self.node.last_icp_wall = None
        self.node.last_odom_wall = None
        self.node.icp_diagnostics = IcpDiagnostics()
        self.node.kiss_diagnostics = KissDiagnostics()
        self.logger = MagicMock()
        self.node.get_logger = lambda: self.logger
        self.node.report = MagicMock()

    def tearDown(self):
        self.patcher.stop()

    def test_kiss_odom_freshness_is_not_tracking_confidence(self):
        msg = module(header=module(frame_id='odom', stamp=module(sec=1, nanosec=0)), child_frame_id='g1_tracking_link',
                     pose=module(pose=module(position=module(x=0., y=0., z=0.),
                                             orientation=module(x=0., y=0., z=0., w=1.))))
        with patch.object(self.module.time, 'monotonic', return_value=42.):
            self.node.on_kiss_odom(msg)
        self.assertEqual(self.node.last_odom_wall, 42.)
        msg.pose.pose.orientation.w = 0.
        with patch.object(self.module.time, 'monotonic', return_value=50.):
            self.node.on_kiss_odom(msg)
        self.assertEqual(self.node.last_odom_wall, 42.)
        self.assertIsNone(self.node.stats.icp_lost)

    def test_kiss_sparse_cloud_warns_and_is_latched(self):
        self.node.stats.odometry_mode = 'kiss'
        msg = module(header=module(frame_id='g1_tracking_link', stamp=module(sec=1, nanosec=0)),
                     width=0, height=1, fields=[], is_bigendian=False, point_step=12, data=b'')
        self.node.on_kiss_cloud(msg)
        self.assertEqual(self.node.kiss_diagnostics.warning, 'sparse_input_cloud')
        self.assertIn('G1_KISS_DIAGNOSTIC_EVENT', self.logger.warn.call_args_list[0].args[0])
        self.node.report.assert_called_once()
        self.node.on_kiss_cloud(msg)
        self.node.report.assert_called_once()

    def test_cloud_and_tracking_tf_are_observed_without_an_estimate(self):
        stamp = types.SimpleNamespace(sec=3, nanosec=500000000)
        cloud = types.SimpleNamespace(header=types.SimpleNamespace(stamp=stamp, frame_id='g1_tracking_link'),
                                      width=10, height=2)
        tf = types.SimpleNamespace(header=types.SimpleNamespace(stamp=stamp, frame_id='odom'),
                                   child_frame_id='g1_tracking_link')
        with patch.object(self.module.time, 'monotonic', return_value=42.):
            self.node.on_cloud(cloud)
            self.node.on_tf(types.SimpleNamespace(transforms=[tf]))
        self.assertEqual(self.node.icp_diagnostics.cloud['point_slots'], 20)
        self.assertEqual(self.node.icp_diagnostics.tracking_tf['stamp_s'], 3.5)
        self.assertTrue(self.node.stats.odom_tracking_seen)

    def test_warn_once_on_loss_and_warn_unverified_recovery(self):
        msg = types.SimpleNamespace(header=types.SimpleNamespace(stamp=types.SimpleNamespace(sec=719, nanosec=0)),
                                    lost=False, interval=.1)
        with patch.object(self.module.time, 'monotonic', return_value=42.):
            self.node.on_icp(msg)
            self.assertEqual(self.node.last_icp_wall, 42.)
            msg.lost, msg.interval = True, 634.
            self.node.on_icp(msg)
            self.node.on_icp(msg)
            self.assertEqual(self.logger.warn.call_count, 2)
            self.assertIn('G1_ICP_LOSS_DIAGNOSTIC', self.logger.warn.call_args_list[0].args[0])
            self.assertIn('LOST', self.logger.warn.call_args.args[0])
            self.assertEqual(self.node.stats.icp_interval, 634.)
            msg.lost = False
            self.node.on_icp(msg)
        self.assertEqual(self.logger.warn.call_count, 3)
        self.assertIn('not verified', self.logger.warn.call_args.args[0])
        self.assertEqual(self.node.report.call_count, 3)


if __name__ == '__main__':
    unittest.main()
