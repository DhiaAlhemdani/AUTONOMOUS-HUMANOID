"""Exercise hold/release and disconnect behavior without ROS or a desktop."""
import importlib.util
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import MagicMock, patch

from g1_sim.control_state import HoldControl


class HoldControlTest(unittest.TestCase):
    def test_only_connected_hold_produces_bounded_commands(self):
        state = HoldControl()
        self.assertIsNone(state.command(.3, .2, True))
        self.assertFalse(state.press('forward', False))
        self.assertIsNone(state.command(.3, .2, True))
        for name, expected in [('forward', (1., 0., 0.)), ('backward', (-.5, 0., 0.)),
                               ('left', (1., 0., 1.)), ('right', (1., 0., -1.))]:
            self.assertTrue(state.press(name, True))
            self.assertEqual(state.command(99, 99, True), expected)
        state.stop()
        self.assertIsNone(state.command(.3, .1, True))
        with self.assertRaises(ValueError):
            state.press('unknown', True)

    def test_requested_speed_respects_asymmetric_policy_limits(self):
        state = HoldControl()
        for direction, expected in [('forward', 1.), ('left', 1.), ('right', 1.), ('backward', -.5)]:
            state.press(direction, True)
            self.assertEqual(state.command(1., .1, True)[0], expected)
            self.assertEqual(state.command(9., .1, True)[0], expected)
        state.press('backward', True)
        self.assertEqual(state.command(.25, .1, True), (-.25, 0., 0.))
        self.assertEqual(state.command(-1., .1, True), (0., 0., 0.))

    def test_disconnect_disarms_and_never_auto_resumes(self):
        state = HoldControl()
        state.press('forward', True)
        self.assertIsNone(state.command(.2, .1, False))
        self.assertIsNone(state.command(.2, .1, True))


def fake_module(**entries):
    return types.SimpleNamespace(**entries)


class PanelInteractionTest(unittest.TestCase):
    def setUp(self):
        mods = {'tkinter': fake_module(ttk=fake_module()),
                'rclpy': fake_module(spin_once=MagicMock()), 'rclpy.node': fake_module(Node=object),
                'rclpy.qos': fake_module(QoSProfile=object, DurabilityPolicy=object, ReliabilityPolicy=object),
                'geometry_msgs': fake_module(), 'geometry_msgs.msg': fake_module(Twist=object),
                'std_msgs': fake_module(), 'std_msgs.msg': fake_module(String=object)}
        self.modules = patch.dict(sys.modules, mods)
        self.modules.start()
        spec = importlib.util.spec_from_file_location('g1_sim.control_panel_test',
                    Path(__file__).resolve().parents[1] / 'src/g1_sim/g1_sim/control_panel.py')
        self.module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.module)
        self.node = MagicMock()
        self.node.pub.get_subscription_count.return_value = 1
        self.node.slam_status = None
        self.node.status_received_at = None
        self.panel = self.module.ControlPanel.__new__(self.module.ControlPanel)
        self.panel.node = self.node
        self.panel.root = MagicMock()
        self.panel.state = HoldControl()
        self.panel.speed = MagicMock(get=lambda: .25)
        self.panel.yaw = MagicMock(get=lambda: .15)
        self.panel.last_sent = 0.
        self.panel.closed = False
        for name in ('connection', 'output', 'speed_text', 'yaw_text', 'slam'):
            setattr(self.panel, name, MagicMock())

    def tearDown(self):
        self.modules.stop()

    def test_default_commands_are_conservative_but_user_adjustable(self):
        # Mars tuning from the working image: slower conservative defaults.
        self.assertEqual(self.module.DEFAULT_SPEED, 0.15)
        self.assertEqual(self.module.DEFAULT_YAW, 0.15)
        self.panel.state.press('left', True)
        self.assertEqual(self.panel.state.command(1., 1., True), (1., 0., 1.))

    def test_interrupt_requests_stop_when_context_is_live(self):
        root = MagicMock()
        root.mainloop.side_effect = KeyboardInterrupt
        self.module.rclpy.init = MagicMock()
        self.module.rclpy.ok = MagicMock(return_value=True)
        self.module.rclpy.shutdown = MagicMock()
        with patch.object(self.module, 'PanelNode', return_value=self.node), \
             patch.object(self.module.tk, 'Tk', return_value=root, create=True), \
             patch.object(self.module, 'ControlPanel'):
            self.module.main()
        self.node.publish_command.assert_called_once_with((0., 0., 0.))
        self.node.destroy_node.assert_called_once()
        self.module.rclpy.shutdown.assert_called_once()

    def test_interrupt_does_not_publish_after_ros_context_shutdown(self):
        root = MagicMock()
        root.mainloop.side_effect = KeyboardInterrupt
        self.module.rclpy.init = MagicMock()
        self.module.rclpy.ok = MagicMock(return_value=False)
        self.module.rclpy.shutdown = MagicMock()
        with patch.object(self.module, 'PanelNode', return_value=self.node), \
             patch.object(self.module.tk, 'Tk', return_value=root, create=True), \
             patch.object(self.module, 'ControlPanel'):
            self.module.main()
        self.node.publish_command.assert_not_called()
        self.node.destroy_node.assert_called_once()
        self.module.rclpy.shutdown.assert_not_called()

    def test_interrupt_publish_race_suppressed_only_when_shutdown(self):
        root = MagicMock()
        root.mainloop.side_effect = KeyboardInterrupt
        self.module.rclpy.init = MagicMock()
        self.module.rclpy.ok = MagicMock(side_effect=[True, False, False])
        self.module.rclpy.shutdown = MagicMock()
        self.node.publish_command.side_effect = RuntimeError('context invalid')
        with patch.object(self.module, 'PanelNode', return_value=self.node), \
             patch.object(self.module.tk, 'Tk', return_value=root, create=True), \
             patch.object(self.module, 'ControlPanel'):
            self.module.main()
        self.node.destroy_node.assert_called_once()

    def test_interrupt_publish_error_not_hidden_when_context_is_live(self):
        root = MagicMock()
        root.mainloop.side_effect = KeyboardInterrupt
        self.module.rclpy.init = MagicMock()
        self.module.rclpy.ok = MagicMock(return_value=True)
        self.module.rclpy.shutdown = MagicMock()
        self.node.publish_command.side_effect = RuntimeError('unexpected failure')
        with patch.object(self.module, 'PanelNode', return_value=self.node), \
             patch.object(self.module.tk, 'Tk', return_value=root, create=True), \
             patch.object(self.module, 'ControlPanel'):
            with self.assertRaisesRegex(RuntimeError, 'unexpected failure'):
                self.module.main()
        self.node.destroy_node.assert_called_once()
        self.module.rclpy.shutdown.assert_called_once()

    def test_press_loop_release_and_idle_does_not_keep_publishing(self):
        self.panel.press('left')
        self.node.publish_command.assert_called_with((.25, 0., .15))
        self.panel.last_sent = 0
        self.panel.loop()
        self.assertEqual(self.node.publish_command.call_count, 2)
        self.panel.release()
        self.node.publish_command.assert_called_with((0., 0., 0.))
        self.panel.loop()
        self.assertEqual(self.node.publish_command.call_count, 3)

    def test_leave_focus_loss_disconnect_and_close_stop(self):
        self.panel.press('forward')
        self.panel.leave()
        self.node.publish_command.assert_called_with((0., 0., 0.))
        self.panel.press('forward')
        self.panel.root.focus_get.return_value = None
        self.panel.check_focus()
        self.node.publish_command.assert_called_with((0., 0., 0.))
        self.panel.press('forward')
        self.node.pub.get_subscription_count.return_value = 0
        self.panel.loop()
        self.node.publish_command.assert_called_with((0., 0., 0.))
        self.assertIsNone(self.panel.state.active)
        self.node.pub.get_subscription_count.return_value = 1
        self.panel.loop()
        self.assertIsNone(self.panel.state.active)
        self.panel.close()
        self.node.publish_command.assert_called_with((0., 0., 0.))
        self.panel.root.destroy.assert_called_once()

    def test_tracking_status_cannot_hide_a_loss_or_stale_info(self):
        import time
        self.node.slam_status = {'odometry_mode': 'icp', 'icp_lost': True, 'icp_info_wall_age_s': .1}
        self.node.status_received_at = time.monotonic()
        self.panel.loop()
        self.assertIn('ICP LOST', self.panel.slam.config.call_args.kwargs['text'])
        self.node.slam_status['icp_info_wall_age_s'] = 10.
        self.panel.loop()
        self.assertIn('unknown or stale', self.panel.slam.config.call_args.kwargs['text'])
        self.node.slam_status.update(icp_lost=False, icp_info_wall_age_s=.1)
        self.panel.loop()
        self.assertIn('accuracy unverified', self.panel.slam.config.call_args.kwargs['text'])

    def test_kiss_reports_unknown_accuracy_and_stale_stream(self):
        import time
        self.node.slam_status = {'odometry_mode': 'kiss', 'odometry_wall_age_s': .1}
        self.node.status_received_at = time.monotonic()
        self.panel.loop()
        self.assertIn('tracking/accuracy unknown', self.panel.slam.config.call_args.kwargs['text'])
        self.node.slam_status['kiss_diagnostics'] = {'warning_latched': 'implausible_odometry_increment'}
        self.panel.loop()
        self.assertIn('KISS warning:', self.panel.slam.config.call_args.kwargs['text'])
        self.node.slam_status['odometry_wall_age_s'] = 10.
        self.panel.loop()
        self.assertIn('missing or stale', self.panel.slam.config.call_args.kwargs['text'])

    def test_disconnected_press_never_sends_motion(self):
        self.node.pub.get_subscription_count.return_value = 0
        self.panel.press('forward')
        self.node.publish_command.assert_not_called()
        self.assertIsNone(self.panel.state.active)


if __name__ == '__main__':
    unittest.main()
