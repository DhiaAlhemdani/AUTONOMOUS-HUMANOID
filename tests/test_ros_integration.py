"""Exercise the ROS 2 topic interface and command callback in one executor."""

import time
import unittest

import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import JointState

from g1_sim.node import G1SimNode


class RosIntegrationTest(unittest.TestCase):
    def test_joint_state_clock_and_position_command(self):
        rclpy.init()
        sim_node = None
        client = None
        executor = SingleThreadedExecutor()
        try:
            sim_node = G1SimNode()
            client = Node('g1_integration_test')
            states, clocks = [], []
            client.create_subscription(JointState, '/joint_states', states.append, 10)
            client.create_subscription(Clock, '/clock', clocks.append, 10)
            publisher = client.create_publisher(
                JointState, '/g1_sim/joint_position_commands', 10)
            executor.add_node(sim_node)
            executor.add_node(client)
            deadline = time.monotonic() + 20
            while time.monotonic() < deadline and (
                not states or not clocks or publisher.get_subscription_count() < 1
            ):
                executor.spin_once(timeout_sec=0.1)
            self.assertTrue(states, 'No joint states received')
            self.assertTrue(clocks, 'No simulation clock received')
            self.assertEqual(len(states[-1].name), 29)
            self.assertEqual(len(states[-1].position), 29)
            self.assertEqual(len(states[-1].velocity), 29)
            self.assertGreater(publisher.get_subscription_count(), 0)
            command = JointState()
            command.name = ['left_elbow_joint']
            command.position = [0.8]
            actuator = sim_node.sim.actuator_indices['left_elbow_joint']
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline and abs(sim_node.sim.data.ctrl[actuator] - 0.8) > 1e-8:
                publisher.publish(command)
                executor.spin_once(timeout_sec=0.1)
            self.assertAlmostEqual(sim_node.sim.data.ctrl[actuator], 0.8)
        finally:
            executor.shutdown()
            if client is not None:
                client.destroy_node()
            if sim_node is not None:
                sim_node.destroy_node()
            rclpy.shutdown()


if __name__ == '__main__':
    unittest.main()
