"""ROS 2 bridge for the G1 simulation; never connects to robot hardware."""

import os
from contextlib import nullcontext

import rclpy
from rclpy.node import Node
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import JointState

from .simulation import G1Simulation


class G1SimNode(Node):
    def __init__(self, *, parameter_overrides=None):
        super().__init__('g1_sim', parameter_overrides=parameter_overrides)
        self.declare_parameter('model_path', os.environ.get(
            'G1_MODEL_PATH', '/opt/humanoid/models/unitree_g1/scene.xml'))
        path = self.get_parameter('model_path').value
        self.sim = G1Simulation(path)
        self.declare_parameter('viewer', False)
        self.viewer = None
        if self.get_parameter('viewer').value:
            # Only import the windowing backend when requested; headless stays default.
            import mujoco.viewer
            try:
                self.viewer = mujoco.viewer.launch_passive(self.sim.model, self.sim.data)
            except Exception as exc:
                raise RuntimeError(
                    'Cannot start the MuJoCo viewer. Check DISPLAY, X11 access, '
                    'and graphics support; see the README.') from exc
        # Five physics steps per 10 ms timer tick for the pinned 2 ms timestep.
        self.steps_per_tick = 5
        period = self.sim.model.opt.timestep * self.steps_per_tick
        self.joints_pub = self.create_publisher(JointState, '/joint_states', 10)
        self.clock_pub = self.create_publisher(Clock, '/clock', 10)
        self.create_subscription(
            JointState, '/g1_sim/joint_position_commands', self.on_command, 10)
        self.create_timer(period, self.tick)
        self.get_logger().info(
            f'Loaded G1 with {len(self.sim.names)} joints from {path}. '
            'Simulation only: no balance or safety controller is active.')

    def on_command(self, msg):
        try:
            with self.viewer.lock() if self.viewer else nullcontext():
                self.sim.set_positions(msg.name, msg.position)
        except (ValueError, TypeError) as exc:
            self.get_logger().warning(f'Ignoring invalid position command: {exc}')

    def tick(self):
        # The passive viewer runs on another thread; coordinate access to MjData.
        with self.viewer.lock() if self.viewer else nullcontext():
            self.sim.step(self.steps_per_tick)
            nanoseconds = int(round(self.sim.data.time * 1_000_000_000))
            positions, velocities = self.sim.state()
        if self.viewer:
            if self.viewer.is_running():
                self.viewer.sync()
            else:
                self.viewer.close()
                self.viewer = None
                self.get_logger().info('Viewer closed; simulation continues headless.')
        # Derive timestamps from the simulation, not from the host wall clock.
        clock = Clock()
        clock.clock.sec, clock.clock.nanosec = divmod(nanoseconds, 1_000_000_000)
        self.clock_pub.publish(clock)
        joints = JointState()
        joints.header.stamp = clock.clock
        joints.name = self.sim.names
        joints.position = positions.tolist()
        joints.velocity = velocities.tolist()
        self.joints_pub.publish(joints)

    def destroy_node(self):
        if self.viewer is not None:
            self.viewer.close()
            self.viewer = None
        return super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = G1SimNode()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
