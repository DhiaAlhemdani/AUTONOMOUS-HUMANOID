"""ROS 2 bridge for the G1 simulation; never connects to robot hardware."""

import os
from contextlib import nullcontext

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped, TransformStamped
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import CameraInfo, Image, Imu, JointState
from tf2_ros import TransformBroadcaster
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy
from visualization_msgs.msg import Marker, MarkerArray
from std_msgs.msg import String

from .pose_math import relative_pose

from .simulation import G1Simulation


class G1SimNode(Node):
    def __init__(self, *, parameter_overrides=None):
        super().__init__('g1_sim', parameter_overrides=parameter_overrides)
        self.declare_parameter('model_path', os.environ.get(
            'G1_MODEL_PATH', '/opt/humanoid/models/unitree_g1/scene.xml'))
        path = self.get_parameter('model_path').value
        self.declare_parameter('enable_sensors', False)
        self.declare_parameter('motion_mode', 'physics')
        self.declare_parameter('odometry_source', 'ground_truth')
        self.declare_parameter('vo_textures', True)
        self.odometry_source = self.get_parameter('odometry_source').value
        if self.odometry_source not in ('ground_truth', 'visual'):
            raise ValueError('odometry_source must be ground_truth or visual')
        self.sensors_enabled = self.get_parameter('enable_sensors').value
        motion_mode = self.get_parameter('motion_mode').value
        if self.odometry_source == 'visual' and (not self.sensors_enabled or motion_mode != 'kinematic_sweep'):
            raise ValueError('Visual odometry currently requires a sensor-enabled kinematic sweep')
        self.sim = G1Simulation(path, with_sensors=self.sensors_enabled, motion_mode=motion_mode,
                                sweep_delay=5.0 if self.odometry_source == 'visual' else 0.0,
                                textured_scene=(self.odometry_source == 'visual'
                                                and self.get_parameter('vo_textures').value))
        self.declare_parameter('publish_robot_visuals', False)
        self.robot_visuals = None
        self.visual_pub = None
        if self.get_parameter('publish_robot_visuals').value:
            if not self.sensors_enabled:
                raise ValueError('Robot visuals need sensor ground-truth TF; enable_sensors must be true')
            from .robot_visual import RobotVisuals
            self.robot_visuals = RobotVisuals(self.sim, path)
            qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL)
            self.visual_pub = self.create_publisher(MarkerArray, '/g1/visual_markers', qos)
        self.sweep_finished = False
        self.sensors = None
        self.tick_count = 0
        if self.sensors_enabled:
            from .sensors import G1Sensors
            self.sensors = G1Sensors(self.sim)
            self.tf_pub = TransformBroadcaster(self)
            # No IMU is published for a kinematic sweep: its derivatives are not physical.
            self.imu_pub = (self.create_publisher(Imu, '/g1/imu', 10)
                            if self.sim.motion_mode == 'physics' else None)
            self.pose_pub = self.create_publisher(PoseStamped, '/g1/ground_truth/base_pose', 10)
            self.sample_pose_pub = (self.create_publisher(PoseStamped, '/g1/ground_truth/rgbd_pose', 50)
                                    if self.odometry_source == 'visual' else None)
            source_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                                    durability=DurabilityPolicy.TRANSIENT_LOCAL)
            self.source_pub = self.create_publisher(String, '/g1/odometry_source', source_qos)
            self.source_pub.publish(String(data=self.odometry_source))
            self.rgb_pub = self.create_publisher(Image, '/g1/camera/rgb/image_raw', 10)
            self.depth_pub = self.create_publisher(Image, '/g1/camera/depth/image_raw', 10)
            self.info_pub = self.create_publisher(CameraInfo, '/g1/camera/camera_info', 10)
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
        if self.sim.motion_mode == 'kinematic_sweep':
            self.get_logger().warn(
                'KINEMATIC MAPPING SWEEP: base pose is scripted, joints are frozen, '
                'joint commands and IMU are disabled; this is not walking.')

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
            samples = self.sensors.samples() if self.sensors else None
            self.tick_count += 1
            images = None
            visuals = (self.robot_visuals.snapshot()
                       if self.robot_visuals and self.tick_count % 20 == 0 else None)
            if visuals is not None and self.odometry_source == 'visual':
                base_pose = samples['base']
                visuals = [(geom, uri, rgba, scale, *relative_pose(base_pose, (position, quat)))
                           for geom, uri, rgba, scale, position, quat in visuals]
            if self.sensors and self.tick_count % 10 == 0:
                try:
                    images = self.sensors.render()
                except Exception as exc:
                    self.get_logger().error(
                        f'RGB-D rendering failed: {exc}. Check EGL/Mesa support.')
                    raise
        if (self.sim.motion_mode == 'kinematic_sweep' and not self.sweep_finished
                and self.sim.data.time >= self.sim.SWEEP_DURATION + self.sim.sweep_delay):
            self.sweep_finished = True
            self.get_logger().info('Kinematic mapping sweep completed; holding final pose.')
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
        if samples is not None:
            self.publish_sensors(clock.clock, samples, images)
        if visuals is not None:
            self.publish_visuals(clock.clock, visuals)

    def publish_visuals(self, stamp, visuals):
        markers = MarkerArray()
        for geom, uri, rgba, scale, position, quat in visuals:
            marker = Marker()
            marker.header.stamp = stamp
            marker.header.frame_id = 'base_link' if self.odometry_source == 'visual' else 'odom'
            # VO TF can lag behind simulator time. RViz resolves a frame-locked
            # marker with the latest available transform, not the future stamp.
            marker.frame_locked = self.odometry_source == 'visual'
            marker.ns = 'g1_visual'
            marker.id = geom
            marker.type = Marker.MESH_RESOURCE
            marker.action = Marker.ADD
            marker.mesh_resource = uri
            marker.pose.position.x, marker.pose.position.y, marker.pose.position.z = map(float, position)
            marker.pose.orientation.w, marker.pose.orientation.x, marker.pose.orientation.y, marker.pose.orientation.z = map(float, quat)
            marker.scale.x, marker.scale.y, marker.scale.z = map(float, scale)
            marker.color.r, marker.color.g, marker.color.b, marker.color.a = map(float, rgba)
            markers.markers.append(marker)
        self.visual_pub.publish(markers)

    @staticmethod
    def transform(stamp, child, pose, parent='odom'):
        position, quaternion = pose
        msg = TransformStamped()
        msg.header.stamp = stamp
        msg.header.frame_id = parent
        msg.child_frame_id = child
        msg.transform.translation.x, msg.transform.translation.y, msg.transform.translation.z = map(float, position)
        msg.transform.rotation.w, msg.transform.rotation.x, msg.transform.rotation.y, msg.transform.rotation.z = map(float, quaternion)
        return msg

    def publish_sensors(self, stamp, samples, images):
        if self.odometry_source == 'visual':
            # No ground-truth world->base TF is exposed to visual odometry.
            # These are the simulated articulated sensor extrinsics in base_link.
            transforms = [
                self.transform(stamp, 'imu_link', relative_pose(samples['base'], samples['imu']), 'base_link'),
                self.transform(stamp, 'camera_optical_frame', relative_pose(samples['base'], samples['camera']), 'base_link'),
            ]
        else:
            transforms = [
                self.transform(stamp, 'base_link', samples['base']),
                self.transform(stamp, 'imu_link', samples['imu']),
                self.transform(stamp, 'camera_optical_frame', samples['camera']),
            ]
        self.tf_pub.sendTransform(transforms)
        pose = PoseStamped()
        pose.header.stamp = stamp
        pose.header.frame_id = 'ground_truth' if self.odometry_source == 'visual' else 'odom'
        position, quaternion = samples['base']
        pose.pose.position.x, pose.pose.position.y, pose.pose.position.z = map(float, position)
        pose.pose.orientation.w, pose.pose.orientation.x, pose.pose.orientation.y, pose.pose.orientation.z = map(float, quaternion)
        self.pose_pub.publish(pose)
        if images is not None and self.sample_pose_pub is not None:
            self.sample_pose_pub.publish(pose)
        if self.imu_pub is not None:
            imu = Imu()
            imu.header.stamp = stamp
            imu.header.frame_id = 'imu_link'
            # MuJoCo provides gyro and accelerometer, not a fused orientation estimate.
            imu.orientation_covariance[0] = -1.0
            imu.angular_velocity.x, imu.angular_velocity.y, imu.angular_velocity.z = map(float, samples['gyro'])
            imu.linear_acceleration.x, imu.linear_acceleration.y, imu.linear_acceleration.z = map(float, samples['accel'])
            self.imu_pub.publish(imu)
        if images is None:
            return
        rgb, depth = images
        width, height = self.sensors.WIDTH, self.sensors.HEIGHT
        rgb_msg = Image()
        rgb_msg.header.stamp = stamp
        rgb_msg.header.frame_id = 'camera_optical_frame'
        rgb_msg.width, rgb_msg.height, rgb_msg.encoding, rgb_msg.step = width, height, 'rgb8', width * 3
        rgb_msg.data = rgb.tobytes()
        depth_msg = Image()
        depth_msg.header = rgb_msg.header
        depth_msg.width, depth_msg.height, depth_msg.encoding, depth_msg.step = width, height, '32FC1', width * 4
        depth_msg.is_bigendian = 0
        depth_msg.data = depth.tobytes()
        fx, fy, cx, cy = self.sensors.camera_intrinsics()
        info = CameraInfo()
        info.header = rgb_msg.header
        info.width, info.height = width, height
        info.distortion_model = 'plumb_bob'
        info.d = [0.0] * 5
        info.k = [fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0]
        info.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        info.p = [fx, 0.0, cx, 0.0, 0.0, fy, cy, 0.0, 0.0, 0.0, 1.0, 0.0]
        self.info_pub.publish(info)
        self.rgb_pub.publish(rgb_msg)
        self.depth_pub.publish(depth_msg)

    def destroy_node(self):
        if self.sensors is not None:
            self.sensors.close()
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
