"""ROS 2 bridge for the G1 simulation; never connects to robot hardware."""

import json
import os
import time
from contextlib import nullcontext

import numpy as np

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped, TransformStamped, Twist
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import CameraInfo, Image, Imu, JointState, PointCloud2, PointField
from std_msgs.msg import String
from tf2_ros import TransformBroadcaster
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy
from visualization_msgs.msg import Marker, MarkerArray

from .simulation import G1Simulation


class G1SimNode(Node):
    def __init__(self, *, parameter_overrides=None):
        super().__init__('g1_sim', parameter_overrides=parameter_overrides)
        self.declare_parameter('model_path', os.environ.get(
            'G1_MODEL_PATH', '/opt/humanoid/models/unitree_g1/scene.xml'))
        path = self.get_parameter('model_path').value
        self.declare_parameter('enable_sensors', False)
        self.declare_parameter('enable_rgbd', True)
        self.declare_parameter('motion_mode', 'physics')
        self.declare_parameter('locomotion', False)
        self.declare_parameter('velocity_command_timeout', 1.0)
        self.declare_parameter('physics_backend', os.environ.get('G1_PHYSICS_BACKEND', 'cpu'))
        self.declare_parameter('cuda_graph', False)
        self.declare_parameter('enable_multi_lidar', False)
        self.declare_parameter('sensor_fusion', False)
        self.declare_parameter('fusion_odometry', 'fused')
        self.declare_parameter('slam_landmarks', False)
        self.declare_parameter('feature_rich_fixture', False)
        self.declare_parameter('slam_start', 'origin')
        self.declare_parameter('fusion_ablation', False)
        self.declare_parameter('experiment_startup_barrier', False)
        self.declare_parameter('experiment_recording', False)
        self.declare_parameter('fixture_profile', 'straight')
        self.declare_parameter('imu_noise_profile', 'none')
        self.declare_parameter('imu_noise_seed', 17)
        self.sensors_enabled = self.get_parameter('enable_sensors').value
        self.rgbd_enabled = self.get_parameter('enable_rgbd').value
        motion_mode = self.get_parameter('motion_mode').value
        self.lidar_enabled = self.get_parameter('enable_multi_lidar').value
        self.sensor_fusion = self.get_parameter('sensor_fusion').value
        self.fusion_odometry = self.get_parameter('fusion_odometry').value
        if self.fusion_odometry not in ('fused', 'icp', 'kiss', 'external'):
            raise ValueError('Unknown fusion odometry mode')
        if not self.rgbd_enabled and not (self.sensors_enabled and self.sensor_fusion and self.lidar_enabled and self.fusion_odometry in ('kiss', 'external')):
            raise ValueError('Disabling RGB-D requires sensor fusion with KISS or external odometry and multi-LiDAR')
        self.fusion_ablation = self.get_parameter('fusion_ablation').value
        self.experiment_startup_barrier = self.get_parameter('experiment_startup_barrier').value
        self.experiment_recording = self.get_parameter('experiment_recording').value
        if self.experiment_recording and not self.experiment_startup_barrier:
            raise ValueError('Experiment recorder requires startup barrier')
        if self.experiment_startup_barrier and not self.fusion_ablation:
            raise ValueError('Startup barrier requires fusion ablation')
        self.fixture_profile = self.get_parameter('fixture_profile').value
        from .imu_noise import ImuNoise
        self.imu_noise = ImuNoise(self.get_parameter('imu_noise_profile').value,
                                  self.get_parameter('imu_noise_seed').value)
        if self.imu_noise.profile != 'none' and not self.sensor_fusion:
            raise ValueError('IMU noise experiment requires sensor_fusion')
        if self.fusion_ablation and self.fusion_odometry != 'fused':
            raise ValueError('Fusion ablation requires fused odometry')
        if self.fusion_ablation and not self.sensor_fusion:
            raise ValueError('Fusion ablation requires sensor_fusion')
        if self.sensor_fusion and (not self.sensors_enabled or not self.lidar_enabled or motion_mode not in ('physics', 'tethered_test')):
            raise ValueError('Sensor fusion requires sensors, multi-LiDAR and a physical mode; the kinematic sweep has no valid IMU')
        locomotion_enabled = self.get_parameter('locomotion').value
        from .locomotion import CommandWatchdog
        self.velocity_watchdog = CommandWatchdog(self.get_parameter('velocity_command_timeout').value)
        if os.environ.get('G1_PMT_POLICY'):
            # PMT was trained in the mjlab plant; default to its collision
            # geometry for PMT runs (explicit G1_PMT_COLLISION_PORT=0 opts out).
            os.environ.setdefault('G1_PMT_COLLISION_PORT', '1')
        self.sim = G1Simulation(path, with_sensors=self.sensors_enabled, motion_mode=motion_mode,
                                with_lidar=self.lidar_enabled, fixture_profile=self.fixture_profile,
                                slam_landmarks=self.get_parameter('slam_landmarks').value,
                                feature_rich_fixture=self.get_parameter('feature_rich_fixture').value,
                                slam_start=self.get_parameter('slam_start').value,
                                physics_backend=self.get_parameter('physics_backend').value, locomotion=locomotion_enabled,
                                cuda_graph=self.get_parameter('cuda_graph').value)
        self._setup_glim_vision()
        self.get_logger().info(f'G1_FEATURE_FIXTURE enabled={str(self.sim.feature_rich_fixture).lower()}; simulation-only, collidable landmarks')
        if self.sim.warp_physics is not None:
            gpu = self.sim.warp_physics
            self.get_logger().info(f'GPU_PHYSICS backend=warp_cuda device={gpu.device_name} name={gpu.description}; cuda_graph={gpu.cuda_graph is not None}; sensor mirror=cpu')
        else:
            self.get_logger().info('PHYSICS backend=cpu')
        self.lidars = None
        if self.lidar_enabled:
            from .lidar import MultiLidar
            self.lidars = MultiLidar(self.sim)
            self.lidar_pubs = {side: self.create_publisher(PointCloud2, f'/g1/lidar/{side}/points', 10)
                               for side in ('left', 'right')}
            self.lidar_combined_pub = self.create_publisher(PointCloud2, '/g1/lidar/combined', 10)
            if self.sensor_fusion:
                if self.rgbd_enabled:
                    self.fusion_cloud_pub = self.create_publisher(PointCloud2, '/g1/fusion/geometry', 10)
                if self.fusion_odometry in ('kiss', 'external'):
                    self.lidar_tracking_pub = self.create_publisher(PointCloud2, '/g1/fusion/lidar_geometry', 10)
                if self.fusion_ablation:
                    self.ablation_cloud_pubs = {name: self.create_publisher(PointCloud2, f'/g1/ablation/{name}/geometry', 10)
                                                for name in ('depth_only', 'lidar_only')}
            qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL)
            self.lidar_coverage_pub = self.create_publisher(String, '/g1/lidar/wall_coverage', qos)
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
                            if self.sim.motion_mode in ('physics', 'tethered_test') else None)
            self.pose_pub = self.create_publisher(PoseStamped, '/g1/ground_truth/base_pose', 10)
            if self.sensor_fusion:
                self.tracking_truth_pub = self.create_publisher(PoseStamped, '/g1/ground_truth/tracking_pose', 10)
                self.imu_truth_pub = self.create_publisher(PoseStamped, '/g1/ground_truth/imu_pose', 10)
            source_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                                    durability=DurabilityPolicy.TRANSIENT_LOCAL)
            self.source_pub = self.create_publisher(String, '/g1/odometry_source', source_qos)
            source = ({'icp': 'geometry_icp', 'kiss': 'kiss_icp', 'fused': 'sensor_fusion', 'external': 'external_odometry'}[self.fusion_odometry]
                      if self.sensor_fusion else 'ground_truth')
            self.source_pub.publish(String(data=source))
            if self.sensor_fusion:
                self.test_config_pub = self.create_publisher(String, '/g1/fusion/test_config', source_qos)
                config = {'motion_mode': motion_mode, 'fixture_profile': self.fixture_profile,
                          'slam_landmarks': self.get_parameter('slam_landmarks').value,
                          'feature_rich_fixture': self.get_parameter('feature_rich_fixture').value,
                          'slam_start': self.get_parameter('slam_start').value,
                          'physics_backend': self.sim.physics_backend, 'locomotion': locomotion_enabled,
                          'imu_noise_profile': self.imu_noise.profile, 'imu_noise_seed': self.imu_noise.seed,
                          'gyro_noise_std_rad_s': self.imu_noise.gyro_sigma,
                          'accel_noise_std_m_s2': self.imu_noise.accel_sigma,
                          'gyro_covariance_diag': 0.0001, 'accel_covariance_diag': 0.01,
                          'noise_model': 'independent per-sample zero-mean Gaussian; no bias or random walk',
                          'covariance_note': 'fixed assumed covariance in both noise profiles',
                          'fusion_ablation': self.fusion_ablation, 'fusion_odometry': self.fusion_odometry,
                          'rgbd_enabled': self.rgbd_enabled,
                          'experiment_startup_barrier': self.experiment_startup_barrier,
                          'experiment_recording': self.experiment_recording}
                self.test_config_pub.publish(String(data=json.dumps(config)))
            self.rgb_pub = self.depth_pub = self.info_pub = None
            if self.rgbd_enabled:
                self.rgb_pub = self.create_publisher(Image, '/g1/camera/rgb/image_raw', 10)
                self.depth_pub = self.create_publisher(Image, '/g1/camera/depth/image_raw', 10)
                self.info_pub = self.create_publisher(CameraInfo, '/g1/camera/camera_info', 10)
            self.get_logger().info(f'RGB-D camera rendering and publication enabled: {self.rgbd_enabled}')
        self.declare_parameter('viewer', False)
        self.declare_parameter('viewer_max_fps', 0.0)
        self.declare_parameter('performance_logging', False)
        self.declare_parameter('physics_profiling', False)
        from .performance import ViewerRate, PerformanceMeter
        self.viewer_rate = ViewerRate(self.get_parameter('viewer_max_fps').value)
        profiling = self.get_parameter('physics_profiling').value
        if profiling:
            self.sim.enable_physics_profiling()
            self.get_logger().warn('Physics profiling enabled: CUDA events and timing instrumentation add overhead.')
        self.performance = PerformanceMeter(self.get_parameter('performance_logging').value or profiling, self.sim.data.time)
        self.viewer = None
        if self.get_parameter('viewer').value:
            # Only import the windowing backend when requested; headless stays default.
            import mujoco.viewer
            try:
                from .isolated_viewer import IsolatedViewer
                self.viewer = IsolatedViewer(
                    self.sim.model, self.sim.data,
                    self.get_parameter('viewer_max_fps').value,
                )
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
        if self.sim.locomotion is not None:
            self.create_subscription(Twist, '/g1/cmd_vel', self.on_velocity_command, 10)
            self.get_logger().warn('EXPERIMENTAL locomotion policy active: simulation only; /g1/cmd_vel requires a continuous command stream. High-speed commands and rough terrain remain unvalidated.')
        self.startup_readiness = None
        self._startup_last_check = self._startup_last_report = 0.0
        if self.experiment_startup_barrier:
            from .startup_readiness import StartupReadiness
            self.startup_readiness = StartupReadiness()
            startup_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                                     durability=DurabilityPolicy.TRANSIENT_LOCAL)
            self.startup_status_pub = self.create_publisher(String, '/g1/fusion/startup_status', startup_qos)
            self._publish_startup_status()
            self.get_logger().info('Fusion experiment: waiting for required ROS graph endpoints before stepping simulation')
        self.create_timer(period, self.tick)
        self.get_logger().info(
            f'Loaded G1 with {len(self.sim.names)} joints from {path}. '
            + ('Simulation only: experimental locomotion policy active; no safety controller.'
             if self.sim.locomotion is not None else 'Simulation only: no balance or safety controller is active.'))
        if self.sim.motion_mode == 'tethered_test':
            self.get_logger().warn('TETHERED TEST: a moving external fixture drives the pelvis; this is not walking or balance.')
        if self.sim.motion_mode == 'kinematic_sweep':
            self.get_logger().warn(
                'KINEMATIC MAPPING SWEEP: base pose is scripted, joints are frozen, '
                'joint commands and IMU are disabled; this is not walking.')

    # -- D4 GLIM vision: policy grid from GLIM aligned points --------------
    def _setup_glim_vision(self):
        """Wire the PMT policy's GLIM vision provider (env-opt-in).

        Enabled only with G1_PMT_VISION_SOURCE=glim AND an active PMT
        policy. Subscribes /glim_ros/aligned_points (accumulate) plus
        IMU poses on both sides to estimate the planar sim-world ->
        GLIM-frame alignment from the first stamp-matched pair.

        Topic types (glim_ros2 rviz_viewer, pinned dc567a1):
        /glim_ros/aligned_points is PointCloud2 in the "map" frame;
        /glim_ros/pose is PoseStamped (IMU pose in "map");
        /glim_ros/odom is nav_msgs/Odometry (IMU pose in "odom") --
        subscribing PoseStamped there never fires (and GLIM skips
        publishing odom entirely with no matching subscription).
        GLIM pose stamps are scan times, published after estimation
        lag, so pairing must search a buffered GT history by nearest
        stamp -- latest-vs-latest skew exceeds any tolerance forever.
        Until alignment + points exist the provider returns None
        (policy feeds blind scan).
        """
        if os.environ.get('G1_PMT_VISION_SOURCE', '').strip().lower() != 'glim':
            return
        if getattr(self.sim, 'pmt', None) is None:
            self.get_logger().warning(
                'G1_PMT_VISION_SOURCE=glim but no PMT policy is active; GLIM vision ignored')
            return
        from .glim_elevation import GlimVisionCache
        from nav_msgs.msg import Odometry
        self._glim_cache = GlimVisionCache()
        self._glim_gt_history = []       # (stamp_ns, pos, yaw), stamp-ordered
        self._glim_imu_poses = {}        # key -> (stamp_ns, pos, yaw) latest
        self._glim_bad_clouds = 0
        self._glim_points_seen = 0
        self._glim_pose_seen = {'map': 0, 'odom': 0}
        self._glim_best_skew_ms = None
        # Matched (glim_pos, glim_yaw, sim_pos, sim_yaw) pairs per key;
        # alignment is estimated from a set (motion-spanned) rather
        # than the single first pair, whose GLIM pose may still be
        # converging during estimator initialization.
        self._glim_pairs = {'map': [], 'odom': []}
        self._glim_pair_stamp = {'map': None, 'odom': None}
        self._glim_scan_calls = 0
        self.create_subscription(PointCloud2, '/glim_ros/aligned_points',
                                 self._on_glim_aligned_points, 10)
        self.create_subscription(PoseStamped, '/g1/ground_truth/imu_pose',
                                 self._on_gt_imu_pose, 10)
        self.create_subscription(Odometry, '/glim_ros/odom',
                                 self._on_glim_odom, 10)
        self.create_subscription(
            PoseStamped, '/glim_ros/pose',
            lambda m: self._on_glim_imu_pose('map', m.pose,
                                             stamp_ns=self._pose_stamp_ns(m)), 10)
        self.sim.pmt.glim_vision_provider = self._glim_vision_scan
        self.get_logger().info(
            'D4 GLIM vision enabled: policy grid from /glim_ros/aligned_points '
            'aligned via GT/GLIM IMU pose pair')

    @staticmethod
    def _pose_stamp_ns(msg):
        return int(msg.header.stamp.sec) * 1_000_000_000 + int(msg.header.stamp.nanosec)

    @staticmethod
    def _pose_pos_yaw(pose):
        from .glim_elevation import yaw_from_quat_wxyz
        p = pose.position
        q = pose.orientation
        return (np.array([p.x, p.y, p.z], dtype=np.float64),
                yaw_from_quat_wxyz([q.w, q.x, q.y, q.z]))

    def _on_glim_aligned_points(self, msg):
        from .glim_elevation import decode_pointcloud2_xyz
        xyz = decode_pointcloud2_xyz(msg)
        if xyz is None:
            self._glim_bad_clouds += 1
            if self._glim_bad_clouds == 1 or self._glim_bad_clouds % 100 == 0:
                self.get_logger().warning(
                    f'Rejected undecodable GLIM cloud #{self._glim_bad_clouds}')
            return
        if self._glim_points_seen == 0:
            self.get_logger().info(
                f'GLIM vision: aligned_points flowing (frame={msg.header.frame_id!r}, '
                f'first cloud {xyz.shape[0]} points)')
        self._glim_points_seen += 1
        self._glim_cache.add_points(xyz, msg.header.frame_id)
        self._try_set_glim_alignment()
        if (self._glim_cache.alignment is None
                and self._glim_points_seen % 1000 == 0):
            best = ('none yet' if self._glim_best_skew_ms is None
                    else f'{self._glim_best_skew_ms:.1f} ms')
            self.get_logger().warning(
                'GLIM vision alignment still pending: '
                f'points_msgs={self._glim_points_seen} '
                f'pose_msgs={self._glim_pose_seen} '
                f'gt buffered={len(self._glim_gt_history)} best_skew={best}')

    def _on_gt_imu_pose(self, msg):
        pos, yaw = self._pose_pos_yaw(msg.pose)
        self._glim_gt_history.append((self._pose_stamp_ns(msg), pos, yaw))
        # Prune to a 30 s stamp window (GLIM lag is well under this);
        # stamps arrive monotonic, so drop from the front.
        cutoff = self._glim_gt_history[-1][0] - 30_000_000_000
        while self._glim_gt_history and self._glim_gt_history[0][0] < cutoff:
            self._glim_gt_history.pop(0)
        self._try_set_glim_alignment()

    def _on_glim_odom(self, msg):
        self._on_glim_imu_pose('odom', msg.pose.pose,
                               stamp_ns=self._pose_stamp_ns(msg))

    def _on_glim_imu_pose(self, key, pose, stamp_ns):
        pos, yaw = self._pose_pos_yaw(pose)
        self._glim_imu_poses[key] = (int(stamp_ns), pos, yaw)
        self._glim_pose_seen[key] = self._glim_pose_seen.get(key, 0) + 1
        match = (self._glim_match(key)
                 if self._glim_cache.alignment is None else None)
        if match is not None and self._glim_pair_stamp.get(key) != int(stamp_ns):
            self._glim_pair_stamp[key] = int(stamp_ns)
            glim_pose, gt_pose, _skew_ms = match
            self._glim_pairs.setdefault(key, []).append(
                (glim_pose[1], glim_pose[2], gt_pose[1], gt_pose[2]))
        self._try_set_glim_alignment()

    def _glim_match(self, key):
        """Nearest-stamp GT partner for the latest GLIM pose of a key.

        Returns (glim_pose, gt_entry, skew_ms) with skew <= 50 ms,
        else None (best skew is tracked for diagnostics either way).
        """
        if not self._glim_gt_history:
            return None
        pair = self._glim_imu_poses.get(key)
        if pair is None:
            return None
        from .glim_elevation import nearest_stamp_index
        stamps = [h[0] for h in self._glim_gt_history]
        idx, skew_ns = nearest_stamp_index(stamps, pair[0])
        if idx is None:
            return None
        skew_ms = skew_ns / 1e6
        if self._glim_best_skew_ms is None or skew_ms < self._glim_best_skew_ms:
            self._glim_best_skew_ms = skew_ms
        if skew_ns > 50_000_000:
            return None
        return pair, self._glim_gt_history[idx], skew_ms

    def _try_set_glim_alignment(self):
        cache = getattr(self, '_glim_cache', None)
        if cache is None or cache.alignment is not None:
            return
        frame = cache.frame_id or ''
        keys = ['map', 'odom'] if 'map' in frame else ['odom', 'map']
        for key in keys:
            pairs = self._glim_pairs.get(key) or []
            if len(pairs) < 8:
                continue
            sim_xy = np.array([[q[2][0], q[2][1]] for q in pairs])
            span = float(np.hypot(*(sim_xy.max(axis=0) - sim_xy.min(axis=0))))
            if span < 0.3 and len(pairs) < 40:
                continue  # wait for motion excitation (or 40 pairs)
            from .glim_elevation import PlanarAlignment
            alignment = PlanarAlignment.from_pair_sets(
                [q[0] for q in pairs], [q[1] for q in pairs],
                [q[2] for q in pairs], [q[3] for q in pairs])
            cache.set_alignment(alignment)
            best = ('none yet' if self._glim_best_skew_ms is None
                    else f'{self._glim_best_skew_ms:.1f} ms')
            self.get_logger().info(
                f'GLIM vision alignment set (frame={cache.frame_id or key}, '
                f'pairs={len(pairs)}, span={span:.2f} m, best_skew={best}, '
                f'yaw_off={alignment.yaw_offset:.3f}, '
                f't=({alignment.tx:.3f}, {alignment.ty:.3f}, {alignment.tz:.3f}))')
            return

    def _glim_vision_scan(self, torso_pos_sim, torso_yaw_sim):
        cache = getattr(self, '_glim_cache', None)
        if cache is None or cache.alignment is None or cache.points.shape[0] == 0:
            return None
        from .glim_elevation import vision_from_points
        pos_g, yaw_g = cache.alignment.apply_pose(
            np.asarray(torso_pos_sim, dtype=np.float64), float(torso_yaw_sim))
        self._glim_scan_calls = getattr(self, '_glim_scan_calls', 0) + 1
        if self._glim_scan_calls % 100 == 0:
            # Keep only the local window the grid can see; an unpruned
            # 250k-point cache made every grid build (and cloud
            # concatenation) scan the full buffer -> RTF collapse.
            cache.prune_around(pos_g, 2.5)
        return vision_from_points(cache.points, pos_g, yaw_g)

    def on_command(self, msg):
        try:
            with nullcontext():
                self.sim.set_positions(msg.name, msg.position)
        except (ValueError, TypeError) as exc:
            self.get_logger().warning(f'Ignoring invalid position command: {exc}')

    def on_velocity_command(self, msg):
        try:
            unused = np.array([msg.linear.z, msg.angular.x, msg.angular.y])
            if not np.isfinite(unused).all() or np.any(unused != 0):
                raise ValueError('Only linear x/y and angular z are supported')
            with nullcontext():
                self.sim.set_velocity_command(msg.linear.x, msg.linear.y, msg.angular.z)
                self.velocity_watchdog.accepted(time.monotonic())
        except (ValueError, TypeError) as exc:
            self.get_logger().warning(f'Ignoring invalid velocity command: {exc}')

    def _publish_startup_status(self):
        self.startup_status_pub.publish(String(data=json.dumps(self.startup_readiness.status())))

    def _startup_ready(self):
        if self.startup_readiness is None or self.startup_readiness.state == 'ready':
            return True
        now = time.monotonic()
        if now - self._startup_last_check < 0.25:
            return False
        self._startup_last_check = now
        # robot_localization waits for nonzero ROS time before constructing its
        # topic endpoints. Publish a stationary bootstrap clock so those
        # endpoints can exist without stepping physics or publishing sensors.
        from .startup_readiness import BOOTSTRAP_CLOCK_NS
        bootstrap = Clock()
        bootstrap.clock.sec, bootstrap.clock.nanosec = divmod(BOOTSTRAP_CLOCK_NS, 1_000_000_000)
        self.clock_pub.publish(bootstrap)
        from rclpy.qos import qos_check_compatible, QoSCompatibility
        from .startup_readiness import missing_links
        def lookup(topic):
            return self.get_publishers_info_by_topic(topic), self.get_subscriptions_info_by_topic(topic)
        def compatible(pub, sub):
            return qos_check_compatible(pub.qos_profile, sub.qos_profile)[0] != QoSCompatibility.ERROR
        state = self.startup_readiness.update(now, missing_links(lookup, compatible, recorder=self.experiment_recording))
        if state != 'waiting' or now - self._startup_last_report >= 5.0:
            self._publish_startup_status()
            self._startup_last_report = now
        if state == 'failed':
            raise RuntimeError('Fusion experiment startup timeout; missing/incompatible links: ' +
                               ', '.join(self.startup_readiness.missing))
        if state == 'ready':
            self.get_logger().info('Fusion experiment ROS graph ready; starting simulation')
        return state == 'ready'

    def tick(self):
        if not self._startup_ready():
            return
        tick_started = time.perf_counter()
        # The passive viewer runs on another thread; coordinate access to MjData.
        with nullcontext():
            if self.sim.locomotion is not None and self.velocity_watchdog.expired(time.monotonic()):
                self.sim.set_velocity_command(0., 0., 0.)
                self.get_logger().info('Velocity command timed out; requesting zero velocity.')
            with self.performance.measure('physics_and_policy'):
                self.sim.step(self.steps_per_tick)
            with self.performance.measure('state_and_sensors'):
                nanoseconds = int(round(self.sim.data.time * 1_000_000_000))
                positions, velocities = self.sim.state()
                # WarpPhysics.step has already refreshed the host mirror.
                samples = (self.sensors.samples(refresh=self.sim.warp_physics is None)
                           if self.sensors else None)
            self.tick_count += 1
            images = None
            lidar_sample = None
            with self.performance.measure('visual_markers'):
                # Every 10 ms tick: a 5 Hz snapshot made the legs trail the
                # MuJoCo viewer by up to 200 ms of swing motion.
                visuals = self.robot_visuals.snapshot() if self.robot_visuals else None
            if self.sensors and self.tick_count % 10 == 0:
                if self.rgbd_enabled:
                    try:
                        with self.performance.measure('rgbd_render'):
                            images = self.sensors.render()
                    except Exception as exc:
                        self.get_logger().error(
                            f'RGB-D rendering failed: {exc}. Check EGL/Mesa support.')
                        raise
                if self.lidars:
                    with self.performance.measure('lidar_raycast'):
                        lidar_sample = self.lidars.sample()
        if (self.sim.motion_mode == 'kinematic_sweep' and not self.sweep_finished
                and self.sim.data.time >= self.sim.SWEEP_DURATION):
            self.sweep_finished = True
            self.get_logger().info('Kinematic mapping sweep completed; holding final pose.')
        if self.viewer:
            if self.viewer.is_running():
                if self.viewer_rate.due(time.monotonic()):
                    with self.performance.measure('viewer_snapshot'):
                        self.viewer.submit()
            else:
                self.viewer.close()
                self.viewer = None
                self.get_logger().info('Viewer closed; simulation continues headless.')
        with self.performance.measure('ros_publication'):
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
                self.publish_sensors(clock.clock, samples, images, lidar_sample)
            if visuals is not None:
                self.publish_visuals(clock.clock, visuals, samples['torso'] if samples else None)
        report = self.performance.finish_tick(tick_started, self.sim.data.time)
        if report is not None:
            if self.sim.physics_profiler is not None:
                report['physics_profile'] = self.sim.physics_profiler.report_and_reset(report['ticks'])
            self.get_logger().info('G1_PERFORMANCE ' + json.dumps(report, allow_nan=False))

    def publish_visuals(self, stamp, visuals, torso_pose=None):
        markers = MarkerArray()
        for geom, uri, rgba, scale, position, quat in visuals:
            marker = Marker()
            if self.sensor_fusion:
                from .fusion_geometry import relative_pose
                position, quat = relative_pose(torso_pose, (position, quat))
                marker.header.frame_id = 'g1_tracking_link'
                # Visualization only: use the latest estimated TF. Its update can
                # lag behind the current joint sample, so it is not time-aligned
                # ground truth and should not be used for evaluation.
                marker.frame_locked = True
            else:
                marker.header.stamp = stamp
                marker.header.frame_id = 'odom'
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

    def publish_sensors(self, stamp, samples, images, lidar_sample=None):
        if self.sensor_fusion:
            # Publish articulated sensor extrinsics, but never world-to-robot ground truth.
            from .fusion_geometry import relative_pose
            links = [('base_link', 'base'), ('imu_link', 'imu')]
            if self.rgbd_enabled:
                links.append(('camera_optical_frame', 'camera'))
            transforms = [self.transform(stamp, child, relative_pose(samples['torso'], samples[key]), 'g1_tracking_link')
                          for child, key in links]
            if lidar_sample is not None:
                for side in ('left', 'right'):
                    transforms.append(self.transform(stamp, f'g1_lidar_{side}_link',
                                                    relative_pose(samples['torso'], lidar_sample[side]['pose']),
                                                    'g1_tracking_link'))
        else:
            transforms = [self.transform(stamp, 'base_link', samples['base']),
                          self.transform(stamp, 'imu_link', samples['imu'])]
            if self.rgbd_enabled:
                transforms.append(self.transform(stamp, 'camera_optical_frame', samples['camera']))
            if lidar_sample is not None:
                for side in ('left', 'right'):
                    transforms.append(self.transform(stamp, f'g1_lidar_{side}_link', lidar_sample[side]['pose']))
        self.tf_pub.sendTransform(transforms)
        pose = PoseStamped()
        pose.header.stamp = stamp
        pose.header.frame_id = 'ground_truth_world' if self.sensor_fusion else 'odom'
        position, quaternion = samples['base']
        pose.pose.position.x, pose.pose.position.y, pose.pose.position.z = map(float, position)
        pose.pose.orientation.w, pose.pose.orientation.x, pose.pose.orientation.y, pose.pose.orientation.z = map(float, quaternion)
        self.pose_pub.publish(pose)
        if self.sensor_fusion:
            truth = PoseStamped()
            truth.header = pose.header
            position, quaternion = samples['torso']
            truth.pose.position.x, truth.pose.position.y, truth.pose.position.z = map(float, position)
            truth.pose.orientation.w, truth.pose.orientation.x, truth.pose.orientation.y, truth.pose.orientation.z = map(float, quaternion)
            self.tracking_truth_pub.publish(truth)
            imu_truth = PoseStamped()
            imu_truth.header = pose.header
            position, quaternion = samples['imu']
            imu_truth.pose.position.x, imu_truth.pose.position.y, imu_truth.pose.position.z = map(float, position)
            imu_truth.pose.orientation.w, imu_truth.pose.orientation.x, imu_truth.pose.orientation.y, imu_truth.pose.orientation.z = map(float, quaternion)
            self.imu_truth_pub.publish(imu_truth)
        if self.imu_pub is not None:
            imu = Imu()
            imu.header.stamp = stamp
            imu.header.frame_id = 'imu_link'
            # MuJoCo provides gyro and accelerometer, not a fused orientation estimate.
            imu.orientation_covariance[0] = -1.0
            # Assumed nonzero estimator variances, not simulated sensor noise.
            imu.angular_velocity_covariance = [0.0001, 0.0, 0.0, 0.0, 0.0001, 0.0, 0.0, 0.0, 0.0001]
            imu.linear_acceleration_covariance = [0.01, 0.0, 0.0, 0.0, 0.01, 0.0, 0.0, 0.0, 0.01]
            gyro, accel = self.imu_noise.sample(samples['gyro'], samples['accel'])
            imu.angular_velocity.x, imu.angular_velocity.y, imu.angular_velocity.z = map(float, gyro)
            imu.linear_acceleration.x, imu.linear_acceleration.y, imu.linear_acceleration.z = map(float, accel)
            self.imu_pub.publish(imu)
        if lidar_sample is not None:
            for side in ('left', 'right'):
                cloud = self.make_cloud(stamp, f'g1_lidar_{side}_link', lidar_sample[side]['points'])
                self.lidar_pubs[side].publish(cloud)
            self.lidar_combined_pub.publish(self.make_cloud(stamp, 'base_link', lidar_sample['combined']))
            if self.sensor_fusion:
                from .fusion_geometry import tracking_cloud_parts, tracking_lidar_cloud
                if images is None:
                    lidar = tracking_lidar_cloud(samples['torso'], lidar_sample)
                else:
                    depth = images[1]
                    intrinsics = self.sensors.camera_intrinsics()
                    camera, lidar = tracking_cloud_parts(depth, intrinsics, samples['torso'], samples['camera'], lidar_sample)
                    cloud = np.concatenate((camera, lidar), axis=0)
                    self.fusion_cloud_pub.publish(self.make_cloud(stamp, 'g1_tracking_link', cloud))
                if self.fusion_odometry in ('kiss', 'external'):
                    self.lidar_tracking_pub.publish(self.make_cloud(stamp, 'g1_tracking_link', lidar))
                if self.fusion_ablation:
                    for name, points in (('depth_only', camera), ('lidar_only', lidar)):
                        self.ablation_cloud_pubs[name].publish(self.make_cloud(stamp, 'g1_tracking_link', points))
            coverage = dict(lidar_sample['coverage'], sim_time_s=stamp.sec + stamp.nanosec / 1e9)
            self.lidar_coverage_pub.publish(String(data=json.dumps(coverage)))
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

    @staticmethod
    def make_cloud(stamp, frame, points):
        cloud = PointCloud2()
        cloud.header.stamp = stamp
        cloud.header.frame_id = frame
        xyz = np.ascontiguousarray(points, dtype='<f4').reshape(-1, 3)
        cloud.height, cloud.width = 1, len(xyz)
        cloud.fields = [PointField(name=name, offset=offset, datatype=PointField.FLOAT32, count=1)
                        for name, offset in [('x', 0), ('y', 4), ('z', 8)]]
        cloud.is_bigendian = False
        cloud.point_step = 12
        cloud.row_step = 12 * cloud.width
        cloud.is_dense = True
        cloud.data = xyz.tobytes()
        return cloud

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
