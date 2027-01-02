"""Display-only bridge giving RViz a zero-latency ground-truth robot.

GLIM owns ``map -> odom -> g1_tracking_link`` (its estimate), and the
robot markers ride that chain, so the RViz robot visibly trails the
MuJoCo viewer. This node never feeds estimation:

* broadcasts ``map -> ground_truth_world`` recomputed per GLIM pose
  from the stamp-matched GT/GLIM IMU pair
  (``T_map_imu o inv(T_gtworld_imu)``), lightly smoothed against
  per-frame estimation jitter, so the simulator's truth frame joins
  robot. The GLIM side is the ``/glim_ros/pose`` topic (verified
  map-frame in the pinned build; composed through TF if its frame is
  ever not ``map``). Laptop logs showed the two candidate sources
  disagreeing by 10-30 cm per update and the map frame itself
  drifting meters over a run, so the anchor is heavily smoothed
  (tracks slow drift, rejects per-frame jitter) from a single source,
  and
* recomposes ``/g1/visual_markers`` (articulation relative to the
  estimated tracking frame) with ``/g1/ground_truth/tracking_pose`` into
  ``/g1/visual_markers_gt`` framed and stamped in ``ground_truth_world``.

Pure display: no output is consumed by odometry, SLAM, or control.
Quaternions are (w, x, y, z); poses are (translation, quaternion).
"""
import math
from bisect import bisect_left


def quat_mul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw)


def quat_rotate(q, v):
    w, x, y, z = q
    vx, vy, vz = v
    # v' = q v q* via the standard rotation matrix form.
    return (vx * (1 - 2 * (y * y + z * z)) + vy * (2 * (x * y - w * z)) + vz * (2 * (x * z + w * y)),
            vx * (2 * (x * y + w * z)) + vy * (1 - 2 * (x * x + z * z)) + vz * (2 * (y * z - w * x)),
            vx * (2 * (x * z - w * y)) + vy * (2 * (y * z + w * x)) + vz * (1 - 2 * (x * x + y * y)))


def quat_normalize(q):
    norm = math.sqrt(sum(component * component for component in q))
    if norm == 0:
        raise ValueError('zero-length quaternion')
    return tuple(component / norm for component in q)


def nearest_pose(history, stamp_ns):
    """(pose, skew_ns) of the stamp-sorted history entry nearest a stamp.

    History entries are (stamp_ns, position, orientation). Returns
    ((position, orientation), skew_ns), or (None, None) when empty.
    Used to latch the GT pose at GLIM's first frame stamp: GLIM's
    odom origin is the robot pose at that stamp, so the display
    anchor must cancel THAT pose -- latching the first GT message
    instead breaks whenever the robot is already moving (PMT clip
    playback) during GLIM initialization, floating the RViz robot
    off the mapped terrain by the motion since spawn.
    """
    if not history:
        return None, None
    stamps = [h[0] for h in history]
    i = bisect_left(stamps, stamp_ns)
    best = None
    for j in (i - 1, i):
        if 0 <= j < len(history):
            skew = abs(int(history[j][0]) - int(stamp_ns))
            if best is None or skew < best[1]:
                best = ((history[j][1], history[j][2]), skew)
    return best


def anchor_from_pairs(glim_pose, gt_pose):
    """map <- ground_truth_world transform from one matched IMU pair.

    glim_pose / gt_pose are ((x, y, z), (w, x, y, z)) poses of the SAME
    physical IMU frame, in the GLIM map frame and the GT world frame
    respectively. Returns (p, q) of T_map_imu o inv(T_gtworld_imu):
    the rigid transform that lands every GT-world point (robot
    markers included) on GLIM's map. Computed per GLIM pose from
    stamp-matched pairs -- no latch-at-spawn timing to get wrong.
    """
    gp, gq = glim_pose
    ip, iq = invert_gt(gt_pose[0], gt_pose[1])
    return compose_gt(gp, gq, ip, iq)


def quat_angle_between(a, b):
    """Unsigned angle (rad) between two quaternions."""
    qa, qb = quat_normalize(a), quat_normalize(b)
    dot = abs(sum(x * y for x, y in zip(qa, qb)))
    return 2.0 * math.acos(min(1.0, dot))


def smooth_anchor(previous, new, alpha=0.05, jump_dist=1.0, jump_angle=0.5):
    """Low-pass an anchor update; snap on genuine frame corrections.

    Per-frame GLIM poses carry 10-30 cm estimation jitter (laptop
    logs) that a raw per-pose anchor passes straight into the rendered
    robot as swimming. Heavy exponential smoothing (normalized-lerp
    rotation, ~2 s time constant at pose rate) suppresses it while
    still tracking slow map-frame drift; a >1 m step means the map
    frame itself was corrected (loop closure), so the new anchor is
    adopted immediately instead of slewing. Returns
    (anchor, translation_jump_m, rotation_jump_rad, snapped).
    """
    if previous is None:
        return new, 0.0, 0.0, False
    dist = math.sqrt(sum((a - b) ** 2 for a, b in zip(new[0], previous[0])))
    angle = quat_angle_between(new[1], previous[1])
    if dist > jump_dist or angle > jump_angle:
        return new, dist, angle, True
    position = tuple(p + alpha * (n - p) for p, n in zip(previous[0], new[0]))
    qp, qn = quat_normalize(previous[1]), quat_normalize(new[1])
    if sum(a * b for a, b in zip(qp, qn)) < 0:
        qn = tuple(-c for c in qn)
    orientation = quat_normalize(
        tuple(p + alpha * (n - p) for p, n in zip(qp, qn)))
    return (position, orientation), dist, angle, False


def compose_gt(p_parent, q_parent, p_child, q_child):
    """Return parent ∘ child: the child pose expressed in the parent frame."""
    rotated = quat_rotate(q_parent, p_child)
    position = tuple(a + b for a, b in zip(p_parent, rotated))
    return position, quat_normalize(quat_mul(q_parent, q_child))


def invert_gt(position, orientation):
    """Inverse of a pose: (R, t) -> (R^-1, -R^-1 t)."""
    w, x, y, z = quat_normalize(orientation)
    conjugate = (w, -x, -y, -z)
    inverse_t = quat_rotate(conjugate, (-position[0], -position[1], -position[2]))
    return inverse_t, conjugate


def main():
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
    from geometry_msgs.msg import PoseStamped, TransformStamped
    from tf2_ros import TransformBroadcaster
    from visualization_msgs.msg import Marker, MarkerArray

    class GtDisplayAnchor(Node):
        def __init__(self):
            super().__init__('g1_gt_display_anchor')
            self.broadcaster = TransformBroadcaster(self)
            self.tracking_gt = None
            self.gt_imu_history = []
            self.anchor = None          # (position, orientation) map <- gt_world
            self.anchor_logged = False
            self.articulation = None
            marker_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                                    durability=DurabilityPolicy.TRANSIENT_LOCAL)
            self.anchor_updates = 0
            self.anchor_max_jump = 0.0
            self.anchor_src_counts = {}
            self.anchor_last_src = None
            self.anchor_skew_warned = 0
            self.tf_buffer = None
            try:
                from rclpy.duration import Duration
                from tf2_ros import Buffer, TransformListener
                try:
                    self.tf_buffer = Buffer(cache_time=Duration(seconds=30.0))
                except TypeError:
                    self.tf_buffer = Buffer()
                TransformListener(self.tf_buffer, self)
            except Exception as exc:  # TF unavailable: pose-topic fallback only
                self.get_logger().warning(f'GT anchor TF listener unavailable: {exc}')
            self.marker_pub = self.create_publisher(MarkerArray, '/g1/visual_markers_gt', marker_qos)
            self.create_subscription(MarkerArray, '/g1/visual_markers', self.on_markers, marker_qos)
            self.create_subscription(PoseStamped, '/g1/ground_truth/tracking_pose', self.on_tracking_gt, 10)
            self.create_subscription(PoseStamped, '/g1/ground_truth/imu_pose', self.on_gt_imu_pose, 10)
            self.create_subscription(PoseStamped, '/glim_ros/pose', self.on_glim_pose, 10)
            # Rebroadcast the latest anchor at 200 Hz so stamp-0 markers
            # always resolve against a fresh transform; the anchor itself
            # only changes at GLIM pose rate.
            self.create_timer(0.005, self.relay_anchor)
            self.create_timer(0.01, self.republish)

        @staticmethod
        def _stamp_ns(msg):
            return int(msg.header.stamp.sec) * 1_000_000_000 + int(msg.header.stamp.nanosec)

        @staticmethod
        def _pose_tuple(msg):
            position, orientation = msg.pose.position, msg.pose.orientation
            return ((position.x, position.y, position.z),
                    (orientation.w, orientation.x, orientation.y, orientation.z))

        def relay_anchor(self):
            if self.anchor is None:
                return
            anchor = TransformStamped()
            anchor.header.stamp = self.get_clock().now().to_msg()
            anchor.header.frame_id = 'map'
            anchor.child_frame_id = 'ground_truth_world'
            (anchor.transform.translation.x, anchor.transform.translation.y,
             anchor.transform.translation.z) = self.anchor[0]
            (anchor.transform.rotation.w, anchor.transform.rotation.x,
             anchor.transform.rotation.y, anchor.transform.rotation.z) = self.anchor[1]
            self.broadcaster.sendTransform(anchor)

        def on_tracking_gt(self, msg):
            self.tracking_gt = msg

        def on_gt_imu_pose(self, msg):
            pose = self._pose_tuple(msg)
            self.gt_imu_history.append((self._stamp_ns(msg), pose[0], pose[1]))
            cutoff = self.gt_imu_history[-1][0] - 30_000_000_000
            while self.gt_imu_history and self.gt_imu_history[0][0] < cutoff:
                self.gt_imu_history.pop(0)

        def _glim_pose_in_map(self, msg):
            """GLIM IMU pose expressed in map, plus which path produced it.

            The pose topic is map-frame in the pinned GLIM build
            (frame_id verified on the laptop, and it agrees with the
            TF-tree composition to ~10 cm -- the disagreement itself
            was a jitter source, so one source only). If a future
            build publishes it in another frame, compose through TF;
            if TF is unavailable then, return (None, src) and the
            caller keeps the last anchor rather than placing the
            robot in a wrong frame.
            """
            pose = self._pose_tuple(msg)
            frame = (msg.header.frame_id or '').lstrip('/')
            if not frame or frame == 'map':
                return pose, f'pose:{frame}'
            if self.tf_buffer is not None:
                from rclpy.duration import Duration
                from rclpy.time import Time
                from tf2_ros import TransformException
                stamp_ns = self._stamp_ns(msg)
                # GLIM stamps TF at scan_stamp + tf_time_offset (1 us), so
                # an exact-stamp lookup can extrapolation-fail; retry 1 ms
                # later (negligible against the simulator-edge interp).
                for when in (Time(nanoseconds=stamp_ns),
                             Time(nanoseconds=stamp_ns + 1_000_000)):
                    try:
                        tf = self.tf_buffer.lookup_transform(
                            'map', frame, when,
                            timeout=Duration(seconds=0.0))
                    except TransformException:
                        continue
                    t, r = tf.transform.translation, tf.transform.rotation
                    tf_pose = ((t.x, t.y, t.z), (r.w, r.x, r.y, r.z))
                    return (compose_gt(tf_pose[0], tf_pose[1],
                                       pose[0], pose[1]),
                            f'tf-frame:{frame}')
            return None, f'pose:{frame}'

        def on_glim_pose(self, msg):
            gt_pose, skew_ns = nearest_pose(self.gt_imu_history,
                                            self._stamp_ns(msg))
            if gt_pose is None:
                return  # GT IMU buffer empty yet; retry on the next pose
            if skew_ns > 2_000_000_000:
                # Stamps not comparable (clock mismatch or empty window):
                # a stale anchor beats a garbage one. Throttled warning.
                self.anchor_skew_warned += 1
                if self.anchor_skew_warned == 1 or self.anchor_skew_warned % 200 == 0:
                    self.get_logger().warning(
                        f'GT display anchor: GLIM pose stamp has no GT IMU '
                        f'partner within 2 s (skew={skew_ns / 1e6:.0f} ms); '
                        f'keeping last anchor')
                return
            glim_pose, src = self._glim_pose_in_map(msg)
            if glim_pose is None:
                self.anchor_skew_warned += 1
                if self.anchor_skew_warned == 1 or self.anchor_skew_warned % 200 == 0:
                    self.get_logger().warning(
                        f'GT display anchor: GLIM pose frame {src!r} not '
                        f'resolvable into map via TF; keeping last anchor')
                return
            raw_anchor = anchor_from_pairs(glim_pose, gt_pose)
            new_anchor, jump_m, jump_rad, snapped = smooth_anchor(
                self.anchor, raw_anchor)
            self.anchor = new_anchor
            self.anchor_updates += 1
            self.anchor_max_jump = max(self.anchor_max_jump, jump_m)
            self.anchor_src_counts[src] = self.anchor_src_counts.get(src, 0) + 1
            self.relay_anchor()
            src_changed = src != self.anchor_last_src
            self.anchor_last_src = src
            if (not self.anchor_logged or snapped or src_changed
                    or self.anchor_updates % 200 == 0):
                self.anchor_logged = True
                self.get_logger().info(
                    f'GT display anchor set (src={src}, skew={skew_ns / 1e6:.1f} ms, '
                    f'jump={jump_m:.3f} m/{jump_rad:.3f} rad, snapped={snapped}, '
                    f'map<-gt_world t=({new_anchor[0][0]:.3f}, '
                    f'{new_anchor[0][1]:.3f}, {new_anchor[0][2]:.3f}))')

        def republish(self):
            if self.articulation is not None:
                self.publish_gt(self.articulation)

        def on_markers(self, msg):
            self.articulation = msg
            self.publish_gt(msg)

        def publish_gt(self, msg):
            if self.tracking_gt is None:
                return
            parent = self.tracking_gt.pose
            p_parent = (parent.position.x, parent.position.y, parent.position.z)
            q_parent = (parent.orientation.w, parent.orientation.x,
                        parent.orientation.y, parent.orientation.z)
            out = MarkerArray()
            for source in msg.markers:
                marker = Marker()
                # Stamp zero = "use the latest transform": the pose itself is
                # composed from the freshest ground truth above, so RViz must
                # not wait on (or extrapolate past) the anchor's timeline.
                # The anchor transform is refreshed per GLIM pose from
                # stamp-matched IMU pairs, so the composed pose lands on
                # GLIM's map at the matched instant.
                marker.header.frame_id = 'ground_truth_world'
                marker.ns, marker.id = source.ns, source.id
                marker.type, marker.action = source.type, source.action
                position, orientation = compose_gt(
                    p_parent, q_parent,
                    (source.pose.position.x, source.pose.position.y, source.pose.position.z),
                    (source.pose.orientation.w, source.pose.orientation.x,
                     source.pose.orientation.y, source.pose.orientation.z))
                marker.pose.position.x, marker.pose.position.y, marker.pose.position.z = position
                (marker.pose.orientation.w, marker.pose.orientation.x,
                 marker.pose.orientation.y, marker.pose.orientation.z) = orientation
                marker.scale = source.scale
                marker.color = source.color
                marker.mesh_resource = source.mesh_resource
                marker.mesh_use_embedded_materials = source.mesh_use_embedded_materials
                marker.lifetime = source.lifetime
                out.markers.append(marker)
            self.marker_pub.publish(out)

    rclpy.init(args=None)
    node = GtDisplayAnchor()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
