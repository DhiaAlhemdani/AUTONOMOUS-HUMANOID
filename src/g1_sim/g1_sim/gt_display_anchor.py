"""Display-only bridge giving RViz a zero-latency ground-truth robot.

GLIM owns ``map -> odom -> g1_tracking_link`` (its estimate), and the
robot markers ride that chain, so the RViz robot visibly trails the
MuJoCo viewer. This node never feeds estimation:

* republishes GLIM's ``map -> odom`` transform as
  ``map -> ground_truth_world`` (composed with the inverse of the GT
  pose at GLIM's first frame stamp -- GLIM's odom origin) so the
  simulator's truth frame joins the RViz tree at the same anchor
  GLIM already uses, and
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
    from tf2_ros import (Buffer, ConnectivityException, ExtrapolationException,
                         LookupException, TransformBroadcaster, TransformListener)
    from visualization_msgs.msg import Marker, MarkerArray

    class GtDisplayAnchor(Node):
        def __init__(self):
            super().__init__('g1_gt_display_anchor')
            self.buffer = Buffer()
            self.listener = TransformListener(self.buffer, self)
            self.broadcaster = TransformBroadcaster(self)
            self.tracking_gt = None
            self.first_gt = None
            self.gt_history = []
            self.articulation = None
            marker_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                                    durability=DurabilityPolicy.TRANSIENT_LOCAL)
            self.marker_pub = self.create_publisher(MarkerArray, '/g1/visual_markers_gt', marker_qos)
            self.create_subscription(MarkerArray, '/g1/visual_markers', self.on_markers, marker_qos)
            self.create_subscription(PoseStamped, '/g1/ground_truth/tracking_pose', self.on_tracking_gt, 10)
            self.create_subscription(PoseStamped, '/glim_ros/pose', self.on_glim_pose, 10)
            # Anchor at 5 ms so marker frames never extrapolate past it; the
            # body pose re-composes at 100 Hz from the freshest ground truth
            # instead of waiting for the sim's 20-tick marker cadence.
            self.create_timer(0.005, self.relay_anchor)
            self.create_timer(0.01, self.republish)

        def relay_anchor(self):
            if self.first_gt is None:
                return
            try:
                source = self.buffer.lookup_transform('map', 'odom', rclpy.time.Time())
            except (LookupException, ConnectivityException, ExtrapolationException):
                return
            anchor = TransformStamped()
            anchor.header.stamp = self.get_clock().now().to_msg()
            anchor.header.frame_id = 'map'
            anchor.child_frame_id = 'ground_truth_world'
            # map->ground_truth_world = map->odom x inverse(anchor pose):
            # the anchor pose is GT at GLIM's first frame stamp (odom's
            # origin), so the robot lands where GLIM's odom-built terrain
            # expects it and every step after is pure zero-lag GT motion.
            origin = invert_gt(*self.first_gt)
            parent = source.transform
            position, orientation = compose_gt(
                (parent.translation.x, parent.translation.y, parent.translation.z),
                (parent.rotation.w, parent.rotation.x, parent.rotation.y, parent.rotation.z),
                origin[0], origin[1])
            (anchor.transform.translation.x, anchor.transform.translation.y,
             anchor.transform.translation.z) = position
            (anchor.transform.rotation.w, anchor.transform.rotation.x,
             anchor.transform.rotation.y, anchor.transform.rotation.z) = orientation
            self.broadcaster.sendTransform(anchor)

        @staticmethod
        def _stamp_ns(msg):
            return int(msg.header.stamp.sec) * 1_000_000_000 + int(msg.header.stamp.nanosec)

        def on_tracking_gt(self, msg):
            self.tracking_gt = msg
            position, orientation = msg.pose.position, msg.pose.orientation
            pose = ((position.x, position.y, position.z),
                    (orientation.w, orientation.x, orientation.y, orientation.z))
            self.gt_history.append((self._stamp_ns(msg), pose[0], pose[1]))
            cutoff = self.gt_history[-1][0] - 30_000_000_000
            while self.gt_history and self.gt_history[0][0] < cutoff:
                self.gt_history.pop(0)
            if self.first_gt is None and len(self.gt_history) >= 500:
                # GLIM pose never arrived: fall back to the earliest
                # buffered GT pose (display may sit off-terrain, but
                # the robot still renders instead of not at all).
                self.first_gt = (self.gt_history[0][1], self.gt_history[0][2])
                self.get_logger().warning(
                    'GT display anchor: no GLIM pose within 500 GT poses; '
                    'latching earliest buffered GT pose as fallback')

        def on_glim_pose(self, msg):
            if self.first_gt is not None:
                return
            pose, skew_ns = nearest_pose(self.gt_history, self._stamp_ns(msg))
            if pose is None:
                return  # GT buffer empty yet; retry on the next GLIM pose
            self.first_gt = pose
            self.get_logger().info(
                f'GT display anchor latched at first GLIM pose stamp '
                f'(skew={skew_ns / 1e6:.1f} ms, gt_pos='
                f'({pose[0][0]:.3f}, {pose[0][1]:.3f}, {pose[0][2]:.3f}))')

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
