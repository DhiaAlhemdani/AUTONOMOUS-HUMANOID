"""Display-only bridge giving RViz a zero-latency ground-truth robot.

GLIM owns ``map -> odom -> g1_tracking_link`` (its estimate), and the
robot markers ride that chain, so the RViz robot visibly trails the
MuJoCo viewer. This node never feeds estimation:

* republishes GLIM's ``map -> odom`` transform, corrected by the
  spawn pose and a low-pass of the odom-vs-truth discrepancy, as
  ``map -> ground_truth_world``: the robot stays glued to GLIM's
  odom-built terrain (slow drift stripped) while every fast displacement
  is pure zero-lag ground truth, and
* recomposes ``/g1/visual_markers`` (articulation relative to the
  estimated tracking frame) with ``/g1/ground_truth/tracking_pose`` into
  ``/g1/visual_markers_gt`` framed and stamped in ``ground_truth_world``.

Pure display: no output is consumed by odometry, SLAM, or control.
Quaternions are (w, x, y, z); poses are (translation, quaternion).
"""
import math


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


def compose_gt(p_parent, q_parent, p_child, q_child):
    """Return parent ∘ child: the child pose expressed in the parent frame."""
    rotated = quat_rotate(q_parent, p_child)
    position = tuple(a + b for a, b in zip(p_parent, rotated))
    return position, quat_normalize(quat_mul(q_parent, q_child))


# Anchor relay period and low-pass time constant for the odom-vs-truth
# discrepancy: slow enough to keep odometry lag out of the correction
# (lag ~0.1-0.3 s), short enough to absorb drift within a few seconds.
ANCHOR_PERIOD_SECONDS = 0.005
SMOOTH_TAU_SECONDS = 2.0
SMOOTH_ALPHA = ANCHOR_PERIOD_SECONDS / SMOOTH_TAU_SECONDS


def smooth_pose(previous, current, alpha):
    """Low-pass a pose: lerp translation, sign-fixed nlerp rotation."""
    if previous is None:
        return current
    position = tuple(a + alpha * (b - a) for a, b in zip(previous[0], current[0]))
    dot = sum(a * b for a, b in zip(previous[1], current[1]))
    target_q = current[1] if dot >= 0 else tuple(-c for c in current[1])
    orientation = tuple(a + alpha * (b - a) for a, b in zip(previous[1], target_q))
    return position, quat_normalize(orientation)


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
            self.discrepancy = None
            self.articulation = None
            marker_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                                    durability=DurabilityPolicy.TRANSIENT_LOCAL)
            self.marker_pub = self.create_publisher(MarkerArray, '/g1/visual_markers_gt', marker_qos)
            self.create_subscription(MarkerArray, '/g1/visual_markers', self.on_markers, marker_qos)
            self.create_subscription(PoseStamped, '/g1/ground_truth/tracking_pose', self.on_tracking_gt, 10)
            # Anchor at 5 ms so marker frames never extrapolate past it; the
            # body pose re-composes at 100 Hz from the freshest ground truth
            # instead of waiting for the sim's 20-tick marker cadence.
            self.create_timer(ANCHOR_PERIOD_SECONDS, self.relay_anchor)
            self.create_timer(0.01, self.republish)

        def relay_anchor(self):
            if self.first_gt is None or self.tracking_gt is None:
                return
            try:
                map_odom = self.buffer.lookup_transform('map', 'odom', rclpy.time.Time())
                odom_tracking = self.buffer.lookup_transform('odom', 'g1_tracking_link', rclpy.time.Time())
            except (LookupException, ConnectivityException, ExtrapolationException):
                return
            gt = self.tracking_gt.pose
            gt_p = (gt.position.x, gt.position.y, gt.position.z)
            gt_q = (gt.orientation.w, gt.orientation.x, gt.orientation.y, gt.orientation.z)
            # True motion since spawn: U = inverse(spawn) o GT.
            origin = invert_gt(*self.first_gt)
            u_p, u_q = compose_gt(origin[0], origin[1], gt_p, gt_q)
            # Odometry-vs-truth discrepancy D = inverse(U) o odom. Its slow
            # component is GLIM's drift (robot would creep off the mapped
            # terrain); its fast component is odometry lag, which must stay
            # out of the anchor or the zero-latency display regresses.
            odom = odom_tracking.transform
            o_p = (odom.translation.x, odom.translation.y, odom.translation.z)
            o_q = (odom.rotation.w, odom.rotation.x, odom.rotation.y, odom.rotation.z)
            d_p, d_q = compose_gt(*invert_gt(u_p, u_q), o_p, o_q)
            self.discrepancy = smooth_pose(self.discrepancy, (d_p, d_q), SMOOTH_ALPHA)
            # Display = map->odom o U o D_slow: drift-corrected (glued to the
            # map) at low frequency, pure ground truth at high frequency.
            parent = map_odom.transform
            c_p = (parent.translation.x, parent.translation.y, parent.translation.z)
            c_q = (parent.rotation.w, parent.rotation.x, parent.rotation.y, parent.rotation.z)
            s_p, s_q = compose_gt(c_p, c_q, u_p, u_q)
            s_p, s_q = compose_gt(s_p, s_q, self.discrepancy[0], self.discrepancy[1])
            # Broadcast F with F o GT = S so markers land at S with their
            # articulation untouched.
            f_p, f_q = compose_gt(s_p, s_q, *invert_gt(gt_p, gt_q))
            anchor = TransformStamped()
            anchor.header.stamp = self.get_clock().now().to_msg()
            anchor.header.frame_id = 'map'
            anchor.child_frame_id = 'ground_truth_world'
            (anchor.transform.translation.x, anchor.transform.translation.y,
             anchor.transform.translation.z) = f_p
            (anchor.transform.rotation.w, anchor.transform.rotation.x,
             anchor.transform.rotation.y, anchor.transform.rotation.z) = f_q
            self.broadcaster.sendTransform(anchor)

        def on_tracking_gt(self, msg):
            self.tracking_gt = msg
            if self.first_gt is None:
                # Latch the spawn pose: GT's origin is the MuJoCo ground
                # while odom starts at identity (origin = initial tracking),
                # so relaying raw map->odom would float the robot by the
                # torso spawn height above the mapped terrain.
                position, orientation = msg.pose.position, msg.pose.orientation
                self.first_gt = ((position.x, position.y, position.z),
                                 (orientation.w, orientation.x, orientation.y, orientation.z))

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
