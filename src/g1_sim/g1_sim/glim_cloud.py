"""Adapt simultaneous XYZ scans to GLIM's per-point-time PointCloud2 format.

Every ray in both simulated scans is sampled at the header stamp. A zero
relative time is therefore a real timestamp, not an invented scan pattern.
"""
import numpy as np
from .kiss_recording import scan_payload


def encode_instantaneous(msg):
    """Validate the existing packed tracking-frame scan; return XYZT bytes.

    An empty scan returns empty bytes and must not be sent to GLIM: upstream
    TimeKeeper v1.2.0 accesses the first and last per-point time unconditionally.
    """
    data = scan_payload(msg)
    if not msg.width:
        return b''
    xyz = np.frombuffer(data, dtype='<f4').reshape(-1, 3)
    xyzt = np.zeros((msg.width, 4), dtype='<f4')
    xyzt[:, :3] = xyz
    return xyzt.tobytes()


def main():
    import rclpy
    from rclpy.node import Node
    from sensor_msgs.msg import PointCloud2, PointField

    class GlimCloudAdapter(Node):
        def __init__(self):
            super().__init__('g1_glim_cloud_adapter')
            self.publisher = self.create_publisher(PointCloud2, '/g1/glim/points', 10)
            self.create_subscription(PointCloud2, '/g1/fusion/lidar_geometry', self.on_scan, 10)
            self.last_stamp_ns = 0
            self.empty_count = 0

        def on_scan(self, msg):
            from .kiss_recording import stamp_ns
            try:
                stamp = stamp_ns(msg.header.stamp)
                if stamp <= self.last_stamp_ns:
                    raise ValueError('non-increasing scan timestamp')
                raw = encode_instantaneous(msg)
            except ValueError as exc:
                self.get_logger().error(f'Rejecting GLIM input scan: {exc}')
                return
            self.last_stamp_ns = stamp
            if not raw:
                self.empty_count += 1
                if self.empty_count == 1 or self.empty_count % 100 == 0:
                    self.get_logger().warning(f'Skipped {self.empty_count} empty GLIM input scans')
                return
            out = PointCloud2()
            out.header = msg.header
            out.height = 1
            out.width = msg.width
            out.fields = [PointField(name=name, offset=offset, datatype=PointField.FLOAT32, count=1)
                          for name, offset in (('x', 0), ('y', 4), ('z', 8), ('time', 12))]
            out.is_bigendian = False
            out.point_step = 16
            out.row_step = 16 * out.width
            out.is_dense = True
            out.data = raw
            self.publisher.publish(out)

    rclpy.init()
    node = GlimCloudAdapter()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
