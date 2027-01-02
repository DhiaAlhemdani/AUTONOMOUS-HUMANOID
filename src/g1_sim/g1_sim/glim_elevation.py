"""D4: torso-centered elevation grid from GLIM points (pure numpy).

Produces the policy vision feed (float32 [374] = 187 rel-heights +
187 validity mask, y-major order k = j*17 + i) from a GLIM point
cloud instead of direct sim raycasts (pmt_policy.vision_scan), with
byte-identical semantics:

  * grid: 1.6 x 1.0 m @ 0.1 m, yaw-aligned on the torso (17 x 11);
  * per cell: rel_h = clip(torso_z - ground_z, -3, 3), where
    ground_z is a low percentile (default 20th) of the GLIM points
    falling in the cell — ground-biased so walls/objects above the
    terrain do not read as floor height;
  * unknown cell (no points): rel_h = clip(torso_z - 30) = -3
    (the vision_scan miss fill), mask 0. Known cell mask 1.

Points and torso pose must be in the SAME frame (GLIM odom/map).
PlanarAlignment bridges sim-world <-> GLIM frames from one paired
pose observation (GT IMU pose paired with GLIM IMU pose — the same
physical frame, so no hand-eye ambiguity beyond timing skew).
"""

from __future__ import annotations

import numpy as np

VISION_MAP_H = 17   # x samples over 1.6 m (forward)
VISION_MAP_W = 11   # y samples over 1.0 m (lateral)
VISION_RES = 0.1
VISION_RAYS = VISION_MAP_H * VISION_MAP_W
_MAX_DISTANCE = 30.0


def yaw_from_quat_wxyz(q) -> float:
    """Yaw (heading) of a wxyz quaternion: atan2(R[1,0], R[0,0])."""
    w, x, y, z = (float(v) for v in q)
    return float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def nearest_stamp_index(stamps, stamp_ns: int):
    """Index of the entry in sorted ``stamps`` nearest ``stamp_ns``.

    Returns (index, skew_ns) or (None, None) for an empty sequence.
    Used to pair a late-arriving GLIM pose (stamped at scan time) with
    the GT pose stamped closest to it, instead of comparing against
    the newest GT pose (whose stamp has already advanced past the
    GLIM stamp by the estimation lag -> permanent >50 ms "skew").
    """
    if not stamps:
        return None, None
    lo, hi = 0, len(stamps) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if stamps[mid] < stamp_ns:
            lo = mid + 1
        else:
            hi = mid
    best = None
    for j in (lo - 1, lo):
        if 0 <= j < len(stamps):
            skew = abs(int(stamps[j]) - int(stamp_ns))
            if best is None or skew < best[1]:
                best = (j, skew)
    return best


class PlanarAlignment:
    """Rigid sim-world -> GLIM-frame transform (yaw + translation).

    Estimated from paired poses (same physical frame observed in
    both worlds, e.g. imu_link via GT and via GLIM odometry). Ground
    robots keep roll/pitch small, so a planar (yaw-only rotation)
    alignment is the deliberate v1 model; z is a pure offset.
    """

    def __init__(self, yaw_offset: float, tx: float, ty: float, tz: float):
        self.yaw_offset = float(yaw_offset)
        self.tx, self.ty, self.tz = float(tx), float(ty), float(tz)
        self._c = float(np.cos(self.yaw_offset))
        self._s = float(np.sin(self.yaw_offset))

    @classmethod
    def from_pair_sets(cls, glim_pos, glim_yaw, sim_pos,
                       sim_yaw) -> "PlanarAlignment":
        """Alignment from N paired poses (arrays (N,3) / (N,)).

        Yaw offset = circular mean of per-pair offsets; translation =
        per-pair residual median at that yaw (robust to a few bad
        GLIM poses while the estimator settles). Far more stable than
        a single first-frame pair when GLIM's initial poses are still
        converging.
        """
        glim_pos = np.asarray(glim_pos, dtype=np.float64).reshape(-1, 3)
        sim_pos = np.asarray(sim_pos, dtype=np.float64).reshape(-1, 3)
        offs = (np.asarray(glim_yaw, dtype=np.float64).reshape(-1)
                - np.asarray(sim_yaw, dtype=np.float64).reshape(-1))
        off = float(np.arctan2(float(np.mean(np.sin(offs))),
                               float(np.mean(np.cos(offs)))))
        c, s = float(np.cos(off)), float(np.sin(off))
        rx = c * sim_pos[:, 0] - s * sim_pos[:, 1]
        ry = s * sim_pos[:, 0] + c * sim_pos[:, 1]
        t_xy = np.median(glim_pos[:, :2] - np.column_stack([rx, ry]), axis=0)
        tz = float(np.median(glim_pos[:, 2] - sim_pos[:, 2]))
        return cls(off, float(t_xy[0]), float(t_xy[1]), tz)

    @classmethod
    def from_pairs(cls, glim_pos, glim_yaw: float,
                   sim_pos, sim_yaw: float) -> "PlanarAlignment":
        off = float(glim_yaw) - float(sim_yaw)
        c, s = float(np.cos(off)), float(np.sin(off))
        sx, sy = float(sim_pos[0]), float(sim_pos[1])
        return cls(
            off,
            float(glim_pos[0]) - (c * sx - s * sy),
            float(glim_pos[1]) - (s * sx + c * sy),
            float(glim_pos[2]) - float(sim_pos[2]),
        )

    def apply_pos(self, pos) -> np.ndarray:
        x, y, z = (float(v) for v in pos)
        return np.array([
            self._c * x - self._s * y + self.tx,
            self._s * x + self._c * y + self.ty,
            z + self.tz,
        ], dtype=np.float64)

    def apply_yaw(self, yaw: float) -> float:
        return float(yaw) + self.yaw_offset

    def apply_pose(self, pos, yaw: float):
        return self.apply_pos(pos), self.apply_yaw(yaw)


def vision_from_points(points_xyz, torso_pos, torso_yaw: float,
                       percentile: float = 20.0) -> np.ndarray:
    """GLIM points -> policy vision feed float32[374] (scan semantics).

    points_xyz: (N, 3) in the same frame as torso_pos. Cells are the
    17x11 ray centers; a point belongs to its nearest cell center
    (half-cell margins included so surface points between rays still
    land in a cell). Ground height per cell = `percentile` of member
    point z values (ground-biased; see module docstring).
    """
    torso_pos = np.asarray(torso_pos, dtype=np.float64).reshape(3)
    torso_z = float(torso_pos[2])
    heights = np.full(VISION_RAYS, torso_z - _MAX_DISTANCE, dtype=np.float64)
    mask = np.zeros(VISION_RAYS, dtype=np.float64)
    pts = np.asarray(points_xyz, dtype=np.float64)
    if pts.size:
        pts = pts.reshape(-1, 3)
        pts = pts[np.isfinite(pts).all(axis=1)]
    if pts.shape[0]:
        dx = pts[:, 0] - torso_pos[0]
        dy = pts[:, 1] - torso_pos[1]
        c, s = float(np.cos(torso_yaw)), float(np.sin(torso_yaw))
        # world -> torso yaw frame (inverse of vision_scan's R(yaw)@(x,y))
        xt = c * dx + s * dy
        yt = -s * dx + c * dy
        hx = (VISION_MAP_H - 1) / 2.0 * VISION_RES   # 0.8
        hy = (VISION_MAP_W - 1) / 2.0 * VISION_RES   # 0.5
        keep = (np.abs(xt) <= hx + VISION_RES / 2.0) & \
               (np.abs(yt) <= hy + VISION_RES / 2.0)
        if np.any(keep):
            ix = np.clip(np.rint((xt[keep] + hx) / VISION_RES)
                         .astype(int), 0, VISION_MAP_H - 1)
            iy = np.clip(np.rint((yt[keep] + hy) / VISION_RES)
                         .astype(int), 0, VISION_MAP_W - 1)
            key = iy * VISION_MAP_H + ix
            z = pts[keep, 2]
            order = np.argsort(key)  # percentile is order-independent
            key_s = key[order]
            z_s = z[order]
            counts = np.bincount(key, minlength=VISION_RAYS)
            starts = np.concatenate([[0], np.cumsum(counts)])
            for cell in np.flatnonzero(counts):
                seg = z_s[starts[cell]:starts[cell] + counts[cell]]
                heights[cell] = torso_z - float(np.percentile(seg, percentile))
                mask[cell] = 1.0
    np.clip(heights, -3.0, 3.0, out=heights)
    return np.concatenate([heights, mask]).astype(np.float32)


def decode_pointcloud2_xyz(msg) -> np.ndarray | None:
    """PointCloud2 (float32 x/y/z fields) -> (N, 3) float64, or None.

    Duck-typed on the ROS message (fields/point_step/width/height/
    is_bigendian/data) so it is unit-testable without rclpy. Only
    FLOAT32 (datatype 7) axis fields are accepted; anything else
    returns None (caller counts/logs and skips the message).
    """
    try:
        fields = {f.name: (int(f.offset), int(f.datatype)) for f in msg.fields}
        if any(name not in fields or fields[name][1] != 7
               for name in ("x", "y", "z")):
            return None
        step = int(msg.point_step)
        n = int(msg.width) * int(msg.height)
        if step < 12 or n < 0:
            return None
        raw = np.frombuffer(bytes(msg.data), dtype=np.uint8)
        if raw.size != n * step:
            return None
        rows = raw.reshape(n, step)
        endian = ">" if msg.is_bigendian else "<"
        cols = []
        for name in ("x", "y", "z"):
            off = fields[name][0]
            cols.append(rows[:, off:off + 4].copy().view(endian + "f4").reshape(-1))
        out = np.column_stack(cols).astype(np.float64)
        return out[np.isfinite(out).all(axis=1)]
    except Exception:
        return None


class GlimVisionCache:
    """Rolling accumulation of GLIM-aligned points + one alignment.

    Aligned-points messages are per-frame scans; accumulating them
    (FIFO cap) approximates the persistent Layer-0 map the policy
    expects. The alignment is set once (frames are rigid); later
    set attempts are ignored.
    """

    def __init__(self, max_points: int = 250_000):
        self.max_points = int(max_points)
        self._points = np.empty((0, 3), dtype=np.float64)
        self.alignment: PlanarAlignment | None = None
        self.frame_id = ""

    @property
    def points(self) -> np.ndarray:
        return self._points

    def add_points(self, xyz, frame_id: str = "") -> None:
        if xyz is None or len(xyz) == 0:
            return
        if frame_id:
            self.frame_id = str(frame_id)
        pts = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
        self._points = pts if self._points.shape[0] == 0 else \
            np.concatenate([self._points, pts])
        if self._points.shape[0] > self.max_points:
            self._points = self._points[-self.max_points:]

    def prune_around(self, center_xy, radius: float) -> int:
        """Drop points farther than ``radius`` (xy) from a GLIM-frame
        center. The policy grid only needs a local window; pruning
        keeps the accumulated cache (and the per-step grid build and
        per-cloud concatenation) from growing to the FIFO cap, which
        collapsed the sim real-time factor in viz runs. Returns the
        number dropped."""
        if self._points.shape[0] == 0:
            return 0
        dx = self._points[:, 0] - float(center_xy[0])
        dy = self._points[:, 1] - float(center_xy[1])
        keep = dx * dx + dy * dy <= float(radius) * float(radius)
        dropped = int(np.count_nonzero(~keep))
        if dropped:
            self._points = self._points[keep]
        return dropped

    def set_alignment(self, alignment: PlanarAlignment) -> bool:
        if self.alignment is not None:
            return False
        self.alignment = alignment
        return True
