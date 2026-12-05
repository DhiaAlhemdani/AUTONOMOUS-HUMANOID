"""Streaming, integrity-checked recording for instantaneous KISS scans and evaluation truth.

Not a rosbag. Scan payloads are the exact packed little-endian XYZ bytes supplied
by the simulator; the truth stream is never fed to KISS or published as TF.
"""
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
import struct

import numpy as np

VERSION = 1
MAGIC = b'G1KISS01'
MAX_POINTS = 200_000
MAX_SCAN_BYTES = 2 * 1024**3
MAX_DURATION_NS = 600 * 1_000_000_000


def scan_payload(msg):
    fields = [(f.name, f.offset, f.datatype, f.count) for f in msg.fields]
    if (msg.header.frame_id != 'g1_tracking_link' or fields != [('x', 0, 7, 1), ('y', 4, 7, 1), ('z', 8, 7, 1)]
            or msg.is_bigendian or msg.height != 1 or msg.point_step != 12
            or msg.width < 0 or msg.width > MAX_POINTS or msg.row_step != msg.width * 12):
        raise ValueError('Unexpected scan frame or PointCloud2 layout; cannot replay faithfully')
    raw = bytes(msg.data)
    if len(raw) != msg.width * 12 or not np.isfinite(np.frombuffer(raw, dtype='<f4')).all():
        raise ValueError('Malformed or non-finite scan payload')
    return raw


def stamp_ns(stamp):
    if not 0 <= stamp.nanosec < 1_000_000_000:
        raise ValueError('Invalid nanosecond field')
    value = int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)
    if not 0 < value < 2**63:
        raise ValueError('Invalid simulation timestamp')
    return value


def truth_tuple(msg):
    if msg.header.frame_id != 'ground_truth_world':
        raise ValueError('Unexpected evaluation truth frame')
    p, q = msg.pose.position, msg.pose.orientation
    v = tuple(float(x) for x in (p.x, p.y, p.z, q.w, q.x, q.y, q.z))
    if not all(math.isfinite(x) for x in v) or math.hypot(*v[3:]) < 1e-9:
        raise ValueError('Invalid truth pose')
    return v


class Writer:
    """Create a new file exclusively; only a clean close marks it usable."""
    def __init__(self, path):
        self.path = Path(path)
        fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        os.close(fd)
        self.db = sqlite3.connect(self.path)
        self.db.executescript('''CREATE TABLE metadata (json TEXT NOT NULL);
            CREATE TABLE scans (stamp_ns INTEGER PRIMARY KEY, xyz BLOB NOT NULL);
            CREATE TABLE truth (stamp_ns INTEGER PRIMARY KEY, pose BLOB NOT NULL);''')
        self.db.execute('INSERT INTO metadata VALUES (?)', (json.dumps({'version': VERSION, 'state': 'recording'}),))
        self.db.commit()
        self.last = {'scan': None, 'truth': None}
        self.count = {'scan': 0, 'truth': 0}
        self.hashes = {'scan': hashlib.sha256(), 'truth': hashlib.sha256()}
        self.first = {'scan': None, 'truth': None}
        self.gaps = {'scan': 0, 'truth': 0}
        self.large_gaps = {'scan': 0, 'truth': 0}
        self.total_bytes = 0
        self.pending = 0
        self.closed = False

    def _add(self, kind, stamp, payload):
        if self.closed or not isinstance(stamp, int) or isinstance(stamp, bool) or not 0 < stamp < 2**63:
            raise ValueError('Invalid recording timestamp or closed writer')
        previous = self.last[kind]
        if previous is not None and stamp <= previous:
            raise ValueError(f'Non-increasing {kind} stamp; recording cannot be replayed safely')
        if self.first[kind] is not None and stamp - self.first[kind] > MAX_DURATION_NS:
            raise ValueError('Recording exceeded the 10 minute simulation-time limit')
        self.first[kind] = stamp if self.first[kind] is None else self.first[kind]
        if previous is not None:
            self.gaps[kind] = max(self.gaps[kind], stamp - previous)
            self.large_gaps[kind] += int(stamp - previous > 500_000_000)
        self.last[kind], self.count[kind] = stamp, self.count[kind] + 1
        self.hashes[kind].update(struct.pack('<qQ', stamp, len(payload)))
        self.hashes[kind].update(payload)
        self.pending += 1

    def scan(self, stamp, raw):
        if not isinstance(raw, bytes) or len(raw) % 12 or len(raw) // 12 > MAX_POINTS:
            raise ValueError('Invalid scan bytes')
        if self.total_bytes + len(raw) > MAX_SCAN_BYTES:
            raise ValueError('Recording exceeded its 2 GiB scan limit')
        self._add('scan', stamp, raw)
        self.db.execute('INSERT INTO scans VALUES (?,?)', (stamp, raw))
        self.total_bytes += len(raw)
        self._commit_periodically()

    def truth(self, stamp, pose):
        if len(pose) != 7 or not all(math.isfinite(v) for v in pose) or math.hypot(*pose[3:]) < 1e-9:
            raise ValueError('Invalid truth pose')
        raw = struct.pack('<7d', *pose)
        self._add('truth', stamp, raw)
        self.db.execute('INSERT INTO truth VALUES (?,?)', (stamp, raw))
        self._commit_periodically()

    def _commit_periodically(self):
        if self.pending >= 200:
            self.db.commit()
            self.pending = 0

    def close(self, *, clean):
        if self.closed:
            return
        meta = {'version': VERSION, 'state': 'closed' if clean else 'failed',
                'scan_bytes': self.total_bytes,
                'scan_topic': '/g1/fusion/lidar_geometry', 'scan_frame': 'g1_tracking_link',
                'scan_layout': 'height=1, little-endian packed float32 x,y,z',
                'truth_topic': '/g1/ground_truth/tracking_pose', 'truth_frame': 'ground_truth_world',
                'streams': {k: {'count': self.count[k], 'first_stamp_ns': self.first[k],
                                'last_stamp_ns': self.last[k], 'max_gap_ns': self.gaps[k],
                                'gaps_over_0_5s': self.large_gaps[k],
                                'sha256': self.hashes[k].hexdigest()} for k in ('scan', 'truth')},
                'limitations': 'Received samples only; DDS delivery loss cannot be ruled out. Truth is evaluation only.'}
        self.db.execute('UPDATE metadata SET json=?', (json.dumps(meta, allow_nan=False),))
        self.db.commit()
        self.db.close()
        self.closed = True
        return meta


def open_recording(path):
    path = Path(path)
    if not path.is_file():
        raise ValueError('Recording does not exist')
    db = sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)
    try:
        if db.execute('PRAGMA integrity_check').fetchone()[0] != 'ok':
            raise ValueError('Recording failed SQLite integrity check')
        rows = db.execute('SELECT json FROM metadata').fetchall()
        if len(rows) != 1:
            raise ValueError('Invalid recording metadata')
        meta = json.loads(rows[0][0])
        if meta.get('version') != VERSION or meta.get('state') != 'closed':
            raise ValueError('Recording is incomplete or has an unsupported format')
        if any(meta['streams'][k]['count'] < 2 for k in ('scan', 'truth')):
            raise ValueError('Recording needs at least two scans and truth poses')
        return db, meta
    except Exception:
        db.close()
        raise


def export_binary(db, meta, path):
    """Verify both stream digests, export original XYZ bytes, and return truth and stamps."""
    hashes = {k: hashlib.sha256() for k in ('scan', 'truth')}
    counts = {'scan': 0, 'truth': 0}
    truth, stamps = [], []
    with open(path, 'xb') as f:
        f.write(MAGIC)
        for t, payload in db.execute('SELECT stamp_ns, xyz FROM scans ORDER BY stamp_ns'):
            raw = bytes(payload)
            if t <= 0 or (stamps and t <= stamps[-1]) or len(raw) % 12 or len(raw)//12 > MAX_POINTS:
                raise ValueError('Invalid stored scan')
            if not np.isfinite(np.frombuffer(raw, dtype='<f4')).all():
                raise ValueError('Non-finite stored scan')
            hashes['scan'].update(struct.pack('<qQ', t, len(raw)))
            hashes['scan'].update(raw)
            f.write(struct.pack('<qI', t, len(raw)//12))
            f.write(raw)
            stamps.append(t)
            counts['scan'] += 1
    previous_truth_ns = 0
    for t, payload in db.execute('SELECT stamp_ns,pose FROM truth ORDER BY stamp_ns'):
        raw = bytes(payload)
        if t <= previous_truth_ns or len(raw) != 56:
            raise ValueError('Invalid stored truth')
        pose = struct.unpack('<7d', raw)
        if not all(math.isfinite(v) for v in pose) or math.hypot(*pose[3:]) < 1e-9:
            raise ValueError('Invalid stored truth')
        hashes['truth'].update(struct.pack('<qQ', t, len(raw)))
        hashes['truth'].update(raw)
        truth.append((t * 1e-9, tuple(pose[:3]), tuple(pose[3:])))
        previous_truth_ns = t
        counts['truth'] += 1
    for kind in ('scan', 'truth'):
        if counts[kind] != meta['streams'][kind]['count'] or hashes[kind].hexdigest() != meta['streams'][kind]['sha256']:
            raise ValueError(f'{kind} hash or count mismatch')
    return truth, stamps
