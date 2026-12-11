"""Small, explicit SQLite container for ROS CDR fusion experiment recordings.

Not a rosbag: samples are ordered for playback by header stamp, not by live
callback arrival. This module never imports ROS or deserializes CDR data.
"""
import hashlib
import json
import math
import os
import sqlite3
import uuid
from pathlib import Path

KINDS = ('tf', 'imu', 'icp', 'truth')
PRIORITY = {'tf': 0, 'truth': 1, 'imu': 2, 'icp': 3}
VERSION = 1


def summarize(events):
    """Check monotonic per-stream stamps and summarize coverage in arrival order."""
    streams = {k: [] for k in KINDS}
    hashes = {k: hashlib.sha256() for k in KINDS}
    for kind, stamp, data in events:
        if kind not in streams or not isinstance(stamp, int) or isinstance(stamp, bool) or stamp <= 0:
            raise ValueError('Invalid recording kind or timestamp')
        if not isinstance(data, bytes) or not data:
            raise ValueError('Empty or invalid CDR message')
        if streams[kind] and stamp <= streams[kind][-1]:
            raise ValueError(f'Non-increasing {kind} timestamps')
        streams[kind].append(stamp)
        hashes[kind].update(stamp.to_bytes(8, 'big', signed=True))
        hashes[kind].update(len(data).to_bytes(8, 'big'))
        hashes[kind].update(data)
    result = {}
    for kind, stamps in streams.items():
        if len(stamps) < 2:
            raise ValueError(f'Insufficient {kind} messages')
        result[kind] = {'count': len(stamps), 'first_stamp_ns': stamps[0], 'last_stamp_ns': stamps[-1],
                        'max_gap_ns': max(b-a for a, b in zip(stamps, stamps[1:])),
                        'sha256': hashes[kind].hexdigest()}
    return result


def validate_coverage(summary, duration_s):
    if not math.isfinite(duration_s) or duration_s <= 1:
        raise ValueError('Recording duration must exceed one second')
    end = int(round(duration_s * 1e9))
    for kind in KINDS:
        item = summary[kind]
        # 3x nominal for the 100 Hz streams: a shared-runner hiccup drops one
        # sample (20 ms gap seen on CI with 1199/1200); real stalls still fail.
        # icp runs through rtabmap on the shared runner: pipeline warmup there
        # delays the first sample to ~0.3 s and leaves ~0.4 s stamp gaps
        # (observed 2026-12-11, four CI runs), so all three icp rules use 1 s
        # tolerances (2.5-3x observed). Real failures still trip: death before
        # 1 s or after end-1 s, or any stall over 1 s; truth/imu stay strict.
        max_gap = 1_000_000_000 if kind == 'icp' else 30_000_000
        max_start = 1_000_000_001 if kind == 'icp' else 10_000_001
        tail = 1_000_000_000 if kind == 'icp' else 50_000_000
        if item['first_stamp_ns'] > max_start or item['last_stamp_ns'] < end - tail or item['max_gap_ns'] > max_gap:
            raise ValueError(f'{kind} has inadequate startup, end or gap coverage: {item}')


def write_recording(path, events, metadata):
    """Atomically create a new recording; never overwrite an existing file."""
    if os.path.exists(path):
        raise FileExistsError(path)
    summary = summarize(events)
    validate_coverage(summary, metadata['duration_s'])
    metadata = dict(metadata, version=VERSION, streams=summary,
                    ordering='live callback order stored; replay sorts by header stamp, then TF, truth, IMU, ICP')
    temporary = path + '.partial-' + uuid.uuid4().hex
    try:
        con = sqlite3.connect(temporary)
        try:
            con.execute('CREATE TABLE metadata (json TEXT NOT NULL)')
            con.execute('CREATE TABLE events (seq INTEGER PRIMARY KEY, kind TEXT NOT NULL, stamp_ns INTEGER NOT NULL, data BLOB NOT NULL)')
            con.execute('INSERT INTO metadata VALUES (?)', (json.dumps(metadata, allow_nan=False),))
            con.executemany('INSERT INTO events (kind, stamp_ns, data) VALUES (?, ?, ?)', events)
            con.commit()
        finally:
            con.close()
        # Hard-link publication is atomic and fails if another file already exists.
        os.link(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return metadata


def load_recording(path):
    con = sqlite3.connect(Path(path).resolve().as_uri() + '?mode=ro', uri=True)
    try:
        if con.execute('PRAGMA integrity_check').fetchone()[0] != 'ok':
            raise ValueError('Recording database failed integrity check')
        rows = con.execute('SELECT json FROM metadata').fetchall()
        if len(rows) != 1:
            raise ValueError('Invalid recording metadata')
        metadata = json.loads(rows[0][0])
        if metadata.get('version') != VERSION:
            raise ValueError('Unsupported recording version')
        events = [(k, t, bytes(data)) for k, t, data in con.execute('SELECT kind, stamp_ns, data FROM events ORDER BY seq')]
    finally:
        con.close()
    summary = summarize(events)
    if summary != metadata.get('streams'):
        raise ValueError('Recording stream hashes or counts do not match metadata')
    validate_coverage(summary, metadata['duration_s'])
    events.sort(key=lambda event: (event[1], PRIORITY[event[0]]))
    return metadata, events
