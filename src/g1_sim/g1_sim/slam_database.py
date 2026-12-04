"""Create isolated RTAB-Map run directories without modifying a source map."""
import os
import sqlite3
from pathlib import Path


def prepare_slam_database(mode, directory, source=''):
    """Return a new map path. Localization uses a consistent SQLite backup.

    The directory must not exist. The mapping database itself must not be
    pre-created: RTAB-Map decides whether to initialize its schema from file
    existence. Call only for a new run, with the original mapping process stopped.
    """
    if mode not in ('mapping', 'localization'):
        raise ValueError('Invalid SLAM mode')
    if not directory or not os.path.isabs(directory) or os.path.normpath(directory) == '/':
        raise ValueError('SLAM run directory must be a new absolute directory')
    if mode == 'mapping' and source:
        raise ValueError('A source map is only valid in localization mode')
    if mode == 'localization' and not source:
        raise ValueError('Localization requires an existing RTAB-Map database')
    if os.path.lexists(directory):
        raise FileExistsError(f'SLAM run directory already exists: {directory}')
    input_db = None
    if mode == 'localization':
        if not os.path.isfile(source):
            raise ValueError('Localization source database does not exist')
        try:
            input_db = sqlite3.connect(Path(source).resolve().as_uri() + '?mode=ro', uri=True, timeout=3)
            if input_db.execute('PRAGMA quick_check').fetchone()[0] != 'ok':
                raise ValueError('Source database integrity check failed')
            tables = {row[0] for row in input_db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if not {'Admin', 'Node', 'Data'}.issubset(tables):
                raise ValueError('Source is not a recognized RTAB-Map database')
            if input_db.execute('SELECT COUNT(*) FROM Node WHERE id > 0').fetchone()[0] == 0:
                raise ValueError('Source RTAB-Map database contains no mapping nodes')
        except (sqlite3.Error, OSError, ValueError):
            if input_db:
                input_db.close()
            raise
    created = False
    try:
        os.mkdir(directory, mode=0o700)
        created = True
        target = os.path.join(directory, 'map.db')
        if input_db:
            dest = sqlite3.connect(target)
            try:
                input_db.backup(dest)
            finally:
                dest.close()
        return target
    except (OSError, sqlite3.Error):
        if created and os.path.isdir(directory):
            candidate = os.path.join(directory, 'map.db')
            if os.path.isfile(candidate):
                os.unlink(candidate)
            os.rmdir(directory)
        raise
    finally:
        if input_db:
            input_db.close()
