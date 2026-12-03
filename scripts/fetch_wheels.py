#!/usr/bin/env python3
"""Resume and verify pinned x86-64 Python 3.12 wheels for Docker builds.

Uses only the Python standard library. The wheelhouse is optional; Docker still
fetches other dependencies normally and verifies them using pip's checks.
"""

import argparse
import hashlib
import http.client
from pathlib import Path
import re
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent.parent
WHEELHOUSE = ROOT / 'wheelhouse'
WHEELS = {
    'onnxruntime': (
        'onnxruntime-1.20.1-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl',
        'https://files.pythonhosted.org/packages/47/42/'
        '2f71f5680834688a9c81becbe5c5bb996fd33eaed5c66ae0606c3b1d6a02/'
        'onnxruntime-1.20.1-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl',
        13333903,
    ),
    'mujoco': (
        'mujoco-3.3.7-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl',
        'https://files.pythonhosted.org/packages/27/45/'
        'f59df4d11130799bbded258ead963d7d58c93430b90ad93fc4b109e90179/'
        'mujoco-3.3.7-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl',
        6853281,
    ),
}


def read_manifest(path):
    hashes = {}
    for line in path.read_text(encoding='utf-8').splitlines():
        digest, name = line.split()
        if not re.fullmatch(r'[0-9a-f]{64}', digest) or Path(name).name != name or name in hashes:
            raise ValueError(f'Invalid wheel manifest entry: {line}')
        hashes[name] = digest
    return hashes


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open('rb') as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def fetch(url, destination, expected_size, expected_hash, *, attempts=8):
    """Download with HTTP Range resumption. Promote only after length and hash match."""
    destination = Path(destination)
    partial = destination.with_name(destination.name + '.part')
    if destination.exists():
        if destination.stat().st_size == expected_size and sha256_file(destination) == expected_hash:
            print(f'Already verified: {destination.name}')
            return
        raise ValueError(f'Existing wheel failed verification: {destination}. Move or remove it before retrying.')
    destination.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, attempts + 1):
        offset = partial.stat().st_size if partial.exists() else 0
        if offset > expected_size:
            raise ValueError(f'Partial file is too large: {partial}. Move or remove it before retrying.')
        if offset == expected_size:
            if sha256_file(partial) != expected_hash:
                raise ValueError(f'SHA-256 mismatch for {partial}; it was not installed. Move or remove it before retrying.')
            partial.replace(destination)
            print(f'Verified {destination.name}: {expected_hash}')
            return
        headers = {'Accept-Encoding': 'identity'}
        if offset:
            headers['Range'] = f'bytes={offset}-'
        print(f'{destination.name}: attempt {attempt}/{attempts}, starting at {offset}/{expected_size} bytes', flush=True)
        try:
            with urlopen(Request(url, headers=headers), timeout=60) as response:
                status = response.getcode()
                if offset and status == 206:
                    content_range = response.headers.get('Content-Range', '')
                    if not re.fullmatch(rf'bytes {offset}-\d+/{expected_size}', content_range):
                        raise ValueError(f'Unexpected Content-Range: {content_range}')
                    mode = 'ab'
                elif status == 200:
                    # A server that ignores Range returned a full file, not a suffix.
                    mode = 'wb'
                else:
                    raise ValueError(f'Unexpected HTTP status: {status}')
                with partial.open(mode) as output:
                    written = offset if mode == 'ab' else 0
                    while True:
                        interrupted = None
                        try:
                            chunk = response.read(64 * 1024)
                        except http.client.IncompleteRead as exc:
                            chunk = exc.partial
                            interrupted = exc
                        if written + len(chunk) > expected_size:
                            raise ValueError('Server sent more bytes than expected; download was not installed.')
                        output.write(chunk)
                        written += len(chunk)
                        if interrupted is not None:
                            raise interrupted
                        if not chunk:
                            break
        except (HTTPError, URLError, TimeoutError, OSError, http.client.IncompleteRead) as exc:
            print(f'Download interrupted: {exc}', file=sys.stderr)
        if partial.exists() and partial.stat().st_size == expected_size:
            if sha256_file(partial) != expected_hash:
                raise ValueError(f'SHA-256 mismatch for {partial}; it was not installed. Move or remove it before retrying.')
            partial.replace(destination)
            print(f'Verified {destination.name}: {expected_hash}')
            return
        if attempt < attempts:
            time.sleep(min(attempt, 5))
    raise RuntimeError(f'Download incomplete after {attempts} attempts. Run the command again to resume {partial}.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('packages', nargs='*', metavar='PACKAGE',
                        help='Packages to fetch: onnxruntime, mujoco (default: both)')
    args = parser.parse_args()
    invalid = [name for name in args.packages if name not in WHEELS]
    if invalid:
        parser.error('unknown package(s): ' + ', '.join(invalid))
    try:
        hashes = read_manifest(WHEELHOUSE / 'SHA256SUMS')
        for name in args.packages or list(WHEELS):
            filename, url, size = WHEELS[name]
            fetch(url, WHEELHOUSE / filename, size, hashes[filename])
    except (KeyError, ValueError, RuntimeError) as exc:
        print(f'Error: {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
