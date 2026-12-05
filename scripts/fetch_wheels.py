#!/usr/bin/env python3
"""Resume and verify pinned x86-64 Python 3.12 wheels for Docker builds.

Uses only the Python standard library. CPU and GPU wheelhouses are optional;
Docker verifies available files before use and can fetch missing dependencies.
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
GPU_WHEELHOUSE = ROOT / 'gpu-wheelhouse'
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


GPU_WHEELS = {
    'jax': ('jax-0.5.3-py3-none-any.whl',
        'https://files.pythonhosted.org/packages/86/bb/fdc6513a9aada13fd21e9860e2adee5f6eea2b4f0a145b219288875acb26/jax-0.5.3-py3-none-any.whl', 2406371),
    'jaxlib': ('jaxlib-0.5.3-cp312-cp312-manylinux2014_x86_64.whl',
        'https://files.pythonhosted.org/packages/3e/03/bace4acec295febca9329b3d2dd927b8ac74841e620e0d675f76109b805b/jaxlib-0.5.3-cp312-cp312-manylinux2014_x86_64.whl', 105132789),
    'mujoco-mjx': ('mujoco_mjx-3.3.7-py3-none-any.whl',
        'https://files.pythonhosted.org/packages/e0/32/2aad9e9107fcc6dd6cc503e74ad78e2a6ed74a55cbc2498b3a5eac9104f0/mujoco_mjx-3.3.7-py3-none-any.whl', 6959457),
    'warp-lang': ('warp_lang-1.9.1-py3-none-manylinux_2_28_x86_64.whl',
        'https://files.pythonhosted.org/packages/a8/35/bde91ead2c8e6f9f3a1c0faaac85724b6d6411ce2c6743ffe2b94e94b6bc/warp_lang-1.9.1-py3-none-manylinux_2_28_x86_64.whl', 132023480),
    'scipy': ('scipy-1.17.1-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl',
        'https://files.pythonhosted.org/packages/01/8e/1e35281b8ab6d5d72ebe9911edcdffa3f36b04ed9d51dec6dd140396e220/scipy-1.17.1-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl', 35235890),
    'ml-dtypes': ('ml_dtypes-0.5.4-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl',
        'https://files.pythonhosted.org/packages/3a/cb/28ce52eb94390dda42599c98ea0204d74799e4d8047a0eb559b6fd648056/ml_dtypes-0.5.4-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl', 5009002),
    'trimesh': ('trimesh-5.2.2-py3-none-any.whl',
        'https://files.pythonhosted.org/packages/65/6a/b762dba087a749a45db73b0dde30c00661f9181dbe3ca4cba1cab28fcdae/trimesh-5.2.2-py3-none-any.whl', 755355),
    'opt-einsum': ('opt_einsum-3.4.0-py3-none-any.whl',
        'https://files.pythonhosted.org/packages/23/cd/066e86230ae37ed0be70aae89aabf03ca8d9f39c8aea0dec8029455b5540/opt_einsum-3.4.0-py3-none-any.whl', 71932),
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
                        help='Packages: onnxruntime, mujoco, gpu (all GPU wheels), or individual GPU package names; default: the two CPU wheels')
    args = parser.parse_args()
    invalid = [name for name in args.packages if name not in WHEELS and name not in GPU_WHEELS and name != 'gpu']
    if invalid:
        parser.error('unknown package(s): ' + ', '.join(invalid))
    try:
        requested = args.packages or list(WHEELS)
        names = []
        for name in requested:
            names.extend(GPU_WHEELS if name == 'gpu' else [name])
        # De-duplicate while preserving the order requested by the caller.
        for name in dict.fromkeys(names):
            is_gpu = name in GPU_WHEELS
            directory = GPU_WHEELHOUSE if is_gpu else WHEELHOUSE
            filename, url, size = (GPU_WHEELS if is_gpu else WHEELS)[name]
            hashes = read_manifest(directory / 'SHA256SUMS')
            fetch(url, directory / filename, size, hashes[filename])
    except (KeyError, ValueError, RuntimeError) as exc:
        print(f'Error: {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
