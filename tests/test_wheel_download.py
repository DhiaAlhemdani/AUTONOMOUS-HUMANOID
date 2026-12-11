"""Exercise interrupted, ignored-range, and corrupted downloads without the network."""

import contextlib
import hashlib
import http.client
import io
import os
import subprocess
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'scripts'))
import fetch_wheels  # noqa: E402


class Response:
    def __init__(self, status, headers, chunks):
        self.status = status
        self.headers = headers
        self.chunks = iter(chunks)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def getcode(self):
        return self.status

    def read(self, size):
        chunk = next(self.chunks, b'')
        if isinstance(chunk, Exception):
            raise chunk
        return chunk


class FetchWheelTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / 'test.whl'
        self.content = b'123456789abcdef'
        self.digest = hashlib.sha256(self.content).hexdigest()

    def fetch(self, attempts=3):
        with patch('fetch_wheels.time.sleep'), contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            fetch_wheels.fetch('https://example.invalid/wheel', self.path,
                               len(self.content), self.digest, attempts=attempts)

    def test_resumes_after_incomplete_read(self):
        calls = []
        def open_response(request, timeout):
            calls.append(request.get_header('Range'))
            if len(calls) == 1:
                return Response(200, {}, [self.content[:3], http.client.IncompleteRead(self.content[3:5], 10)])
            self.assertEqual(request.get_header('Range'), 'bytes=5-')
            return Response(206, {'Content-Range': f'bytes 5-14/{len(self.content)}'}, [self.content[5:]])
        with patch('fetch_wheels.urlopen', side_effect=open_response):
            self.fetch()
        self.assertEqual(self.path.read_bytes(), self.content)
        self.assertFalse(self.path.with_name(self.path.name + '.part').exists())
        self.assertEqual(calls, [None, 'bytes=5-'])

    def test_server_ignoring_range_restarts_from_zero(self):
        self.path.with_name(self.path.name + '.part').write_bytes(b'old')
        with patch('fetch_wheels.urlopen', return_value=Response(200, {}, [self.content])):
            self.fetch()
        self.assertEqual(self.path.read_bytes(), self.content)

    def test_hash_mismatch_is_never_promoted(self):
        with patch('fetch_wheels.urlopen', return_value=Response(200, {}, [b'X' * len(self.content)])):
            with self.assertRaisesRegex(ValueError, 'SHA-256 mismatch'):
                self.fetch()
        self.assertFalse(self.path.exists())
        self.assertTrue(self.path.with_name(self.path.name + '.part').exists())

    def test_wrong_content_range_is_rejected(self):
        self.path.with_name(self.path.name + '.part').write_bytes(b'123')
        with patch('fetch_wheels.urlopen', return_value=Response(206, {'Content-Range': 'bytes 0-14/15'}, [self.content])):
            with self.assertRaisesRegex(ValueError, 'Unexpected Content-Range'):
                self.fetch()
        self.assertFalse(self.path.exists())

    def test_oversized_response_is_not_installed(self):
        with patch('fetch_wheels.urlopen', return_value=Response(200, {}, [self.content + b'extra'])):
            with self.assertRaisesRegex(ValueError, 'more bytes than expected'):
                self.fetch()
        self.assertFalse(self.path.exists())

    def test_existing_valid_file_is_reused(self):
        self.path.write_bytes(self.content)
        with patch('fetch_wheels.urlopen') as opener:
            self.fetch()
            opener.assert_not_called()

    def test_existing_bad_file_is_not_overwritten(self):
        self.path.write_bytes(b'bad')
        with patch('fetch_wheels.urlopen') as opener:
            with self.assertRaisesRegex(ValueError, 'Existing wheel failed verification'):
                self.fetch()
            opener.assert_not_called()
        self.assertEqual(self.path.read_bytes(), b'bad')

    def test_default_cli_fetches_all_cpu_wheels(self):
        with patch.object(sys, 'argv', ['fetch_wheels.py']), patch('fetch_wheels.fetch') as download:
            self.assertEqual(fetch_wheels.main(), 0)
        self.assertEqual(download.call_count, len(fetch_wheels.WHEELS))

    def test_gpu_group_fetches_each_gpu_wheel_only_once(self):
        with patch.object(sys, 'argv', ['fetch_wheels.py', 'gpu', 'jaxlib']), patch('fetch_wheels.fetch') as download:
            self.assertEqual(fetch_wheels.main(), 0)
        self.assertEqual(download.call_count, len(fetch_wheels.GPU_WHEELS))
        self.assertTrue(all(call.args[1].parent == fetch_wheels.GPU_WHEELHOUSE for call in download.call_args_list))

    def test_individual_gpu_wheel_leaves_cpu_defaults_alone(self):
        with patch.object(sys, 'argv', ['fetch_wheels.py', 'warp-lang']), patch('fetch_wheels.fetch') as download:
            self.assertEqual(fetch_wheels.main(), 0)
        self.assertEqual(download.call_count, 1)
        self.assertEqual(download.call_args.args[1].name, fetch_wheels.GPU_WHEELS['warp-lang'][0])

    def test_gpu_manifest_contains_exact_wheel_names(self):
        manifest = fetch_wheels.read_manifest(fetch_wheels.GPU_WHEELHOUSE / 'SHA256SUMS')
        self.assertEqual(set(manifest), {item[0] for item in fetch_wheels.GPU_WHEELS.values()})
        self.assertTrue(set(manifest).isdisjoint(fetch_wheels.read_manifest(fetch_wheels.WHEELHOUSE / 'SHA256SUMS')))

    def test_manifest_contains_exact_wheel_names(self):
        manifest = fetch_wheels.read_manifest(fetch_wheels.WHEELHOUSE / 'SHA256SUMS')
        self.assertEqual(set(manifest), {item[0] for item in fetch_wheels.WHEELS.values()})


class GpuDockerWheelTest(unittest.TestCase):
    """Exercise the actual Docker RUN shell, replacing pip with a recorder."""

    def run_install(self, bad=False):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            wheelhouse = root / 'wheelhouse'
            wheelhouse.mkdir()
            wheel = wheelhouse / 'recognized.whl'
            wheel.write_bytes(b'bad' if bad else b'good')
            (wheelhouse / 'unrecognized.whl').write_bytes(b'not verified')
            digest = hashlib.sha256(b'good').hexdigest()
            (wheelhouse / 'SHA256SUMS').write_text(
                f'{digest}  recognized.whl\n{digest}  missing.whl\n')
            pip = root / 'python3'
            pip.write_text("#!/bin/sh\necho \"$*\" >> \"$PIP_LOG\"\n")
            pip.chmod(0o755)
            dockerfile = (fetch_wheels.ROOT / 'Dockerfile').read_text()
            command = dockerfile.split('RUN --mount=', 1)[1].split('\n', 1)[1].split('\n\n', 1)[0]
            command = command.replace('/tmp/gpu-wheelhouse', str(wheelhouse))
            env = dict(os.environ, PATH=f'{root}:' + os.environ['PATH'], PIP_LOG=str(root / 'pip.log'))
            result = subprocess.run(['/bin/sh', '-c', command], env=env, capture_output=True, text=True)
            log = (root / 'pip.log').read_text() if (root / 'pip.log').exists() else ''
            return result, log

    def test_valid_recognized_wheel_is_installed_and_unlisted_is_ignored(self):
        result, log = self.run_install()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('--no-deps', log)
        self.assertIn('recognized.whl', log)
        self.assertNotIn('unrecognized.whl', log)
        self.assertNotIn('missing.whl', log)
        self.assertIn('jaxlib==0.5.3', log)
        self.assertIn('warp-lang==1.9.1', log)

    def test_corrupt_recognized_wheel_aborts_before_pip(self):
        result, log = self.run_install(bad=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(log, '')


if __name__ == '__main__':
    unittest.main()
