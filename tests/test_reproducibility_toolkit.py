"""Exercise the image preservation, delta and build-stack scripts without a
Docker daemon, network, or GPU.

A fake `docker` executable records every invocation and synthesizes the small
outputs the scripts consume (inspect formats, save tars, export tars, volume
tarballs). The tests also assert the destructive-command guarantees: the
preservation and build scripts never remove or retag anything, and the delta
script only removes the helper containers it created.
"""
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = (
    ROOT / 'docker/preserve-artifacts.sh',
    ROOT / 'docker/image-delta.sh',
    ROOT / 'docker/build-glim-stack.sh',
    ROOT / 'docker/run-viewer.sh',
    # Appended (not inserted): tests index SCRIPTS positionally.
    ROOT / 'docker/build-runtime.sh',
)

SHIM = r'''#!/usr/bin/env python3
import hashlib
import io
import json
import os
import sys
import tarfile

args = sys.argv[1:]
with open(os.environ['SHIM_LOG'], 'a') as fh:
    fh.write(json.dumps(args) + '\n')
if args and args[0] == '--context':
    args = args[2:]
if not args:
    sys.exit('shim: missing command')
cmd = args[0]

def sha(text):
    return 'sha256:' + hashlib.sha256(text.encode()).hexdigest()

def image_id(tag):
    same = [t for t in os.environ.get('FAKE_SAME_ID_TAGS', '').split(',') if t]
    if len(same) > 1 and tag in same:
        tag = same[0]
    return sha(tag)

def safe_name(tag):
    return tag.replace(':', '_').replace('/', '_')

if cmd == 'image' and len(args) > 1 and args[1] == 'inspect':
    tag = args[-1]
    if tag.startswith('missing'):
        print('Error: No such image: ' + tag, file=sys.stderr)
        sys.exit(1)
    if '-f' not in args:
        print(json.dumps({'Id': image_id(tag), 'RepoTags': [tag], 'Size': 1048576}))
        sys.exit(0)
    fmt = args[args.index('-f') + 1]
    known = {
        '{{.Id}}': image_id(tag),
        '{{.Size}}': '1048576',
        '{{json .RepoTags}}': json.dumps([tag]),
    }
    if fmt not in known:
        sys.exit('shim: unsupported image inspect format: ' + fmt)
    print(known[fmt])
elif cmd == 'image' and len(args) > 1 and args[1] == 'save':
    path = args[args.index('-o') + 1]
    with tarfile.open(path, 'w') as tar:
        info = tarfile.TarInfo('layer.txt')
        data = b'shim layer'
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
elif cmd == 'image' and len(args) > 1 and args[1] == 'history':
    print('sha256:deadbeef /bin/sh -c #(nop) shim history')
elif cmd == 'volume' and len(args) > 1 and args[1] == 'inspect':
    name = args[-1]
    if name.startswith('missing'):
        print('Error: no such volume: ' + name, file=sys.stderr)
        sys.exit(1)
    print(json.dumps({'Name': name, 'Driver': 'local'}))
elif cmd == 'create':
    tag = args[1]
    if tag.startswith('missing'):
        print('Error: No such image: ' + tag, file=sys.stderr)
        sys.exit(1)
    cid = 'c' + hashlib.sha1(tag.encode()).hexdigest()[:10]
    with open(os.environ['SHIM_STATE'], 'a') as fh:
        fh.write(cid + '\t' + tag + '\n')
    print(cid)
elif cmd == 'export':
    cid = args[1]
    tag = None
    state = os.environ['SHIM_STATE']
    if os.path.exists(state):
        with open(state) as fh:
            for line in fh:
                parts = line.rstrip('\n').split('\t')
                if len(parts) == 2 and parts[0] == cid:
                    tag = parts[1]
    if tag is None:
        sys.exit('shim: unknown container: ' + cid)
    tar_path = os.path.join(os.environ['FAKE_TAR_DIR'], safe_name(tag) + '.tar')
    with open(tar_path, 'rb') as fh:
        sys.stdout.buffer.write(fh.read())
elif cmd == 'rm':
    cid = args[1]
    if not cid.startswith('c'):
        sys.exit('shim: refusing to remove non-helper container: ' + cid)
elif cmd == 'run':
    backup_host = None
    tar_member = None
    i = 0
    while i < len(args):
        if args[i] == '-v' and i + 1 < len(args):
            spec = args[i + 1]
            if spec.endswith(':/backup'):
                backup_host = spec[:-len(':/backup')]
            i += 1
        elif args[i] == '-czf' and i + 1 < len(args):
            tar_member = os.path.basename(args[i + 1])
            i += 1
        i += 1
    if backup_host is None or tar_member is None:
        sys.exit('shim: unexpected docker run: ' + json.dumps(args))
    with tarfile.open(os.path.join(backup_host, tar_member), 'w:gz') as tar:
        info = tarfile.TarInfo('map.db')
        data = b'shim volume'
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
elif cmd == 'build':
    pass
elif cmd == 'version':
    print('27.0.1')
elif cmd == 'context' and len(args) > 1 and args[1] == 'show':
    print(os.environ.get('SHIM_ACTIVE_CONTEXT', 'default'))
else:
    sys.exit('shim: unexpected command: ' + json.dumps(args))
'''


def make_tar(path, files):
    with tarfile.open(path, 'w') as tar:
        for name, content in files.items():
            data = content.encode()
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))


class ToolkitTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.directory = Path(self.tmp.name)
        shim_dir = self.directory / 'bin'
        shim_dir.mkdir()
        shim = shim_dir / 'docker'
        shim.write_text(SHIM)
        shim.chmod(0o755)
        self.log = self.directory / 'docker.log'
        self.state = self.directory / 'docker.state'
        self.tar_dir = self.directory / 'tars'
        self.tar_dir.mkdir()
        for path in SCRIPTS:
            self.assertTrue(path.is_file(), path)

    def run_script(self, script, *args, extra_env=None):
        env = {
            **os.environ,
            'PATH': str(self.directory / 'bin') + os.pathsep + os.environ['PATH'],
            'SHIM_LOG': str(self.log),
            'SHIM_STATE': str(self.state),
            'FAKE_TAR_DIR': str(self.tar_dir),
        }
        if extra_env:
            env.update(extra_env)
        return subprocess.run(
            ['bash', str(script), *args], cwd=ROOT, env=env, text=True,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    def shim_calls(self):
        if not self.log.exists():
            return []
        return [json.loads(line) for line in self.log.read_text().splitlines() if line]

    def assert_no_destructive_docker(self, allowed_rm=False):
        for call in self.shim_calls():
            self.assertNotIn('rmi', call, call)
            self.assertNotIn('prune', call, call)
            self.assertNotIn('system', call, call)
            if call[:2] == ['volume', 'rm']:
                self.fail('volume rm was invoked: %r' % (call,))
            if call and call[0] == 'rm':
                if not allowed_rm:
                    self.fail('container rm was invoked: %r' % (call,))
                self.assertTrue(call[1].startswith('c'), call)


class SyntaxTest(ToolkitTestCase):
    def test_all_toolkit_scripts_parse(self):
        for script in SCRIPTS:
            result = subprocess.run(['bash', '-n', str(script)], text=True,
                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            self.assertEqual(result.returncode, 0, '%s: %s' % (script, result.stderr))


class PreserveArtifactsTest(ToolkitTestCase):
    def run_preserve(self, *args, extra_env=None):
        return self.run_script(SCRIPTS[0], *args, extra_env=extra_env)

    def test_backup_writes_every_artifact_and_deletes_nothing(self):
        out = self.directory / 'out'
        result = self.run_preserve(
            '--image', 'autonomous-humanoid:glim-mars-holosoma-isolated-viewer-join-test',
            '--volume', 'g1-rtabmap', '--output', str(out))
        self.assertEqual(result.returncode, 0, result.stderr)
        tars = list(out.glob('*.tar'))
        self.assertEqual(len(tars), 1, tars)
        self.assertTrue(tarfile.is_tarfile(tars[0]))
        self.assertEqual(len(list(out.glob('*.inspect.json'))), 2)
        self.assertEqual(len(list(out.glob('*.history.txt'))), 1)
        volume_tars = list(out.glob('g1-rtabmap__*.tar.gz'))
        self.assertEqual(len(volume_tars), 1, volume_tars)
        self.assertTrue(tarfile.is_tarfile(volume_tars[0]))
        manifest = (out / 'manifest.txt').read_text()
        self.assertIn('image_save', manifest)
        self.assertIn('volume_save', manifest)
        self.assertIn('failures=0', manifest)
        self.assert_no_destructive_docker()

    def test_missing_image_is_reported_and_other_items_still_backed_up(self):
        out = self.directory / 'out'
        result = self.run_preserve(
            '--image', 'missing:tag', '--image', 'real:tag',
            '--volume', 'g1-rtabmap', '--output', str(out))
        self.assertEqual(result.returncode, 1, result.stdout)
        self.assertIn('image inspect failed for missing:tag', result.stderr)
        self.assertIn('No such image', result.stderr)
        self.assertEqual(len(list(out.glob('*.tar'))), 1)
        self.assertEqual(len(list(out.glob('g1-rtabmap__*.tar.gz'))), 1)
        manifest = (out / 'manifest.txt').read_text()
        self.assertIn('failure\timage inspect failed for missing:tag', manifest)
        self.assertIn('failures=1', manifest)
        self.assert_no_destructive_docker()

    def test_shared_image_id_is_saved_once(self):
        out = self.directory / 'out'
        result = self.run_preserve(
            '--image', 'tag-a', '--image', 'tag-b', '--output', str(out),
            extra_env={'FAKE_SAME_ID_TAGS': 'tag-a,tag-b'})
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(list(out.glob('*.tar'))), 1)
        manifest = (out / 'manifest.txt').read_text()
        self.assertIn('image_save_skipped\ttag-b shares image ID with tag-a', manifest)
        self.assert_no_destructive_docker()

    def test_missing_volume_is_reported(self):
        out = self.directory / 'out'
        result = self.run_preserve('--image', 'real:tag', '--volume', 'missing-vol',
                                   '--output', str(out))
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn('volume inspect failed for missing-vol', result.stderr)
        self.assertIn('no such volume', result.stderr)
        self.assertEqual(len(list(out.glob('*.tar'))), 1)
        self.assert_no_destructive_docker()

    def test_context_flag_reaches_every_docker_call(self):
        out = self.directory / 'out'
        result = self.run_preserve('--context', 'default', '--image', 'missing:tag',
                                   '--output', str(out))
        self.assertEqual(result.returncode, 1, result.stdout)
        self.assertIn('(docker context: default)', result.stderr)
        calls = self.shim_calls()
        self.assertTrue(calls)
        for call in calls:
            self.assertEqual(call[:2], ['--context', 'default'], call)
        self.assertNotEqual(self.run_preserve('--context').returncode, 0)

    def test_failure_names_the_active_context_when_none_is_given(self):
        out = self.directory / 'out'
        result = self.run_preserve('--image', 'missing:tag', '--output', str(out),
                                   extra_env={'SHIM_ACTIVE_CONTEXT': 'desktop-linux'})
        self.assertEqual(result.returncode, 1, result.stdout)
        self.assertIn('(docker context: desktop-linux)', result.stderr)
        for call in self.shim_calls():
            self.assertNotEqual(call[:2], ['--context', 'desktop-linux'], call)


class ImageDeltaTest(ToolkitTestCase):
    def setUp(self):
        super().setUp()
        make_tar(self.tar_dir / 'work_test.tar', {
            'etc/os-release': 'ID=base',
            'opt/app/main.py': 'version-two',
            'opt/app/new.py': 'fresh',
            'opt/only-work/keep.txt': 'dir-only',
        })
        make_tar(self.tar_dir / 'base_test.tar', {
            'etc/os-release': 'ID=base',
            'opt/app/main.py': 'version-one',
            'opt/app/gone.py': 'goodbye',
        })

    def test_delta_extracts_working_side_of_changes(self):
        out = self.directory / 'delta'
        result = self.run_script(SCRIPTS[1], '--context', 'default',
                                 'work:test', 'base:test', str(out))
        self.assertEqual(result.returncode, 0, result.stderr)
        for call in self.shim_calls():
            self.assertEqual(call[:2], ['--context', 'default'], call)
        portable = out / 'portable-delta'
        self.assertEqual((portable / 'opt/app/main.py').read_text(), 'version-two')
        self.assertEqual((portable / 'opt/app/new.py').read_text(), 'fresh')
        self.assertEqual((portable / 'opt/only-work/keep.txt').read_text(), 'dir-only')
        self.assertFalse((portable / 'opt/app/gone.py').exists())
        self.assertFalse((portable / 'etc/os-release').exists())
        report = (out / 'delta-report.txt').read_text()
        self.assertIn('modified: 1', report)
        self.assertIn('removed: 1', report)
        self.assertIn('opt/app/main.py', report)
        self.assertIn('opt/app/gone.py', report)
        self.assertIn('opt/only-work/keep.txt', report)
        self.assertTrue((out / 'files.diff').is_file())
        self.assertTrue((out / 'working-history.txt').is_file())
        self.assertTrue((out / 'baseline-history.txt').is_file())
        self.assertEqual(list(out.glob('.exports.*')), [],
                         'temporary exports must be cleaned up')
        self.assert_no_destructive_docker(allowed_rm=True)

    def test_identical_tags_short_circuit_without_export(self):
        out = self.directory / 'delta'
        result = self.run_script(SCRIPTS[1], 'same:test', 'same:test', str(out))
        self.assertEqual(result.returncode, 0, result.stderr)
        report = (out / 'delta-report.txt').read_text()
        self.assertIn('same image ID', report)
        self.assertFalse((out / 'portable-delta').exists())
        self.assertNotIn('export', [call[0] for call in self.shim_calls()])
        self.assert_no_destructive_docker(allowed_rm=True)

    def test_unknown_working_image_fails_cleanly(self):
        out = self.directory / 'delta'
        result = self.run_script(SCRIPTS[1], 'missing:tag', 'base:test', str(out))
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn('Working image inspect failed for missing:tag', result.stderr)
        self.assertIn('No such image', result.stderr)
        self.assertNotIn('export', [call[0] for call in self.shim_calls()])


class BuildGlimStackTest(ToolkitTestCase):
    def run_build(self, *args):
        return self.run_script(SCRIPTS[2], *args)

    def builds(self):
        return [call for call in self.shim_calls()
                if any(arg == 'build' for arg in call)]

    def test_default_stack_builds_in_order_with_pinned_context(self):
        out = self.directory / 'logs'
        result = self.run_build('--output', str(out))
        self.assertEqual(result.returncode, 0, result.stderr)
        builds = self.builds()
        self.assertEqual(len(builds), 3, builds)
        expectations = (
            ('Dockerfile', 'autonomous-humanoid:sim'),
            ('docker/Dockerfile.glim', 'autonomous-humanoid:glim'),
            ('docker/Dockerfile.glim-gpu', 'autonomous-humanoid:glim-gpu'),
        )
        for build, (dockerfile, tag) in zip(builds, expectations):
            self.assertIn('--network=host', build)
            self.assertEqual(build[build.index('-f') + 1], dockerfile)
            self.assertEqual(build[build.index('-t') + 1], tag)
            self.assertEqual(build[-1], '.')
        manifests = list(out.glob('stack-build-manifest-*.json'))
        self.assertEqual(len(manifests), 1, manifests)
        manifest = json.loads(manifests[0].read_text())
        self.assertEqual(len(manifest['stages']), 3)
        for stage in manifest['stages']:
            self.assertTrue(stage['id'].startswith('sha256:'), stage)
            self.assertEqual(stage['action'], 'built')
            self.assertTrue((out / stage['log']).is_file(), stage)
        self.assertIn('git_commit', manifest)
        self.assert_no_destructive_docker()

    def test_skip_existing_leaves_existing_tags_untouched(self):
        out = self.directory / 'logs'
        result = self.run_build('--skip-existing', '--output', str(out))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.builds(), [])
        manifest = json.loads(next(out.glob('stack-build-manifest-*.json')).read_text())
        for stage in manifest['stages']:
            self.assertEqual(stage['action'], 'skipped')
        self.assert_no_destructive_docker()

    def test_overlay_builds_extra_image_after_the_stack(self):
        out = self.directory / 'logs'
        result = self.run_build(
            '--overlay', 'docker/Dockerfile.glim-fixture',
            '--tag', 'autonomous-humanoid:glim-fixture', '--output', str(out))
        self.assertEqual(result.returncode, 0, result.stderr)
        builds = self.builds()
        self.assertEqual(len(builds), 4)
        self.assertEqual(builds[-1][builds[-1].index('-f') + 1], 'docker/Dockerfile.glim-fixture')
        self.assertEqual(builds[-1][builds[-1].index('-t') + 1], 'autonomous-humanoid:glim-fixture')
        self.assert_no_destructive_docker()

    def test_context_flag_prefixes_all_docker_calls(self):
        out = self.directory / 'logs'
        result = self.run_build('--context', 'default', '--output', str(out))
        self.assertEqual(result.returncode, 0, result.stderr)
        calls = self.shim_calls()
        self.assertTrue(calls)
        for call in calls:
            self.assertEqual(call[:2], ['--context', 'default'], call)
        self.assertEqual(len(self.builds()), 3)

    def test_overlay_requires_tag(self):
        result = self.run_build('--overlay', 'docker/Dockerfile.glim-fixture')
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn('--overlay requires --tag', result.stderr)
        self.assertEqual(self.builds(), [])

    def test_unknown_stage_is_rejected(self):
        result = self.run_build('not-a-stage')
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertEqual(self.builds(), [])


if __name__ == '__main__':
    unittest.main()
