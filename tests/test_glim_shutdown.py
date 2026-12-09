"""OS-level tests for the live test's noninteractive shutdown protocol."""
import importlib.util
import os
from pathlib import Path
import selectors
import signal
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

PATH = Path(__file__).with_name('test_glim_integration.py')
spec = importlib.util.spec_from_file_location('glim_live_shutdown', PATH)
live = importlib.util.module_from_spec(spec)
spec.loader.exec_module(live)


class ShutdownContractTest(unittest.TestCase):
    def test_parent_forwards_one_interrupt_to_child(self):
        # Emulate noninteractive ROS launch forwarding SIGINT. The child remains
        # alive briefly after its first signal, so a duplicate is observable.
        child_script = '''
import signal, sys, time
count = 0
def on_int(*args):
    global count
    count += 1
signal.signal(signal.SIGINT, on_int)
print('CHILD_READY', flush=True)
while count == 0:
    time.sleep(.01)
time.sleep(.3)
with open(sys.argv[1], 'w') as f:
    f.write(str(count))
'''
        parent_script = '''
import os, signal, subprocess, sys
p = subprocess.Popen([sys.executable, '-c', sys.argv[1], sys.argv[2]], stdout=subprocess.PIPE, text=True)
assert p.stdout.readline().strip() == 'CHILD_READY'
signal.signal(signal.SIGINT, lambda *_: os.kill(p.pid, signal.SIGINT))
print('READY', flush=True)
sys.exit(p.wait())
'''
        with tempfile.TemporaryDirectory() as tmp:
            result = Path(tmp) / 'count'
            process = subprocess.Popen([sys.executable, '-c', parent_script, child_script, str(result)],
                                       stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                       stderr=subprocess.PIPE, text=True, start_new_session=True)
            try:
                with selectors.DefaultSelector() as sel:
                    sel.register(process.stdout, selectors.EVENT_READ)
                    self.assertTrue(sel.select(timeout=5), 'parent/child did not start')
                self.assertEqual(process.stdout.readline().strip(), 'READY')
                code, forced = live.stop_launch(process, timeout=5)
                self.assertEqual(code, 0)
                self.assertFalse(forced)
                self.assertEqual(result.read_text(), '1')
            finally:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
                process.stdout.close()
                process.stderr.close()

    def test_timeout_escalates_to_group_kill(self):
        process = MagicMock(pid=12345)
        process.poll.return_value = None
        process.wait.side_effect = [subprocess.TimeoutExpired('launch', 1), -signal.SIGKILL]
        with patch.object(live.os, 'killpg') as kill:
            code, forced = live.stop_launch(process, timeout=1)
        process.send_signal.assert_called_once_with(signal.SIGINT)
        kill.assert_called_once_with(12345, signal.SIGKILL)
        self.assertEqual(code, -signal.SIGKILL)
        self.assertTrue(forced)

    def test_shutdown_report_uses_only_new_log_and_includes_exception(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'log'
            path.write_text('BEFORE\n')
            offset = path.stat().st_size
            with path.open('a') as file:
                file.write('waiting for local mapping\nterminate called after throwing an exception\n')
                file.write('detail about failure\n')
            report = live.shutdown_report(path, offset, -6, False)
        self.assertNotIn('BEFORE', report)
        self.assertIn('waiting for local mapping', report)
        self.assertIn('detail about failure', report)
        self.assertIn('Launch exit code: -6', report)


if __name__ == '__main__':
    unittest.main()
