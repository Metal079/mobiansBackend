import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

import requests

spec = importlib.util.spec_from_file_location('watchdog', Path(__file__).with_name('watchdog.py'))
watchdog = importlib.util.module_from_spec(spec)
spec.loader.exec_module(watchdog)


class WatchdogTests(unittest.TestCase):
    def test_live_but_cuda_broken_server_is_restarted_after_two_minutes(self):
        policy = watchdog.RecoveryPolicy(1000)
        self.assertEqual(policy.decide(1000, False, False, True, 0), 'waiting')
        self.assertEqual(policy.decide(1120, False, False, True, 0), 'restart')

    def test_healthy_long_generation_never_restarts(self):
        policy = watchdog.RecoveryPolicy(1000)
        for stamp in (1000, 1200, 9000):
            self.assertEqual(policy.decide(stamp, True, True, True, 0), 'healthy')

    def test_active_generation_gets_its_existing_two_hour_timeout(self):
        policy = watchdog.RecoveryPolicy(1000)
        policy.decide(1000, False, True, True, 0)
        self.assertEqual(policy.decide(1120, False, True, True, 0), 'waiting_for_job')
        self.assertEqual(policy.decide(8200, False, True, True, 0), 'restart')

    def test_missing_process_starts_immediately(self):
        self.assertEqual(watchdog.RecoveryPolicy(1000).decide(1000, False, None, False, 0), 'restart')

    def test_startup_grace_and_restart_cap(self):
        policy = watchdog.RecoveryPolicy(1000)
        policy.restarting(1000)
        self.assertEqual(policy.decide(1120, False, False, False, 0), 'starting')
        policy.restarting(1300)
        policy.restarting(1600)
        self.assertEqual(policy.decide(1900, False, False, False, 0), 'restart_limit')
        self.assertEqual(policy.decide(4600, False, False, False, 0), 'restart')

    def test_unrelated_python_and_ports_do_not_match(self):
        root = Path(__file__).resolve().parent
        config = {'command': [str(root/'python.exe'), '-u', str(root/'main.py')], 'url':'http://127.0.0.1:8188'}
        info = {'cmdline':[str(root/'python.exe'), 'main.py', '--port', '8188'], 'cwd':str(root)}
        self.assertTrue(watchdog.matches_process(info, config))
        info['cmdline'][-1] = '8189'
        self.assertFalse(watchdog.matches_process(info, config))
        info['cmdline'] = [str(root/'other-python.exe'), 'main.py']
        self.assertFalse(watchdog.matches_process(info, config))
        info['cmdline'] = [str(root/'python.exe'), 'unrelated.py']
        self.assertFalse(watchdog.matches_process(info, config))

    def test_http_500_is_unhealthy_even_with_working_empty_queue(self):
        session = Mock()
        stats, queue = Mock(), Mock()
        stats.status_code = 500
        stats.raise_for_status.side_effect = requests.HTTPError(response=stats)
        queue.json.return_value = {'queue_running':[], 'queue_pending':[]}
        session.get.side_effect = [stats, queue]
        healthy, busy, reason = watchdog.probe(session, 'http://127.0.0.1:8188')
        self.assertFalse(healthy)
        self.assertFalse(busy)
        self.assertIn('HTTP 500', reason)

    @unittest.skipUnless(os.name == 'nt', 'Windows process recovery')
    def test_recovers_only_the_configured_fake_worker(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            script = root / 'main.py'
            script.write_text('import time\ntime.sleep(120)\n')
            config = {'command':[sys.executable, '-u', str(script), '--port', '28188'],
                      'url':'http://127.0.0.1:28188', 'working_directory':str(root)}
            child = subprocess.Popen(config['command'], cwd=root, creationflags=subprocess.CREATE_NO_WINDOW)
            unrelated = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'], creationflags=subprocess.CREATE_NO_WINDOW)
            restarted = None
            try:
                deadline = time.monotonic() + 5
                while not watchdog.find_processes(config) and time.monotonic() < deadline:
                    time.sleep(.05)
                old = watchdog.find_processes(config)
                self.assertTrue(old)
                old_pids = {p.pid for p in old}
                with patch.object(watchdog.time, 'sleep'):
                    restarted = watchdog.restart(config, old, root)
                self.assertIsNotNone(child.poll())
                self.assertIsNone(unrelated.poll())
                deadline = time.monotonic() + 5
                replacement = watchdog.find_processes(config)
                while not replacement and time.monotonic() < deadline:
                    time.sleep(.05)
                    replacement = watchdog.find_processes(config)
                self.assertTrue(replacement)
                self.assertFalse(old_pids & {p.pid for p in replacement})
            finally:
                for process in watchdog.find_processes(config):
                    try:
                        process.kill()
                        process.wait(timeout=5)
                    except watchdog.psutil.NoSuchProcess:
                        pass
                if child.poll() is None:
                    child.kill()
                child.wait(timeout=5)
                if restarted is not None:
                    restarted.wait(timeout=5)
                unrelated.kill()
                unrelated.wait(timeout=5)


if __name__ == '__main__':
    unittest.main()
