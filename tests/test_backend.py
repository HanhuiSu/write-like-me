import io
import os
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch
import json
import subprocess
import sys
import time
from personal_voice.backend import Backend, JOB_START, JOB_POLL


def local_remote(code, *args, timeout=60):
    out = subprocess.run(
        [sys.executable, '-c', code, *args], capture_output=True, text=True, timeout=timeout, check=True
    )
    return json.loads(out.stdout.strip().splitlines()[-1])


class BackendTest(unittest.TestCase):
    def test_ssh_quoting_and_archive_scope(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / 'run with space'
            (root / 'bundle').mkdir(parents=True)
            for name in (
                'config.json',
                'train.messages.jsonl',
                'train.manifest.jsonl',
                'examples.json',
                'data_report.json',
            ):
                (root / 'bundle' / name).write_text('{}')
            (root / 'private.txt').write_text('must not sync')
            cfg = {
                'execution': {
                    'mode': 'ssh',
                    'host': 'my-gpu',
                    'remote_dir': '/home/example/voice runs',
                    'python': '/home/example/venv/bin/python',
                }
            }
            b = Backend(cfg, root)
            command, _ = b.command('train', True)
            self.assertEqual(command[0], 'ssh')
            self.assertIn("'/home/example/voice runs/", command[-1])
            self.assertIn('--resume', command[-1])
            with tarfile.open(fileobj=io.BytesIO(b.source_archive()), mode='r:gz') as tar:
                names = tar.getnames()
            self.assertNotIn('private.txt', names)
            self.assertTrue(all(n.startswith(('src/personal_voice/', 'bundle/')) for n in names))

    def test_remote_directory_follows_frozen_config(self):
        with tempfile.TemporaryDirectory() as td:
            run = Path(td) / 'abc'
            (run / 'bundle').mkdir(parents=True)
            cfg = {
                'execution': {
                    'mode': 'ssh',
                    'host': 'my-gpu',
                    'remote_dir': '/srv/voice',
                    'python': '/srv/venv/bin/python',
                }
            }
            b = Backend(cfg, run)
            self.assertEqual(b.remote_run, '/srv/voice/runs/abc')
            (run / 'bundle/config.json').write_text('{"config_fingerprint":"0123456789abcdef"}')
            self.assertEqual(b.remote_run, '/srv/voice/runs/abc-0123456789ab')
            (run / 'bundle/config.json').write_text('{"config_fingerprint":"fedcba9876543210"}')
            self.assertEqual(b.remote_run, '/srv/voice/runs/abc-fedcba987654')

    @unittest.skipUnless(os.name == 'posix', 'GPU-host process sessions require Linux/WSL2')
    def test_detached_job_attach_and_exit_code(self):
        with tempfile.TemporaryDirectory() as td:
            bundle = Path(td) / 'bundle'
            bundle.mkdir()
            slow = [
                sys.executable,
                '-c',
                'import time;print("步骤一",flush=True);time.sleep(1.5);print("done");raise SystemExit(3)',
            ]
            first = local_remote(JOB_START, str(bundle), 'train', td, td, json.dumps(slow))
            self.assertEqual(first['state'], 'started')
            # A second start while it runs must attach, never launch a duplicate.
            self.assertEqual(
                local_remote(JOB_START, str(bundle), 'train', td, td, json.dumps(slow))['state'], 'attached'
            )
            offset, log, code = first['offset'], '', None
            for _ in range(50):
                poll = local_remote(JOB_POLL, str(bundle), 'train', str(offset))
                log += poll['log']
                offset = poll['offset']
                if poll['exit'] is not None:
                    code = poll['exit']
                    break
                time.sleep(0.2)
            self.assertEqual(code, 3)
            self.assertIn('步骤一', log)
            self.assertIn('done', log)
            # Exit was consumed; the next start is a new run.
            self.assertEqual(
                local_remote(JOB_START, str(bundle), 'train', td, td, json.dumps(slow[:2] + ['pass']))[
                    'state'
                ],
                'started',
            )

    def test_job_finished_while_disconnected_is_reported_once(self):
        with tempfile.TemporaryDirectory() as td:
            bundle = Path(td) / 'bundle'
            bundle.mkdir()
            (bundle / '.job-compare.exit').write_text('0')
            self.assertEqual(
                local_remote(JOB_START, str(bundle), 'compare', td, td, '[]'),
                {'state': 'finished', 'exit': 0},
            )
            self.assertFalse((bundle / '.job-compare.exit').exists())

    def test_remote_job_survives_connection_loss(self):
        with tempfile.TemporaryDirectory() as td:
            run = Path(td) / 'run'
            (run / 'bundle').mkdir(parents=True)
            b = Backend(
                {'execution': {'mode': 'ssh', 'host': 'gpu', 'remote_dir': '/srv/voice', 'python': '/usr/bin/python3'}}, run
            )
            b.poll_interval = 0
            calls = iter(
                [
                    {'state': 'started', 'offset': 0},
                    subprocess.CalledProcessError(255, 'ssh'),
                    {'exit': None, 'log': 'step 1\n', 'offset': 7},
                    {'exit': 0, 'log': '', 'offset': 7},
                ]
            )

            def fake(code, *args, timeout=60):
                value = next(calls)
                if isinstance(value, Exception):
                    raise value
                return value

            with patch.object(b, 'remote', side_effect=fake), patch('sys.stdout', new_callable=io.StringIO) as output:
                self.assertEqual(b.remote_job('train'), 0)
                self.assertIn('step 1', output.getvalue())
            b.max_disconnect_seconds = -1
            with patch('sys.stdout', new_callable=io.StringIO), patch.object(
                b,
                'remote',
                side_effect=[{'state': 'started', 'offset': 0}, subprocess.TimeoutExpired('ssh', 60)],
            ):
                with self.assertRaisesRegex(RuntimeError, '接回'):
                    b.remote_job('train')

    def test_unavailable_gpu_never_starts_training(self):
        b = Backend({'execution': {'mode': 'local', 'python': 'python3'}}, Path('/tmp/nonexistent-run'))
        with (
            patch.object(b, 'doctor', return_value={'gpu_ready': False, 'cuda_available': False}),
            patch.object(b, 'sync') as sync,
        ):
            with self.assertRaisesRegex(RuntimeError, '环境检查未通过'):
                b.execute('train')
            sync.assert_not_called()

    def test_invalid_remote_configuration(self):
        for host, path in [('-oProxyCommand=bad', '/safe'), ('host', '/'), ('host', 'relative')]:
            with self.assertRaises(ValueError):
                Backend(
                    {
                        'execution': {
                            'mode': 'ssh',
                            'host': host,
                            'remote_dir': path,
                            'python': '/usr/bin/python3',
                        }
                    },
                    Path('/tmp/run'),
                )


if __name__ == '__main__':
    unittest.main()
