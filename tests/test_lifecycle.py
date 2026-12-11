import contextlib
import io
from pathlib import Path
import subprocess
import sys
import unittest

import test_pipeline
from write_like_me import pipeline, trainer
from write_like_me.common import sha


@contextlib.contextmanager
def held_by_child(path):
    child = subprocess.Popen(
        [sys.executable, '-c',
         'from write_like_me.common import exclusive; import sys\n'
         'with exclusive(sys.argv[1]):\n print("locked", flush=True)\n sys.stdin.read()', str(path)],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
    )
    try:
        if child.stdout.readline().strip() != 'locked':
            raise AssertionError('Child did not acquire the execution lock')
        yield
    finally:
        child.stdin.close()
        child.wait(timeout=10)
        child.stdout.close()


class LifecycleTest(unittest.TestCase):
    def test_busy_run_cannot_move_or_rewrite_bundle(self):
        for lock_name in ('.execution.lock', 'bundle/.gpu.lock'):
            with self.subTest(lock=lock_name):
                fixture = test_pipeline.PipelineTest('test_full_flow_and_loss_mask')
                fixture.setUp()
                try:
                    bundle = Path(fixture.finish()['bundle'])
                    (bundle / 'training_result.json').write_text('{}')
                    before = {p.name: sha(p) for p in bundle.iterdir() if not p.name.startswith('.')}
                    with held_by_child(bundle.parent / lock_name):
                        fixture.change('learning_rate = 0.0001', 'learning_rate = 0.0002')
                        with self.assertRaisesRegex(ValueError, '正在训练'):
                            pipeline.build(fixture.root)
                        self.assertEqual(before, {p.name: sha(p) for p in bundle.iterdir() if not p.name.startswith('.')})
                        with contextlib.redirect_stderr(io.StringIO()):
                            self.assertEqual(trainer.main(['train', '--bundle', str(bundle)]), 1)
                        self.assertFalse((bundle / 'failure.json').exists())
                    rebuilt = pipeline.build(fixture.root)
                    archived = Path(rebuilt['archived_previous_bundle'])
                    self.assertTrue((archived / 'training_result.json').exists())
                    self.assertNotEqual(sha(bundle / 'config.json'), before['config.json'])
                finally:
                    fixture.tearDown()


if __name__ == '__main__':
    unittest.main()
