import importlib.util
from pathlib import Path
import unittest
import zlib

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('release_check', ROOT / 'scripts/release_check.py')
release = importlib.util.module_from_spec(spec)
spec.loader.exec_module(release)


class ReleaseTest(unittest.TestCase):
    def test_public_image_and_web_regression_test_are_packaged(self):
        paths = {p.relative_to(ROOT).as_posix() for p in release.public_files()}
        self.assertIn('assets/rewrite-demo.png', paths)
        self.assertIn('tests/test_web.js', paths)
        self.assertFalse(any(p.startswith(('workspaces/', '.venv/', 'local-data/')) for p in paths))

    def test_image_contains_no_metadata_or_extra_payload(self):
        data = (ROOT / 'assets/rewrite-demo.png').read_bytes()
        self.assertTrue(release.metadata_free_png(data))
        payload = b'tEXtComment\0private metadata'
        chunk = (len(payload) - 4).to_bytes(4, 'big') + payload + zlib.crc32(payload).to_bytes(4, 'big')
        self.assertFalse(release.metadata_free_png(data[:-12] + chunk + data[-12:]))
        self.assertFalse(release.metadata_free_png(data + b'extra payload'))


if __name__ == '__main__':
    unittest.main()
