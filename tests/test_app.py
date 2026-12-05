"""Isolated API tests. Synthetic outputs never enter the user's feedback database."""

import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from personal_voice import app as server


class FakeWorker:
    state = '测试'

    def rewrite(self, source):
        time.sleep(0.1)
        return {
            'type': 'result',
            'text': '模型原始输出',
            'truncated': source == 'too-long-output',
            'has_think_tag': False,
            'seconds': 0.1,
            'model': {'version': 'test-only'},
        }

    def close(self):
        pass


class AppTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        server.DATA = Path(cls.temp.name)
        server.WORKER = FakeWorker()
        server.init_db()
        cls.http = server.ThreadingHTTPServer(('127.0.0.1', 0), server.Handler)
        server.PORT = cls.http.server_port
        cls.base = 'http://127.0.0.1:' + str(server.PORT)
        cls.thread = threading.Thread(target=cls.http.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.http.shutdown()
        cls.http.server_close()
        cls.thread.join()
        cls.temp.cleanup()

    def request(self, path, data=None, headers=None):
        h = {'Content-Type': 'application/json', 'X-App-Token': server.TOKEN}
        h.update(headers or {})
        req = urllib.request.Request(
            self.base + path, data=None if data is None else json.dumps(data).encode(), headers=h
        )
        try:
            response = urllib.request.urlopen(req, timeout=4)
        except urllib.error.HTTPError as exc:
            response = exc
        with response:
            body = response.read().decode()
            return response.status, (
                json.loads(body) if 'application/json;' in response.headers['Content-Type'] else body
            )

    def generate(self, text='原始输入'):
        code, job = self.request('/api/rewrite', {'source': text})
        self.assertEqual(code, 202)
        for _ in range(100):
            _, status = self.request('/api/job/' + job['id'])
            if status['status'] == 'done':
                return job['id']
            time.sleep(0.02)
        self.fail('generation timeout')

    def test_feedback_provenance_revisions_export(self):
        gid = self.generate()
        for text in ('本人修改一', '本人修改二'):
            code, saved = self.request(
                '/api/feedback',
                {
                    'generation_id': gid,
                    'final_text': text,
                    'rating': 'accepted',
                    'source': '伪造原文',
                    'note': '测试备注',
                },
            )
            self.assertEqual(code, 201)
            self.assertEqual(saved['rating'], 'edited')
        _, history = self.request('/api/history')
        rows = [r for r in history['items'] if r['generation_id'] == gid]
        self.assertEqual(len(rows), 2)
        self.assertEqual({r['final_text'] for r in rows}, {'本人修改一', '本人修改二'})
        self.assertTrue(
            all(r['source'] == '原始输入' and r['result']['text'] == '模型原始输出' for r in rows)
        )
        _, exported = self.request('/api/export')
        records = [json.loads(line) for line in exported.splitlines()]
        self.assertTrue(all(r['training_status'] == 'pending_review' for r in records))

    def test_security_and_validation(self):
        code, state = self.request('/api/state')
        self.assertEqual(code, 200)
        self.assertEqual(state['app'], 'personal-voice')
        self.assertEqual(len(state['workspace_id']), 20)
        self.assertNotIn(str(server.DATA), state['workspace_id'])
        self.assertEqual(self.request('/api/rewrite', {'source': ''})[0], 400)
        self.assertEqual(self.request('/api/rewrite', {'source': 'a'}, {'X-App-Token': 'wrong'})[0], 403)
        self.assertEqual(self.request('/api/state', headers={'Host': 'evil.test'})[0], 403)
        self.assertEqual(self.request('/api/state', headers={'Origin': 'https://evil.test'})[0], 403)
        self.assertEqual(self.request('/api/feedback', {'generation_id': 'missing'})[0], 400)
        self.assertEqual(self.request('/api/rewrite', {'source': 'a' * 12001})[0], 400)

    def test_truncation_and_single_generation(self):
        gid = self.generate('too-long-output')
        self.assertEqual(
            self.request(
                '/api/feedback', {'generation_id': gid, 'final_text': '模型原始输出', 'rating': 'accepted'}
            )[0],
            400,
        )
        self.assertEqual(
            self.request('/api/feedback', {'generation_id': gid, 'final_text': '', 'rating': 'rejected'})[0],
            201,
        )
        server.BUSY.acquire()
        try:
            self.assertEqual(self.request('/api/rewrite', {'source': 'a'})[0], 409)
            self.assertEqual(self.request('/api/unload', {})[0], 409)
        finally:
            server.BUSY.release()


if __name__ == '__main__':
    unittest.main(verbosity=2)
