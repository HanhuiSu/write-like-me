"""Local-only personal rewriting UI. Inference runs in a local or SSH GPU worker; feedback stays in local SQLite."""

import argparse
import atexit
import hashlib
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import queue
import secrets
import shlex
import signal
import sqlite3
import subprocess
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent / 'web'
DATA = Path(os.environ.get('STYLE_APP_DATA', str(ROOT / '本地数据'))).resolve()
BACKEND = None
MODEL_LABEL = '个人文风模型'
TOKEN = secrets.token_urlsafe(32)
LOCK = threading.Lock()
BUSY = threading.Lock()
JOBS = {}
PORT = 8765


def now():
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def db():
    conn = sqlite3.connect(DATA / 'feedback.sqlite3', timeout=15)
    conn.row_factory = sqlite3.Row
    try:
        with conn:
            yield conn
    finally:
        conn.close()


def init_db():
    DATA.mkdir(parents=True, exist_ok=True, mode=0o700)
    with db() as conn:
        conn.execute('PRAGMA journal_mode=WAL')
        conn.execute(
            'CREATE TABLE IF NOT EXISTS generations (id TEXT PRIMARY KEY, created_at TEXT NOT NULL, source TEXT NOT NULL, result_json TEXT NOT NULL)'
        )
        conn.execute(
            'CREATE TABLE IF NOT EXISTS feedback (id TEXT PRIMARY KEY, generation_id TEXT NOT NULL REFERENCES generations(id), created_at TEXT NOT NULL, final_text TEXT NOT NULL, rating TEXT NOT NULL, note TEXT NOT NULL)'
        )


def generation(gid):
    with db() as conn:
        row = conn.execute('SELECT * FROM generations WHERE id=?', (gid,)).fetchone()
    if row is None:
        raise ValueError('没有找到这次改写，请重新打开历史记录。')
    item = dict(row)
    item['result'] = json.loads(item.pop('result_json'))
    return item


def feedback_rows(limit=None):
    sql = 'SELECT f.*, g.source, g.result_json FROM feedback f JOIN generations g ON g.id=f.generation_id ORDER BY f.created_at DESC'
    with db() as conn:
        rows = conn.execute(sql + (' LIMIT ?' if limit else ''), (limit,) if limit else ()).fetchall()
    result = []
    for row in rows:
        item = dict(row)
        item['result'] = json.loads(item.pop('result_json'))
        item['training_status'] = 'pending_review'
        result.append(item)
    return result


class Worker:
    def __init__(self):
        self.process = None
        self.messages = queue.Queue()
        self.state = '未加载'
        self.last_used = time.monotonic()
        self.guard = threading.RLock()
        self.log = None

    def read(self, process, messages):
        try:
            for line in process.stdout:
                if line.startswith('STYLE_RESPONSE:'):
                    messages.put(json.loads(line[len('STYLE_RESPONSE:') :]))
        finally:
            messages.put({'type': 'error', 'error': '与模型进程的连接已断开，请确认电脑和网络在线后重试。'})

    def receive(self, timeout):
        try:
            message = self.messages.get(timeout=timeout)
        except queue.Empty:
            self.close()
            raise RuntimeError('等待模型超时，连接已释放，请稍后重试。')
        if message['type'] == 'error':
            raise RuntimeError(message['error'])
        return message

    def start(self):
        with self.guard:
            if self.process and self.process.poll() is None:
                return
            self.close()
            self.state = '正在加载模型'
            try:
                if BACKEND is None:
                    raise RuntimeError('未配置模型执行环境。')
                BACKEND.sync()
                command, env = BACKEND.command('worker')
                self.log = (DATA / 'worker.log').open('a', encoding='utf-8')
                self.process = subprocess.Popen(
                    command,
                    env=env,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=self.log,
                    text=True,
                    encoding='utf-8',
                    bufsize=1,
                )
                self.messages = queue.Queue()
                threading.Thread(target=self.read, args=(self.process, self.messages), daemon=True).start()
                ready = self.receive(600)
                if ready['type'] != 'ready':
                    raise RuntimeError('模型启动状态异常。')
                self.state = '模型已就绪'
            except Exception:
                self.close()
                raise

    def rewrite(self, source):
        with self.guard:
            self.start()
            self.last_used = time.monotonic()
            self.state = '正在改写'
            try:
                self.process.stdin.write(json.dumps({'source': source}, ensure_ascii=False) + '\n')
                self.process.stdin.flush()
                result = self.receive(180)
                if result['type'] != 'result':
                    raise RuntimeError('模型返回格式异常。')
                return result
            except Exception:
                self.close()
                raise
            finally:
                self.last_used = time.monotonic()
                if self.process:
                    self.state = '模型已就绪'

    def close(self):
        with self.guard:
            p, self.process = self.process, None
            if p:
                try:
                    p.stdin.close()
                    p.wait(timeout=10)
                except (OSError, subprocess.TimeoutExpired):
                    p.terminate()
                    try:
                        p.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        p.kill()
                        p.wait()
            if self.log:
                self.log.close()
                self.log = None
            self.state = '未加载'


WORKER = Worker()


def rewrite_job(gid, source):
    try:
        result = WORKER.rewrite(source)
        with db() as conn:
            conn.execute(
                'INSERT INTO generations VALUES (?, ?, ?, ?)',
                (gid, now(), source, json.dumps(result, ensure_ascii=False)),
            )
        with LOCK:
            JOBS[gid] = {'status': 'done', 'generation': generation(gid)}
    except Exception as exc:
        error = str(exc)
        if isinstance(exc, subprocess.CalledProcessError):
            error = '无法连接模型进程，请检查配置、GPU 主机与 SSH。'
        with LOCK:
            JOBS[gid] = {'status': 'error', 'error': error}
    finally:
        BUSY.release()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass  # Do not log user text or API payloads.

    def reply(self, code, payload, kind='application/json; charset=utf-8', attachment=None):
        body = (
            json.dumps(payload, ensure_ascii=False).encode()
            if kind.startswith('application/json;')
            else payload
        )
        self.send_response(code)
        self.send_header('Content-Type', kind)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header(
            'Content-Security-Policy',
            "default-src 'self'; script-src 'self'; style-src 'self'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'",
        )
        if attachment:
            self.send_header('Content-Disposition', 'attachment; filename="' + attachment + '"')
        self.end_headers()
        self.wfile.write(body)

    def allowed(self, mutation=False):
        hosts = {f'127.0.0.1:{PORT}', f'localhost:{PORT}'}
        if self.headers.get('Host') not in hosts:
            self.reply(403, {'error': '仅允许本机访问。'})
            return False
        origin = self.headers.get('Origin')
        if origin and origin not in {'http://' + h for h in hosts}:
            self.reply(403, {'error': '请求来源不匹配。'})
            return False
        if mutation and self.headers.get('X-App-Token') != TOKEN:
            self.reply(403, {'error': '页面会话已更新，请刷新页面。'})
            return False
        return True

    def do_GET(self):
        if not self.allowed():
            return
        path = urlparse(self.path).path
        static = {
            '/': ('index.html', 'text/html; charset=utf-8'),
            '/app.js': ('app.js', 'text/javascript; charset=utf-8'),
            '/style.css': ('style.css', 'text/css; charset=utf-8'),
        }
        if path in static:
            name, kind = static[path]
            return self.reply(200, (ROOT / name).read_bytes(), kind)
        if path == '/api/state':
            return self.reply(
                200,
                {
                    'app': 'personal-voice',
                    'model': MODEL_LABEL,
                    'workspace_id': hashlib.sha256(str(DATA).encode()).hexdigest()[:20],
                    'token': TOKEN,
                    'worker': WORKER.state,
                    'busy': BUSY.locked(),
                },
            )
        if path == '/api/history':
            return self.reply(200, {'items': feedback_rows(100)})
        if path == '/api/export':
            body = ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in feedback_rows()).encode()
            return self.reply(200, body, 'application/x-ndjson; charset=utf-8', 'style-feedback.jsonl')
        if path.startswith('/api/job/'):
            with LOCK:
                value = JOBS.get(path.rsplit('/', 1)[-1])
            return self.reply(
                200 if value else 404, value or {'error': '任务不存在，请查看历史记录或重新改写。'}
            )
        return self.reply(404, {'error': '页面不存在。'})

    def do_POST(self):
        if not self.allowed(mutation=True):
            return
        try:
            if self.headers.get('Content-Type', '').split(';')[0] != 'application/json':
                raise ValueError('请求必须使用 JSON。')
            length = int(self.headers.get('Content-Length', '0'))
            if not 0 < length <= 100000:
                raise ValueError('请求大小不合适。')
            data = json.loads(self.rfile.read(length))
            if not isinstance(data, dict):
                raise ValueError('请求格式不正确。')
            if self.path == '/api/rewrite':
                source = data.get('source', '')
                if not isinstance(source, str) or not source.strip():
                    raise ValueError('请先填写要改写的文字。')
                if len(source) > 12000:
                    raise ValueError('原文太长，请按段落改写。')
                if not BUSY.acquire(blocking=False):
                    return self.reply(409, {'error': '已有一段文字正在改写，请等它完成。'})
                gid = uuid.uuid4().hex
                with LOCK:
                    JOBS[gid] = {'status': 'running'}
                threading.Thread(target=rewrite_job, args=(gid, source), daemon=True).start()
                return self.reply(202, {'id': gid})
            if self.path == '/api/feedback':
                gid = data.get('generation_id')
                if not isinstance(gid, str):
                    raise ValueError('请选择一次改写结果。')
                original = generation(gid)
                final, note, rating = data.get('final_text', ''), data.get('note', ''), data.get('rating')
                if rating not in ('accepted', 'edited', 'rejected'):
                    raise ValueError('请选择对结果的评价。')
                if (
                    not isinstance(final, str)
                    or not isinstance(note, str)
                    or len(final) > 20000
                    or len(note) > 4000
                ):
                    raise ValueError('保存内容过长或格式不正确。')
                if rating != 'rejected' and not final.strip():
                    raise ValueError('请填写最终文字，或标记为不满意。')
                if rating == 'accepted' and final != original['result']['text']:
                    rating = 'edited'
                if rating == 'accepted' and (
                    original['result']['truncated'] or original['result']['has_think_tag']
                ):
                    raise ValueError('这次输出不完整或格式异常，请先修改，或标记为不满意。')
                fid = uuid.uuid4().hex
                with db() as conn:
                    conn.execute(
                        'INSERT INTO feedback VALUES (?, ?, ?, ?, ?, ?)',
                        (fid, gid, now(), final, rating, note),
                    )
                return self.reply(201, {'id': fid, 'rating': rating, 'training_status': 'pending_review'})
            if self.path == '/api/unload':
                if not BUSY.acquire(blocking=False):
                    return self.reply(409, {'error': '正在改写，完成后再释放模型。'})
                try:
                    WORKER.close()
                finally:
                    BUSY.release()
                return self.reply(200, {'ok': True})
            return self.reply(404, {'error': '接口不存在。'})
        except (ValueError, TypeError) as exc:
            return self.reply(400, {'error': str(exc)})
        except Exception:
            return self.reply(500, {'error': '保存或读取失败，请检查本机磁盘空间，文字仍保留在页面中。'})


def idle_watch():
    while True:
        time.sleep(30)
        if time.monotonic() - WORKER.last_used > 1200 and BUSY.acquire(blocking=False):
            try:
                WORKER.close()
            finally:
                BUSY.release()


def start(backend, data, port=8765):
    global PORT, DATA, BACKEND, MODEL_LABEL
    PORT, DATA, BACKEND = port, Path(data).resolve(), backend
    from .trainer import bundle_config
    from .common import read_json, sha

    cfg = bundle_config(backend.run / 'bundle')
    meta = read_json(backend.run / 'bundle/adapter_meta.json')
    if sha(backend.run / 'bundle/adapter/adapter_model.safetensors') != meta['adapter_sha256']:
        raise ValueError('adapter 校验失败，请先 collect 或重新完成训练。')
    if cfg['config_fingerprint'] != meta['config_fingerprint']:
        raise ValueError('模型版本与当前配置不一致。')
    MODEL_LABEL = cfg['profile'] + ' · ' + str(cfg['expected_rows']) + ' 条'
    os.umask(0o077)
    init_db()
    httpd = ThreadingHTTPServer(('127.0.0.1', PORT), Handler)
    httpd.daemon_threads = True
    atexit.register(WORKER.close)
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(SystemExit(0)))
    threading.Thread(target=idle_watch, daemon=True).start()
    print(f'个人改写台：http://127.0.0.1:{PORT}', flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        WORKER.close()
