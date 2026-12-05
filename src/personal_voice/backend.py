"""Local/SSH execution without embedding a host name, user name or model directory."""

import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import subprocess
import sys
import tarfile
import time

from .common import sha

PACKAGE = Path(__file__).resolve().parent
PROBE = r'''
import importlib.metadata,json,platform,shutil,subprocess,sys
r={'python':sys.version.split()[0],'platform':platform.platform(),'disk_free_gib':round(shutil.disk_usage('.').free/2**30,1),'gpu_ready':False}
for name in ['torch','transformers','unsloth','unsloth-zoo','peft','bitsandbytes','accelerate','datasets']:
 try:r[name]=importlib.metadata.version(name)
 except importlib.metadata.PackageNotFoundError:r[name]=None
try:
 p=subprocess.run(['nvidia-smi','--query-gpu=name,memory.total,memory.free','--format=csv,noheader'],capture_output=True,text=True,timeout=15)
 r['nvidia_smi']=(p.stdout+p.stderr).strip();r['nvidia_smi_ok']=p.returncode==0
except Exception as e:r['nvidia_smi']=str(e);r['nvidia_smi_ok']=False
try:
 import torch
 r['cuda_available']=torch.cuda.is_available()
 r['bf16_supported']=r['cuda_available'] and torch.cuda.is_bf16_supported()
 r['gpu_ready']=r['nvidia_smi_ok'] and r['cuda_available'] and r['bf16_supported'] and all(r.get(n) for n in ['unsloth','unsloth-zoo','transformers','peft','bitsandbytes','accelerate','datasets'])
except Exception as e:r['cuda_error']=str(e)
print(json.dumps(r,ensure_ascii=False))
'''


# Runs on the GPU host. Starts the stage in its own session so that an SSH
# disconnect does not stop training; a second call attaches instead of starting twice.
JOB_START = r'''
import json,os,pathlib,subprocess,sys
bundle=pathlib.Path(sys.argv[1]);action=sys.argv[2];cwd=sys.argv[3];pythonpath=sys.argv[4];cmd=json.loads(sys.argv[5])
pid=bundle/('.job-'+action+'.pid');done=bundle/('.job-'+action+'.exit');log=bundle/('.job-'+action+'.log')
def alive(n):
 try:os.kill(n,0);return True
 except ProcessLookupError:return False
 except PermissionError:return True
running=pid.exists() and pid.read_text().strip().isdigit() and alive(int(pid.read_text()))
if running:print(json.dumps({'state':'attached','offset':log.stat().st_size if log.exists() else 0}));sys.exit()
if done.exists():
 code=int(done.read_text().strip() or -1);os.replace(done,done.with_name(done.name+'.seen'))
 print(json.dumps({'state':'finished','exit':code}));sys.exit()
runner="import os,subprocess,sys;c=subprocess.call(sys.argv[2:]);t=sys.argv[1]+'.tmp';open(t,'w').write(str(c));os.replace(t,sys.argv[1])"
env=dict(os.environ,PYTHONPATH=pythonpath,PYTHONUNBUFFERED='1')
with open(log,'ab') as out:
 out.write(('\n=== start '+action+' ===\n').encode());out.flush();offset=out.tell()
 p=subprocess.Popen([sys.executable,'-c',runner,str(done)]+cmd,cwd=cwd,env=env,stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,start_new_session=True,close_fds=True)
pid.write_text(str(p.pid))
print(json.dumps({'state':'started','offset':offset}))
'''
JOB_POLL = r'''
import json,os,pathlib,sys
bundle=pathlib.Path(sys.argv[1]);action=sys.argv[2];offset=int(sys.argv[3])
pid=bundle/('.job-'+action+'.pid');done=bundle/('.job-'+action+'.exit');log=bundle/('.job-'+action+'.log')
def alive(n):
 try:os.kill(n,0);return True
 except ProcessLookupError:return False
 except PermissionError:return True
finished=done.exists()
running=not finished and pid.exists() and pid.read_text().strip().isdigit() and alive(int(pid.read_text()))
data,size=b'',0
if log.exists():
 size=log.stat().st_size
 with open(log,'rb') as f:f.seek(offset);data=f.read(65536)
 if len(data)==65536 and b'\n' in data:data=data[:data.rindex(b'\n')+1]
exit_code=None
if offset+len(data)>=size:
 if finished:exit_code=int(done.read_text().strip() or -1);os.replace(done,done.with_name(done.name+'.seen'))
 elif not running:exit_code=-1
print(json.dumps({'exit':exit_code,'log':data.decode('utf-8','replace'),'offset':offset+len(data)}))
'''


class Backend:
    poll_interval = 10
    max_disconnect_seconds = 1800

    def __init__(self, cfg, run):
        self.cfg = cfg
        self.run = Path(run).resolve()
        self.exec = cfg['execution']
        self.mode = self.exec['mode']
        self.python = self.exec.get('python') or sys.executable
        if self.mode == 'ssh':
            host = self.exec.get('host', '')
            directory = self.exec.get('remote_dir', '')
            if not re.fullmatch(r'[A-Za-z0-9_][A-Za-z0-9_.@-]*', host):
                raise ValueError('SSH host 必须是有效别名或 user@host，不能包含 shell 命令。')
            path = PurePosixPath(directory)
            if not path.is_absolute() or '..' in path.parts or str(path) == '/':
                raise ValueError('remote_dir 必须是独立的绝对路径，不支持 ~ 或根目录。')
            if not PurePosixPath(self.python).is_absolute():
                raise ValueError('SSH 模式的 python 必须是远端虚拟环境 Python 的绝对路径。')
            self.remote_root = path / 'runs'
            self.ssh = [
                'ssh',
                '-T',
                '-o',
                'BatchMode=yes',
                '-o',
                'ConnectTimeout=10',
                '-o',
                'ServerAliveInterval=15',
                '-o',
                'ServerAliveCountMax=3',
                host,
            ]

    @property
    def remote_run(self):
        """Remote directory per run and frozen training config, so a rebuilt bundle never collides."""
        if self.mode != 'ssh':
            return None
        name = self.run.name
        config = self.run / 'bundle' / 'config.json'
        if config.exists():
            fingerprint = str(json.loads(config.read_text(encoding='utf-8')).get('config_fingerprint') or '')
            if fingerprint:
                name += '-' + fingerprint[:12]
        return str(self.remote_root / name)

    def doctor(self):
        if self.mode == 'ssh':
            command = self.ssh + [shlex.join([self.python, '-c', PROBE])]
        else:
            command = [self.python, '-c', PROBE]
        result = subprocess.run(command, capture_output=True, text=True, timeout=120)
        try:
            report = json.loads(result.stdout.strip().splitlines()[-1])
        except (ValueError, IndexError):
            return {'gpu_ready': False, 'error': (result.stderr + result.stdout)[-3000:]}
        return report

    def source_archive(self):
        stream = io.BytesIO()
        with tarfile.open(fileobj=stream, mode='w:gz') as tar:
            for p in sorted(PACKAGE.glob('*.py')):
                tar.add(p, arcname='src/personal_voice/' + p.name)
            for name in (
                'config.json',
                'train.messages.jsonl',
                'train.manifest.jsonl',
                'examples.json',
                'data_report.json',
            ):
                tar.add(self.run / 'bundle' / name, arcname='bundle/' + name)
        return stream.getvalue()

    def sync(self):
        if self.mode == 'local':
            return
        # Code and the selected frozen bundle only. Never copy the user's whole project.
        code = r'''
import io,os,pathlib,sys,tarfile
root=pathlib.Path(sys.argv[1]);root.mkdir(parents=True,exist_ok=True)
with tarfile.open(fileobj=io.BytesIO(sys.stdin.buffer.read()),mode='r:gz') as tar:
 for m in tar.getmembers():
  rel=pathlib.PurePosixPath(m.name)
  if rel.is_absolute() or '..' in rel.parts or not m.isfile():raise ValueError('unsafe archive')
  p=root/m.name;p.parent.mkdir(parents=True,exist_ok=True)
  data=tar.extractfile(m).read()
  if p.exists() and p.read_bytes()!=data and m.name.startswith('bundle/'):raise ValueError('remote frozen input differs')
  temp=p.with_name(p.name+'.incoming');temp.write_bytes(data);os.replace(temp,p)
'''
        subprocess.run(
            self.ssh + [shlex.join([self.python, '-c', code, self.remote_run])],
            input=self.source_archive(),
            check=True,
            timeout=120,
        )

    def command(self, action, resume=False):
        if self.mode == 'ssh':
            parts = [
                self.python,
                '-m',
                'personal_voice.trainer',
                action,
                '--bundle',
                self.remote_run + '/bundle',
            ]
            if resume:
                parts.append('--resume')
            script = (
                'cd '
                + shlex.quote(self.remote_run)
                + ' && PYTHONPATH='
                + shlex.quote(self.remote_run + '/src')
                + ' '
                + shlex.join(parts)
            )
            return self.ssh + [script], None
        parts = [self.python, '-m', 'personal_voice.trainer', action, '--bundle', str(self.run / 'bundle')]
        if resume:
            parts.append('--resume')
        env = os.environ.copy()
        env['PYTHONPATH'] = str(PACKAGE.parent) + os.pathsep + env.get('PYTHONPATH', '')
        return parts, env

    def remote(self, code, *args, timeout=60):
        result = subprocess.run(
            self.ssh + [shlex.join([self.python, '-c', code, *args])],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=True,
        )
        return json.loads(result.stdout.strip().splitlines()[-1])

    def remote_job(self, action, resume=False):
        """Start (or re-attach to) a detached GPU stage and follow it until it exits."""
        parts = [
            self.python,
            '-m',
            'personal_voice.trainer',
            action,
            '--bundle',
            self.remote_run + '/bundle',
        ] + (['--resume'] if resume else [])
        bundle = self.remote_run + '/bundle'
        state = self.remote(
            JOB_START, bundle, action, self.remote_run, self.remote_run + '/src', json.dumps(parts)
        )
        if state['state'] == 'finished':
            print(
                json.dumps(
                    {'remote_job': action, 'state': 'finished_while_disconnected', 'exit': state['exit']},
                    ensure_ascii=False,
                ),
                flush=True,
            )
            return state['exit']
        print(
            json.dumps(
                {
                    'remote_job': action,
                    'state': state['state'],
                    'note': '远端任务独立于 SSH 会话运行；断线或按 Control+C 不会停止它，重新执行同一命令即可接回。',
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
        offset, lost_since = state['offset'], None
        try:
            while True:
                time.sleep(self.poll_interval)
                try:
                    poll = self.remote(JOB_POLL, bundle, action, str(offset))
                except (subprocess.SubprocessError, OSError, ValueError, IndexError) as exc:
                    lost_since = lost_since or time.monotonic()
                    if time.monotonic() - lost_since > self.max_disconnect_seconds:
                        raise RuntimeError(
                            '与 GPU 主机失联超过 30 分钟；远端任务可能仍在运行。恢复连接后重新执行同一命令会接回，不会重复启动。'
                        ) from exc
                    print(
                        json.dumps(
                            {
                                'remote_job': action,
                                'state': 'connection_lost_retrying',
                                'error': str(exc)[-300:],
                            },
                            ensure_ascii=False,
                        ),
                        file=sys.stderr,
                        flush=True,
                    )
                    continue
                lost_since = None
                if poll['log']:
                    sys.stdout.write(poll['log'])
                    sys.stdout.flush()
                offset = poll['offset']
                if poll['exit'] is not None:
                    return poll['exit']
        except KeyboardInterrupt:
            raise RuntimeError('已停止本地等待；远端任务仍在运行。重新执行同一命令会接回该任务。') from None

    def collect(self):
        if self.mode != 'ssh':
            return
        # Keep checkpoints on the GPU host; back up portable adapter, tokenizer and reports locally.
        code = r'''
import pathlib,sys,tarfile
root=pathlib.Path(sys.argv[1])/'bundle'
with tarfile.open(fileobj=sys.stdout.buffer,mode='w|gz') as tar:
 for p in sorted(root.iterdir()):
  if p.name=='adapter':
   for f in sorted(p.rglob('*')):
    if f.is_file():tar.add(f,arcname=str(f.relative_to(root)))
  elif p.is_file() and p.suffix in ('.json','.jsonl','.html','.log'):
   tar.add(p,arcname=p.name)
'''
        destination = self.run / 'bundle'
        process = subprocess.Popen(
            self.ssh + [shlex.join([self.python, '-c', code, self.remote_run])], stdout=subprocess.PIPE
        )
        try:
            with tarfile.open(fileobj=process.stdout, mode='r|gz') as tar:
                for member in tar:
                    path = PurePosixPath(member.name)
                    if path.is_absolute() or '..' in path.parts or not member.isfile():
                        raise ValueError('远端返回了不安全的文件路径。')
                    out = destination.joinpath(*path.parts)
                    out.parent.mkdir(parents=True, exist_ok=True)
                    data = tar.extractfile(member).read()
                    if (
                        out.exists()
                        and out.name
                        in ('config.json', 'train.messages.jsonl', 'train.manifest.jsonl', 'examples.json')
                        and out.read_bytes() != data
                    ):
                        raise ValueError('远端返回的冻结输入与本地不一致。')
                    temp = out.with_name(out.name + '.incoming')
                    temp.write_bytes(data)
                    os.replace(temp, out)
            if process.wait(timeout=60):
                raise RuntimeError('收集远端产物失败。')
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=15)
            process.stdout.close()

    def execute(self, action, resume=False):
        report = self.doctor()
        if not report.get('gpu_ready'):
            raise RuntimeError('GPU 环境检查未通过：' + json.dumps(report, ensure_ascii=False))
        self.sync()
        if self.mode == 'ssh':
            returncode = self.remote_job(action, resume)
        else:
            command, env = self.command(action, resume)
            # Local stages stay attached to this terminal and stream their logs.
            returncode = subprocess.run(command, env=env).returncode
        try:
            self.collect()
        except Exception:
            if returncode == 0:
                raise
        if returncode:
            raise RuntimeError('GPU 阶段失败，详见运行目录 failure.json、status.json 或远端日志。')
        return {'action': action, 'completed': True, 'bundle': str(self.run / 'bundle')}
