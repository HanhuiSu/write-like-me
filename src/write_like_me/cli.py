import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

from . import pipeline
from .backend import Backend
from .common import write_json


def main(argv=None):
    # Redirected Windows consoles otherwise use a legacy encoding for Chinese.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, 'reconfigure'):
            stream.reconfigure(encoding='utf-8')
    parser = argparse.ArgumentParser(
        prog='write-like-me', description='Agent-guided personal voice training; read AGENTS.md first.'
    )
    sub = parser.add_subparsers(dest='command', required=True)
    for name in (
        'init',
        'ingest',
        'next',
        'accept',
        'reopen',
        'build',
        'status',
        'doctor',
        'smoke',
        'train',
        'compare',
        'collect',
        'serve',
        'run',
    ):
        p = sub.add_parser(name)
        p.add_argument('--workspace', type=Path, default=Path('workspaces/my-voice'))
        if name == 'accept':
            p.add_argument('--batch', required=True, type=Path)
            p.add_argument('--response', required=True, type=Path)
        if name == 'reopen':
            p.add_argument('--record-id', required=True)
            p.add_argument('--from-stage', choices=pipeline.STAGES, required=True)
            p.add_argument('--reason', required=True)
        if name == 'doctor':
            p.add_argument('--gpu', action='store_true')
        if name == 'train':
            p.add_argument('--resume', action='store_true')
        if name == 'serve':
            p.add_argument('--port', type=int, default=8765)
        if name == 'run':
            p.add_argument(
                '--train',
                action='store_true',
                help='After Agent decisions are complete, run smoke, train and compare.',
            )
    args = parser.parse_args(argv)
    try:
        name = args.command
        root = args.workspace.resolve()
        if name == 'init':
            result = pipeline.init(root)
        elif name in ('ingest', 'build', 'status'):
            result = getattr(pipeline, name)(root)
        elif name == 'next':
            result = pipeline.next_batch(root)
        elif name == 'accept':
            result = pipeline.accept(root, args.batch, args.response)
        elif name == 'reopen':
            result = pipeline.reopen(root, args.record_id, args.from_stage, args.reason)
        elif name == 'doctor':
            cfg = pipeline.config(root)
            result = {
                'python': sys.version.split()[0],
                'workspace': str(root),
                'input_exists': (root / cfg['input_dir']).is_dir(),
                'ssh_available': bool(shutil.which('ssh')),
                'local_disk_free_gib': round(shutil.disk_usage(root).free / 2**30, 1),
            }
            if args.gpu:
                result['gpu'] = Backend(cfg, root / 'runs/doctor').doctor()
            write_json(root / 'doctor.json', result)
        elif name == 'run':
            pipeline.ingest(root)
            result = pipeline.next_batch(root)
            if result['stage'] == 'ready_to_build':
                result = pipeline.build(root)
                if args.train:
                    _, cfg, run = pipeline.active(root)
                    backend = Backend(cfg, run)
                    for stage in ('smoke', 'train', 'compare'):
                        backend.execute(stage)
                    result['completed'] = 'training_and_comparison'
                    result['next'] = 'serve'
            else:
                result['awaiting_agent'] = True
                result['not_completed'] = (
                    'Agent must read the batch, generate/review real text and accept the response before continuing.'
                )
        else:
            _, cfg, run = pipeline.active(root)
            if not (run / 'bundle/config.json').exists():
                raise ValueError('请先完成 build。')
            if name in ('smoke', 'train', 'compare'):
                changed = pipeline.stale_training_settings(root)
                if changed:
                    raise ValueError(
                        'voice.toml 的模型/训练参数与已构建的训练包不一致（'
                        + ', '.join(changed)
                        + '）。请先运行 build；已有 GPU 结果会归档保留。'
                    )
            backend = Backend(cfg, run)
            if name == 'collect':
                backend.collect()
                result = {'collected': True}
            elif name == 'serve':
                from . import app

                app.start(backend, root / 'local-data' / run.name, args.port)
                return 0
            else:
                result = backend.execute(name, getattr(args, 'resume', False))
        print(json.dumps(result, ensure_ascii=False, indent=2))
        if name == 'doctor' and args.gpu and not result['gpu'].get('gpu_ready'):
            return 2
        return 0
    except (ValueError, RuntimeError, OSError, subprocess.SubprocessError) as exc:
        print(json.dumps({'error': str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
