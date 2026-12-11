"""Allowlisted source release: personal workspaces and weights are never packaged."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import tarfile

ROOT = Path(__file__).resolve().parents[1]
ROOT_FILES = {
    'README.md',
    'AGENTS.md',
    'LICENSE',
    'pyproject.toml',
    '.gitignore',
    'requirements-training.txt',
    'CONTRIBUTING.md',
    'CLAUDE.md',
}
# Generic secrets only. Split literals so the scanner does not match itself.
GENERIC = [
    r'BEGIN ' + r'(?:RSA |EC |OPENSSH )?PRIVATE KEY',
    r'sk-' + r'[A-Za-z0-9_-]{32,}',
    r'gh' + r'[pousr]_[A-Za-z0-9]{36,}',
    r'hf' + r'_[A-Za-z0-9]{30,}',
]
# Your own user names, host names, IPs and emails: one regex per line in this
# git-ignored file (or WRITE_LIKE_ME_PRIVATE_PATTERNS, separated by newlines).
# Never put them in this script: it is published.
PRIVATE_FILE = ROOT / '.release-private-patterns'


def personal_patterns():
    lines = os.environ.get('WRITE_LIKE_ME_PRIVATE_PATTERNS', '').splitlines()
    if PRIVATE_FILE.exists():
        lines += PRIVATE_FILE.read_text(encoding='utf-8').splitlines()
    patterns = [l.strip() for l in lines if l.strip() and not l.lstrip().startswith('#')]
    for pattern in patterns:
        re.compile(pattern)
    return patterns


def public_files():
    result = []
    for p in sorted(ROOT.rglob('*')):
        if not p.is_file() or p.is_symlink():
            continue
        rel = p.relative_to(ROOT)
        allowed = len(rel.parts) == 1 and p.name in ROOT_FILES
        allowed |= rel.parts[0] in ('docs', 'prompts') and p.suffix == '.md'
        allowed |= rel.parts[0] == 'scripts' and p.suffix == '.py'
        allowed |= rel.parts[0] == 'tests' and p.suffix in ('.py', '.js')
        allowed |= rel.parts[0] == 'src' and p.suffix in ('.py', '.html', '.css', '.js')
        allowed |= rel.parts[0] == 'examples' and p.name == 'demo_pairs.jsonl'
        allowed |= rel.parts[:2] == ('.github', 'workflows') and p.suffix in ('.yml', '.yaml')
        if '__pycache__' in rel.parts:
            allowed = False
        if allowed:
            result.append(p)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--archive', type=Path)
    args = parser.parse_args()
    files = public_files()
    issues = []
    patterns = GENERIC + personal_patterns()
    for p in files:
        text = p.read_text(encoding='utf-8')
        if any(re.search(pattern, text) for pattern in patterns):
            issues.append(str(p.relative_to(ROOT)))
    if issues:
        raise SystemExit('Potential private data in public files: ' + ', '.join(issues))
    if args.archive:
        args.archive.parent.mkdir(parents=True, exist_ok=True)

        def public_metadata(info):
            info.uid = info.gid = 0
            info.uname = info.gname = ''
            info.mtime = 0
            info.pax_headers = {}
            info.mode = 0o644
            return info

        with tarfile.open(args.archive, 'w:gz') as tar:
            for p in files:
                tar.add(p, arcname='write-like-me/' + str(p.relative_to(ROOT)), filter=public_metadata)
    print(
        json.dumps(
            {
                'public_files': len(files),
                'privacy_scan': 'passed limited pattern scan; not a guarantee',
                'personal_patterns': len(patterns) - len(GENERIC),
                'manifest': [
                    {'path': str(p.relative_to(ROOT)), 'sha256': hashlib.sha256(p.read_bytes()).hexdigest()}
                    for p in files
                ],
            },
            indent=2,
        )
    )


if __name__ == '__main__':
    main()
