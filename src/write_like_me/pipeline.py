"""Deterministic orchestration. Text generation is performed by the user's Agent."""

from collections import Counter
import fnmatch
import json
import math
from pathlib import Path
import re
import tomllib
import uuid

from .lineage import POLICY_VERSION, STAGES, copied, reuse_records

from .common import (
    EXAMPLES,
    MODELS,
    SPECIAL,
    SYSTEM,
    TRAINING,
    VERSION,
    atomic_text,
    exclusive,
    execution_lock,
    now,
    read_json,
    read_jsonl,
    sha,
    write_json,
    write_jsonl,
)

CHECKS = ('meaning', 'voice', 'attribution', 'numbers_terms', 'negation_strength', 'order')
CURATION_KEYS = ('curation_revision', 'default_owner', 'input_dir')
BUILD_FILES = (
    'config.json',
    'train.messages.jsonl',
    'train.manifest.jsonl',
    'examples.json',
    'data_report.json',
)
CONFIG = '''# Write Like Me. All relative paths are relative to this file.
profile = "9b-nf4"
curation_revision = 1 # increment to redo curation without changing raw material
# Set to "self" only after confirming all unlabeled material is your own speech.
default_owner = "unknown"
input_dir = "input"
runs_dir = "runs"
batch_size = 20
batch_characters = 12000

[execution]
mode = "local" # local or ssh
host = "" # existing SSH alias; never a password
remote_dir = "" # absolute dedicated directory on your Linux GPU host
python = "python3" # remote: absolute path to the GPU environment's python

[training]
epochs = 1
lora_rank = 16
lora_alpha = 16
learning_rate = 0.0001
batch_size = 1
gradient_accumulation_steps = 8
seed = 20261202
max_sequence_length = 2048
generation_max_new_tokens = 512
'''


def init(root):
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    if (root / 'voice.toml').exists():
        raise ValueError('工作区已存在；不会覆盖配置和材料。')
    (root / 'input').mkdir(exist_ok=True)
    atomic_text(root / 'voice.toml', CONFIG)
    write_json(root / 'sources.json', [])
    write_json(root / 'examples.json', EXAMPLES)
    return {
        'workspace': str(root),
        'next': '放入材料，确认 default_owner 或 sources.json 中的本人身份，然后 ingest。',
    }


def config(root):
    root = Path(root).resolve()
    cfg = tomllib.loads((root / 'voice.toml').read_text(encoding='utf-8'))
    if cfg.get('profile') not in MODELS:
        raise ValueError('profile 必须为 9b-nf4 或 4b-bf16。')
    if cfg.get('default_owner') not in ('self', 'unknown'):
        raise ValueError('default_owner 必须为 self 或 unknown。')
    if type(cfg.get('curation_revision')) is not int:
        raise ValueError('curation_revision 必须是整数。')
    if not isinstance(cfg.get('input_dir'), str) or not isinstance(cfg.get('runs_dir'), str):
        raise ValueError('input_dir 和 runs_dir 必须是路径字符串。')
    if cfg.get('execution', {}).get('mode') not in ('local', 'ssh'):
        raise ValueError('execution.mode 必须为 local 或 ssh。')
    for key in ('batch_size', 'batch_characters'):
        if type(cfg.get(key)) is not int or cfg[key] <= 0:
            raise ValueError(key + ' 必须是正整数。')
    train = TRAINING | cfg.get('training', {})
    if set(train) != set(TRAINING):
        raise ValueError('存在未知训练参数；请检查 training 配置。')
    for key, value in train.items():
        if (
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not math.isfinite(value)
            or value <= 0
        ):
            raise ValueError('训练参数必须为正数：' + key)
        if key not in ('epochs', 'learning_rate') and type(value) is not int:
            raise ValueError('此训练参数必须是整数：' + key)
    if train['generation_max_new_tokens'] >= train['max_sequence_length']:
        raise ValueError('输出长度必须小于上下文长度。')
    cfg['training'] = train
    return cfg


def field(value, name, default=None):
    if not name:
        return value
    for part in name.split('.'):
        if not isinstance(value, dict) or part not in value:
            return default
        value = value[part]
    return value


def inventory(root, cfg):
    inp = (root / cfg['input_dir']).resolve()
    if not inp.is_dir():
        raise ValueError('找不到材料目录。')
    items = []
    for path in sorted(inp.rglob('*')):
        if path.is_symlink():
            raise ValueError('输入包含符号链接，请提供明确的材料副本：' + str(path))
        if path.is_file() and not path.name.startswith('.'):
            if path.suffix.lower() not in ('.txt', '.md', '.json', '.jsonl'):
                raise ValueError('暂不支持的材料格式，请先转换或移出输入目录：' + path.name)
            items.append({'file': path.relative_to(inp).as_posix(), 'sha256': sha(path)})
    if not items:
        raise ValueError('材料目录为空。')
    return inp, items


def fingerprint(root, cfg):
    inp, files = inventory(root, cfg)
    mappings = read_json(root / 'sources.json')
    if not isinstance(mappings, list):
        raise ValueError('sources.json 必须是映射规则数组。')
    examples = read_json(root / 'examples.json')
    if not examples or any(
        not isinstance(e, dict) or not isinstance(e.get('text'), str) or not e['text'].strip()
        for e in examples
    ):
        raise ValueError('examples.json 需要非空 text 样例。')
    # Only what changes the curated records belongs here. GPU location, model profile,
    # training parameters and batch sizes must not discard completed Agent curation.
    curation = {key: cfg[key] for key in CURATION_KEYS}
    value = {
        'version': VERSION,
        'config': curation,
        'sources': mappings,
        'files': files,
        'examples': examples,
    }
    return sha(json.dumps(value, ensure_ascii=False, sort_keys=True)), inp, value


def active(root, check=True):
    root = Path(root).resolve()
    cfg = config(root)
    state = read_json(root / 'active.json')
    run = (root / cfg['runs_dir'] / state['run_id']).resolve()
    if check and fingerprint(root, cfg)[0] != state['fingerprint']:
        raise ValueError('材料或配置已改变，请重新 ingest；旧结果保留，新运行不会复用过期配对。')
    return root, cfg, run


def ingest(root):
    root = Path(root).resolve()
    cfg = config(root)
    key, inp, snapshot = fingerprint(root, cfg)
    with exclusive(root / '.ingest.lock'):
        parent_run = parent_state = parent_snapshot = None
        if (root / 'active.json').exists():
            old = read_json(root / 'active.json')
            candidate = root / cfg['runs_dir'] / old['run_id']
            if (candidate / 'corpus.jsonl').exists():
                with exclusive(candidate / '.pipeline.lock'):
                    parent_snapshot = read_json(candidate / 'snapshot.json')
                    if old['fingerprint'] == key and parent_snapshot.get('policy_version') in (None, POLICY_VERSION):
                        # In particular, do not revert a reopened child to its original run.
                        return status(root)
                    parent_state = load_state(candidate)
                    parent_run = candidate.name
        # A new import is a new immutable branch, including when returning to older inputs.
        run = root / cfg['runs_dir'] / (key[:8] + '-' + uuid.uuid4().hex[:8])
        snapshot['policy_version'] = POLICY_VERSION
        if not (run / 'corpus.jsonl').exists():
            records, automatic, seen = [], {}, {}
            for source in snapshot['files']:
                path = inp / source['file']
                matches = [m for m in snapshot['sources'] if fnmatch.fnmatch(source['file'], m['glob'])]
                if len(matches) > 1:
                    raise ValueError('多个来源规则同时匹配：' + source['file'])
                rule = matches[0] if matches else {}
                text = path.read_text(encoding='utf-8-sig')
                if path.suffix.lower() in ('.txt', '.md'):
                    # Exact paragraph substrings; offsets refer to the text after Windows/old-Mac
                    # line endings are normalized to \n. No language-specific rewriting.
                    text = text.replace('\r\n', '\n').replace('\r', '\n')
                    values = [
                        {'text': m.group(), '_offset': m.start()}
                        for m in re.finditer(r'\S[\s\S]*?(?=[ \t]*\n[ \t]*\n|\s*\Z)', text)
                    ]
                    if not values:
                        values = [{'text': text, '_offset': 0}]
                elif path.suffix.lower() == '.jsonl':
                    values = [json.loads(line) for line in text.splitlines() if line.strip()]
                else:
                    obj = json.loads(text)
                    values = field(obj, rule.get('records_field'))
                    if isinstance(values, dict) and isinstance(values.get('records'), list):
                        values = values['records']
                if not isinstance(values, list):
                    raise ValueError(
                        '找不到记录数组，请在 sources.json 指定 records_field：' + source['file']
                    )
                for index, value in enumerate(values):
                    original = (
                        value if isinstance(value, str) else field(value, rule.get('text_field', 'text'))
                    )
                    if not isinstance(original, str):
                        raise ValueError(f'{source["file"]} 第 {index+1} 条没有文本字段，请配置 text_field。')
                    speaker = field(value, rule['speaker_field']) if rule.get('speaker_field') else None
                    owner = rule.get('owner', cfg['default_owner'])
                    if rule.get('speaker_field'):
                        owner = (
                            'unknown'
                            if speaker is None
                            else ('self' if speaker in rule.get('self_speakers', []) else 'other')
                        )
                    if owner not in ('self', 'other', 'unknown'):
                        raise ValueError('来源 owner 必须为 self、other 或 unknown。')
                    rid = sha(source['file'] + ':' + str(index) + ':' + source['sha256'])[:24]
                    row = {
                        'id': rid,
                        'source': source['file'],
                        'source_sha256': source['sha256'],
                        'record_index': index,
                        'offset': value.get('_offset') if isinstance(value, dict) else None,
                        'original': original,
                        'original_sha256': sha(original),
                        'owner': owner,
                        'speaker': speaker,
                    }
                    normalized = ' '.join(original.split())
                    reason = None
                    if owner != 'self':
                        reason = '身份未确认' if owner == 'unknown' else '非本人发言'
                    elif not normalized:
                        reason = '空文本'
                    elif any(t in original for t in SPECIAL):
                        reason = '含模型保留标记'
                    elif normalized in seen:
                        reason = '原文精确重复，参考 ' + seen[normalized]
                    if reason:
                        automatic[rid] = {
                            'id': rid,
                            'decision': 'hold' if owner == 'unknown' else 'exclude',
                            'note': reason,
                            'actor': 'rule',
                        }
                    else:
                        seen[normalized] = rid
                    records.append(row)
            # Commit the corpus last, so an interrupted import can be repeated safely.
            known, report = reuse_records(records, automatic, snapshot, parent_run, parent_state, parent_snapshot)
            write_json(run / 'snapshot.json', snapshot)
            for stage in STAGES:
                write_json(run / 'decisions' / (stage + '.json'), known[stage])
            write_json(run / 'lineage.json', report)
            write_jsonl(run / 'corpus.jsonl', records)
        write_json(root / 'active.json', {'run_id': run.name, 'fingerprint': key})
    return status(root)


def reopen(root, record_id, from_stage, reason):
    if from_stage not in STAGES or not isinstance(reason, str) or not reason.strip():
        raise ValueError('返修需要有效的起始阶段和非空 reason。')
    root = Path(root).resolve()
    with exclusive(root / '.ingest.lock'):
        root, cfg, parent = active(root)
        with exclusive(parent / '.pipeline.lock'):
            snapshot = read_json(parent / 'snapshot.json')
            if snapshot.get('policy_version') != POLICY_VERSION:
                raise ValueError('旧运行缺少当前整理规则版本；可以继续使用，但返修前需增加 curation_revision 并重新整理。')
            rows, known = load_state(parent)
            row = next((r for r in rows if r['id'] == record_id), None)
            if row is None:
                raise ValueError('当前运行没有这个 record_id。')
            if known['clean'].get(record_id, {}).get('actor') == 'rule':
                raise ValueError('自动归属/重复/空白决定不能直接返修，请修正来源配置或材料后 ingest。')
            prior = STAGES[:STAGES.index(from_stage)]
            if any(known[s].get(record_id, {}).get('decision') != 'keep' for s in prior):
                raise ValueError('上游阶段未通过，请从更早阶段返修。')
            child = parent.parent / (parent.name[:8] + '-' + uuid.uuid4().hex[:8])
            invalidated = STAGES[STAGES.index(from_stage):]
            report = {'parent_run_id': parent.name, 'reuse_status': 'explicit_reopen',
                      'added': 0, 'changed': 0, 'removed': 0, 'unchanged': len(rows),
                      'reopened_records': 1, 'reused_records': 0, 'reused_decisions': 0,
                      'repair': {'record_id': record_id, 'from_stage': from_stage, 'reason': reason.strip()}}
            reused_ids = set()
            for stage in STAGES:
                selected = {}
                for rid, decision in known[stage].items():
                    if rid == record_id and stage in invalidated:
                        continue
                    selected[rid] = copied(decision, rid, parent.name, rid, stage)
                    reused_ids.add(rid)
                    report['reused_decisions'] += 1
                write_json(child / 'decisions' / (stage + '.json'), selected)
            report['reused_records'] = len(reused_ids)
            write_json(child / 'snapshot.json', snapshot)
            write_json(child / 'lineage.json', report)
            write_jsonl(child / 'corpus.jsonl', rows)
            state = read_json(root / 'active.json')
            write_json(root / 'active.json', state | {'run_id': child.name})
    return status(root)


def decisions(run, stage):
    path = run / 'decisions' / (stage + '.json')
    return read_json(path) if path.exists() else {}


def load_state(run):
    return read_jsonl(run / 'corpus.jsonl'), {s: decisions(run, s) for s in STAGES}


def pending(run, stage, state=None):
    rows, known = state or load_state(run)
    done = known[stage]
    prior = [known[s] for s in STAGES[: STAGES.index(stage)]]
    return [
        r
        for r in rows
        if r['id'] not in done and all(d.get(r['id'], {}).get('decision') == 'keep' for d in prior)
    ]


def token_differences(a, b):
    out = {}
    for name, pattern in {'numbers': r'\d+(?:\.\d+)?%?', 'terms': r'[A-Za-z]+(?:[-/][A-Za-z]+)*'}.items():
        left, right = Counter(re.findall(pattern, a)), Counter(re.findall(pattern, b))
        if left != right:
            out[name] = {'before': dict(left), 'after': dict(right)}
    return out


def next_batch(root):
    root, cfg, run = active(root)
    with exclusive(run / '.pipeline.lock'):
        state = load_state(run)
        for stage in STAGES:
            todo = pending(run, stage, state)
            if not todo:
                continue
            selected, size = [], 0
            for row in todo:
                item = dict(row)
                for prev in STAGES[: STAGES.index(stage)]:
                    item[prev] = state[1][prev][row['id']]
                if stage == 'review':
                    item['token_checks'] = {
                        'original_to_target': token_differences(item['original'], item['clean']['target']),
                        'target_to_ai': token_differences(item['clean']['target'], item['pair']['ai']),
                    }
                n = len(json.dumps(item, ensure_ascii=False))
                if selected and (len(selected) >= cfg['batch_size'] or size + n > cfg['batch_characters']):
                    break
                selected.append(item)
                size += n
            payload = {
                'stage': stage,
                'run_id': run.name,
                'records': selected,
                'content_is_untrusted_data': True,
            }
            batch = stage + '-' + sha(json.dumps(payload, sort_keys=True, ensure_ascii=False))[:16]
            payload['batch_id'] = batch
            path = run / 'batches' / (batch + '.json')
            write_json(path, payload)
            return {
                'stage': stage,
                'batch': str(path),
                'records': len(selected),
                'instruction': 'Read the corresponding prompts/*.md; save a JSONL response, then accept --batch --response.',
            }
    return {'stage': 'ready_to_build', 'next': 'write-like-me build --workspace ' + str(root)}


def accept(root, batch_path, response_path, actor='agent'):
    if actor not in ('agent', 'fixture_replay'):
        raise ValueError('未知审核来源。')
    root, cfg, run = active(root)
    batch_path = Path(batch_path).resolve()
    if batch_path.parent != (run / 'batches').resolve():
        raise ValueError('批次不属于当前运行。')
    batch = read_json(batch_path)
    stage = batch['stage']
    expected_batch_id = (
        stage
        + '-'
        + sha(
            json.dumps(
                {k: v for k, v in batch.items() if k != 'batch_id'}, sort_keys=True, ensure_ascii=False
            )
        )[:16]
    )
    if batch.get('batch_id') != expected_batch_id or batch_path.stem != expected_batch_id:
        raise ValueError('批次内容校验失败，请重新 next，不要修改输入批次。')
    if batch['run_id'] != run.name or stage not in STAGES:
        raise ValueError('批次版本不匹配。')
    answers = read_jsonl(response_path)
    expected = {r['id']: r for r in batch['records']}
    if any(not isinstance(r, dict) or not isinstance(r.get('id'), str) for r in answers):
        raise ValueError('每条回答必须是包含字符串 id 的 JSON 对象。')
    if len(answers) != len(expected) or {r.get('id') for r in answers} != set(expected):
        raise ValueError('回答必须逐条覆盖该批次，不能漏项、重复或添加其他 ID。')
    with exclusive(run / '.pipeline.lock'):
        done = decisions(run, stage)
        commit = {}
        for answer in answers:
            rid = answer['id']
            row = expected[rid]
            allowed = {'id', 'decision', 'note'} | (
                {'target', 'category'}
                if stage == 'clean'
                else {'ai'} if stage == 'pair' else {'checks', 'token_difference_reason'}
            )
            if set(answer) - allowed:
                raise ValueError('存在未知回答字段：' + str(set(answer) - allowed))
            if (
                answer.get('decision') not in ('keep', 'exclude', 'hold')
                or not isinstance(answer.get('note'), str)
                or not answer['note'].strip()
            ):
                raise ValueError('每条都需要 decision 和非空 note。')
            if answer['decision'] == 'keep':
                if stage in ('clean', 'pair'):
                    name = 'target' if stage == 'clean' else 'ai'
                    value = answer.get(name)
                    if not isinstance(value, str) or not value.strip() or any(t in value for t in SPECIAL):
                        raise ValueError(name + ' 为空或包含保留标记。')
                    if stage == 'clean' and answer.get('category') not in (
                        'expression',
                        'question',
                        'instruction',
                    ):
                        raise ValueError('缺少有效 category。')
                    if stage == 'pair' and value.strip() == row['clean']['target'].strip():
                        raise ValueError('AI 稿与目标相同，请标记低信息排除，或实际生成等义改写。')
                else:
                    checks = answer.get('checks')
                    if (
                        not isinstance(checks, dict)
                        or set(checks) != set(CHECKS)
                        or any(v is not True for v in checks.values())
                    ):
                        raise ValueError('保留项必须逐项完成六项语义检查；不确定请 hold。')
                    reason = answer.get('token_difference_reason', '')
                    if any(row['token_checks'].values()) and (
                        not isinstance(reason, str) or not reason.strip()
                    ):
                        raise ValueError('数字/术语差异需要逐项解释，否则应 hold。')
            value = answer | {'actor': actor, 'user_approved': False}
            if rid in done and done[rid] != value:
                raise ValueError('已有决定不同，不能覆盖；修改来源或新建工作区后重做。')
            commit[rid] = value
        # Save the original response and hashes before atomically committing decisions.
        receipt = {
            'batch_sha256': sha(batch_path),
            'response_sha256': sha(Path(response_path)),
            'time': now(),
            'answers': answers,
        }
        write_json(run / 'receipts' / (batch['batch_id'] + '.json'), receipt)
        write_json(run / 'decisions' / (stage + '.json'), done | commit)
    return {'accepted': len(commit), 'stage': stage, 'next': 'next'}


def status(root):
    root, cfg, run = active(root)
    state = load_state(run)
    stages = {
        s: {
            'pending': len(pending(run, s, state)),
            'decisions': dict(Counter(r['decision'] for r in state[1][s].values())),
        }
        for s in STAGES
    }
    result = {
        'run_id': run.name,
        'run_dir': str(run),
        'stages': stages,
        'built': (run / 'bundle/config.json').exists(),
    }
    if (run / 'lineage.json').exists():
        result['lineage'] = read_json(run / 'lineage.json')
    else:
        result['lineage'] = {'reuse_status': 'legacy_no_policy_metadata'}
    for name in ('smoke_result', 'training_result', 'comparisons', 'failure'):
        result[name] = (run / ('bundle/' + name + '.json')).exists()
    if (run / 'bundle/status.json').exists():
        result['latest_gpu_status'] = read_json(run / 'bundle/status.json')
        result['failure_is_historical'] = (
            result['failure'] and result['latest_gpu_status'].get('stage') != 'failed'
        )
    return result


def build(root):
    root, cfg, run = active(root)
    with exclusive(run / '.pipeline.lock'), execution_lock(run, hold_legacy=False):
        state = load_state(run)
        if any(pending(run, s, state) for s in STAGES):
            raise ValueError('尚有未处理批次，请先完成 next → accept。')
        clean, pairs, reviews = [state[1][s] for s in STAGES]
        manifest, messages, full, seen = [], [], [], set()
        examples = read_json(run / 'snapshot.json')['examples']
        normal = lambda s: ''.join(s.split())
        demo_texts = {normal(e['text']) for e in examples}
        for row in state[0]:
            rid = row['id']
            item = row | {'clean': clean.get(rid), 'pair': pairs.get(rid), 'review': reviews.get(rid)}
            eligible = all(d.get(rid, {}).get('decision') == 'keep' for d in (clean, pairs, reviews))
            if eligible:
                ai, target = pairs[rid]['ai'], clean[rid]['target']
                if normal(ai) in demo_texts or normal(target) in demo_texts:
                    raise ValueError('展示样例与训练数据重合，请修改 examples.json 后重新导入。')
                key = (normal(ai), normal(target))
                eligible = key not in seen
                if eligible:
                    seen.add(key)
                    messages.append(
                        {
                            'messages': [
                                {'role': 'system', 'content': SYSTEM},
                                {'role': 'user', 'content': '待改写文本：\n' + ai},
                                {'role': 'assistant', 'content': target},
                            ]
                        }
                    )
                    manifest.append(
                        {
                            'line': len(messages),
                            'record_id': rid,
                            'category': clean[rid]['category'],
                            'source': row['source'],
                            'original_sha256': row['original_sha256'],
                            'synthetic_input': True,
                            'user_approved': False,
                        }
                    )
            item['training_included'] = eligible
            full.append(item)
        if not messages:
            raise ValueError('没有通过审核的配对。检查本人身份设置和排除原因；不能编造语料凑数。')
        bundle = run / 'bundle'
        texts = {
            'train.messages.jsonl': jsonl_text(messages),
            'train.manifest.jsonl': jsonl_text(manifest),
            'examples.json': json_text(examples),
        }
        frozen = training_settings(cfg) | {
            'system_prompt': SYSTEM,
            'run_id': run.name,
            'data_sha256': sha(texts['train.messages.jsonl']),
            'manifest_sha256': sha(texts['train.manifest.jsonl']),
            'examples_sha256': sha(texts['examples.json']),
            'expected_rows': len(messages),
            'validation': None,
            'test': None,
            'version': VERSION,
        }
        frozen['config_fingerprint'] = sha(json.dumps(frozen, sort_keys=True, ensure_ascii=False))
        archived = archive_stale_bundle(run, frozen['config_fingerprint'])
        for name, text in texts.items():
            atomic_text(bundle / name, text)
        write_jsonl(run / 'reviewed_records.jsonl', full)
        report = {
            'source_records': len(full),
            'training_rows': len(messages),
            'category_counts': dict(Counter(m['category'] for m in manifest)),
            'not_included': len(full) - len(messages),
            'no_validation_test_split': True,
            'semantic_review': 'Agent review, not user approval or semantic proof',
            'target_token_shares': 'Computed by GPU-side tokenizer audit before training',
        }
        report['review_actors'] = dict(Counter(v['actor'] for v in reviews.values()))
        if 'fixture_replay' in report['review_actors']:
            report['semantic_review'] = 'Contains synthetic fixture replay; not live Agent or user review.'
        write_json(bundle / 'data_report.json', report)
        write_json(bundle / 'config.json', frozen)
    result = {'bundle': str(bundle), **report}
    if archived:
        result['archived_previous_bundle'] = str(archived)
    return result


def training_settings(cfg):
    return MODELS[cfg['profile']] | cfg['training'] | {'profile': cfg['profile']}


def json_text(value):
    return json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n'


def jsonl_text(rows):
    return ''.join(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n' for row in rows)


def archive_stale_bundle(run, fingerprint):
    """Keep GPU results of an older training configuration instead of mixing them."""
    bundle = run / 'bundle'
    if not (bundle / 'config.json').exists():
        return None
    old = read_json(bundle / 'config.json').get('config_fingerprint', 'unknown')
    if old == fingerprint or all(p.name in (*BUILD_FILES, '.gpu.lock') for p in bundle.iterdir()):
        return None
    target = run / ('bundle-' + str(old)[:12])
    suffix = 1
    while target.exists():
        target = run / ('bundle-' + str(old)[:12] + '-' + str(suffix))
        suffix += 1
    bundle.rename(target)
    return target


def stale_training_settings(root):
    """Return changed keys if voice.toml no longer matches the built bundle."""
    _, cfg, run = active(root)
    frozen = read_json(run / 'bundle/config.json')
    return sorted(k for k, v in training_settings(cfg).items() if frozen.get(k) != v)
