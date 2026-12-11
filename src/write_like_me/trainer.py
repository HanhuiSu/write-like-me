"""GPU-side training and inference. Importing this module does not import torch."""

import argparse
from collections import Counter
import contextlib
import html
import json
import math
import os
from pathlib import Path
import re
import sys
import time
import traceback

from .common import TEMPLATE, SPECIAL, execution_lock, now, read_json, read_jsonl, sha, write_json, atomic_text


def bundle_config(bundle):
    cfg = read_json(bundle / 'config.json')
    expected = cfg.pop('config_fingerprint')
    if sha(json.dumps(cfg, sort_keys=True, ensure_ascii=False)) != expected:
        raise ValueError('冻结配置校验失败，请重新 build 到新运行。')
    cfg['config_fingerprint'] = expected
    for name, key in [
        ('train.messages.jsonl', 'data_sha256'),
        ('train.manifest.jsonl', 'manifest_sha256'),
        ('examples.json', 'examples_sha256'),
    ]:
        if sha(bundle / name) != cfg[key]:
            raise ValueError('运行输入已改变：' + name)
    return cfg


def event(bundle, stage, **fields):
    value = {'time': now(), 'stage': stage, **fields}
    with (bundle / 'events.jsonl').open('a', encoding='utf-8') as f:
        f.write(json.dumps(value, ensure_ascii=False, default=str) + '\n')
    write_json(bundle / 'status.json', value)
    print(json.dumps(value, ensure_ascii=False, default=str), flush=True)


def configure_tokenizer(processor):
    tokenizer = getattr(processor, 'tokenizer', processor)
    tokenizer.chat_template = TEMPLATE
    for special in ('<|im_start|>', '<|im_end|>'):
        if len(tokenizer.encode(special, add_special_tokens=False)) != 1:
            raise ValueError('此 tokenizer 与当前 ChatML 模板不兼容。')
    tokenizer.eos_token = '<|im_end|>'
    tokenizer.pad_token = '<|endoftext|>'
    tokenizer.padding_side = 'right'
    if processor is not tokenizer:
        processor.chat_template = TEMPLATE
    return tokenizer


def load_model(bundle, cfg, adapter=False):
    import unsloth
    import torch
    import bitsandbytes as bnb
    from unsloth import FastLanguageModel
    from huggingface_hub import snapshot_download

    if not torch.cuda.is_available():
        raise RuntimeError('CUDA 不可用，请先运行 doctor --gpu；不会自动改为 CPU 训练。')
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError('此 GPU 不支持本配置的 BF16，请使用支持 BF16 的 NVIDIA GPU。')
    if adapter:
        meta = read_json(bundle / 'adapter_meta.json')
        if (
            meta['config_fingerprint'] != cfg['config_fingerprint']
            or sha(bundle / 'adapter/adapter_model.safetensors') != meta['adapter_sha256']
        ):
            raise ValueError('adapter 与本次运行不匹配或权重校验失败。')
    # Resolve the pinned base explicitly: adapter metadata may have an absolute path
    # from another machine. Never silently fall back to the latest base revision.
    path = snapshot_download(
        cfg['model'],
        revision=cfg['revision'],
        allow_patterns=['*.json', '*.txt', '*.safetensors', '*.jinja'],
        max_workers=2,
    )
    model, processor = FastLanguageModel.from_pretrained(
        model_name=path,
        max_seq_length=cfg['max_sequence_length'],
        dtype=torch.bfloat16,
        load_in_4bit=cfg['load_in_4bit'],
        load_in_16bit=not cfg['load_in_4bit'],
        full_finetuning=False,
        trust_remote_code=False,
        use_exact_model_name=True,
        device_map={'': 0},
    )
    quant = [m for m in model.modules() if isinstance(m, bnb.nn.Linear4bit)]
    if cfg['load_in_4bit']:
        if (
            not quant
            or {m.weight.quant_type for m in quant} != {'nf4'}
            or {str(m.compute_dtype) for m in quant} != {'torch.bfloat16'}
        ):
            raise RuntimeError('NF4/BF16 配置未实际生效。')
    elif quant:
        raise RuntimeError('BF16 配置意外加载了 4bit 模块。')
    if {str(p.device) for p in model.parameters()} != {'cuda:0'}:
        raise RuntimeError('模型没有完整加载到指定 GPU。')
    tokenizer = configure_tokenizer(processor)
    model.generation_config.eos_token_id = tokenizer.eos_token_id
    model.generation_config.pad_token_id = tokenizer.pad_token_id
    model.config.use_cache = False
    if hasattr(model.config, 'text_config'):
        model.config.text_config.use_cache = False
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(bundle / 'adapter'), is_trainable=False)
    else:
        targets = {
            'q_proj',
            'k_proj',
            'v_proj',
            'o_proj',
            'gate_proj',
            'up_proj',
            'down_proj',
            'in_proj_qkv',
            'in_proj_z',
            'out_proj',
        }
        names = [
            name
            for name, _ in model.named_modules()
            if name.split('.')[-1] in targets and 'visual' not in name
        ]
        if not names:
            raise RuntimeError('没有找到 LoRA 目标层。')
        model = FastLanguageModel.get_peft_model(
            model,
            r=cfg['lora_rank'],
            lora_alpha=cfg['lora_alpha'],
            target_modules='(?:' + '|'.join(re.escape(n) for n in names) + ')',
            lora_dropout=0,
            bias='none',
            use_gradient_checkpointing='unsloth',
            random_state=cfg['seed'],
            max_seq_length=cfg['max_sequence_length'],
        )
        trainable = [(n, p.numel()) for n, p in model.named_parameters() if p.requires_grad]
        if not trainable or any('lora_' not in n or 'visual' in n for n, _ in trainable):
            raise RuntimeError('可训练参数范围不符合 LoRA 文本训练配置。')
        write_json(
            bundle / 'trainable_parameters.json',
            {'parameters': trainable, 'count': sum(n for _, n in trainable)},
        )
    return (
        model,
        tokenizer,
        processor,
        {'linear4bit_modules': len(quant), 'profile': cfg['profile'], 'device': 'cuda:0'},
    )


def prepare(bundle, cfg, tokenizer):
    rows = read_jsonl(bundle / 'train.messages.jsonl')
    manifest = read_jsonl(bundle / 'train.manifest.jsonl')
    if len(rows) != cfg['expected_rows'] or len(rows) != len(manifest):
        raise ValueError('训练条数与 manifest 不一致。')
    features, counts, audits = [], Counter(), []
    for index, (row, source) in enumerate(zip(rows, manifest)):
        m = row['messages']
        if [x['role'] for x in m] != ['system', 'user', 'assistant'] or m[0]['content'] != cfg[
            'system_prompt'
        ]:
            raise ValueError('消息角色或系统提示词不一致。')
        if source['line'] != index + 1 or any(
            not x['content'].strip() or any(t in x['content'] for t in SPECIAL) for x in m
        ):
            raise ValueError('消息为空、含保留标记或 manifest 行号错误。')
        prompt = tokenizer.apply_chat_template(m[:2], tokenize=False, add_generation_prompt=True)
        full = tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=False)
        p = tokenizer.encode(prompt, add_special_tokens=False)
        ids = tokenizer.encode(full, add_special_tokens=False)
        target = tokenizer.encode(m[-1]['content'] + '<|im_end|>', add_special_tokens=False)
        if (
            ids[: len(p)] != p
            or ids[len(p) : len(p) + len(target)] != target
            or target[-1] != tokenizer.eos_token_id
        ):
            raise ValueError('训练与推理模板边界不一致。')
        if len(ids) > cfg['max_sequence_length']:
            raise ValueError(
                f'记录 {source["record_id"]} 有 {len(ids)} tokens，超出上下文；没有截断。请另建运行，按原文自然边界分段。'
            )
        labels = [-100] * len(p) + target + [-100] * (len(ids) - len(p) - len(target))
        if len(ids) != len(labels):
            raise ValueError('标签长度错误。')
        features.append({'input_ids': ids, 'labels': labels, 'attention_mask': [1] * len(ids)})
        counts[source['category']] += len(target)
        audits.append({'record_id': source['record_id'], 'tokens': len(ids), 'target_tokens': len(target)})
    normal = lambda s: ''.join(s.split())
    known = {normal(m['content'].removeprefix('待改写文本：\n')) for row in rows for m in row['messages'][1:]}
    if any(normal(e['text']) in known for e in read_json(bundle / 'examples.json')):
        raise ValueError('回归样例与训练数据存在精确重合。')
    write_json(
        bundle / 'token_audit.json',
        {
            'rows': len(rows),
            'max_tokens': max(r['tokens'] for r in audits),
            'target_tokens_by_category': dict(counts),
            'target_token_shares': {k: v / sum(counts.values()) for k, v in counts.items()},
            'truncated_rows': 0,
            'all_loss_masks_checked': True,
            'records': audits,
        },
    )
    return features


def train(bundle, cfg, smoke=False, resume=False):
    import unsloth
    import torch
    from transformers import Trainer, TrainingArguments, TrainerCallback
    from datasets import Dataset

    if not smoke:
        check = read_json(bundle / 'smoke_result.json')
        if check['config_fingerprint'] != cfg['config_fingerprint']:
            raise ValueError('正式训练前必须通过当前配置的 smoke。')
        if (bundle / 'training_result.json').exists():
            # Validate the finished adapter instead of accidentally training it twice.
            meta = read_json(bundle / 'adapter_meta.json')
            if (
                meta['config_fingerprint'] != cfg['config_fingerprint']
                or sha(bundle / 'adapter/adapter_model.safetensors') != meta['adapter_sha256']
            ):
                raise ValueError('已完成 adapter 损坏。')
            return read_json(bundle / 'training_result.json')
    model, tokenizer, processor, loaded = load_model(bundle, cfg)
    features = prepare(bundle, cfg, tokenizer)
    if smoke:
        features = sorted(features, key=lambda r: len(r['input_ids']), reverse=True)[:16]

    class Collator:
        def __call__(self, batch):
            length = max(len(r['input_ids']) for r in batch)
            return {
                k: torch.tensor([r[k] + [pad] * (length - len(r[k])) for r in batch], dtype=torch.long)
                for k, pad in [('input_ids', tokenizer.pad_token_id), ('attention_mask', 0), ('labels', -100)]
            }

    class Progress(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            if logs:
                if any(not math.isfinite(float(logs[k])) for k in ('loss', 'grad_norm') if k in logs):
                    raise RuntimeError('训练出现非有限 loss 或梯度。')
                event(
                    bundle,
                    'smoke_progress' if smoke else 'training_progress',
                    step=state.global_step,
                    max_steps=state.max_steps,
                    logs=logs,
                )

    output = bundle / ('smoke_checkpoints' if smoke else 'checkpoints')
    checkpoints = (
        sorted(output.glob('checkpoint-*'), key=lambda p: int(p.name.split('-')[-1]))
        if output.exists()
        else []
    )
    if not smoke and checkpoints and not resume:
        raise ValueError('存在未完成 checkpoint，请显式使用 --resume，不覆盖已有运行。')
    if resume and not checkpoints:
        raise ValueError('没有可恢复的 checkpoint。')
    steps = math.ceil(math.ceil(len(features) / cfg['batch_size']) / cfg['gradient_accumulation_steps'])
    args = TrainingArguments(
        output_dir=str(output),
        per_device_train_batch_size=cfg['batch_size'],
        gradient_accumulation_steps=cfg['gradient_accumulation_steps'],
        num_train_epochs=cfg['epochs'],
        max_steps=2 if smoke else -1,
        learning_rate=cfg['learning_rate'],
        warmup_steps=1 if smoke else math.ceil(steps * cfg['epochs'] * 0.05),
        lr_scheduler_type='cosine',
        optim='adamw_8bit',
        weight_decay=0.0,
        max_grad_norm=1.0,
        bf16=True,
        fp16=False,
        tf32=True,
        logging_steps=1 if smoke else 5,
        save_strategy='no' if smoke else 'steps',
        save_steps=50,
        save_total_limit=2,
        eval_strategy='no',
        report_to='none',
        seed=cfg['seed'],
        data_seed=cfg['seed'],
        dataloader_num_workers=0,
        dataloader_pin_memory=False,
        remove_unused_columns=False,
        label_names=['labels'],
        disable_tqdm=True,
        logging_nan_inf_filter=False,
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=Dataset.from_list(features),
        data_collator=Collator(),
        processing_class=tokenizer,
        callbacks=[Progress()],
    )
    write_json(bundle / ('smoke_arguments.json' if smoke else 'training_arguments.json'), args.to_dict())
    torch.cuda.reset_peak_memory_stats()
    event(bundle, 'smoke_started' if smoke else 'training_started', rows=len(features), resume=resume)
    result = trainer.train(resume_from_checkpoint=str(checkpoints[-1]) if resume else None)
    dest = bundle / ('smoke_adapter' if smoke else 'adapter')
    trainer.save_model(str(dest))
    processor.save_pretrained(str(dest))
    tokenizer.save_pretrained(str(dest))
    trainer.save_state()
    from safetensors.torch import load_file

    tensors = load_file(str(dest / 'adapter_model.safetensors'))
    if not tensors or not all(torch.isfinite(t).all().item() for t in tensors.values()):
        raise RuntimeError('保存的 adapter 存在非有限权重。')
    metrics = {
        **result.metrics,
        'global_step': trainer.state.global_step,
        'epoch': trainer.state.epoch,
        'config_fingerprint': cfg['config_fingerprint'],
        'peak_allocated_gib': torch.cuda.max_memory_allocated() / 2**30,
        'peak_reserved_gib': torch.cuda.max_memory_reserved() / 2**30,
        'loaded': loaded,
    }
    if not smoke:
        write_json(
            bundle / 'adapter_meta.json',
            {
                'adapter_sha256': sha(dest / 'adapter_model.safetensors'),
                'config_fingerprint': cfg['config_fingerprint'],
                'base_model': cfg['model'],
                'base_revision': cfg['revision'],
            },
        )
    write_json(bundle / ('smoke_result.json' if smoke else 'training_result.json'), metrics)
    event(bundle, 'smoke_complete' if smoke else 'training_complete', **metrics)
    return metrics


def generate(model, tokenizer, cfg, source):
    import torch

    if not isinstance(source, str) or not source.strip() or any(t in source for t in SPECIAL):
        raise ValueError('原文为空或含模型保留标记。')
    prompt = tokenizer.apply_chat_template(
        [
            {'role': 'system', 'content': cfg['system_prompt']},
            {'role': 'user', 'content': '待改写文本：\n' + source.strip()},
        ],
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(prompt, add_special_tokens=False, return_tensors='pt').to('cuda')
    count = inputs['input_ids'].shape[1]
    if count + cfg['generation_max_new_tokens'] > cfg['max_sequence_length']:
        raise ValueError('原文太长，请按自然段拆分；本次没有截断。')
    start = time.monotonic()
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=cfg['generation_max_new_tokens'],
            do_sample=False,
            use_cache=True,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )
    ids = output[0, count:].tolist()
    text = tokenizer.decode(ids, skip_special_tokens=True).strip()
    return {
        'text': text,
        'input_tokens': count,
        'output_tokens': len(ids),
        'seconds': round(time.monotonic() - start, 3),
        'truncated': not ids or ids[-1] != tokenizer.eos_token_id,
        'has_think_tag': '<think>' in text or '</think>' in text,
    }


def compare(bundle, cfg):
    from unsloth import FastLanguageModel

    model, tokenizer, _, loaded = load_model(bundle, cfg, adapter=True)
    FastLanguageModel.for_inference(model)
    model.eval()
    results = []
    for e in read_json(bundle / 'examples.json'):
        with model.disable_adapter():
            baseline = generate(model, tokenizer, cfg, e['text'])
        tuned = generate(model, tokenizer, cfg, e['text'])
        results.append(e | {'base': baseline, 'tuned': tuned})
    write_json(
        bundle / 'comparisons.json',
        {'profile': cfg['profile'], 'loaded': loaded, 'same_precision_baseline': True, 'examples': results},
    )
    esc = html.escape
    body = ''.join(
        '<tr><td>'
        + esc(r['text'])
        + '</td><td>'
        + esc(r['base']['text'])
        + ('<br>⚠ 输出未完整结束' if r['base']['truncated'] else '')
        + '</td><td>'
        + esc(r['tuned']['text'])
        + ('<br>⚠ 输出未完整结束' if r['tuned']['truncated'] else '')
        + '</td></tr>'
        for r in results
    )
    atomic_text(
        bundle / 'comparison.html',
        '<!doctype html><meta charset="utf-8"><title>文风改写对比</title><style>body{max-width:1300px;margin:40px auto;font:16px/1.8 sans-serif;padding:16px;background:#fafbf6}table{border-collapse:collapse;width:100%;table-layout:fixed}td,th{border:1px solid #ddd;padding:16px;vertical-align:top;white-space:pre-wrap;overflow-wrap:anywhere}</style><h1>同一输入，微调前后对比</h1><p>基模与微调版使用相同精度、提示词和生成设置。回归展示不是独立质量测试，像不像你由你判断。</p><table><tr><th>输入</th><th>未微调</th><th>微调后</th></tr>'
        + body
        + '</table>',
    )
    event(bundle, 'comparison_complete', examples=len(results), adapter_reloaded=True)
    return {'examples': len(results), 'report': str(bundle / 'comparison.html')}


def worker(bundle, cfg):
    def emit(obj):
        print('STYLE_RESPONSE:' + json.dumps(obj, ensure_ascii=False), flush=True)

    with contextlib.redirect_stdout(sys.stderr):
        from unsloth import FastLanguageModel

        model, tokenizer, _, _ = load_model(bundle, cfg, adapter=True)
        FastLanguageModel.for_inference(model)
        model.eval()
    identity = read_json(bundle / 'adapter_meta.json') | {
        'version': cfg['profile'] + '-' + cfg['run_id'],
        'system_prompt': cfg['system_prompt'],
        'data_sha256': cfg['data_sha256'],
        'max_new_tokens': cfg['generation_max_new_tokens'],
        'do_sample': False,
    }
    emit({'type': 'ready', 'model': identity})
    for line in sys.stdin:
        try:
            with contextlib.redirect_stdout(sys.stderr):
                result = generate(model, tokenizer, cfg, json.loads(line)['source'])
            emit(result | {'type': 'result', 'model': identity})
        except Exception as exc:
            emit({'type': 'error', 'error': str(exc)})
            if 'cuda' in str(exc).lower():
                return


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['smoke', 'train', 'compare', 'worker'])
    parser.add_argument('--bundle', required=True, type=Path)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args(argv)
    bundle = args.bundle.resolve()
    os.environ.setdefault('HF_HUB_DISABLE_TELEMETRY', '1')
    os.environ.setdefault('WANDB_DISABLED', 'true')
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    # Put any library-generated caches in the run, never in the original experiment.
    try:
        with execution_lock(bundle.parent):
            try:
                cfg = bundle_config(bundle)
                os.chdir(bundle)
                if args.action == 'worker':
                    worker(bundle, cfg)
                elif args.action == 'compare':
                    compare(bundle, cfg)
                else:
                    train(bundle, cfg, smoke=args.action == 'smoke', resume=args.resume)
            except Exception as exc:
                if args.action != 'worker':
                    write_json(bundle / 'failure.json', {'action': args.action, 'time': now(), 'error': str(exc)})
                    event(bundle, 'failed', action=args.action, error=str(exc))
                raise
    except Exception as exc:
        if args.action == 'worker':
            print(
                'STYLE_RESPONSE:' + json.dumps({'type': 'error', 'error': str(exc)}, ensure_ascii=False),
                flush=True,
            )
        traceback.print_exc(file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
