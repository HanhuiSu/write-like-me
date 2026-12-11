import json
from pathlib import Path
import tempfile
import unittest

from write_like_me import pipeline as p
from write_like_me.common import read_json, read_jsonl, write_json, write_jsonl, SPECIAL
from write_like_me.trainer import bundle_config, prepare


class Tokenizer:
    eos_token_id = 2

    def encode(self, s, add_special_tokens=False):
        tokens = []
        while s:
            for token, number in [('<|im_start|>', 1), ('<|im_end|>', 2), ('<|endoftext|>', 3)]:
                if s.startswith(token):
                    tokens.append(number)
                    s = s[len(token) :]
                    break
            else:
                tokens.append(ord(s[0]) + 10)
                s = s[1:]
        return tokens

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        return ''.join(
            '<|im_start|>' + m['role'] + '\n' + m['content'] + '<|im_end|>\n' for m in messages
        ) + ('<|im_start|>assistant\n' if add_generation_prompt else '')


class PipelineTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / 'workspace with spaces'
        p.init(self.root)
        self.change('default_owner = "unknown"', 'default_owner = "self"')
        write_jsonl(self.root / 'input/text.jsonl', [{'text': '我觉得先花200块试试看，不行再说。'}])

    def tearDown(self):
        self.tmp.cleanup()

    def change(self, a, b):
        f = self.root / 'voice.toml'
        f.write_text(f.read_text().replace(a, b))

    def answer(self, job, decision='keep'):
        batch = read_json(job['batch'])
        answers = []
        for row in batch['records']:
            a = {'id': row['id'], 'decision': decision, 'note': '测试用决定，不代表真实审核。'}
            if decision == 'keep':
                if job['stage'] == 'clean':
                    a.update(target=row['original'], category='expression')
                elif job['stage'] == 'pair':
                    a['ai'] = '我认为可以先花200元尝试，不合适时再讨论。'
                else:
                    a['checks'] = dict.fromkeys(p.CHECKS, True)
            answers.append(a)
        path = self.root / 'answer.jsonl'
        write_jsonl(path, answers)
        return path

    def finish(self):
        p.ingest(self.root)
        for stage in p.STAGES:
            job = p.next_batch(self.root)
            self.assertEqual(job['stage'], stage)
            p.accept(self.root, Path(job['batch']), self.answer(job), actor='fixture_replay')
        return p.build(self.root)

    def test_full_flow_and_loss_mask(self):
        result = self.finish()
        self.assertEqual(result['training_rows'], 1)
        bundle = Path(result['bundle'])
        self.assertNotIn(b'\r\n', (bundle / 'train.messages.jsonl').read_bytes())
        cfg = bundle_config(bundle)
        features = prepare(bundle, cfg, Tokenizer())
        tokens = Tokenizer().encode('我觉得先花200块试试看，不行再说。<|im_end|>')
        self.assertEqual([x for x in features[0]['labels'] if x != -100], tokens)
        self.assertTrue(features[0]['labels'][0] == -100)
        self.assertEqual(read_json(bundle / 'token_audit.json')['truncated_rows'], 0)
        cfg['max_sequence_length'] = 10
        with self.assertRaisesRegex(ValueError, '没有截断'):
            prepare(bundle, cfg, Tokenizer())

    def test_mixed_ownership_duplicates_empty(self):
        write_jsonl(
            self.root / 'input/text.jsonl',
            [
                {'text': '原话', 'who': '本人'},
                {'text': '别人的话', 'who': '同事'},
                {'text': '没归属'},
                {'text': '原话', 'who': '本人'},
                {'text': '', 'who': '本人'},
            ],
        )
        write_json(
            self.root / 'sources.json',
            [{'glob': '*.jsonl', 'speaker_field': 'who', 'self_speakers': ['本人']}],
        )
        state = p.ingest(self.root)
        self.assertEqual(state['stages']['clean']['pending'], 1)
        self.assertEqual(state['stages']['clean']['decisions'], {'exclude': 3, 'hold': 1})

    def test_batch_coverage_atomicity_and_idempotency(self):
        p.ingest(self.root)
        job = p.next_batch(self.root)
        self.assertEqual(job['batch'], p.next_batch(self.root)['batch'])
        response = self.answer(job)
        write_jsonl(response, [])
        with self.assertRaisesRegex(ValueError, '覆盖'):
            p.accept(self.root, Path(job['batch']), response)
        self.assertEqual(p.status(self.root)['stages']['clean']['pending'], 1)
        write_jsonl(response, [{'id': []}])
        with self.assertRaisesRegex(ValueError, '字符串 id'):
            p.accept(self.root, Path(job['batch']), response)
        response = self.answer(job)
        p.accept(self.root, Path(job['batch']), response)
        p.accept(self.root, Path(job['batch']), response)
        changed = read_jsonl(response)
        changed[0]['note'] = '改变决定'
        write_jsonl(response, changed)
        with self.assertRaisesRegex(ValueError, '不能覆盖'):
            p.accept(self.root, Path(job['batch']), response)

    def test_stale_material_and_configuration(self):
        self.finish()
        old = p.status(self.root)['run_id']
        self.change('curation_revision = 1', 'curation_revision = 2')
        with self.assertRaisesRegex(ValueError, '已改变'):
            p.status(self.root)
        new = p.ingest(self.root)['run_id']
        self.assertNotEqual(old, new)
        self.assertTrue((self.root / 'runs' / old / 'bundle/config.json').exists())
        with (self.root / 'input/text.jsonl').open('a', encoding='utf-8') as f:
            f.write('{"text":"新材料"}\n')
        with self.assertRaisesRegex(ValueError, '已改变'):
            p.next_batch(self.root)

    def test_execution_and_training_changes_keep_curation(self):
        first = self.finish()
        run = p.status(self.root)['run_id']
        self.change('python = "python3"', 'python = "/opt/gpu/bin/python"')
        self.change('mode = "local"', 'mode = "ssh"')
        self.change('host = ""', 'host = "my-gpu"')
        self.change('batch_size = 20', 'batch_size = 5')
        self.assertEqual(p.status(self.root)['run_id'], run)
        self.assertEqual(p.ingest(self.root)['run_id'], run)
        self.assertEqual(p.stale_training_settings(self.root), [])
        bundle = Path(first['bundle'])
        old = read_json(bundle / 'config.json')['config_fingerprint']
        self.change('learning_rate = 0.0001', 'learning_rate = 0.0002')
        self.assertEqual(p.status(self.root)['run_id'], run)
        self.assertEqual(p.stale_training_settings(self.root), ['learning_rate'])
        write_json(bundle / 'training_result.json', {'config_fingerprint': old})
        rebuilt = p.build(self.root)
        archived = Path(rebuilt['archived_previous_bundle'])
        self.assertTrue((archived / 'training_result.json').exists())
        self.assertFalse((bundle / 'training_result.json').exists())
        self.assertEqual(read_json(bundle / 'config.json')['learning_rate'], 0.0002)
        self.assertEqual(p.stale_training_settings(self.root), [])
        self.assertNotIn('archived_previous_bundle', p.build(self.root))
        self.change('profile = "9b-nf4"', 'profile = "4b-bf16"')
        self.assertIn('profile', p.stale_training_settings(self.root))

    def test_unknown_owner_and_no_fabricated_approval(self):
        self.change('default_owner = "self"', 'default_owner = "unknown"')
        p.ingest(self.root)
        self.assertEqual(p.next_batch(self.root)['stage'], 'ready_to_build')
        with self.assertRaisesRegex(ValueError, '没有通过'):
            p.build(self.root)

    def test_numeric_difference_needs_review_explanation(self):
        p.ingest(self.root)
        job = p.next_batch(self.root)
        p.accept(self.root, Path(job['batch']), self.answer(job))
        job = p.next_batch(self.root)
        response = self.answer(job)
        rows = read_jsonl(response)
        rows[0]['ai'] = '我认为可以先花300元尝试。'
        write_jsonl(response, rows)
        p.accept(self.root, Path(job['batch']), response)
        job = p.next_batch(self.root)
        with self.assertRaisesRegex(ValueError, '差异需要'):
            p.accept(self.root, Path(job['batch']), self.answer(job))
        p.accept(self.root, Path(job['batch']), self.answer(job, 'hold'))
        with self.assertRaisesRegex(ValueError, '没有通过'):
            p.build(self.root)

    def test_bundle_integrity_and_demo_overlap(self):
        result = self.finish()
        bundle = Path(result['bundle'])
        with (bundle / 'train.messages.jsonl').open('a') as f:
            f.write('\n')
        with self.assertRaisesRegex(ValueError, '已改变'):
            bundle_config(bundle)
        write_json(self.root / 'examples.json', [{'text': '我觉得先花200块试试看，不行再说。'}])
        p.ingest(self.root)
        with self.assertRaisesRegex(ValueError, '重合'):
            p.build(self.root)

    def test_formats_and_source_mapping(self):
        (self.root / 'input/text.jsonl').unlink()
        (self.root / 'input/speech.md').write_text('第一段。\n\n第二段。', encoding='utf-8')
        (self.root / 'input/windows.txt').write_bytes(
            '第四段，第一行。  \r\n第二行。\r\n\r\n第五段。\r\n'.encode('utf-8')
        )
        write_json(self.root / 'input/nested.json', {'data': {'items': [{'body': {'text': '第三段。'}}]}})
        write_json(
            self.root / 'sources.json',
            [{'glob': 'nested.json', 'records_field': 'data.items', 'text_field': 'body.text'}],
        )
        state = p.ingest(self.root)
        rows = read_jsonl(Path(state['run_dir']) / 'corpus.jsonl')
        self.assertEqual(
            {r['original'] for r in rows},
            {'第一段。', '第二段。', '第三段。', '第四段，第一行。  \n第二行。', '第五段。'},
        )

    def test_tampered_batch_and_non_finite_configuration(self):
        p.ingest(self.root)
        job = p.next_batch(self.root)
        response = self.answer(job)
        batch = read_json(job['batch'])
        batch['records'][0]['original'] = '换掉原文'
        write_json(Path(job['batch']), batch)
        with self.assertRaisesRegex(ValueError, '批次内容校验'):
            p.accept(self.root, Path(job['batch']), response)
        self.change('learning_rate = 0.0001', 'learning_rate = nan')
        with self.assertRaisesRegex(ValueError, '正数'):
            p.config(self.root)


if __name__ == '__main__':
    unittest.main()
