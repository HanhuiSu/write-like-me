import json
from pathlib import Path
import unittest
from unittest.mock import patch

import test_pipeline
from write_like_me import pipeline as p
from write_like_me.common import read_json, read_jsonl, sha, write_json, write_jsonl


class IncrementalTest(unittest.TestCase):
    def setUp(self):
        self.fixture = test_pipeline.PipelineTest('test_full_flow_and_loss_mask')
        self.fixture.setUp()
        self.root = self.fixture.root
        self.bundle = Path(self.fixture.finish()['bundle'])
        self.parent = self.bundle.parent
        self.rows = read_jsonl(self.parent / 'corpus.jsonl')
        self.rid = self.rows[0]['id']
        self.original = self.rows[0]['original']

    def tearDown(self):
        self.fixture.tearDown()

    def run_path(self):
        return Path(p.status(self.root)['run_dir'])

    def test_insert_reuses_exact_record_despite_shifted_index_and_id(self):
        before = sha(self.parent / 'decisions/review.json')
        write_jsonl(self.root / 'input/text.jsonl', [{'text': '新增的一段。'}, {'text': self.original}])
        result = p.ingest(self.root)
        self.assertEqual(result['lineage']['added'], 1)
        self.assertEqual(result['lineage']['changed'], 0)
        self.assertEqual(result['lineage']['reused_decisions'], 3)
        self.assertEqual(result['stages']['clean']['pending'], 1)
        run = self.run_path()
        new_row = read_jsonl(run / 'corpus.jsonl')[1]
        self.assertNotEqual(new_row['id'], self.rid)
        decision = p.decisions(run, 'review')[new_row['id']]
        self.assertEqual(decision['actor'], 'fixture_replay')
        self.assertIs(decision['user_approved'], False)
        self.assertEqual(decision['reused_from']['record_id'], self.rid)
        self.assertEqual(decision['reused_from']['decision_sha256'],
                         sha(json.dumps(p.decisions(self.parent, 'review')[self.rid], sort_keys=True, ensure_ascii=False)))
        self.assertEqual(sha(self.parent / 'decisions/review.json'), before)
        self.assertFalse((run / 'bundle').exists())

    def test_modified_text_is_not_reused(self):
        write_jsonl(self.root / 'input/text.jsonl', [{'text': self.original + '先别急。'}])
        result = p.ingest(self.root)
        self.assertEqual(result['lineage']['changed'], 1)
        self.assertEqual(result['lineage']['reused_records'], 0)
        self.assertEqual(result['stages']['clean']['pending'], 1)

    def test_duplicate_rules_are_recomputed_and_deleted_records_do_not_survive(self):
        write_jsonl(self.root / 'input/text.jsonl', [{'text': self.original}, {'text': self.original}])
        result = p.ingest(self.root)
        self.assertEqual(result['lineage']['reused_records'], 1)
        self.assertEqual(result['stages']['clean']['decisions']['exclude'], 1)
        self.assertEqual(p.build(self.root)['training_rows'], 1)
        write_jsonl(self.root / 'input/text.jsonl', [{'text': self.original}])
        result = p.ingest(self.root)
        self.assertEqual(result['lineage']['removed'], 1)
        self.assertEqual(result['lineage']['reused_records'], 1)
        self.assertEqual(len(read_jsonl(self.run_path() / 'corpus.jsonl')), 1)

    def test_ownership_and_source_rule_changes_never_reuse(self):
        write_json(self.root / 'sources.json', [{'glob': '*.jsonl', 'owner': 'other'}])
        result = p.ingest(self.root)
        self.assertEqual(result['lineage']['reused_records'], 0)
        self.assertEqual(result['stages']['clean']['decisions'], {'exclude': 1})
        write_json(self.root / 'sources.json', [{'glob': '*.jsonl', 'owner': 'self'}])
        self.assertEqual(p.ingest(self.root)['stages']['clean']['pending'], 1)

    def test_revision_and_policy_change_disable_reuse(self):
        self.fixture.change('curation_revision = 1', 'curation_revision = 2')
        result = p.ingest(self.root)
        self.assertEqual(result['lineage']['reuse_status'], 'curation_revision_changed_no_reuse')
        self.assertEqual(result['stages']['clean']['pending'], 1)
        with patch('write_like_me.pipeline.POLICY_VERSION', 2), patch('write_like_me.lineage.POLICY_VERSION', 2):
            result = p.ingest(self.root)
        self.assertEqual(result['lineage']['reuse_status'], 'legacy_or_different_policy_no_reuse')

    def test_examples_change_reuses_curation_but_checks_overlap(self):
        write_json(self.root / 'examples.json', [{'text': '另一段全新的展示。'}])
        result = p.ingest(self.root)
        self.assertEqual(result['lineage']['reused_decisions'], 3)
        self.assertEqual(p.build(self.root)['training_rows'], 1)
        write_json(self.root / 'examples.json', [{'text': self.original}])
        self.assertEqual(p.ingest(self.root)['lineage']['reused_decisions'], 3)
        with self.assertRaisesRegex(ValueError, '重合'):
            p.build(self.root)

    def test_legacy_run_stays_usable_but_is_not_automatically_reused(self):
        snap = read_json(self.parent / 'snapshot.json'); snap.pop('policy_version')
        write_json(self.parent / 'snapshot.json', snap)
        self.assertEqual(p.ingest(self.root)['run_id'], self.parent.name)
        self.assertEqual(p.build(self.root)['training_rows'], 1)
        with self.assertRaisesRegex(ValueError, '旧运行'):
            p.reopen(self.root, self.rid, 'clean', '修复')
        write_jsonl(self.root / 'input/text.jsonl', [{'text': self.original}, {'text': '新话'}])
        result = p.ingest(self.root)
        self.assertEqual(result['lineage']['reuse_status'], 'legacy_or_different_policy_no_reuse')
        self.assertEqual(result['stages']['clean']['pending'], 2)

    def test_each_repair_stage_preserves_upstream_and_parent(self):
        before = {stage: sha(self.parent / 'decisions' / (stage + '.json')) for stage in p.STAGES}
        for stage in p.STAGES:
            with self.subTest(stage=stage):
                write_json(self.root / 'active.json', {'run_id': self.parent.name, 'fingerprint': p.fingerprint(self.root, p.config(self.root))[0]})
                result = p.reopen(self.root, self.rid, stage, '修复测试')
                child = self.run_path()
                self.assertNotEqual(child, self.parent)
                self.assertEqual(p.next_batch(self.root)['stage'], stage)
                self.assertEqual(p.ingest(self.root)['run_id'], result['run_id'])
                self.assertFalse((child / 'bundle').exists())
                for previous in p.STAGES[:p.STAGES.index(stage)]:
                    self.assertEqual(p.decisions(child, previous)[self.rid]['actor'], 'fixture_replay')
                self.assertEqual(before, {s: sha(self.parent / 'decisions' / (s + '.json')) for s in p.STAGES})

    def test_repair_requires_upstream_and_never_undoes_pending_repairs(self):
        p.reopen(self.root, self.rid, 'clean', '保留更多原话')
        with self.assertRaisesRegex(ValueError, '上游'):
            p.reopen(self.root, self.rid, 'pair', '不能跳过清洗')
        write_jsonl(self.root / 'input/text.jsonl', [{'text': self.original}, {'text': '新段落'}])
        result = p.ingest(self.root)
        self.assertEqual(result['stages']['clean']['pending'], 2)

    def test_repair_complete_builds_new_bundle_and_preserves_old(self):
        old_hash = sha(self.bundle / 'train.messages.jsonl')
        p.reopen(self.root, self.rid, 'pair', '换一个等义输入')
        for stage in ('pair', 'review'):
            job = p.next_batch(self.root)
            self.assertEqual(job['stage'], stage)
            p.accept(self.root, Path(job['batch']), self.fixture.answer(job), actor='fixture_replay')
        built = p.build(self.root)
        self.assertEqual(built['training_rows'], 1)
        self.assertNotEqual(Path(built['bundle']), self.bundle)
        self.assertEqual(sha(self.bundle / 'train.messages.jsonl'), old_hash)

    def test_automatic_exclusions_cannot_be_reopened_directly(self):
        write_json(self.root / 'sources.json', [{'glob': '*.jsonl', 'owner': 'other'}])
        p.ingest(self.root)
        rid = read_jsonl(self.run_path() / 'corpus.jsonl')[0]['id']
        with self.assertRaisesRegex(ValueError, '自动归属'):
            p.reopen(self.root, rid, 'clean', '必须修正来源')


if __name__ == '__main__':
    unittest.main()
