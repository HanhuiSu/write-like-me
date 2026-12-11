"""Exact-record reuse with provenance; no text generation or semantic decisions."""

from collections import Counter
import fnmatch
import json

from .common import sha

STAGES = ('clean', 'pair', 'review')
# Bump when curation policy changes; legacy snapshots lack this field and are not reusable.
POLICY_VERSION = 1


def record_key(row, snapshot):
    rules = [r for r in snapshot['sources'] if fnmatch.fnmatch(row['source'], r['glob'])]
    value = {
        'source': row['source'], 'original': row['original'],
        'owner': row['owner'], 'speaker': row['speaker'],
        'rules': rules, 'default_owner': snapshot['config']['default_owner'],
        'input_dir': snapshot['config']['input_dir'],
    }
    return sha(json.dumps(value, sort_keys=True, ensure_ascii=False))


def copied(decision, record_id, parent_run, parent_id, stage):
    # Preserve the actual actor and user_approved, including fixture_replay.
    return decision | {
        'id': record_id,
        'reused_from': {
            'run_id': parent_run, 'record_id': parent_id, 'stage': stage,
            'decision_sha256': sha(json.dumps(decision, sort_keys=True, ensure_ascii=False)),
        },
    }


def reuse_records(rows, automatic, snapshot, parent_run=None, parent_state=None, parent_snapshot=None):
    decisions = {s: {} for s in STAGES}
    decisions['clean'].update(automatic)
    report = {'parent_run_id': parent_run, 'added': len(rows), 'changed': 0, 'removed': 0,
              'unchanged': 0, 'reused_records': 0, 'reused_decisions': 0,
              'reopened_records': 0, 'automatic_records': len(automatic)}
    if parent_state is None:
        report['reuse_status'] = 'no_parent'
        return decisions, report
    previous, known = parent_state
    old_keys = Counter(record_key(r, parent_snapshot) for r in previous)
    new_keys = Counter(record_key(r, snapshot) for r in rows)
    report['unchanged'] = sum((old_keys & new_keys).values())
    old_unmatched, new_unmatched = old_keys - new_keys, new_keys - old_keys
    old_sources, new_sources = Counter(), Counter()
    for data, snap, unmatched, counts in (
        (previous, parent_snapshot, old_unmatched, old_sources),
        (rows, snapshot, new_unmatched, new_sources),
    ):
        for row in data:
            key = record_key(row, snap)
            if unmatched[key]:
                counts[row['source']] += 1
                unmatched[key] -= 1
    report['changed'] = sum((old_sources & new_sources).values())
    report['added'] = sum(new_sources.values()) - report['changed']
    report['removed'] = sum(old_sources.values()) - report['changed']
    report['count_basis'] = 'Unmatched records within each source are counted as changes; counts never authorize reuse.'
    if parent_snapshot.get('policy_version') != POLICY_VERSION:
        report['reuse_status'] = 'legacy_or_different_policy_no_reuse'
        return decisions, report
    if parent_snapshot['config']['curation_revision'] != snapshot['config']['curation_revision']:
        report['reuse_status'] = 'curation_revision_changed_no_reuse'
        return decisions, report
    report['reuse_status'] = 'exact_record_reuse'
    # Never inherit rule-generated exclusions: ownership and duplicates are checked anew.
    candidates = {
        record_key(r, parent_snapshot): r['id'] for r in previous
        if known['clean'].get(r['id'], {}).get('actor') in ('agent', 'fixture_replay')
    }
    for row in rows:
        rid = row['id']
        if rid in automatic:
            continue
        old_id = candidates.get(record_key(row, snapshot))
        reused = False
        for stage in STAGES:
            decision = known[stage].get(old_id)
            if decision is None:
                break
            decisions[stage][rid] = copied(decision, rid, parent_run, old_id, stage)
            report['reused_decisions'] += 1
            reused = True
            if decision['decision'] != 'keep':
                break
        report['reused_records'] += int(reused)
    return decisions, report
