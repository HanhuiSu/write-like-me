"""Replay explicitly authored synthetic fixtures, not a substitute for Agent curation."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from personal_voice import pipeline
from personal_voice.common import read_json, read_jsonl, write_jsonl


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workspace', type=Path, required=True)
    parser.add_argument('--profile', choices=['9b-nf4', '4b-bf16'], default='9b-nf4')
    args = parser.parse_args()
    root = args.workspace.resolve()
    fixtures = read_jsonl(Path(__file__).resolve().parents[1] / 'examples/demo_pairs.jsonl')
    lookup = {r['original']: r for r in fixtures}
    pipeline.init(root)
    path = root / 'voice.toml'
    path.write_text(
        path.read_text()
        .replace('default_owner = "unknown"', 'default_owner = "self"')
        .replace('profile = "9b-nf4"', 'profile = "' + args.profile + '"'),
        encoding='utf-8',
    )
    write_jsonl(root / 'input/synthetic.jsonl', [{'text': r['original']} for r in fixtures])
    pipeline.ingest(root)
    while True:
        job = pipeline.next_batch(root)
        if job['stage'] == 'ready_to_build':
            break
        batch = read_json(job['batch'])
        answers = []
        for row in batch['records']:
            fixture = lookup[row['original']]
            answer = {
                'id': row['id'],
                'decision': 'keep',
                'note': 'Synthetic fixture replay for engineering acceptance; not user-reviewed personal data.',
            }
            if job['stage'] == 'clean':
                answer.update(target=fixture['original'], category=fixture['category'])
            elif job['stage'] == 'pair':
                answer.update(ai=fixture['ai'])
            else:
                answer.update(checks=dict.fromkeys(pipeline.CHECKS, True))
            answers.append(answer)
        response = root / 'fixture-response.jsonl'
        write_jsonl(response, answers)
        pipeline.accept(root, Path(job['batch']), response, actor='fixture_replay')
    print(json.dumps(pipeline.build(root), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
