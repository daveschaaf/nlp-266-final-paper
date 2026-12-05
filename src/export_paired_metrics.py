"""Build the paired R@10/MRR test inputs from an MPNet-only evaluation directory."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

CONDITIONS = {
    'Base MPNet': 'base-enriched.json',
    'LoRA trained': 'lora.json',
    'Base MPNet + HyST': 'base-enriched-hyst.json',
    'LoRA trained + HyST': 'lora-hyst.json',
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluation-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    rows, hashes, expected_ids = [], {}, None
    for condition, filename in CONDITIONS.items():
        path = args.evaluation_dir / filename
        content = path.read_bytes()
        hashes[filename] = hashlib.sha256(content).hexdigest()
        records = json.loads(content)['per_question']
        ids = {r['id'] for r in records}
        if len(records) != 1185 or len(ids) != 1185:
            raise ValueError(f'{filename}: expected 1,185 distinct question IDs')
        if expected_ids is not None and ids != expected_ids:
            raise ValueError('Conditions have different question IDs')
        expected_ids = ids
        for record in records:
            recall, rr = float(record['recall@10']), float(record['mrr'])
            if not (0 <= recall <= 1 and 0 <= rr <= 1):
                raise ValueError('Per-question scores must be fractions in [0, 1]')
            rows.append(dict(question_id=record['id'], condition=condition,
                             **{'R@10': recall, 'MRR': rr}))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / 'paired-recall-per-question.csv').open('w') as handle:
        writer = csv.DictWriter(handle, fieldnames=['question_id', 'condition', 'R@10', 'MRR'], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    provenance = dict(source='MPNet-only evaluation', source_sha256=hashes,
                      evaluation_plan=json.loads((args.evaluation_dir / 'plan.json').read_text()),
                      metrics=['R@10', 'MRR'],
                      scale='Per-question recall@10 and reciprocal rank range from 0 to 1; mean differences are multiplied by 100.',
                      family='Six comparisons separately per metric; Bonferroni alpha = 0.05/6.')
    (args.output_dir / 'paired-recall-provenance.json').write_text(json.dumps(provenance, indent=2)+'\n')
    print(f'Exported {len(rows)} observations (1,185 questions x 4 conditions).')


if __name__ == '__main__':
    main()
