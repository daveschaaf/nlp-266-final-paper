"""Export the frozen final training pairs without changing their questions or passages."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'data/experiments/finrank_training/matched-issuer-8020-v1/synthetic-general/retriever-source/records.jsonl.gz'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'data/synthetic-questions.jsonl')
    args = parser.parse_args()
    with gzip.open(SOURCE, 'rt') as handle:
        rows = [json.loads(line) for line in handle]
    assert len(rows) == 561
    assert sum(r['split'] == 'train' for r in rows) == 449
    assert sum(r['split'] == 'validation' for r in rows) == 112
    train = {r['ticker'] for r in rows if r['split'] == 'train'}
    held = {r['ticker'] for r in rows if r['split'] == 'validation'}
    assert len(train) == 78 and len(held) == 25 and train.isdisjoint(held)
    output = []
    for row in rows:
        provenance = []
        for entry in row['provenance']:
            entry = dict(entry)
            source = entry['source_run']
            entry['source_run'] = 'data/experiments/' + source.split('/data/experiments/', 1)[1]
            provenance.append(entry)
        output.append(dict(id=row['id'], question=row['question'], split=row['split'],
                           ticker=row['ticker'], positive=row['positive'], provenance=provenance))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in output))
    print(json.dumps(dict(records=len(output), unique_normalized_questions=len({' '.join(r['question'].lower().split()) for r in output}),
                         source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest()), indent=2))


if __name__ == '__main__':
    main()
