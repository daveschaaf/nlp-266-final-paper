"""Reproduce the six full-FinRank MPNet-only conditions; never loads a reranker."""
import argparse
import csv
import gc
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
METRICS = {"R@1": "recall@1", "R@5": "recall@5", "R@10": "recall@10",
           "R@20": "recall@20", "MRR": "mrr", "nDCG@10": "ndcg@10"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True, help='Selected merged MPNet best/ directory')
    parser.add_argument('--output-dir', type=Path, required=True, help='New directory; saved paper results are never overwritten')
    parser.add_argument('--device', choices=['cpu', 'mps', 'cuda'], default='mps')
    args = parser.parse_args()
    if not (args.checkpoint / 'model.safetensors').is_file():
        parser.error('Checkpoint must contain model.safetensors')
    if args.output_dir.exists():
        parser.error('Use a new output directory')

    from sentence_transformers import SentenceTransformer
    from dearborn.finrank import RECORDS, TEXT, METADATA, INDEX, GOLDS
    from dearborn.retrieval.metadata import enrich_passage
    from dearborn.experiments.finrank_source_recovery import source_labels
    from dearborn.experiments.finrank_quantitative_baseline import DENSE, digest, metrics_for
    from dearborn.training.finrank_retriever import checkpoint_hash

    assert len(RECORDS) == 1185 and len(TEXT) == 5230
    filter_path = ROOT / 'data/experiments/finrank_hyst_full/filters.jsonl'
    from dearborn.hyst_query import QueryExtraction, period_filters
    filters = {r['id']: period_filters(QueryExtraction(**r['extraction'])).model_dump()
               for r in map(json.loads, filter_path.read_text().splitlines())}
    assert set(filters) == {r['id'] for r in RECORDS}
    reference = json.loads((ROOT / 'data/experiments/finrank_metadata_enrichment/v1/results.json').read_text())
    labels = source_labels(RECORDS, INDEX)
    enriched = [enrich_passage(t, labels[i], reference['plan']['issuer_display_names']) for i, t in enumerate(TEXT)]
    assert digest(enriched) == reference['plan']['enriched_corpus_sha256']

    def eligible(f, metadata):
        ticker, year, form = metadata
        year = int(year) if str(year).isdigit() else None
        for key, value in [('ticker', ticker), ('year', year), ('doc_type', form)]:
            rule = f.get(key)
            if rule and not (value == rule['$eq'] if '$eq' in rule else value in rule['$in']):
                return False
        return True

    allowed = {r['id']: {i for i, m in enumerate(METADATA) if eligible(filters[r['id']], m)} for r in RECORDS}
    args.output_dir.mkdir(parents=True)
    protocol = dict(query_sha256=digest([r['question'] for r in RECORDS]),
                    raw_corpus_sha256=digest(TEXT), enriched_corpus_sha256=digest(enriched),
                    extractions_sha256=hashlib.sha256(filter_path.read_bytes()).hexdigest(),
                    applied_filters_sha256=digest(filters),
                    checkpoint_sha256=checkpoint_hash(args.checkpoint), device=args.device,
                    similarity='dot product of L2-normalized embeddings', reranking=False,
                    gold_injection=False, query_count=1185, passage_count=5230)
    (args.output_dir / 'plan.json').write_text(json.dumps(protocol, indent=2)+'\n')
    (args.output_dir / 'applied-filters.json').write_text(json.dumps(filters, indent=2)+'\n')
    output = []
    for name, model_path, texts in [('Pretrained (no enrichment)', DENSE, TEXT),
                                    ('Pretrained', DENSE, enriched),
                                    ('General LoRA', str(args.checkpoint), enriched)]:
        print('Encoding ' + name, flush=True)
        encoder = SentenceTransformer(model_path, device=args.device, local_files_only=True)
        corpus = encoder.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=True)
        queries = encoder.encode([r['question'] for r in RECORDS], batch_size=32, normalize_embeddings=True, show_progress_bar=True)
        dense = np.argsort(-(queries @ corpus.T).astype(np.float32), axis=1)
        cache_name = 'lora' if name == 'General LoRA' else 'base-raw' if texts is TEXT else 'base-enriched'
        np.save(args.output_dir / (cache_name + '-rankings.npy'), dense)
        del encoder, corpus, queries
        gc.collect()
        if args.device == 'mps':
            import torch
            torch.mps.empty_cache()
        for hyst in [False, True]:
            rankings = [[int(j) for j in row if not hyst or int(j) in allowed[r['id']]] for r, row in zip(RECORDS, dense)]
            measured = metrics_for(rankings, RECORDS, GOLDS)
            row = dict(Condition=name, HyST=hyst, Set='Full', N=1185)
            row.update({label: round(measured['metrics'][key], 2) for label, key in METRICS.items()})
            row['Checkpoint'] = str(args.checkpoint) if name == 'General LoRA' else 'Pretrained'
            output.append(row)
            slug = ('lora' if name == 'General LoRA' else 'base-raw' if texts is TEXT else 'base-enriched') + ('-hyst' if hyst else '')
            (args.output_dir / (slug + '.json')).write_text(json.dumps(measured, indent=2)+'\n')
            print(row, flush=True)
    with (args.output_dir / 'final-mpnet-results.csv').open('w') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(output[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(output)


if __name__ == '__main__':
    main()
