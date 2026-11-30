"""Evaluate selected enriched LoRA models against frozen metadata baseline."""
import argparse
import fcntl
import gc
import json
from pathlib import Path
import numpy as np
from sentence_transformers import SentenceTransformer
from dearborn.finrank import RECORDS,TEXT,INDEX
from dearborn.retrieval.metadata import enrich_passage
from dearborn.experiments.finrank_source_recovery import source_labels,assess
from dearborn.experiments.finrank_quantitative_baseline import digest,atomic_array
from .finrank_retriever import checkpoint_hash,rerank
from dearborn.experiments.finrank_quantitative_baseline import DENSE,CROSS
from .finrank_pilot import atomic_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--training-dir',type=Path)
    p.add_argument('--full',action='store_true')
    p.add_argument('--untrained',choices=['raw','enriched'])
    p.add_argument('--baseline',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--learning-rate',type=float,default=2e-5)
    p.add_argument('--device',default='mps')
    a=p.parse_args()
    if bool(a.training_dir)==bool(a.untrained) or (a.untrained and not a.full):
        p.error("Choose a training directory or an untrained condition with --full.")
    a.output_dir.mkdir(parents=True,exist_ok=True)
    with (a.output_dir/'evaluation.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        reference=json.loads(a.baseline.read_text());baseline=reference['plan']['baseline']
        records=[r for r in RECORDS if r['reasoning_type']=='Quantitative']
        assert len(records)==376 and len(RECORDS)==1185 and len(TEXT)==5230
        assert baseline['query_ids']==[r['id'] for r in records]
        assert baseline['corpus_sha256']==digest(TEXT)
        assert baseline['query_sha256']==digest([r['question'] for r in records])
        labels=source_labels(RECORDS,INDEX)
        texts=[enrich_passage(t,labels[i],reference['plan']['issuer_display_names']) for i,t in enumerate(TEXT)]
        assert digest(texts)==reference['plan']['enriched_corpus_sha256']
        if a.full:
            records=RECORDS
        if a.untrained=='raw':
            texts=TEXT
        checkpoints={};selected={}
        for kind in ['retriever','reranker']:
            if a.untrained:
                checkpoints[kind]=DENSE if kind=='retriever' else CROSS
                selected[kind]={'model':checkpoints[kind]}
                continue
            d=a.training_dir/'enriched'/kind/f'lr-{a.learning_rate:.0e}'
            status=json.loads((d/'status.json').read_text())
            assert status['phase']=='trained',kind
            checkpoints[kind]=d/'best'
            selected[kind]=dict(step=status['best_step'],validation_mrr=status['best_validation_mrr'],checkpoint_sha256=checkpoint_hash(d/'best'))
        protocol=dict(selected=selected,query_sha256=baseline['query_sha256'],corpus_sha256=digest(texts),baseline_sha256=checkpoint_hash(a.baseline.parent),query_count=len(records),corpus_count=len(TEXT),top_k=20,learning_rate=a.learning_rate)
        if a.full:
            protocol.update(query_sha256=digest([r['question'] for r in records]),
                            untrained=a.untrained)
        plan=a.output_dir/'plan.json'
        if plan.exists() and json.loads(plan.read_text())!=protocol:raise ValueError('Evaluation inputs changed')
        atomic_json(plan,protocol)
        cache=a.output_dir/'dense_rankings.npy'
        if cache.exists():dense=np.load(cache)
        else:
            encoder=SentenceTransformer(str(checkpoints['retriever']),device=a.device,local_files_only=True)
            corpus=encoder.encode(texts,batch_size=32,normalize_embeddings=True,show_progress_bar=True)
            queries=encoder.encode([r['question'] for r in records],batch_size=32,normalize_embeddings=True,show_progress_bar=True)
            dense=np.argsort(-(queries@corpus.T).astype(np.float32),axis=1);atomic_array(cache,dense)
            del encoder,corpus,queries;gc.collect()
            if a.device=='mps':
                import torch
                torch.mps.empty_cache()
        ranked=rerank(a.output_dir,'trained_both',checkpoints['reranker'],dense,records,texts,a.device)
        atomic_array(a.output_dir/'rankings.npy',ranked)
        golds=[{INDEX[x['text']] for x in r['passages'] if x['text'].strip()} for r in records]
        result=assess(ranked,records,golds,labels)
        original=reference['models']['metadata_mpnet_msmarco']['gold_passage_metrics']
        if a.full:
            output=dict(protocol=protocol,trained_both=result,
                        retriever_only=assess(dense,records,golds,labels))
            atomic_json(a.output_dir/'results.json',output)
            print(json.dumps(result['gold_passage_metrics'],indent=2),flush=True)
            return
        delta={k:result['gold_passage_metrics'][k]-v for k,v in original.items()}
        output=dict(protocol=protocol,metadata_baseline=original,trained_both=result,delta_percentage_points=delta,retriever_only=assess(dense,records,golds,labels))
        atomic_json(a.output_dir/'results.json',output)
        print(json.dumps(dict(baseline=original,trained=result['gold_passage_metrics'],delta=delta),indent=2),flush=True)

if __name__=='__main__':main()
