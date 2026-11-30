"""Tiny training-set memorization diagnostic; never reads FinRank evaluation queries."""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import random
import time
import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from .finrank_lora import attach_lora
from .finrank_ablation import read_rows, training_records, batch_loss, DENSE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--device', default='mps')
    parser.add_argument('--steps', type=int, default=160)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results_path = args.output_dir/'results.json'
    if results_path.exists():
        raise ValueError('Use a fresh diagnostic output directory')
    source = args.source_dir/'records.jsonl.gz'
    all_rows = training_records(read_rows(source), True)
    eligible = [r for r in all_rows if r['split'] == 'train' and r['negatives']]
    rows = random.Random(42).sample(eligible, 16)
    pool = list(dict.fromkeys(t for r in rows for t in [r['positive_text']]+[n['text'] for n in r['negatives']]))
    lookup = {t:i for i,t in enumerate(pool)}
    report = dict(purpose='Training-set overfit diagnostic, not held-out evaluation',
        source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        ids=[r['id'] for r in rows], examples=16, candidate_count=len(pool),
        settings=dict(seed=42, rank=8, alpha=16, dropout=.05, temperature=.05,
                      batch_size=2, steps=args.steps, rates=[2e-6,2e-5,2e-4]), runs={})
    def save():
        tmp=results_path.with_suffix('.tmp');tmp.write_text(json.dumps(report,indent=2));tmp.replace(results_path)
    save()
    for rate in report['settings']['rates']:
        random.seed(42);np.random.seed(42);torch.manual_seed(42)
        encoder=SentenceTransformer(DENSE,local_files_only=True,device=args.device)
        attach_lora(encoder,'retriever',8,16,.05)
        optimizer=torch.optim.AdamW([p for p in encoder.parameters() if p.requires_grad],lr=rate)
        history=[];report['runs'][str(rate)]=dict(history=history,complete=False)
        started=time.perf_counter()
        def measure(step):
            encoder.eval()
            with torch.no_grad():
                loss=np.mean([batch_loss(encoder,rows[i:i+2],args.device,.05).item() for i in range(0,len(rows),2)])
                q=encoder.encode([r['question'] for r in rows],normalize_embeddings=True,show_progress_bar=False)
                p=encoder.encode(pool,normalize_embeddings=True,show_progress_bar=False)
                scores=q@p.T
                margins=[];ranks=[]
                for i,r in enumerate(rows):
                    positive=lookup[r['positive_text']]
                    margins.append(float(scores[i,positive]-max(scores[i,lookup[n['text']]] for n in r['negatives'])))
                    ranks.append(int(np.where(np.argsort(-scores[i],kind='stable')==positive)[0][0])+1)
            item=dict(step=step,loss=float(loss),positive_above_sampled_negatives=float(np.mean(np.array(margins)>0)),mean_margin=float(np.mean(margins)),pool_top1=float(np.mean(np.array(ranks)==1)),pool_mrr=float(np.mean(1/np.array(ranks))),seconds=time.perf_counter()-started)
            history.append(item);save();print(json.dumps(dict(rate=rate,**item)),flush=True)
            encoder.train()
        measure(0)
        for step in range(1,args.steps+1):
            epoch=(step-1)//8;offset=((step-1)%8)*2
            order=list(rows);random.Random(43+epoch).shuffle(order)
            optimizer.zero_grad(set_to_none=True)
            loss=batch_loss(encoder,order[offset:offset+2],args.device,.05)
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite training loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(encoder.parameters(),1.,error_if_nonfinite=True);optimizer.step()
            if step%40==0 or step==args.steps:measure(step)
        report['runs'][str(rate)]['complete']=True;save()
        del optimizer,encoder;gc.collect()
        if args.device=='mps':torch.mps.empty_cache()
    print('DONE: '+str(results_path),flush=True)

if __name__=='__main__':main()
