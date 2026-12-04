"""Alternate LoRA training on frozen ablation inputs; no gold evaluation."""
import argparse
import copy
import fcntl
import json
from pathlib import Path
import random
import resource
import shutil
import sys
import time
import numpy as np
from .finrank_ablation import (read_rows, training_records, render, device_name,
    validate, batch_loss, pair_rows, cleanup, digest, atomic_json, DENSE, CROSS)


def attach_lora(encoder, kind, rank, alpha, dropout):
    from peft import LoraConfig, get_peft_model
    # MPNet uses q/v; the BERT-based MiniLM uses query/value.
    targets = ['q', 'v'] if kind == 'retriever' else ['query', 'value']
    base = encoder[0].model
    config = LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=dropout,
                        target_modules=targets, bias='none')
    adapted = get_peft_model(base, config)
    encoder[0].model = adapted
    names = [n for n, p in adapted.named_parameters() if p.requires_grad]
    if not names or any('lora_' not in n for n in names):
        raise ValueError('Expected only LoRA adapter weights to be trainable')


def run_dir(out, metadata, kind, rate):
    return out / ('enriched' if metadata else 'raw') / kind / f'lr-{rate:.0e}'


def save_best(encoder, path):
    # Export merged weights for the unchanged SentenceTransformer/CrossEncoder
    # evaluation loaders. Resume checkpoints retain the unmerged adapter model.
    from .finrank_ablation import save_best as save_full
    merged = copy.deepcopy(encoder)
    merged[0].model = merged[0].model.merge_and_unload()
    save_full(merged, path)
    del merged


def train_one(out,metadata,kind,rate,device=None, lora_rank=8, lora_alpha=16, lora_dropout=0.05, epoch_validation=False):
    import torch
    from sentence_transformers import SentenceTransformer,CrossEncoder
    plan=json.loads((out/'plan.json').read_text());settings=plan['request']
    directory=run_dir(out,metadata,kind,rate);directory.mkdir(parents=True,exist_ok=True)
    config=dict(plan_sha256=digest(plan),metadata=metadata,component=kind,learning_rate=rate, lora=dict(rank=lora_rank, alpha=lora_alpha, dropout=lora_dropout))
    config_path=directory/'config.json'
    if config_path.exists() and json.loads(config_path.read_text())!=config:raise ValueError('Training configuration changed')
    atomic_json(config_path,config)
    last=directory/'last.pt';status_path=directory/'status.json'
    if status_path.exists() and json.loads(status_path.read_text())['phase']=='trained':
        print(f'SKIP completed {directory.relative_to(out)}',flush=True);return
    frozen=read_rows(out/'records.jsonl.gz');records=training_records(frozen,metadata)
    raw_pool=read_rows(out/'validation_pool.jsonl.gz');pool=[dict(p,text=render(p,metadata)) for p in raw_pool]
    # Enriched copies of a shared raw text can differ by source; all gold and negative
    # lookups must use the representative source chosen when freezing the pool.
    representative={p['text']:q['text'] for p,q in zip(raw_pool,pool)}
    for r,raw in zip(records,frozen):
        if r['split']=='validation':
            r['positive_text']=representative[raw['positive']['text']]
            for n,original in zip(r['negatives'],raw['negatives']):n['text']=representative[original['text']]
    validation=json.loads((out/'validation.json').read_text());golds=validation['golds'];heads=np.load(out/'reranker_candidates.npy')
    device=device_name(device);seed=settings['seed'];random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    encoder=SentenceTransformer(DENSE,local_files_only=True,device=device) if kind=='retriever' else CrossEncoder(CROSS,local_files_only=True,device=device)
    attach_lora(encoder, kind, lora_rank, lora_alpha, lora_dropout)
    model=encoder if kind=='retriever' else encoder.model
    atomic_json(directory/'parameters.json', dict(total=sum(p.numel() for p in model.parameters()), trainable=sum(p.numel() for p in model.parameters() if p.requires_grad)))
    optimizer=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=rate)
    items=[r for r in records if r['split']=='train'] if kind=='retriever' else pair_rows(records,'train')
    batch_size=settings[kind+'_batch_size'];steps_per_epoch=(len(items)+batch_size-1)//batch_size;total_steps=steps_per_epoch*settings['epochs']
    validation_interval=steps_per_epoch if epoch_validation else settings['evaluate_every_steps']
    first_selection_step=2*steps_per_epoch if epoch_validation else 0
    start=0;history=[];best=-1.;best_step=0;total_loss=0.;count=0;started=time.perf_counter();cpu=time.process_time()
    def checkpoint(step):
        nonlocal best,best_step
        metrics=validate(encoder,kind,records,pool,golds,heads,device,settings['temperature'])
        history.append(dict(step=step,epoch=step/steps_per_epoch,train_loss=total_loss/count if count else None,validation=metrics))
        if step>=first_selection_step and metrics['mrr']>best:
            best=metrics['mrr'];best_step=step;save_best(encoder,directory/'best')
        payload=dict(config=config,step=step,model=model.state_dict(),optimizer=optimizer.state_dict(),history=history,best=best,best_step=best_step,total_loss=total_loss,count=count,torch_rng=torch.get_rng_state())
        if device=='mps':payload['mps_rng']=torch.mps.get_rng_state()
        if device.startswith('cuda'):payload['cuda_rng']=torch.cuda.get_rng_state_all()
        temporary=directory/'last.tmp';torch.save(payload,temporary);temporary.replace(last)
        status=dict(phase='trained' if step==total_steps else 'training',config=config,step=step,total_steps=total_steps,best_step=best_step,best_validation_mrr=best,history=history,device=device,seconds_this_invocation=time.perf_counter()-started,cpu_seconds=time.process_time()-cpu,peak_rss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1e9 if sys.platform=='darwin' else 1e6))
        if device=='mps':status.update(mps_allocated_gb=torch.mps.current_allocated_memory()/1e9,mps_driver_gb=torch.mps.driver_allocated_memory()/1e9)
        atomic_json(status_path,status);print(f'{directory.relative_to(out)} '+json.dumps(history[-1]),flush=True)
    if last.exists():
        p=torch.load(last,map_location='cpu',weights_only=False)
        if p['config']!=config:raise ValueError('Checkpoint differs')
        model.load_state_dict(p['model']);optimizer.load_state_dict(p['optimizer'])
        for state in optimizer.state.values():
            for key,value in state.items():
                if isinstance(value,torch.Tensor) and key!='step':state[key]=value.to(device)
        start=p['step'];history=p['history'];best=p['best'];best_step=p['best_step'];total_loss=p['total_loss'];count=p['count'];torch.set_rng_state(p['torch_rng'].cpu())
        if device=='mps' and 'mps_rng' in p:torch.mps.set_rng_state(p['mps_rng'].cpu())
        if device.startswith('cuda') and 'cuda_rng' in p:torch.cuda.set_rng_state_all(p['cuda_rng'])
        if epoch_validation and (best_step<first_selection_step or best_step%steps_per_epoch):
            best=-1.;best_step=0
        del p;print(f'RESUME {directory.relative_to(out)} step={start}',flush=True)
    else:checkpoint(0)
    model.train()
    for epoch in range(settings['epochs']):
        group=list(items);random.Random(seed+epoch+1).shuffle(group)
        for offset in range(0,len(group),batch_size):
            step=epoch*steps_per_epoch+offset//batch_size+1
            if step<=start:continue
            batch=group[offset:offset+batch_size];optimizer.zero_grad(set_to_none=True)
            if kind=='retriever':loss=batch_loss(encoder,batch,device,settings['temperature'])
            else:
                tokens=encoder.tokenizer([r[0] for r in batch],[r[1] for r in batch],padding=True,truncation=True,max_length=512,return_tensors='pt').to(device)
                loss=torch.nn.functional.binary_cross_entropy_with_logits(model(**tokens).logits.reshape(-1),torch.tensor([r[2] for r in batch],dtype=torch.float32,device=device))
            if not torch.isfinite(loss):raise FloatingPointError(f'Non-finite loss step={step}')
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);optimizer.step()
            total_loss+=loss.item()*len(batch);count+=len(batch)
            if step%validation_interval==0 or step==total_steps:checkpoint(step)
    del model,encoder,optimizer;cleanup()


def main(kind):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-dir', type=Path, required=True, help='Frozen full-training experiment directory')
    parser.add_argument('--output-dir', type=Path, required=True, help='Separate LoRA experiment directory')
    parser.add_argument('--device', choices=['cpu', 'mps', 'cuda'])
    parser.add_argument('--learning-rate', type=float, default=2e-5)
    parser.add_argument('--rank', type=int, default=8)
    parser.add_argument('--alpha', type=int, default=16)
    parser.add_argument('--dropout', type=float, default=0.05)
    parser.add_argument('--raw', action='store_true', help='Omit passage metadata prefixes')
    parser.add_argument('--epoch-validation', action='store_true', help='Validate at epoch boundaries and select from epoch two onward')
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    if args.rank < 1 or args.alpha < 1 or not 0 <= args.dropout < 1 or args.learning_rate <= 0:
        parser.error('Invalid LoRA hyperparameters')
    source, out = args.source_dir.resolve(), args.output_dir.resolve()
    if source == out or source in out.parents or out in source.parents:
        parser.error('Use a separate output directory outside the source experiment')
    names = ['plan.json', 'records.jsonl.gz', 'validation_pool.jsonl.gz',
             'validation.json', 'reranker_candidates.npy']
    missing = [n for n in names if not (source/n).is_file()]
    if missing:
        parser.error('Missing frozen inputs: ' + ', '.join(missing))
    out.mkdir(parents=True, exist_ok=True)
    with (out/'lora.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for name in names:
            target = out/name
            if target.exists() and target.read_bytes() != (source/name).read_bytes():
                raise ValueError(f'Frozen input differs: {name}')
        for name in names:
            if not (out/name).exists():
                shutil.copy2(source/name, out/name)
        if args.prepare_only:
            print('Frozen inputs verified; no models loaded.')
            return
        train_one(out, not args.raw, kind, args.learning_rate, args.device,
                  args.rank, args.alpha, args.dropout, args.epoch_validation)
