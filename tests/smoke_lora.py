import json,gzip,subprocess,sys,os
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
import argparse,tempfile
parser=argparse.ArgumentParser(description='Bounded LoRA integration test; cached models required.')
parser.add_argument('--device',choices=['cpu','mps','cuda'],default='cpu')
args=parser.parse_args()
OUT=Path(tempfile.mkdtemp(prefix='nlp266-lora-smoke-'))
print('Temporary test artifacts:', OUT, flush=True)
os.environ['PYTHONPATH']=str(ROOT/'src')
os.environ['HF_HUB_OFFLINE']='1'
sys.path.insert(0,str(ROOT/'src'))
def read(p):
 with gzip.open(p,'rt') as f:return [json.loads(l) for l in f]
def write(p,rows):
 with gzip.open(p,'wt') as f:
  for r in rows:f.write(json.dumps(r)+'\n')
for dataset in ['hard-negatives-ablation-v1','remark561-metadata-v1']:
 src=ROOT/'data/experiments/finrank_training'/dataset;target=OUT/(dataset+'-fixture');target.mkdir(exist_ok=True)
 rows=read(src/'records.jsonl.gz');train=[r for r in rows if r['split']=='train'][:2];held=[r for r in rows if r['split']=='validation'][:1]
 pool=read(src/'validation_pool.jsonl.gz');val=json.loads((src/'validation.json').read_text());head=np.load(src/'reranker_candidates.npy')[0]
 texts={held[0]['positive']['text']}|{n['text'] for n in held[0]['negatives']}
 gold=np.atleast_1d(val['golds'][0]).tolist();ids=sorted(set(head.tolist()+gold+[i for i,p in enumerate(pool) if p['text'] in texts]));mapping={old:i for i,old in enumerate(ids)}
 write(target/'records.jsonl.gz',train+held);write(target/'validation_pool.jsonl.gz',[pool[i] for i in ids]);(target/'validation.json').write_text(json.dumps({'golds':[[mapping[i] for i in gold]]}));np.save(target/'reranker_candidates.npy',np.array([[mapping[i] for i in head]]))
 plan=json.loads((src/'plan.json').read_text());plan['request'].update(epochs=1,evaluate_every_steps=1,retriever_batch_size=2,reranker_batch_size=16);(target/'plan.json').write_text(json.dumps(plan))
 for kind in ['retriever','reranker']:
  output=OUT/(dataset+'-'+kind)
  cmd=[sys.executable,'-m',f'dearborn.training.finrank_{kind}_lora','--source-dir',str(target),'--output-dir',str(output),'--device',args.device]
  print('START',dataset,kind,flush=True)
  subprocess.run(cmd,check=True,cwd=ROOT)
  subprocess.run(cmd,check=True,cwd=ROOT) # completed run should skip safely
  print('PASS',dataset,kind,flush=True)

from pathlib import Path
import torch,json,gc
from sentence_transformers import SentenceTransformer,CrossEncoder
from dearborn.training.finrank_lora import attach_lora
root=OUT
for dataset in ['hard-negatives-ablation-v1','remark561-metadata-v1']:
 for kind,name in [('retriever','sentence-transformers/all-mpnet-base-v2'),('reranker','cross-encoder/ms-marco-MiniLM-L-6-v2')]:
  d=root/(dataset+'-'+kind)/'enriched'/kind/'lr-2e-05'
  checkpoint=torch.load(d/'last.pt',map_location='cpu',weights_only=False)
  cls=SentenceTransformer if kind=='retriever' else CrossEncoder
  encoder=cls(name,local_files_only=True,device='cpu');attach_lora(encoder,kind,8,16,.05)
  model=encoder if kind=='retriever' else encoder.model
  frozen=0
  for n,p in model.named_parameters():
   if not p.requires_grad:
    assert torch.equal(p,checkpoint['model'][n]),n
    frozen+=p.numel()
  assert any('lora_B' in n and v.abs().sum()>0 for n,v in checkpoint['model'].items())
  loaded=cls(str(d/'best'),local_files_only=True,device='cpu')
  if kind=='retriever':values=loaded.encode(['Revenue increased this quarter.'],normalize_embeddings=True)
  else:values=loaded.predict([('What changed?','Revenue increased this quarter.')])
  assert torch.isfinite(torch.as_tensor(values)).all()
  print(dataset,kind,'PASS frozen base',frozen,'adapter updated, best export reload/inference',flush=True)
  del model,encoder,loaded,checkpoint;gc.collect()

from pathlib import Path
import json,shutil,subprocess,sys
import dearborn.training.finrank_lora as runner
root=OUT
original=runner.atomic_json
for kind in ['retriever','reranker']:
 out=root/('resume-'+kind);out.mkdir(exist_ok=True)
 for p in (root/'hard-negatives-ablation-v1-fixture').iterdir():shutil.copy2(p,out/p.name)
 p=out/'plan.json';plan=json.loads(p.read_text());plan['request']['epochs']=2;p.write_text(json.dumps(plan))
 class Interrupted(Exception):pass
 def stop(path,data):
  original(path,data)
  if path.name=='status.json' and data['step']==1:raise Interrupted()
 runner.atomic_json=stop
 try:runner.train_one(out,True,kind,2e-5,args.device)
 except Interrupted:print('SIMULATED INTERRUPTION',kind,flush=True)
 finally:runner.atomic_json=original
 runner.train_one(out,True,kind,2e-5,args.device)
 status=json.loads((out/'enriched'/kind/'lr-2e-05/status.json').read_text())
 assert status['phase']=='trained' and [r['step'] for r in status['history']]==[0,1,2]
 print('RESUME PASS',kind,flush=True)
