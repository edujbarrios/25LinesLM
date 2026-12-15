"""Additional wording test: frozen before the augmented experiment, not used for selection."""
import argparse, csv, hashlib, json, statistics, time
from pathlib import Path
import torch
from benchmark import LM, score, generate_batch
from cached_bench import cached_generate
TEMPLATES = ['Could you give me a geographic profile for {}? >','List the capital city, dialing prefix and local time zones for {} >','For {}, provide the main geographic facts >']
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True); p.add_argument('--corpus',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--threads',type=int,default=3)
    a=p.parse_args();torch.set_num_threads(a.threads)
    ck=torch.load(a.checkpoint,map_location='cpu',weights_only=True);model=LM(**ck['config']);model.load_state_dict(ck['state_dict']);model.eval()
    corpus=a.corpus.read_text(encoding='utf-8');facts={}
    training_prompts=set()
    for line in corpus.splitlines():
        prompt,answer=line.split('>',1); training_prompts.add(prompt+'>')
        if prompt.startswith('Capital of ') and prompt.endswith('? '): facts[prompt[len('Capital of '):-2]]=answer
    assert len(facts)==197
    cases=[(t.format(n),n,v) for t in TEMPLATES for n,v in facts.items()];assert all(p not in training_prompts for p,_,_ in cases)
    checks=[cases[i][0] for i in [0,45,99,196,197,245,393,394,500,590]]
    assert cached_generate(model,checks,96)==generate_batch(model,checks,96)
    rows=[];start=time.perf_counter()
    for i in range(0,len(cases),32):
        batch=cases[i:i+32];outs=cached_generate(model,[p for p,_,_ in batch],768)
        rows.extend(dict(prompt=p,country=n,expected=v,output=o,**score(v,o)) for (p,n,v),o in zip(batch,outs))
    keys=['exact','capital','calling_code','zones','offsets','zone_offset_pairs','valid_format']
    def summarize(rs): return dict(total=len(rs),**{k:sum(r[k] for r in rs) for k in keys})
    result=dict(checkpoint_sha256=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),corpus_sha256=hashlib.sha256(a.corpus.read_bytes()).hexdigest(),templates=TEMPLATES,torch=torch.__version__,threads=a.threads,evaluation_seconds=time.perf_counter()-start,summary=summarize(rows),per_template={t:summarize(rows[i*197:(i+1)*197]) for i,t in enumerate(TEMPLATES)})
    a.output.mkdir(parents=True,exist_ok=True)
    with (a.output/'predictions.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    result['predictions_sha256']=hashlib.sha256((a.output/'predictions.csv').read_bytes()).hexdigest();(a.output/'summary.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
