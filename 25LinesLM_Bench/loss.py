"""Teacher-forced answer-byte loss for trained and random-initialized Geo models."""
import argparse
import json
import math
from pathlib import Path
import torch
from benchmark import LM, SEEN, HELD

@torch.inference_mode()
def evaluate(model, records, batch=16):
    nll, count = 0.0, 0
    for start in range(0, len(records), batch):
        rows = records[start:start+batch]
        encoded = [list((p+a+'\n').encode()) for p,a in rows]
        size = max(map(len, encoded))
        x = torch.tensor([r + [0]*(size-len(r)) for r in encoded])
        targets = x[:,1:].clone()
        for i,(p,a) in enumerate(rows):
            targets[i,:len(p.encode())-1] = -100
            targets[i,len(encoded[i])-1:] = -100
        loss = torch.nn.functional.cross_entropy(model(x[:,:-1]).transpose(1,2),targets,ignore_index=-100,reduction='sum')
        nll += loss.item()
        count += int((targets != -100).sum())
    mean = nll/count
    return {'answer_bytes':count,'nll_nats_per_byte':mean,'bits_per_byte':mean/math.log(2),'byte_perplexity':math.exp(mean)}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,default=Path('runs/geo/geo.pt'))
    p.add_argument('--corpus',type=Path,default=Path('runs/geo/corpus.txt'))
    p.add_argument('--output',type=Path,default=Path('25LinesLM_Bench/results/loss.json'))
    p.add_argument('--threads',type=int,default=1)
    a=p.parse_args(); torch.set_num_threads(a.threads)
    ck=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    facts={}; train=[]
    for line in a.corpus.read_text(encoding='utf-8').splitlines():
        prompt,answer=line.split('>',1); prompt+='>'; train.append((prompt,answer))
        if prompt.startswith('Capital of ') and prompt.endswith('? >'):
            facts[prompt[len('Capital of '):-len('? >')]]=answer
    held=[(t.format(n),v) for t in HELD for n,v in facts.items()]
    splits={'train':sorted(train,key=lambda r:len((''.join(r)).encode())), 'held_out':sorted(held,key=lambda r:len((''.join(r)).encode()))}
    torch.manual_seed(42); random_model=LM(**ck['config']).eval()
    model=LM(**ck['config']);model.load_state_dict(ck['state_dict']);model.eval()
    result={'torch':torch.__version__,'random_seed':42,'threads':a.threads,'metrics':{name:{split:evaluate(m,rows) for split,rows in splits.items()} for name,m in [('random',random_model),('trained',model)]}}
    a.output.parent.mkdir(parents=True,exist_ok=True); a.output.write_text(json.dumps(result,indent=2)+'\n'); print(json.dumps(result,indent=2))
if __name__=='__main__':main()
