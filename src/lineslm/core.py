import torch as T
class LM(T.nn.Module):
    def __init__(self, d=96, h=4, n=2, c=800, f=2):
        super().__init__()
        self.token, self.pos, self.norm = T.nn.Embedding.from_pretrained(T.randn(256,d)*.1, freeze=False), T.nn.Embedding.from_pretrained(T.randn(c,d)*.1, freeze=False), T.nn.LayerNorm(d)
        self.blocks = T.nn.ModuleList(T.nn.ModuleList((T.nn.LayerNorm(d), T.nn.MultiheadAttention(d,h,batch_first=True), T.nn.Sequential(T.nn.LayerNorm(d),T.nn.Linear(d,f*d),T.nn.GELU(),T.nn.Linear(f*d,d)))) for _ in range(n))
    def forward(self, ids):
        x = self.token(ids) + self.pos(T.arange(ids.size(1)))
        for norm, attn, ff in self.blocks:
            z = norm(x)
            x = x + attn(z,z,z,attn_mask=T.ones(z.size(1),z.size(1),dtype=T.bool).triu(1),need_weights=False)[0]
            x = x + ff(x)
        return self.norm(x) @ self.token.weight.T
    def fit(self, records, steps=400, batch=8, lr=.003, separator=None):
        data, opt = sorted((T.tensor(list(r.encode())) for r in records), key=len), T.optim.AdamW(self.parameters(),lr=lr)
        for _ in range(steps):
            x = T.nn.utils.rnn.pad_sequence(data[(i:=int(T.randint((len(data)+batch-1)//batch,())))*batch:(i+1)*batch],batch_first=True)
            opt.zero_grad()
            T.nn.functional.cross_entropy(self(x[:,:-1]).transpose(1,2),x[:,1:] if separator is None else x[:,1:].masked_fill((x[:,:-1]==separator).cumsum(1)==0,0),ignore_index=0).backward()
            opt.step()
    @T.no_grad()
    def generate(self, prompt, steps=64):
        ids = list(prompt.encode())
        for _ in range(steps): ids.append(int(self(T.tensor([ids[-self.pos.num_embeddings:]]))[0,-1].argmax()))
        return bytes(ids[len(prompt.encode()):]).decode(errors='replace').split('\n')[0]
