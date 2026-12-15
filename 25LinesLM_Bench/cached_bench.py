"""Evaluation-only KV cache; equivalent greedy inference, not part of the core."""
import torch as T
import torch.nn.functional as F

@T.inference_mode()
def cached_generate(model, prompts, max_bytes):
    B=len(prompts); c=model.pos.num_embeddings; D=model.token.embedding_dim
    seq=[list(p.encode()) for p in prompts]; out=[bytearray() for _ in seq]
    lengths=T.tensor([len(s) for s in seq]); L=int(lengths.max()); ar=T.arange(B)
    xids=T.tensor([s+[0]*(L-len(s)) for s in seq]); x=model.token(xids)+model.pos(T.arange(L))
    caches=[]
    for norm,attn,ff in model.blocks:
        h=attn.num_heads; dh=D//h; z=norm(x)
        q,k,v=F.linear(z,attn.in_proj_weight,attn.in_proj_bias).chunk(3,-1)
        q,k,v=[a.reshape(B,L,h,dh).transpose(1,2) for a in (q,k,v)]
        a=F.scaled_dot_product_attention(q,k,v,is_causal=True).transpose(1,2).reshape(B,L,D)
        x=x+attn.out_proj(a); x=x+ff(x)
        K=T.zeros(B,h,c,dh); V=T.zeros_like(K); K[:,:,:L]=k; V[:,:,:L]=v; caches.append((K,V))
    nxt=(model.norm(x[ar,lengths-1])@model.token.weight.T).argmax(-1)
    active=T.ones(B,dtype=T.bool)
    for step in range(max_bytes):
        for i in active.nonzero().flatten().tolist():
            b=int(nxt[i])
            if b==10: active[i]=False
            else: out[i].append(b); seq[i].append(b)
        if not active.any() or step==max_bytes-1: break
        # Absolute position embeddings shift when the sliding window overflows.
        for i in (active & (lengths>=c)).nonzero().flatten().tolist():
            ids=seq[i]
            for _ in range(max_bytes-step-1):
                b=int(model(T.tensor([ids[-c:]]))[0,-1].argmax())
                if b==10: break
                ids.append(b); out[i].append(b)
            active[i]=False
        if not active.any(): break
        pos=lengths.clamp(max=c-1); x=model.token(nxt)[:,None,:]+model.pos(pos)[:,None,:]
        M=int(pos.max())+1; mask=T.arange(M)[None,None,None,:]<=pos[:,None,None,None]
        for (norm,attn,ff),(K,V) in zip(model.blocks,caches):
            h=attn.num_heads;dh=D//h; z=norm(x)
            q,k,v=F.linear(z,attn.in_proj_weight,attn.in_proj_bias).chunk(3,-1)
            q,k,v=[a.reshape(B,1,h,dh).transpose(1,2) for a in (q,k,v)]
            K[ar,:,pos,:]=k[:,:,0,:]; V[ar,:,pos,:]=v[:,:,0,:]
            a=F.scaled_dot_product_attention(q,K[:,:,:M,:],V[:,:,:M,:],attn_mask=mask).transpose(1,2).reshape(B,1,D)
            x=x+attn.out_proj(a);x=x+ff(x)
        nxt=(model.norm(x[:,0])@model.token.weight.T).argmax(-1)
        lengths=(lengths+active.long()).clamp(max=c)
    return [bytes(o).decode(errors='replace') for o in out]
