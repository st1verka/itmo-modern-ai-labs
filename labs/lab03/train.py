import time, math, json, psutil, torch
from torch import nn
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM
torch.set_num_threads(6)
torch.manual_seed(42)
tok=Tokenizer.from_file('hf/tokenizer.json')
s=open('input.txt',encoding='utf8').read()
ids=torch.tensor(tok.encode(s).ids)
v,x=ids.unique(sorted=True,return_inverse=True)
V=len(v)
N=64
def windows(i,n):
    return x[i:i+n*N+1].unfold(0,N+1,N)
train,val=windows(0,1024),windows(len(x)-8193,128)
print('Tiny Shakespeare | chars, tokens, vocabulary:',len(s),len(x),V)
print('train',train.shape,'validation',val.shape,'torch',torch.__version__)
class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.a=nn.MultiheadAttention(64,4,0.1,batch_first=True)
        self.l1,self.l2=nn.LayerNorm(64),nn.LayerNorm(64)
        self.ff=nn.Sequential(nn.Linear(64,256),nn.GELU(),nn.Linear(256,64),nn.Dropout(.1))
    def forward(self,h):
        z=self.l1(h)
        mask=torch.ones(z.size(1),z.size(1),dtype=torch.bool).triu(1)
        h=h+self.a(z,z,z,attn_mask=mask,need_weights=False)[0]
        return h+self.ff(self.l2(h))
class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb=nn.Embedding(V,64)
        nn.init.normal_(self.emb.weight,std=.02)
        self.pos=nn.Parameter(torch.randn(N,64)*.02)
        self.net=nn.Sequential(Block(),Block(),Block(),nn.LayerNorm(64),nn.Linear(64,V,bias=False))
        self.net[-1].weight=self.emb.weight
    def forward(self,t):
        return self.net(self.emb(t)+self.pos[:t.size(1)])
for name,lr in [('Scratch',.003),('Transfer',.0005)]:
    if name=='Scratch':
        model=Decoder()
        predict=model
    else:
        model=AutoModelForCausalLM.from_pretrained('hf')
        w=model.transformer.wte.weight.detach()[v].clone()
        model.transformer.wte=nn.Embedding.from_pretrained(w,freeze=False)
        model.lm_head=nn.Linear(64,V,bias=False)
        model.lm_head.weight=model.transformer.wte.weight
        model.config.vocab_size=V
        predict=lambda t:model(t,use_cache=False).logits
    opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=.01)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,6,eta_min=lr*.1)
    def loss(b):
        return nn.functional.cross_entropy(predict(b[:,:-1]).flatten(0,1),b[:,1:].reshape(-1))
    @torch.no_grad()
    def evaluate():
        model.eval()
        return sum(loss(b).item() for b in val.split(8))/16
    @torch.no_grad()
    def sample(mode):
        g=torch.Generator().manual_seed(123)
        t=torch.searchsorted(v,torch.tensor(tok.encode('ROMEO:').ids)).tolist()
        out=[]
        for _ in range(64):
            z=predict(torch.tensor([t[-N:]]))[0,-1]/.85
            a,j=z.sort(descending=True)
            if mode=='top-k': a[30:]=-torch.inf
            if mode=='top-p':
                p=a.softmax(0)
                a[p.cumsum(0)-p>=.9]=-torch.inf
            i=int(j[0] if mode=='greedy' else j[torch.multinomial(a.softmax(0),1,generator=g)])
            out.append(i)
            t.append(i)
        return [tok.decode(v[out].tolist())]+[round(len(set(zip(*[out[k:] for k in range(n)])))/(65-n),3) for n in (1,2)]
    d=dict(params=sum(p.numel() for p in model.parameters()),initial=evaluate(),history=[],samples={},final={})
    print(name,d['params'],'initial CE',d['initial'])
    print('epoch  train CE  valid CE   valid PPL   train seconds')
    for ep in range(1,7):
        model.train()
        start=time.perf_counter()
        total=0
        for b in train[torch.randperm(len(train))].split(8):
            opt.zero_grad()
            l=loss(b)
            l.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
            total+=l.item()
        elapsed=time.perf_counter()-start
        sched.step()
        ce=evaluate()
        row=[total/128,ce,math.exp(ce),elapsed]
        print(ep,*['%10.4f'%u for u in row])
        d['history'].append(row)
        if ep in (1,3,6):
            d['samples'][ep]=sample('top-k')[0]
            print('ROMEO:',repr(d['samples'][ep]))
        if ep==6:
            for mode in ['greedy','temperature','top-k','top-p']:
                d['final'][mode]=sample(mode)
                print(mode,repr(d['final'][mode]))
        d['peak_MB']=psutil.Process().memory_info().peak_wset/1e6
        json.dump(d,open(name+'.json','w'),indent=2)
    torch.save(dict(weights=model.state_dict(),vocab=v),name+'.pt')
