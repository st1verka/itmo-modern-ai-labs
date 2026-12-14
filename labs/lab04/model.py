import torch
from torch import nn
V = 11706
N = 64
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
