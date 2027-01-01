import torch
import numpy as np
import math

class MFCC:
    def setup(self):
        self.device='cuda' if torch.cuda.is_available() else 'cpu'
        d=self.device
        self.win=torch.hann_window(400,device=d)
        edges=700*(torch.linspace(0,math.log1p(8000/700),66,device=d).exp()-1)
        hz=torch.arange(257,device=d)*31.25
        slopes=(hz[None]-edges[:-1,None])/edges.diff()[:,None]
        self.filters=torch.minimum(slopes[:-1],1-slopes[1:]).clamp_min(0)
        i=torch.arange(64,device=d)
        self.dct=torch.cos(math.pi/64*i[:,None]*(i[None]+.5))*math.sqrt(2/64)
        self.dct[0]/=math.sqrt(2)
    def mfcc(self,x):
        x=torch.cat([x[:,:1],x[:,1:]-.97*x[:,:-1]],1)
        power=torch.stft(x,512,160,400,self.win,return_complex=True).abs().square()
        return self.dct@torch.log(self.filters@power+1e-7)

from torch import nn
from torch.nn import functional as F

def conv(a,b,k,dilation=1,stride=1):
    return nn.Sequential(nn.Conv1d(a,a,k,stride=stride,padding=dilation*(k//2),dilation=dilation,groups=a,bias=False),
                         nn.Conv1d(a,b,1,bias=False),nn.BatchNorm1d(b))

class Block(nn.Module):
    def __init__(self,a,k):
        super().__init__()
        self.body=nn.Sequential(conv(a,64,k),nn.ReLU(),nn.Dropout(.1),conv(64,64,k))
        self.skip=nn.Sequential(nn.Conv1d(a,64,1,bias=False),nn.BatchNorm1d(64))
        self.out=nn.Sequential(nn.ReLU(),nn.Dropout(.1))
    def forward(self,x):
        return self.out(self.body(x)+self.skip(x))

class Classifier(MFCC):
    def features(self,x,augment):
        n=len(x)
        d=self.device
        if augment:
            idx=torch.arange(16000,device=d)[None]+torch.randint(-80,81,(n,1),device=d)
            x=x.gather(1,idx.clamp(0,15999))*((idx>=0)&(idx<16000))
            x=x+torch.randn_like(x)*10**(torch.empty(n,1,device=d).uniform_(-90,-46)/20)
        z=self.mfcc(x)
        z=(z-z.mean(-1,keepdim=True))/z.std(-1,keepdim=True).clamp_min(1e-5)
        z=F.pad(z,(13,14))
        if augment:
            def masks(length,maxwidth):
                width=torch.randint(0,maxwidth+1,(n,7,1),device=d)
                offset=torch.floor(torch.rand(n,7,1,device=d)*(length-width+1))
                p=torch.arange(length,device=d)-offset
                return (p>=0)&(p<width)
            t=masks(128,25)
            f=masks(64,15)
            mask=t[:,:2].any(1)[:,None,:]|f[:,:2].any(1)[:,:,None]
            mask|=(f[:,2:,:,None]&t[:,2:,None,:]).any(1)
            z.masked_fill_(mask,0)
        return z

    def fit(self,X_train,y_train,seed):
        torch.manual_seed(seed)
        self.setup()
        x=torch.as_tensor(X_train,device=self.device).float()/32768
        y=torch.as_tensor(y_train,device=self.device).long()
        k=int(y.max()+1)
        self.model=nn.Sequential(conv(64,128,11,stride=2),nn.ReLU(),nn.Dropout(.1),
            Block(128,13),Block(64,15),Block(64,17),conv(64,128,29,2),nn.ReLU(),nn.Dropout(.1),
            nn.Conv1d(128,128,1,bias=False),nn.BatchNorm1d(128),nn.ReLU(),nn.Dropout(.1),
            nn.AdaptiveAvgPool1d(1),nn.Conv1d(128,k,1),nn.Flatten()).to(self.device)
        weights=1/torch.bincount(y).float()
        params=list(self.model.parameters())
        velocity=[torch.zeros_like(p) for p in params]
        v=torch.zeros(len(params),device=self.device)
        for epoch in range(200):
            lr=.001+0.049*min((epoch+1)/10,1,((200-epoch)/100)**2)
            for j,idx in enumerate(torch.randperm(len(x),device=self.device).split(256)):
                self.model.zero_grad(set_to_none=True)
                a=self.features(x[idx],True)
                with torch.autocast(self.device,dtype=torch.bfloat16,enabled=self.device=='cuda'):
                    loss=F.cross_entropy(self.model(a),y[idx],weight=weights)
                loss.backward()
                with torch.no_grad():
                    gs=[p.grad for p in params]
                    norms=torch.stack(torch._foreach_norm(gs)).square()
                    v.lerp_(norms,1. if epoch==j==0 else .5)
                    torch._foreach_mul_(gs,list((v.sqrt()+1e-8).reciprocal().unbind()))
                    torch._foreach_add_(gs,params,alpha=0.0005)
                    torch._foreach_mul_(velocity,0.975)
                    torch._foreach_add_(velocity,gs)
                    torch._foreach_add_(params,velocity,alpha=-lr)
            print(epoch,float(loss.detach()),flush=True)
            if not torch.isfinite(loss):raise FloatingPointError('loss')
        self.model.eval()
    @torch.no_grad()
    def predict(self,X):
        return torch.cat([self.model(self.features(torch.as_tensor(X[i:i+256],device=self.device).float()/32768,False)).argmax(1) for i in range(0,len(X),256)]).cpu().numpy()
