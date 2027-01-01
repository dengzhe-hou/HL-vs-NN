import torch
from torch import nn
from collections import Counter

class Encoder(nn.Module):
    def __init__(self,n,k):
        super().__init__()
        self.embed=nn.Embedding(n,128,padding_idx=0)
        self.pos=nn.Parameter(torch.randn(1,128,128)*.02)
        self.encoder=nn.TransformerEncoder(nn.TransformerEncoderLayer(128,4,512,batch_first=True,norm_first=True,activation="gelu"),6,nn.LayerNorm(128),enable_nested_tensor=False)
        self.head=nn.Linear(128,k)
    def forward(self,x):
        mask=x.eq(0)
        h=self.encoder(self.embed(x)+self.pos,src_key_padding_mask=mask)
        return self.head(h.masked_fill(mask.unsqueeze(-1),0).sum(1)/(~mask).sum(1,keepdim=True))

class Classifier:
    def features(self,X):
        if not hasattr(self,'vocab'):
            count=Counter(w for t in X for w in t.lower().split())
            self.vocab={w:i+2 for i,(w,_) in enumerate(count.most_common(50000))}
        tokens=[]
        for t in X:
            ids=[self.vocab.get(w,1) for w in t.lower().split()[:128]] or [1]
            tokens.append(ids+[0]*(128-len(ids)))
        return torch.tensor(tokens,device=self.device)
    def build(self,k):
        return Encoder(len(self.vocab)+2,k)

    def fit(self,X_train,y_train,seed):
        torch.manual_seed(seed)
        self.device='cuda' if torch.cuda.is_available() else 'cpu'
        x=self.features(X_train)
        y=torch.as_tensor(y_train,device=self.device).long()
        self.model=self.build(int(y.max())+1).to(self.device)
        opt=torch.optim.AdamW(self.model.parameters(),lr=0.00025,weight_decay=0.001)
        schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,10)
        for epoch in range(10):
            for idx in torch.randperm(len(y),device=self.device).split(128):
                opt.zero_grad()
                loss=nn.functional.cross_entropy(self.model(x[idx]),y[idx])
                loss.backward()
                opt.step()
            schedule.step()
            print(epoch,float(loss.detach()),flush=True)
        self.model.eval()

    @torch.no_grad()
    def predict(self,X):
        return torch.cat([self.model(self.features(X[i:i+128])).argmax(1) for i in range(0,len(X),128)]).cpu().numpy()
