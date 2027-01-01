import torch
from torch import nn

class Classifier:
    def features(self,X):
        return (torch.as_tensor(X,device=self.device)-self.mean)/self.std
    def build(self,k):
        return nn.Sequential(nn.Linear(54,128),nn.ReLU(),nn.Linear(128,64),nn.ReLU(),nn.Linear(64,k))

    def fit(self,X_train,y_train,seed):
        torch.manual_seed(seed)
        self.device='cuda' if torch.cuda.is_available() else 'cpu'
        a=torch.as_tensor(X_train,device=self.device)
        self.mean=a.mean(0)
        self.std=a.std(0).clamp_min(1e-6)
        x=self.features(X_train)
        y=torch.as_tensor(y_train,device=self.device).long()
        self.model=self.build(int(y.max())+1).to(self.device)
        opt=torch.optim.AdamW(self.model.parameters(),lr=0.002,weight_decay=0.001)
        for epoch in range(40):
            for idx in torch.randperm(len(y),device=self.device).split(64):
                opt.zero_grad()
                loss=nn.functional.cross_entropy(self.model(x[idx]),y[idx])
                loss.backward()
                opt.step()
            print(epoch,float(loss.detach()),flush=True)
        self.model.eval()

    @torch.no_grad()
    def predict(self,X):
        return torch.cat([self.model(self.features(X[i:i+128])).argmax(1) for i in range(0,len(X),128)]).cpu().numpy()
