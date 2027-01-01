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

from sklearn.model_selection import train_test_split

def delta(x):
    z=torch.cat([x[:,:,:1].expand(-1,-1,2),x,x[:,:,-1:].expand(-1,-1,2)],2)
    return (2*(z[:,:,4:]-z[:,:,:-4])+z[:,:,3:-1]-z[:,:,1:-3])/10

def unit(x):
    return x/x.norm(dim=-1,keepdim=True).clamp_min(1e-12)

class Classifier(MFCC):
    def frames(self,X):
        a=torch.as_tensor(X,device=self.device).float()/32768
        x=self.mfcc(a)[:,:32,:100]
        x=x-x.mean(2,keepdim=True)
        dx=delta(x)
        return torch.cat([x,dx,delta(dx)],1).transpose(1,2).contiguous()

    def posterior(self,z):
        prec=self.var.reciprocal()
        score=z@(self.mu*prec).T-.5*z.square()@prec.T
        offset=self.pi.log()-.5*(self.mu.square()*prec+self.var.log()).sum(1)
        return (score+offset).softmax(-1)

    def learn(self,X,rng):
        x=torch.cat([self.frames(X[i:i+128]) for i in range(0,len(X),128)]).reshape(-1,96)
        self.mean=x.mean(0)
        self.std=x.std(0).clamp_min(1e-4)
        x=(x-self.mean)/self.std
        v,u=torch.linalg.eigh(x.T@x/(len(x)-1))
        self.proj=u[:,-32:]/v[-32:].clamp_min(1e-4).sqrt()
        z=x@self.proj
        self.mu=z[rng.choice(len(z),32,replace=False)]
        self.var=torch.ones_like(self.mu)
        self.pi=z.new_full((32,),1/32)
        for _ in range(12):
            p=self.posterior(z)
            n=p.sum(0).clamp_min(.001)
            self.pi=n/n.sum()
            self.mu=(p.T@z)/n[:,None]
            self.var=((p.T@z.square())/n[:,None]-self.mu.square()).clamp_min(0.005)

    def encode(self,X):
        z=((self.frames(X)-self.mean)/self.std)@self.proj
        p=self.posterior(z)
        outputs=[]
        for count in (1,2,4):
            a=z.reshape(-1,100//count,32)
            b=p.reshape_as(a)
            n=b.sum(1)[:,:,None]
            s=b.transpose(1,2)@a
            t=b.transpose(1,2)@a.square()
            first=(s-n*self.mu)/(self.var*self.pi[:,None]).sqrt()
            second=((t-2*s*self.mu+n*self.mu.square())/self.var-n)/(2*self.pi[:,None]).sqrt()
            fv=torch.cat([first,second],2).flatten(1)/(100//count)
            outputs.append(unit(fv.sign()*fv.abs().sqrt()).reshape(len(X),-1))
        return unit(torch.cat(outputs,1))

    def fit(self,X_train,y_train,seed):
        self.setup()
        rng=np.random.default_rng(seed)
        train,valid=train_test_split(np.arange(len(y_train)),test_size=.1,random_state=seed,stratify=y_train)
        self.learn(X_train[rng.choice(train,min(8192,len(train)),replace=False)],rng)
        y=torch.eye(int(y_train.max()+1),device=self.device,dtype=torch.float64)[torch.as_tensor(y_train,device=self.device).long()]
        gram=torch.zeros((14336,14336),device=self.device,dtype=torch.float64)
        rhs=gram.new_zeros((14336,y.size(1)))
        def accumulate(indices):
            for i in range(0,len(indices),512):
                j=indices[i:i+512]
                x=self.encode(X_train[j]).double()
                gram.addmm_(x.T,x)
                rhs.addmm_(x.T,y[j])
        def solve(lam):
            a=gram.clone()
            a.diagonal().add_(lam)
            return torch.cholesky_solve(rhs,torch.linalg.cholesky(a))
        accumulate(train)
        val=torch.cat([self.encode(X_train[valid[i:i+512]]) for i in range(0,len(valid),512)]).double()
        self.inner={}
        for lam in (.01,.1,1.,10.):
            self.inner[lam]=int(((val@solve(lam)).argmax(1)==y[valid].argmax(1)).sum())
        self.lam=max(self.inner,key=self.inner.get)
        print('fit-only',self.inner,self.lam,flush=True)
        accumulate(valid)
        self.coef=solve(self.lam)
    def predict(self,X):
        return torch.cat([(self.encode(X[i:i+256]).double()@self.coef).argmax(1) for i in range(0,len(X),256)]).cpu().numpy()
