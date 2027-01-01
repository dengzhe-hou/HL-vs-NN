"""Tuning control: the search spaces, the proposal rule and the edits applied to the starting programs."""
import itertools
import random
from fractions import Fraction
from pathlib import Path
DATA=['cifar10','cifar100','tabular','text','speech']
SPACE={'nn':{'lr':[.05,.1,.2],'momentum':[.8,.9,.95],'weight_decay':[.0001,.0005,.001]},
       'non_nn':{'components':[8,16,32],'dims':[8,16,32],'ridge':[.1,1.,10.]}}
def propose(space,seed,feedback):
    options=list(itertools.product(*space.values()))
    rng=random.Random(seed)
    chosen=[]
    for n in range(len(feedback)+1):
        available=options
        if n>=4 and any(x is not None for x in feedback[:n]):
            ranked=sorted(range(n),key=lambda i:feedback[i] if feedback[i] is not None else -1,reverse=True)
            m=(n+3)//4
            def ratio(x):
                p=Fraction(1)
                for j,v in enumerate(x):
                    p*=Fraction(1+sum(chosen[i][j]==v for i in ranked[:m]),
                                1+sum(chosen[i][j]==v for i in ranked[m:]))
                return p
            weights=[ratio(x) for x in options]
            available=[x for x,w in zip(options,weights) if w==max(weights)]
        x=rng.choice(available)
        options.remove(x)
        chosen.append(x)
    return dict(zip(space,chosen[-1]))
def render(source,route,p):
    if route=='nn':
        edits={'float(os.getenv("HL_LR", "0.1"))':str(p['lr']),'momentum=0.9':f"momentum={p['momentum']}",'weight_decay=5e-4':f"weight_decay={p['weight_decay']}"}
    else:
        edits={'components=16, dims=16, ridge=1.0':"components={components}, dims={dims}, ridge={ridge}".format(**p)}
    for a,b in edits.items():
        assert source.count(a)==1
        source=source.replace(a,b)
    return source
spaces={'tabular':dict(nn=dict(lr=[.001,.002,.004],weight_decay=[.001,.01,.1],batch=[64,128,256]),
                      non_nn=dict(learning_rate=[.05,.1,.2],max_leaf_nodes=[15,31,63],min_samples_leaf=[10,20,40]))}
spaces['speech']=dict(nn=dict(peak=[.025,.05,.1],momentum=[.9,.95,.975],decay=[.0005,.001,.002]),
                      non_nn=dict(sample=[2048,4096,8192],steps=[12,25,50],floor=[.005,.01,.02]))
spaces['text']=dict(nn=dict(lr=[.00025,.0005,.001],weight_decay=[.001,.01,.1],batch=[64,128,256]),
                    non_nn=dict(C=[.1,1.,10.],grams=[3,5,7],limit=[250000,500000,1000000]))
def render_domain(name,route,p):
    src=Path(f'programs/{name}/pilot/P0/{route}/candidate.py').read_text()
    if name=='tabular':
        if route=='nn':
            edits={'lr=.002)':"lr={lr},weight_decay={weight_decay})".format(**p),'.split(128)':".split({batch})".format(**p)}
        else:
            edits={'max_iter=2000,':"learning_rate={learning_rate},max_leaf_nodes={max_leaf_nodes},min_samples_leaf={min_samples_leaf},max_iter=2000,".format(**p)}
    if name=='speech':
        if route=='nn':
            edits={'lr=.001+.049*':f"lr=.001+{p['peak']-.001}*",'_(velocity,.95)':f"_(velocity,{p['momentum']})",'params,alpha=.001':f"params,alpha={p['decay']}"}
        else:
            edits={'min(4096,len(train))':f"min({p['sample']},len(train))",'range(25)':f"range({p['steps']})",'.clamp_min(.01)':f".clamp_min({p['floor']})"}
    if name=='text':
        if route=='nn':
            edits={'lr=.0005)':"lr={lr},weight_decay={weight_decay})".format(**p),'.split(128)':".split({batch})".format(**p)}
        else:
            edits={'dual=True,':"C={C},dual=True,".format(**p),'ngram_range=(1,5),max_features=500000':"ngram_range=(1,{grams}),max_features={limit}".format(**p)}
    for a,b in edits.items():
        assert src.count(a)==1
        src=src.replace(a,b)
    return src
