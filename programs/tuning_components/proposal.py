import itertools,json,random,sys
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
