import json,pickle
from pathlib import Path
import numpy as np
# Draws the 1% and 10% subsets. The published copies are in data/splits.
out=Path('data/subsets_redrawn')
out.mkdir(exist_ok=True)
for name in ('cifar10','cifar100','tabular','text','speech'):
    if name.startswith('cifar'):
        fit=json.loads(Path(f'data/splits/{name}.json').read_text())['indices']['fit']
        files=[f'cifar-10-batches-py/data_batch_{i}' for i in range(1,6)] if name=='cifar10' else ['cifar-100-python/train']
        labels=[]
        for f in files:
            with open('data/raw/'+f,'rb') as fp:
                labels.extend(pickle.load(fp,encoding='latin1')['labels' if name=='cifar10' else 'fine_labels'])
        y=np.asarray(labels)
    else:
        base=Path('data')
        fit=json.loads((base/'splits'/(name+'.json')).read_text())['fit']
        y=np.load(base/(name+'_y.npy'))
    rng=np.random.default_rng(0)
    fit=np.asarray(fit)
    groups=[rng.permutation(fit[y[fit]==c]) for c in np.unique(y[fit])]
    sizes=np.array(list(map(len,groups)))
    prev=set()
    for pct in (1,10):
        k=(len(fit)*pct+50)//100
        counts=sizes*pct//100
        counts[np.argsort(-(sizes*pct%100),kind='stable')[:k-sum(counts)]]+=1
        chosen=np.concatenate([g[:n] for g,n in zip(groups,counts)])
        ids=fit[np.isin(fit,chosen)].tolist()
        assert min(counts)>0 and len(set(ids))==len(ids)==k and prev<=set(ids)
        prev=set(ids)
        print(name,pct,k,min(counts),max(counts))
        with (out/f'{name}_{pct}.json').open('x') as f:
            json.dump(dict(dataset=name,seed=0,pct=pct,counts=counts.tolist(),fit=ids),f)
