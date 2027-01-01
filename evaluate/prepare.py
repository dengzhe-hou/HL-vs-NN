import gzip,csv,json,sys,tarfile,wave,io
from pathlib import Path
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold,train_test_split
# Run from the package root after evaluate/download.sh. Writes the arrays used by run_program.py under data/.
D=Path("data")
cfg=json.loads(Path("evaluate/config.json").read_text())
def grouped(ids,y,group,k):
    a,b=next(StratifiedGroupKFold(k,shuffle=True,random_state=0).split(ids,y[ids],group[ids]))
    return ids[a],ids[b]
def speech(path):
    with tarfile.open(path,'r|gz') as t:
        lists={}
        for m in t:
            name=m.name.removeprefix('./')
            if name in ('testing_list.txt','validation_list.txt','LICENSE','README.md'):
                raw=t.extractfile(m).read()
                (D/name).write_bytes(raw)
                if name.endswith('txt'): lists[name]=set(raw.decode().splitlines())
    test,valid=lists['testing_list.txt'],lists['validation_list.txt']
    assert len(test)==11005 and len(valid)==9981 and not valid & test
    names=[]
    x=np.lib.format.open_memmap(D/'speech.npy','w+',np.int16,(94824,16000))
    with tarfile.open(path,'r|gz') as t:
        for m in t:
            n=m.name.removeprefix('./')
            if n in test or not n.endswith('.wav') or n.startswith('_'): continue
            with wave.open(io.BytesIO(t.extractfile(m).read())) as w:
                assert (w.getframerate(),w.getsampwidth(),w.getnchannels())==(16000,2,1)
                row=np.frombuffer(w.readframes(w.getnframes()),'<i2')
                x[len(names),:len(row)]=row
                names.append(n)
    x.flush()
    assert len(names)==94824 and valid.issubset(names)
    (D/'speech_names.json').write_text(json.dumps(names))
    labels,y=np.unique([n.split('/')[0] for n in names],return_inverse=True)
    (D/'labels.json').write_text(json.dumps(labels.tolist()))
    def speaker(n):return n.split('/')[-1].split('_nohash_')[0]
    g=np.array(list(map(speaker,names)))
    v=np.array([n in valid for n in names])
    assert not set(g[~v])&set(g[v]) and not set(g)&set(map(speaker,test))
    return x,y,np.where(~v)[0],*grouped(np.where(v)[0],y,g,2)
for domain,c in cfg.items():
    if len(sys.argv)>1 and domain not in sys.argv[1:]: continue
    path=D/c['file']
    if domain=='tabular':
        with gzip.open(path) as f:
            a=np.loadtxt(f,delimiter=',',max_rows=c['fit']+c['valid'],dtype=np.int32)
        x=a[:,:-1].astype('f'); y=a[:,-1]-1
        fit=np.arange(c['fit'])
        feedback,select=train_test_split(np.arange(len(fit),len(y)),test_size=.5,stratify=y[len(fit):],random_state=0)
    elif domain=='text':
        with path.open() as f: rows=list(csv.reader(f))
        assert len(rows)==120000
        x=np.array([r[1]+' '+r[2] for r in rows],object)
        y=np.array([int(r[0])-1 for r in rows])
        g=np.array([' '.join(s.lower().split()) for s in x],object)
        fit,v=grouped(np.arange(len(x)),y,g,5)
        feedback,select=grouped(v,y,g,2)
    else: x,y,fit,feedback,select=speech(path)
    if domain!='speech': np.save(D/(domain+'.npy'),x)
    np.save(D/(domain+'_y.npy'),y)
    parts=dict(fit=fit,feedback=feedback,select=select)
    assert np.array_equal(np.sort(np.concatenate(list(parts.values()))),np.arange(len(y)))
    assert all(len(set(y[i]))==c['classes'] for i in parts.values())
    assert json.loads((D/'splits'/(domain+'.json')).read_text())=={k:i.tolist() for k,i in parts.items()}, 'split differs from the published one'
    # Group by cheap signal summary, then compare actual samples, without retaining byte copies.
    seen={}; duplicates=conflicts=cross=0
    for k,ids in parts.items():
        for i in ids:
            key=g[i] if domain=='text' else tuple(x[i]) if domain=='tabular' else int(np.abs(x[i].astype('i')).sum())
            pool=seen.setdefault(key,[])
            for j,p in pool:
                if domain=='text' or np.array_equal(x[i],x[j]):
                    duplicates+=1; conflicts+=int(y[i]!=y[j]);cross+=int(k!=p)
                    break
            else: pool.append((i,k))
    result=dict(counts={k:len(i) for k,i in parts.items()},duplicate_rows=duplicates,conflicting=conflicts,across=cross)
    print(domain,result,flush=True)
    (D/(domain+'_audit.json')).write_text(json.dumps(result))
