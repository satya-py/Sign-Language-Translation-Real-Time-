"""Train on the independent 20-phrase export. Use --wait for parallel crop generation."""
import json
from collections import Counter
from pathlib import Path
import sys
import time
import numpy as np
import torch
from torch.nn import functional as F
from svr.phrase_pilot import train, envelope

ROOT=Path('recordings/a0_phrases20')
OUT=Path('checkpoints/phrases20')
CACHE=Path('tmp/crops20')


def read():
    rows=[]
    for i,n in enumerate([8,4,3],1):
        folder=ROOT/f'session_{i:02d}'
        batch=[json.loads(x) for x in (folder/'manifest.jsonl').read_text().splitlines()]
        counts=Counter(r['prompt'] or 'REST' for r in batch)
        if i==1:
            labels=sorted(set(counts)-{'REST'})+['REST']
        assert len(labels)==21 and counts==Counter({k:n for k in labels})
        for r in batch:
            assert r['session']==folder.name and not r['warnings']
            x,t,v=[np.load(folder/r[f]) for f in ['emg','emg_ts','video_ts']]
            if (x.shape!=(len(t),1) or len(t)<500 or len(v)!=r['n_frames'] or len(v)<15
                or not all(np.all(np.diff(s)>0) for s in (t,v)) or x.std()<.1
                or ((x<=2)|(x>=1021)).mean()>.01 or max(abs(t[0]-v[0]),abs(t[-1]-v[-1]))>.25):
                raise ValueError(r['id'])
            rows.append((r,envelope(x),labels.index(r['prompt'] or 'REST'),i))
    assert len({r[0]['id'] for r in rows})==315
    return rows,labels


@torch.inference_mode()
def visual(rows):
    from lipread.model import cpu_tick_reader
    import lipread
    reader=cpu_tick_reader()
    features=[]
    for j,(r,*_) in enumerate(rows):
        feat=OUT/(r['id']+'.npy')
        if feat.exists():
            features.append(torch.from_numpy(np.load(feat)))
            continue
        path=CACHE/(r['id']+'_640x480.npy')
        if '--wait' in sys.argv:
            for _ in range(240):
                if path.exists():break
                time.sleep(.5)
            a=np.load(path)
        else:
            from lipread.adapt import crops
            a=crops(r,str(Path(lipread.LIPFLOW_MODELS)/'face_landmarker.task'),(640,480),str(ROOT),str(CACHE))
        if a.any((1,2)).mean()<.9:
            raise ValueError('Mouth tracking '+r['id'])
        h,_=reader.model.encoder(reader.to_tensor(a)[None],None)
        features.append(F.adaptive_avg_pool1d(h.transpose(1,2),4).flatten())
        np.save(feat,features[-1].numpy())
        if j%30==0: print(j,r['id'])
    return torch.stack(features)


if __name__=='__main__':
    torch.set_num_threads(3)
    d,labels=read()
    print('validated',len(d))
    OUT.mkdir(parents=True,exist_ok=True)
    v=visual(d).clone()
    torch.save(v,OUT/'features.pt')
    train(torch.stack([a[1] for a in d]),v,torch.tensor([a[2] for a in d]),
          torch.tensor([a[3] for a in d]),OUT,labels)
