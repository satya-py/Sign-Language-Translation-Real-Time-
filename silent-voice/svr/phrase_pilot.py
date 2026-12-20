"""Train the five-phrase + rest pilot on a completed A0 pilot export."""
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from rig.filters import EmgFilter

ROOT = Path('recordings/a0_pilot')
LABELS = ['Hello','Good morning','I need water','Please call my mother','Thank you','REST']


def envelope(x):
    filtered = EmgFilter()(x.astype(float))[:,0]
    # Compress the rectified A0 signal over 25 ms windows, keep timing and amplitude.
    a = torch.from_numpy(filtered.copy()).float()[None,None]
    energy = F.avg_pool1d(a.square(),25,10).sqrt().log1p()
    return F.interpolate(energy,128,mode='linear',align_corners=False)[0]


def read():
    data = []
    for i,n in enumerate((6,2,2),1):
        session = f'session_{i:02d}'
        folder = ROOT/session
        rows = [json.loads(s) for s in (folder/'manifest.jsonl').read_text().splitlines() if s.strip()]
        if len({r['id'] for r in rows}) != n*6 or Counter(r['prompt'] or 'REST' for r in rows) != Counter({k:n for k in LABELS}):
            raise ValueError(f'{session}: expected {n} of each phrase and rest')
        for r in rows:
            k = r['id']
            if not k.startswith(f'p{i}_') or r['session'] != session:
                raise ValueError(k)
            x,t,v = [np.load(folder/r[f]) for f in ('emg','emg_ts','video_ts')]
            if (x.shape != (len(t),1) or len(t)<500 or len(v)<10 or r['warnings']
                or not all(np.all(np.diff(s)>0) for s in (v,t))
                or ((x<=2)|(x>=1021)).mean()>.01 or x.std()<.1
                or max(abs(t[0]-v[0]),abs(t[-1]-v[-1]))>.25):
                raise ValueError(f'Check recording {k}: {r["warnings"]}')
            data.append((r, envelope(x), LABELS.index(r['prompt'] or 'REST'), i))
    return data


def visual(data):
    import lipread
    from lipread.adapt import crops
    from lipread.model import cpu_tick_reader
    import tempfile
    face = str(Path(lipread.LIPFLOW_MODELS)/'face_landmarker.task')
    feats = []
    with tempfile.TemporaryDirectory() as cache, torch.no_grad():
        for row,*_ in data:
            a = crops(row, face, (640,480), str(ROOT), cache)
            if a.any((1,2)).mean()<.9:
                raise ValueError('Mouth tracking failed '+row['id'])
        reader = cpu_tick_reader()
        device = 'cpu'
        reader.model.encoder.to(device)
        for row,*_ in data:
            a = crops(row, face, (640,480), str(ROOT), cache)
            h,_ = reader.model.encoder(reader.to_tensor(a)[None].to(device), None)
            feats.append(F.adaptive_avg_pool1d(h.transpose(1,2),4).flatten().cpu())
    return torch.stack(feats)


def classifier(kind,d,classes=6):
    if kind=='video':
        return nn.Linear(d,classes)
    return nn.Sequential(nn.Conv1d(1,16,7,padding=3),nn.ReLU(),nn.MaxPool1d(2),
                         nn.Conv1d(16,32,5,padding=2),nn.ReLU(),nn.AdaptiveAvgPool1d(8),
                         nn.Flatten(),nn.Dropout(.2),nn.Linear(256,classes))


def train(x,v,y,s,out,labels=LABELS):
    count = len(labels)
    rest = labels.index("REST")
    torch.manual_seed(41)
    tr,dev,test = (s==i for i in (1,2,3))
    out.mkdir(parents=True,exist_ok=True)
    scores = {}
    for name,z in [('emg',x),('video',v)]:
        dims = (0,2) if name=='emg' else (0,)
        mu = z[tr].mean(dims,keepdim=True)
        std = z[tr].std(dims,keepdim=True).clamp_min(.001)
        z = (z-mu)/std
        model = classifier(name,z.shape[1],count)
        opt = torch.optim.AdamW(model.parameters(),lr=.003 if name=='emg' else .0003)
        best = float('inf')
        for epoch in range(120):
            model.train()
            opt.zero_grad()
            loss = F.cross_entropy(model(z[tr]),y[tr])
            loss.backward()
            opt.step()
            model.eval()
            with torch.no_grad():
                val = F.cross_entropy(model(z[dev]),y[dev]).item()
            if val<best:
                best,last = val,epoch
                torch.save(dict(weights=model.state_dict(),mu=mu,std=std,labels=labels,epoch=epoch+1),out/(name+'.pt'))
            if epoch-last>=15:
                break
        model.load_state_dict(torch.load(out/(name+'.pt'),weights_only=True)['weights'])
        scores[name]=model(z).detach().softmax(1)
    def mix(w):
        return w*scores['emg']+(1-w)*scores['video']
    w = min([0,.25,.5,.75,1],key=lambda a:F.nll_loss(mix(a)[dev].clamp_min(1e-9).log(),y[dev]).item())
    scores['fusion']=mix(w)
    report = {'labels':labels,'emg_weight':w}
    for name,p in scores.items():
        pred = p[test].argmax(1)
        truth = y[test]
        matrix = torch.bincount(truth*count+pred,minlength=count**2).view(count,count)
        report[name] = dict(correct=int((pred==truth).sum()),total=len(pred),
                            phrase_correct=int(((pred==truth)&(truth!=rest)).sum()),
                            false_rest_activations=int(((truth==rest)&(pred!=rest)).sum()),matrix=matrix.tolist())
        print(name, report[name]['correct'],'/',len(pred))
    (out/'results.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':
    torch.set_num_threads(3)
    if '--smoke' in sys.argv:
        torch.manual_seed(1)
        print('Synthetic pipeline test only')
        x = torch.stack([envelope(np.random.default_rng(i).normal(size=(2000,1))) for i in range(60)])
        train(x,torch.randn(60,128),torch.arange(60)%6,torch.tensor([1]*36+[2]*12+[3]*12),Path('tmp/pilot_test_models'))
    else:
        data = read()
        train(torch.stack([d[1] for d in data]),visual(data),torch.tensor([d[2] for d in data]),
              torch.tensor([d[3] for d in data]),Path('checkpoints/phrase_pilot'))
