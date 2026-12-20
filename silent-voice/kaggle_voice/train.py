"""GPU experiments for Silent Voice. Run each stage in a fresh process."""
from pathlib import Path
import argparse, hashlib, json, random, re, shutil, zipfile, os
import numpy as np
import torch
import torch.nn.functional as F

BASE=Path(__file__).resolve().parent
WEIGHTS=BASE/'models'
INPUT=Path(os.environ.get('VOICE_INPUT','/kaggle/input'))
OUT=Path(os.environ.get('VOICE_OUT','/kaggle/working/voice-results'))
DEVICE='cuda' if torch.cuda.is_available() else 'cpu'


def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for data in iter(lambda:f.read(2**20),b''): h.update(data)
    return h.hexdigest()


def mounted(pattern):
    files=list(INPUT.rglob(pattern))
    if files:return files
    # Some notebook mounts retain the ZIP. Unpack only the expected data files.
    scratch=BASE/'mounted'
    for i,archive in enumerate(sorted(INPUT.rglob('SilentVoice-*.zip'))):
        prefix=scratch/str(i)
        with zipfile.ZipFile(archive) as z:
            if pattern=='voice_index.json' and 'voice_index.json' in z.namelist():
                for key in z.namelist():
                    if key=='voice_index.json' or re.fullmatch(r'clips/[A-Za-z0-9_-]+[.]npz',key):
                        if not (prefix/key).exists():z.extract(key,prefix)
                files.append(prefix/pattern)
            elif pattern.startswith('voice_weights/') and pattern in z.namelist():
                z.extract(pattern,prefix)
                files.append(prefix/pattern)
    return files


def fetch():
    import requests
    hosts={'vsr':'Amanvir/LRS3_V_WER19.1','lm':'Amanvir/lm_en_subword'}
    urls={f'{k}/model.{ext}':f'https://huggingface.co/{v}/resolve/main/model.{ext}' for k,v in hosts.items() for ext in ['json','pth']}
    urls.update({'lm/unigram5000.model':'https://raw.githubusercontent.com/mpc001/auto_avsr/main/spm/unigram/unigram5000.model',
                 'gaddy.pt':'https://zenodo.org/records/7183877/files/model.pt?download=1'})
    for name,expected in json.loads((BASE/'hashes.json').read_text()).items():
        dst=WEIGHTS/name
        dst.parent.mkdir(exist_ok=True,parents=True)
        if dst.exists() and digest(dst)==expected:continue
        tmp=dst.with_suffix('.part')
        local=next(iter(mounted('voice_weights/'+name)),None)
        if local:shutil.copyfile(local,tmp)
        else:
            try:
                with requests.get(urls[name],stream=True,timeout=(30,120)) as res:
                    res.raise_for_status()
                    with tmp.open('wb') as f:
                        for chunk in res.iter_content(2**20):f.write(chunk)
            except requests.RequestException as exc:
                raise RuntimeError(f'Cannot fetch {name}. Attach the extracted offline weights dataset and retry.') from exc
        if digest(tmp)!=expected: raise RuntimeError(f'File mismatch for {name}. Use the supplied fallback weights.')
        tmp.replace(dst)
        print('Verified',name,flush=True)


def dataset():
    rows=[]
    for mf in sorted(mounted('voice_index.json')):
        for row in json.loads(mf.read_text()):
            assert re.fullmatch('[a-zA-Z0-9_-]+',row['id'])
            path=mf.parent/'clips'/(row['id']+'.npz')
            if not path.is_file():raise FileNotFoundError(path)
            rows.append(dict(row,path=path))
    if not rows:raise RuntimeError('Attach the extracted private dataset containing voice_index.json and clips/')
    if len({r['id'] for r in rows})!=len(rows):raise ValueError('Duplicate clip IDs. Attach each dataset only once.')
    return rows


def norm(s):
    return ' '.join(re.sub("[^A-Z' ]",' ',s.upper()).split())


def sample(row,key):
    with np.load(row['path'],allow_pickle=False) as d:return d[key]


def prepare(kind):
    if kind=='lip':
        from lipflow.vsr import LipReader
        from lipflow.train_vsr import _targets,_augment,clip_loss
        reader=LipReader(device=DEVICE,beam_size=5,use_lm=True,personal=False)
        model=reader.model.eval().requires_grad_(False)
        for name,p in model.named_parameters():
            if name.startswith(('encoder.encoders.0.','encoder.embed.')):p.requires_grad_(True)
        def loss(r):
            return clip_loss(reader,_augment(sample(r,'mouth')),_targets(reader,r['text']))
        def predict(r,beam=False):
            h=reader.encode(sample(r,'mouth'))
            return reader.beam_search(h) if beam else reader.greedy(h)
        return model,loss,predict
    from svr.model import load_gaddy_checkpoint
    from svr.text import BLANK,ids_to_text,text_to_ids
    model=load_gaddy_checkpoint(WEIGHTS/'gaddy.pt',DEVICE).requires_grad_(False)
    for name,p in model.named_parameters():
        if name.startswith(('conv_blocks.0.','transformer.layers.5.','w_out.')):p.requires_grad_(True)
    def logits(r,augment=False):
        signal=torch.from_numpy(sample(r,'a0')).float().to(DEVICE)
        if augment:signal=signal*random.uniform(.8,1.2)
        x=signal.new_zeros(1,len(signal),8)
        x[0,:,2]=50*torch.tanh(signal*4/1000)
        return model(x)[0].log_softmax(-1)
    def loss(r):
        y=torch.tensor(text_to_ids(r['text']),dtype=torch.long)
        lp=logits(r,True).cpu()
        return F.ctc_loss(lp,y,torch.tensor(len(lp)),torch.tensor(len(y)),blank=BLANK)
    def predict(r,beam=False):
        ids=logits(r).argmax(-1).unique_consecutive().tolist()
        return ids_to_text([i for i in ids if i!=BLANK])
    return model,loss,predict


def run(kind,epochs,smoke):
    import jiwer
    random.seed(43)
    torch.manual_seed(43)
    torch.set_num_threads(2)
    allrows=dataset()
    train=[r for r in allrows if r['part']=='train']
    # Pick epochs only on diverse sentences. Report repeated phrases separately.
    dev=[r for r in allrows if r['part']=='dev' and r['group']=='one_channel']
    test=[r for r in allrows if r['part']=='test']
    assert train and dev and test
    if not smoke and DEVICE!='cuda':raise RuntimeError('Enable a GPU in Kaggle settings.')
    print(kind,DEVICE,len(train),len(dev),len(test),flush=True)
    model,loss,predict=prepare(kind)
    params={k:p for k,p in model.named_parameters() if p.requires_grad}
    opt=torch.optim.AdamW(params.values(),lr=2e-5 if kind=='lip' else 5e-5)
    OUT.mkdir(exist_ok=True,parents=True)
    path=OUT/(kind+'_candidate.pt')
    report={}
    @torch.no_grad()
    def evaluate(rows,tag,beam=False):
        pairs=[(r['id'],norm(r['text']),norm(predict(r,beam))) for r in rows]
        _,ref,hyp=zip(*pairs)
        stats=dict(wer=jiwer.wer(list(ref),list(hyp)),cer=jiwer.cer(list(ref),list(hyp)),exact=sum(a==b for a,b in zip(ref,hyp)),n=len(rows))
        print(tag,stats,flush=True)
        report[tag]=stats
        (OUT/(kind+'_'+tag+'.json')).write_text(json.dumps(pairs,indent=2))
        return stats['wer' if kind=='lip' else 'cer']
    if smoke:
        r=min(train,key=lambda r:len(sample(r,'mouth')))
        value=loss(r)
        value.backward()
        torch.nn.utils.clip_grad_norm_(list(params.values()),1.,error_if_nonfinite=True)
        opt.step()
        print('Training step OK',float(value.detach()),predict(r,kind=='lip'))
        return
    baseline=evaluate(dev,'original_dev')
    if kind=='lip':evaluate(dev,'original_beam_dev',True)
    original={k:p.detach().cpu().clone() for k,p in params.items()}
    best=float('inf')
    for epoch in range(1,epochs+1):
        random.shuffle(train)
        opt.zero_grad(set_to_none=True)
        # Eval mode keeps pretrained batch statistics fixed. Gradients remain enabled.
        for i,r in enumerate(train):
            value=loss(r)
            if not torch.isfinite(value):raise ValueError(r['id'])
            (value/min(4,len(train)-4*(i//4))).backward()
            if (i+1)%4==0 or i+1==len(train):
                torch.nn.utils.clip_grad_norm_(list(params.values()),1.,error_if_nonfinite=True)
                opt.step()
                opt.zero_grad(set_to_none=True)
        score=evaluate(dev,'dev_'+str(epoch))
        if score<best:
            best,last=score,epoch
            torch.save({k:p.detach().cpu() for k,p in params.items()},path)
        if epoch-last>=3:break
    report.update(best_epoch=last,better_than_base=best<baseline)
    candidate=torch.load(path,weights_only=True,map_location='cpu')
    for name,weights in [('original',original),('adapted',candidate)]:
        model.load_state_dict(weights,strict=False)
        if kind=='lip' and name=='adapted':evaluate(dev,'adapted_beam_dev',True)
        for group in sorted(set(r['group'] for r in test)):
            rows=[r for r in test if r['group']==group]
            evaluate(rows,name+'_'+group)
            if kind=='lip' and group not in ('a0_phrases20','a0_pilot'):evaluate(rows,name+'_beam_'+group,True)
    (OUT/(kind+'_summary.json')).write_text(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['fetch','lip','emg'])
    p.add_argument('--epochs',type=int,default=8)
    p.add_argument('--smoke',action='store_true')
    a=p.parse_args()
    if a.stage=='fetch':fetch()
    else:run(a.stage,a.epochs,a.smoke)
