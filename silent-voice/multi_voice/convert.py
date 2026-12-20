"""Convert an exported three-speaker backup on the main laptop. No network access."""
from pathlib import Path
import sys,zipfile,io,tempfile,json
from collections import Counter

PLAN=json.loads(Path(__file__).with_name('plan.json').read_text())

def partitions(full,hold):
    plan={}
    for key,items in PLAN.items():
        speaker,session=key.split('/')
        if not full and session!='session_01':continue
        for item in items:
            if item['role']=='rest': continue
            if speaker==hold:
                part='test'
                group='new_speaker_shared' if item['role']=='shared' else 'new_speaker_new_text'
            elif item['role']=='evaluation':
                part,group='test','known_speaker_new_text'
            elif item['role']=='unique' and session=='session_01':
                part,group='dev','one_channel'
            else:
                part,group='train','multispeaker'
            plan[item['id']]=dict(id=item['id'],speaker=speaker,group=group,part=part,text=item['prompt'])
    return plan

def check(z,full):
    rows={}
    for key,items in PLAN.items():
        if not full and not key.endswith('session_01'):continue
        folder='recordings/multispeaker/'+key+'/'
        if folder+'manifest.jsonl' not in z.namelist():raise ValueError('Missing '+key)
        data=list(map(json.loads,z.read(folder+'manifest.jsonl').splitlines()))
        indexed={r['id']:r for r in data}
        if len(indexed)!=len(items) or len(data)!=len(items):raise ValueError(f'{key}: {len(indexed)}/{len(items)}. Finish this session.')
        for item in items:
            k=item['id']
            r=indexed[k]
            if (r['speaker']+'/'+r['session']!=key or r['prompt']!=item['prompt'] or r['warnings']):
                raise ValueError('Check label or warning '+k)
            for field,ext in [('video','.mp4'),('emg','_emg.npy'),('video_ts','_video_ts.npy'),('emg_ts','_emg_ts.npy')]:
                if r[field]!=k+ext or not z.getinfo(folder+k+ext).file_size:raise ValueError(k)
            rows[k]=(folder,r)
    return rows

def main(path,full,hold):
    plan=partitions(full,hold)
    name='full' if full else 'pilot'
    out=path.parent/f'SilentVoice-{name}-hold-{hold}.zip'
    if out.exists():raise FileExistsError(f'Keep or rename the existing export first: {out}')
    with zipfile.ZipFile(path) as z,tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        rows=check(z,full)
        import lipread,numpy as np
        from lipread.adapt import crops
        from svr.preprocess import rig_unscaled
        face=str(Path(lipread.LIPFLOW_MODELS)/'face_landmarker.task')
        with zipfile.ZipFile(Path(tmp)/'private.zip','w',zipfile.ZIP_DEFLATED,compresslevel=1) as dest:
            for i,k in enumerate(plan):
                folder,row=rows[k]
                parent=Path(tmp)/'recordings/multispeaker'/row['speaker']
                if not (parent/row['session']/'manifest.jsonl').is_file():
                    z.extract(folder+'manifest.jsonl',tmp)
                for field in ['video','video_ts']:
                    z.extract(folder+row[field],tmp)
                data=[np.load(io.BytesIO(z.read(folder+row[f]))) for f in ['emg','emg_ts','video_ts']]
                x,t,v=data
                if x.shape!=(len(t),1) or len(t)<500 or len(v)<15 or max(abs(t[0]-v[0]),abs(t[-1]-v[-1]))>.25:
                    raise ValueError('Check timing '+k)
                mouth=crops(row,face,(640,480),str(parent),None)
                if mouth.any((1,2)).mean()<.9:raise ValueError('Check face tracking '+k)
                b=io.BytesIO()
                np.savez(b,mouth=mouth,a0=rig_unscaled(x)[:,2].copy())
                dest.writestr('clips/'+k+'.npz',b.getvalue())
                if i%10==0:print(i+1,'/',len(plan),flush=True)
            dest.writestr('voice_index.json',json.dumps(list(plan.values())))
        with zipfile.ZipFile(Path(tmp)/'private.zip') as result:
            if result.testzip():raise ValueError('Export verification failed')
        (Path(tmp)/'private.zip').rename(out)
    print(Counter(r['part'] for r in plan.values()))
    print('Private Kaggle input',out)

if __name__=='__main__':
    from tkinter import Tk,filedialog
    ui=Tk()
    ui.withdraw()
    path=filedialog.askopenfilename(title='Select MultiVoice-Data ZIP',filetypes=[('ZIP','*.zip')])
    ui.destroy()
    if path:
        stage=input('P for pilot or F for all three sessions [P]: ').strip().upper() or 'P'
        hold=input('Which speaker should be held out? 1, 2 or 3 [3]: ').strip() or '3'
        if stage not in ('P','F') or hold not in ('1','2','3'):sys.exit('Invalid selection')
        main(Path(path),stage=='F','speaker_0'+hold)
