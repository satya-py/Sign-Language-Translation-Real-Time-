"""Run from project root with venv-live Python -m kaggle_voice.prepare."""
import json,zipfile,io,os,re
from pathlib import Path
import numpy as np
import lipread
from lipread.adapt import crops
from svr.preprocess import rig_unscaled

def norm(s):
    return ' '.join(re.sub("[^a-zA-Z' ]"," ",s).lower().split())

def main():
    split=json.loads(Path('checkpoints/a0_session01/split.json').read_text())
    rows=[]
    for folder,cache in [('one_channel','tmp/pilot01'),('a0_phrases20','tmp/crops20'),('a0_pilot','tmp/crops5')]:
        root=Path('recordings')/folder
        for mf in sorted(root.glob('session_*/manifest.jsonl')):
            for r in map(json.loads,mf.read_text().splitlines()):
                if not r['prompt']: continue
                k=r['id']
                part=split[k] if folder=='one_channel' else ['train','dev','test'][int(r['session'][-1])-1]
                rows.append((r,root,cache,part))
    reserved={norm(r['prompt']) for r,root,_,part in rows if root.name=='one_channel' and part!='train'}
    index=[]
    with zipfile.ZipFile('SilentVoice-private-data.zip','w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for r,root,cache,part in rows:
            k=r['id']
            if root.name!='one_channel' and norm(r['prompt']) in reserved:
                print('Exclude repeated evaluation text',k)
                continue
            a=crops(r,os.path.join(lipread.LIPFLOW_MODELS,'face_landmarker.task'),(640,480),str(root),cache)
            raw=np.load(root/r['session']/r['emg'])
            assert raw.shape[1]==1 and a.any((1,2)).mean()>=.9
            emg=rig_unscaled(raw)[:,2].copy()
            b=io.BytesIO()
            np.savez(b,mouth=a,a0=emg)
            z.writestr('clips/'+k+'.npz',b.getvalue())
            index.append(dict(id=k,text=r['prompt'],part=part,group=root.name,speaker=r.get('speaker','unknown')))
        assert len(set(x['id'] for x in index))==len(index)
        z.writestr('voice_index.json',json.dumps(index))
    from collections import Counter
    print(Counter((x['part'],x['group']) for x in index))

if __name__=='__main__':main()
