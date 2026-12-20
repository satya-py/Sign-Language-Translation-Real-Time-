"""From the project folder run python -m kaggle_voice.add_speaker PATH speaker02 train"""
import argparse
import io
import os
import json
import re
import zipfile
from pathlib import Path
import numpy as np
import lipread
from lipread.adapt import crops
from svr.preprocess import rig_unscaled

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('folder',type=Path,help='Parent of session_01 etc. Use separate folders per speaker.')
    parser.add_argument('speaker',help='A new anonymous ID for the whole speaker')
    parser.add_argument('part',choices=['train','test'])
    args=parser.parse_args()
    if not re.fullmatch('[A-Za-z0-9_-]+',args.speaker) or args.speaker=='presenter':
        parser.error('Choose a new anonymous speaker ID')
    data=[]
    for mf in sorted(args.folder.glob('session_*/manifest.jsonl')):
        for r in map(json.loads,mf.read_text().splitlines()):
            if not r.get('prompt'):continue
            if not re.fullmatch('[A-Za-z0-9_-]+',r['id']) or r['session']!=mf.parent.name:
                raise ValueError('Unexpected session or clip ID')
            for field in ['emg','video','video_ts','emg_ts']:
                if Path(r[field]).name!=r[field]:raise ValueError(field)
            if r.get('warnings'):raise ValueError('Check '+r['id'])
            data.append((mf.parent,r))
    if not data:parser.error('No labeled speech found')
    index=[]
    dest=Path('SilentVoice-'+args.speaker+'.zip')
    with zipfile.ZipFile(dest,'x',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for folder,r in data:
            k=args.speaker+'_'+folder.name+'_'+r['id']
            raw=np.load(folder/r['emg'])
            if raw.shape[1:]!=(1,) or ((raw<=2)|(raw>=1021)).mean()>.01:raise ValueError(k)
            a=crops(r,os.path.join(lipread.LIPFLOW_MODELS,'face_landmarker.task'),(640,480),str(args.folder),None)
            if a.any((1,2)).mean()<.9:raise ValueError('Face tracking '+k)
            b=io.BytesIO()
            np.savez(b,mouth=a,a0=rig_unscaled(raw)[:,2].copy())
            z.writestr('clips/'+k+'.npz',b.getvalue())
            index.append(dict(id=k,text=r['prompt'],part=args.part,group=args.speaker,speaker=args.speaker))
        z.writestr('voice_index.json',json.dumps(index))
    print('Private dataset',dest,len(index))

if __name__=='__main__':main()
