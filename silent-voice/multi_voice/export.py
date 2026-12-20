from pathlib import Path
import datetime,json,zipfile
root=Path('recordings/multispeaker')
plan=json.loads(Path('docs/recording/plan.json').read_text())
files=[]
pilot=full=0
for path,items in plan.items():
    folder=root/path
    manifest=folder/'manifest.jsonl'
    labels={i['id']:i['prompt'] for i in items}
    ids=set()
    if manifest.exists():
        files.extend([manifest,folder/'meta.json'])
        for line in manifest.read_text().splitlines():
            r=json.loads(line)
            k=r['id']
            if k in ids or labels.get(k)!=r['prompt'] or r['speaker']!=path.split('/')[0]:
                raise ValueError('Check labels for '+path)
            ids.add(k)
            if r['warnings']: print('Warning',k,r['warnings'])
            for field,ext in [('video','.mp4'),('emg','_emg.npy'),('emg_ts','_emg_ts.npy'),('video_ts','_video_ts.npy')]:
                if r[field]!=k+ext:raise ValueError(k)
                files.append(folder/r[field])
    print(path,len(ids),'/',len(items))
    if path.endswith('01'):pilot+=len(ids)
    full+=len(ids)
if not files:raise SystemExit('No recordings yet.')
for path in files:
    if not path.is_file() or not path.stat().st_size:raise SystemExit('Missing or empty file '+str(path))
print('Full set complete' if full==945 else 'Pilot complete' if pilot==159 else 'Partial backup only')
name=datetime.datetime.now().strftime('MultiVoice-Data-%Y%m%d-%H%M%S.zip')
with zipfile.ZipFile(name,'x',allowZip64=True) as z:
    for path in files:z.write(path)
with zipfile.ZipFile(name) as z:
    if z.testzip():raise SystemExit('Archive failed verification. Keep originals.')
print('Verified local backup',name)
