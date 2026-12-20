"""Build a separate 20-phrase package from the verified A0 pilot ZIP."""
import random
import zipfile
from pathlib import Path

groups = {
    'Daily conversation': ['Hello','Good morning','How are you','Thank you','Good night'],
    'Medical assistance': ['I need a doctor','I have a headache','I have a fever','I feel sick','I need medicine'],
    'Emergency communication': ['I need help','Call an ambulance','I cannot breathe','Please stay with me','Please call my mother'],
    'Personal needs': ['I need water','I want to eat','I want to go home','I am tired','I need the bathroom'],
}
phrases = sum(groups.values(), [])
assert len(set(phrases)) == 20
files = {'Phrase list.txt': '\n\n'.join(k+'\n'+'\n'.join(v) for k,v in groups.items())}
for i,(name,n) in enumerate(zip(['session1','session2','session3_test'],[8,4,3]),1):
    files['docs/recording/'+name+'.txt'] = ''.join(
        f'q{i}_{j:03d}\t{x}\n' for j,x in enumerate(phrases*n,1))
files['START HERE.txt'] = """Silent Voice   |   20 phrases   |   Windows x64
Extract this entire folder into a new location. Keep the included runtime beside the launchers.
Use the same speaker throughout and your existing single-channel A0 sketch.
Close Camera, Phrase Chat, Arduino IDE and video calls before recording.
Before attaching pads, disconnect the charger and all wall-powered accessories.
Run Record One Channel.bat. Follow the signal check cues silently.
Record in separate sessions. Keep your face visible and use your natural pace.
1   Training     8 rounds   160 phrases + 8 rest = 168
2   Validation   4 rounds    80 phrases + 4 rest = 84
3   Test         3 rounds    60 phrases + 3 rest = 63
Each round has 20 different prompts and one rest clip in random order.
Click the video window. Press Space, wait half a second, silently mouth the phrase once,
wait half a second and press Space again. Follow REST cues for 3 seconds without speaking.
Emergency phrases are practice text only. Breathe normally. This is not an emergency service.
Check the first video. R redoes the last clip. Q exits between clips.
Take breaks after rounds. Reopen the same session to resume. Avoid skipping prompts.
Data is saved under recordings/a0_phrases20. Do not mix it with the pilot.
After 315 clips, quit and run Zip My Recordings.bat. Check the counts.
Transfer A0-20-Data-*.zip privately. Keep the originals until the data is verified.
"""
target=Path('Silent Voice A0 20 Phrases.zip')
folder='A0 20 Phrases/'
with zipfile.ZipFile('Silent Voice A0 Pilot.zip') as src, zipfile.ZipFile(target,'x',zipfile.ZIP_DEFLATED,compresslevel=2) as out:
    for name in src.namelist():
        assert name.startswith('A0 Pilot/')
        key=name[len('A0 Pilot/'):]
        if key in files or key=='recorder/test_record.py':
            continue
        b=src.read(name)
        if key=='recorder/record.py':
            s=b.decode().replace("f'p{session}_rest_", "f'q{session}_rest_").replace('Silent Voice - A0 Pilot','Silent Voice - A0 20 phrases')
            s=s.replace("3 seconds'] * 3","3 seconds'] * 4").replace('6 if session == 1 else 2','{1:8,2:4,3:3}[session]')
            s=s.replace("pace = 'demo' if session == 3 else ('fast' if num >= FAST_FROM else 'natural')","pace = 'natural'")
            i=s.index('    random.Random(',s.index('def load_items'))
            j=s.index('# -----',i)
            s=s[:i]+"""    rng = random.Random(9020+session)
    ordered = []
    for i, rest in enumerate(items[-({1:8,2:4,3:3}[session]):]):
        block = items[i*20:i*20+20]+[rest]
        rng.shuffle(block)
        if ordered and block[0]['prompt'] == ordered[-1]['prompt']:
            block[0],block[1] = block[1],block[0]
        ordered.extend(block)
    return ordered


"""+s[j:]
            b=s.encode()
        if key=='Record One Channel.bat':
            b=b.replace(b'a0_pilot',b'a0_phrases20')
        if key=='export_recordings.py':
            s=b.decode().replace('a0_pilot','a0_phrases20').replace('A0-Pilot-Data','A0-20-Data')
            s=s.replace('archive = Path', '''import json
complete = True
for i,total in enumerate([168,84,63],1):
    manifest = folder/f"session_{i:02d}"/"manifest.jsonl"
    rows = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()] if manifest.exists() else []
    count = len({r["id"] for r in rows})
    print(f"Session {i}   {count}/{total}")
    complete &= count == total
    for row in rows:
        for field in ("video","video_ts","emg","emg_ts"):
            if not (manifest.parent/row[field]).is_file():
                raise SystemExit("Missing file for "+row["id"])
if not complete:
    print("Partial backup only. Resume unfinished sessions before training.")
archive = Path''')
            b=s.encode()
        out.writestr(folder+key,b)
    for key,body in files.items():
        out.writestr(folder+key,body)
with zipfile.ZipFile(target) as z:
    assert z.testzip() is None
    assert not any('/recordings/' in k or k.endswith('.mp4') for k in z.namelist())
    assert b'a0_phrases20' in z.read(folder+'Record One Channel.bat')
    for k in z.namelist():
        if '/runtime/' not in k:
            z.extract(k,'tmp/check20')
print(target,target.stat().st_size)
