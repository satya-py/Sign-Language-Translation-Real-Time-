from pathlib import Path
import json,zipfile
plan=json.loads(Path('multi_voice/plan.json').read_text())
bat=r"""@echo off
setlocal
cd /d "%~dp0"
set "PYTHONHOME="
set "PYTHONPATH="
set "PYTHONNOUSERSITE=1"
echo Silent Voice - one A0 sensor. Use a separate speaker number for each person.
echo Use only with consent. Disconnect charger and wall-powered accessories before attaching pads.
choice /c YN /m "Consent confirmed, battery only and accessories disconnected?"
if not errorlevel 1 goto done
if errorlevel 2 goto done
choice /c 123 /m "Speaker number"
set "person=%errorlevel%"
if %person% GTR 3 goto done
if %person% LSS 1 goto done
choice /c 123 /m "Session (1 pilot, 2 and 3 expansion only)"
set "session=%errorlevel%"
if %session% GTR 3 goto done
if %session% LSS 1 goto done
echo Speaker %person%   Session %session%
if not exist logs mkdir logs
set "check=logs\check-%person%-%session%.npz"
runtime\python.exe rig\signal_check.py "%check%" --channels 1
if errorlevel 1 goto done
runtime\python.exe rig\signal_report.py "%check%"
if errorlevel 1 goto done
choice /c YN /m "Does A0 say OK and respond to your movements?"
if not errorlevel 1 goto done
if errorlevel 2 goto done
runtime\python.exe recorder\record.py --channels 1 --speaker speaker_0%person% --root recordings\multispeaker --session %session% --width 640 --height 480
:done
pause
"""
readme="""Silent Voice  |  Three speakers  |  Windows x64
Extract the whole folder into a fresh local folder. Use one copy for all three speakers.
Get permission for recording and any private cloud training. Use anonymous IDs and fresh pads per person.
Keep the same number for each person throughout. Keep other people out of the frame.
Close camera apps and Arduino IDE. Use the existing A0-only sketch.
Disconnect charger and wall-powered accessories before attaching pads. Stay on battery.
Open Record One Channel.bat. Choose your speaker number and session 1.
Follow the signal prompts silently. A failed check stops recording.
Click the video window. Space starts a clip. Wait half a second, silently mouth the exact
sentence once, wait half a second and press Space to finish. Use a natural pace.
REST means relax silently for three seconds. Health prompts are practice words only.
R redoes the last take. Q quits between clips. Resume using the same speaker and session.
Check your first video. Take breaks. Warnings are kept aside and queued again.
1   Pilot       50 sentences + 3 rest per person. Stop after all three finish session 1.
2   Expansion  125 sentences + 6 rest per person. Wait for pilot results first.
3   Expansion  125 sentences + 6 rest per person.
After quitting, run Zip My Recordings.bat. Check the three session_01 counts are 53/53.
Transfer the MultiVoice-Data ZIP privately to the main laptop. Keep a backup.
Do not upload the raw ZIP to Kaggle. Use Prepare MultiSpeaker Kaggle.bat in the main project.
"""
files={'START HERE.txt':readme,'Record One Channel.bat':bat,'export_recordings.py':Path('multi_voice/export.py').read_text(),
'docs/recording/plan.json':json.dumps(plan,indent=1)}
for key,items in plan.items():
    files['docs/recording/'+key+'.txt']=''.join(r['id']+'\t'+(r['prompt'] or 'REST')+'\n' for r in items)
def patch(s):
    i=s.index('def load_items(')
    j=s.index('# -----',i)
    s=s[:i]+"""def load_items(session,speaker):
    with open(os.path.join(PROMPTS,'plan.json'),encoding='utf8') as file:
        items=json.load(file)[f'{speaker}/session_{session:02d}']
    for item in items:
        item.update(pace='natural' if item['prompt'] else 'rest',
                    set={'rest':'B','evaluation':'E'}.get(item['role'],'C'))
    return assign_styles(items,session)


"""+s[j:]
    changes=[
    ("os.path.join(root, f'session_", "os.path.join(root, speaker, f'session_"),
    ('self.items = load_items(session)','self.items = load_items(session,speaker)'),
    ("SESSIONS[self.session][0]","f'{self.speaker}/session_{self.session:02d}.txt'"),
    ("default='austin'","required=True, choices=['speaker_01','speaker_02','speaker_03']"),
    ("f'session {sess.session}:","f'{sess.speaker} / S{sess.session}:"),
    ("'prompt': item['prompt'],","'prompt': item['prompt'], 'role': item['role'], 'category': item['category'],"),
    ('pinned[c] > 0.5','pinned[c] > 0.01'),
    ('        warnings = []','''        warnings = []
        if dur<1 or dur>10:
            warnings.append('Use a clip of 1 to 10 seconds')
        if len(video_ts) and len(emg_ts) and (max(abs(video_ts[0]-emg_ts[0]),abs(video_ts[-1]-emg_ts[-1]))>.25
                or np.any(np.diff(emg_ts)<=0) or np.any(np.diff(video_ts)<=0)):
            warnings.append('Check camera and A0 timing')'''),
    ('        self.entries[uid] = entry','''        if warnings:
            backup=os.path.join(self.dir,'review',str(time.time_ns()))
            os.makedirs(backup,exist_ok=True)
            for field in ('emg','emg_ts','video','video_ts'):
                path=os.path.join(self.dir,entry[field])
                if os.path.isfile(path):
                    os.replace(path,os.path.join(backup,entry[field]))
            self.current=self.writer=self.last_id=None
            return entry
        self.entries[uid] = entry'''),
    ('msg = f"saved {e','msg = ("Retry " if e["warnings"] else "Saved ") + f"{e'),
    ('sess.redo(sess.last_id)  # a clip','if sess.last_id: sess.redo(sess.last_id)  # a clip'),
    ("'Silent Voice - A0 Pilot'","'Silent Voice - Three speakers'")]
    for a,b in changes:
        assert a in s,a
        s=s.replace(a,b)
    compile(s,'record.py','exec')
    return s
archive='Silent Voice Three Speakers.zip'
with zipfile.ZipFile('Silent Voice A0 Pilot.zip') as src,zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=2) as out:
    for path in src.namelist():
        key=path.split('/',1)[1]
        if key in files or key.startswith('docs/recording/') or key=='recorder/test_record.py':continue
        if key=='recorder/record.py':
            files[key]=patch(src.read(path).decode('utf8'))
        else:out.writestr('Three Speakers/'+key,src.read(path))
    for key,body in files.items():
        out.writestr('Three Speakers/'+key,body.replace('\n','\r\n') if key.endswith('.bat') else body)
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None
    for name in z.namelist():
        if '/runtime/' not in name:z.extract(name,'tmp/mscheck')
    print('Verified',len(z.namelist()))
