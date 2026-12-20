"""Build the independent Windows pilot recorder from the existing portable runtime."""
import random
from pathlib import Path
import shutil
import zipfile

src = Path('Silent Voice Recorder')
dst = Path('tmp/A0 Pilot')
phrases = ['Hello', 'Good morning', 'I need water', 'Please call my mother', 'Thank you']
shutil.copytree(src, dst, ignore=shutil.ignore_patterns('recordings','logs','__pycache__','*.pyc','*.zip'))
def edit(name, changes):
    p = dst/name
    s = p.read_text(encoding='utf8')
    for old,new in changes:
        assert old in s, old
        s = s.replace(old,new)
    p.write_text(s, encoding='utf8')

for i,count in enumerate([6,2,2],1):
    name = ['session1.txt','session2.txt','session3_test.txt'][i-1]
    prompts = phrases*count
    random.Random(400+i).shuffle(prompts)
    (dst/'docs/recording'/name).write_text(''.join(f'p{i}_{j:03d}\t{x}\n' for j,x in enumerate(prompts,1)))
edit('recorder/record.py', [
    ('def load_items(session):',"""STYLES = {}
REST_CUES = ['Stay still, relaxed for 3 seconds', 'Blink naturally for 3 seconds'] * 3

def load_items(session):"""),
    ('enumerate(REST_CUES, 1)', 'enumerate(REST_CUES[:6 if session == 1 else 2], 1)'),
    ("f's{session}_rest_", "f'p{session}_rest_"),
    ("default=4, help='1 reads", "default=1, help='1 reads"),
    ("'Silent Voice recorder'", "'Silent Voice - A0 Pilot'"),
    ('    return items\n\n\n#', '''    # Avoid back-to-back repeats while keeping resume order stable.
    rng = random.Random(190+session)
    for _ in range(5000):
        if all(a['prompt'] != b['prompt'] for a,b in zip(items,items[1:])):
            return items
        rng.shuffle(items)
    raise RuntimeError("Could not separate repeated prompts")


#''')])
edit('Record One Channel.bat', [
    ('1 or 2 for training, 3 for testing','1 training, 2 validation, 3 testing'),
    ('recordings\\one_channel','recordings\\a0_pilot'),
    ('choice /c 123', '''choice /c YN /m "On battery with all wall-powered accessories disconnected?"
if not errorlevel 1 goto done
if errorlevel 2 goto done
choice /c 123'''),
    ('if errorlevel 2 goto done\n"runtime', 'if not errorlevel 1 goto done\nif errorlevel 2 goto done\n"runtime')])
edit('rig/signal_report.py', [
    ('    y = EmgFilter()(raw)', '''    if raw.ndim != 2 or raw.shape[1] != 1 or not np.isfinite(raw).all() or len(raw) < 42000:
        sys.exit("Incomplete A0 check. Retry.")
    y = EmgFilter()(raw)'''),
    ('    clipped =', '''    if len(tasks) != 3:
        sys.exit("Missing movement cues. Retry.")
    clipped ='''),
    ('    if detail:', '''    if not np.isfinite(score) or score < 2 or clipped[0] > 1 or hum[0] > 20:
        sys.exit("A0 check failed. Check signal and retry before recording.")
    if detail:''')])
edit('export_recordings.py',[('one_channel','a0_pilot'),('SilentVoice-Data','A0-Pilot-Data')])
p=dst/'START HERE.txt'
p.write_text('\n'.join(p.read_text().splitlines()[:6])+'''
A0 PILOT ONLY. Use one speaker and record sessions separately.
Open Record One Channel.bat for each session. Follow all signal cues silently.
1 training: 30 phrases + 6 rest clips. 2 validation: 10 + 2. 3 test: 10 + 2.
Finish each session before the next. Take a break between sessions.
Click the video window. Press Space, wait half a second, mouth the prompt once,
wait half a second, then press Space again. For REST follow the cue without speech.
Use R to redo the last clip if incorrect or warned. Q exits between clips.
Reopen the same session to resume. Do not skip prompts. Check the first video.
When all 60 clips are saved, quit and run Zip My Recordings.bat.
Transfer the A0-Pilot-Data ZIP privately to your main laptop. Keep a backup.
The data folder is recordings/a0_pilot. Never merge with the original session.
''')
with zipfile.ZipFile('Silent Voice A0 Pilot.zip','x',zipfile.ZIP_DEFLATED,compresslevel=2) as z:
    for p in dst.rglob('*'):
        if p.is_file():
            z.write(p,p.relative_to(dst.parent))
with zipfile.ZipFile('Silent Voice A0 Pilot.zip') as z:
    assert not z.testzip()
    print(len(z.namelist()),'files verified')
