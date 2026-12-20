import zipfile,json,base64,io
from pathlib import Path
lf=Path('third_party/lipflow')
b=io.BytesIO()
with zipfile.ZipFile(b,'w',zipfile.ZIP_DEFLATED) as z:
 for p in (lf/'espnet').rglob('*.py'):z.write(p,p.relative_to(lf))
 for f in ['__init__.py','vsr.py','train_vsr.py','train_lm.py','unigram5000_units.txt','paths.py','personal.py','vocab.py']:
  z.write(lf/'lipflow'/f,'lipflow/'+f)
 for f in ['LICENSE','NOTICE']:z.write(lf/f,'lipflow/'+f)
 for f in ['svr/__init__.py','svr/model.py','svr/text.py','LICENSE']:z.write(f)
 z.write('kaggle_voice/hashes.json','hashes.json')
code=Path('kaggle_voice/train.py').read_text()
cells=[]
def cell(s,md=False,hide=False):
 c=dict(cell_type='markdown' if md else 'code',metadata={},source=s.splitlines(True))
 if not md:c.update(outputs=[],execution_count=None)
 if hide:c['metadata']['jupyter']={'source_hidden':True}
 cells.append(c)
cell("""# Silent Voice ? single A0 + visual speech
Keep this notebook, input dataset and results private. Attach the prepared dataset with voice_index.json and clips/. Enable a GPU and internet. Use Run All. No API keys needed.

The next cell unpacks the bundled project libraries into temporary storage. Training runs in separate processes. No recordings are sent to model hosts.""",True)
cell("""import base64, io, zipfile, pathlib, torch, sys, subprocess
assert torch.cuda.is_available(), 'Enable a GPU accelerator first'
print(torch.cuda.get_device_name(0))
work=pathlib.Path('/tmp/silent_voice')
work.mkdir(exist_ok=True)
payload='"""+base64.b64encode(b.getvalue()).decode()+"""'
with zipfile.ZipFile(io.BytesIO(base64.b64decode(payload))) as z:z.extractall(work)
def run(*args):
    subprocess.run([sys.executable,'-u',str(work/'train.py'),*args],check=True)
""",hide=True)
cell('%pip install -q jiwer Unidecode sentencepiece six requests')
cell('## Training source\nThis writes the script into the temporary runtime. The next cell retrieves the pretrained weights.',True)
cell('%%writefile /tmp/silent_voice/train.py\n'+code)
cell("run('fetch')")
cell('## Fine-tune one A0 EMG channel\nGaddy character CTC, A0 in slot 2. This is experimental. Blank transcripts can still occur.',True)
cell("run('emg','--epochs','12')")
cell('## Fine-tune visual speech\nAuto-AVSR encoder adaptation, greedy and beam decoding with the pretrained language model. Use validation to compare decoding methods.',True)
cell("run('lip','--epochs','8')")
cell("""## Export
Check the summaries before using the candidates. Lower WER and CER are better. Compare one_channel for open sentences separately from repeated phrase sessions. The earlier split was reused and is not a fresh speaker test. The archive includes candidate model updates and private prediction reports. It does not include recordings or the pretrained weights.""",True)
cell("""import json,shutil
out=pathlib.Path('/kaggle/working/voice-results')
for path in out.glob('*summary.json'):
    print(path.name)
    for k,v in json.loads(path.read_text()).items():
        if not k.startswith('dev_'):print(k,v)
print(shutil.make_archive('/kaggle/working/SilentVoice-results','zip',out))""")
Path('SilentVoice-GPU.ipynb').write_text(json.dumps(dict(nbformat=4,nbformat_minor=4,cells=cells,metadata={'kernelspec':{'name':'python3','display_name':'Python 3','language':'python'}})))
with zipfile.ZipFile('SilentVoice-training-code.zip','w',zipfile.ZIP_DEFLATED) as z:
 with zipfile.ZipFile(b) as a:
  for name in a.namelist():z.writestr(name,a.read(name))
 z.writestr('train.py',code)
 z.write('SilentVoice-GPU.ipynb')
 z.write('kaggle_voice/prepare.py','kaggle_voice/prepare.py')
 z.write('kaggle_voice/add_speaker.py','kaggle_voice/add_speaker.py')
