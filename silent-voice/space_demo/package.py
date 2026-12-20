"""Build a source-only private Space plus the trained phrase head."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from shutil import copyfile

root = Path(__file__).resolve().parents[1]
out = root/'SilentVoice-Space'
files = ['LICENSE','bus/__init__.py','checkpoints/phrases20/video.pt']
files += ['lipread/'+name+'.py' for name in ('__init__','types','endpoint','continuous','crop','model')]
vendor = root/'third_party/lipflow'
files += ['third_party/lipflow/'+name for name in
          ('LICENSE','NOTICE','lipflow/__init__.py','lipflow/face.py','lipflow/vsr.py',
           'lipflow/mean_face.npy','lipflow/unigram5000_units.txt')]
files += [p.relative_to(root).as_posix() for p in (vendor/'espnet').rglob('*.py')]
sources = {f:root/f for f in files}
sources.update({f:root/'space_demo'/f for f in ('server.py','Dockerfile','README.md','index.html')})
with ZipFile(root/'SilentVoice-Space.zip','w',ZIP_DEFLATED) as z:
    for name,path in sources.items():
        target = out/name
        target.parent.mkdir(parents=True,exist_ok=True)
        copyfile(path,target)
        z.write(target,name)
print(len(sources),'files')
