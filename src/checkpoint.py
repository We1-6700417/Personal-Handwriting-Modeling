"""Replay the local snapshot, including selected foreground, without changing the live DB."""
import hashlib,contextlib,tempfile,shutil
from pathlib import Path
from .snapshot import run
from .dataset import samples

def fingerprints():
    return {m['sample_id']:hashlib.sha256(str(m).encode()+str(b.shape).encode()+b.tobytes()).hexdigest()
            for m,b in samples()}

def check():
    root=Path.cwd()
    a=fingerprints()
    with tempfile.TemporaryDirectory() as d,contextlib.chdir(d):
        Path('data').mkdir()
        for f in ['pages.json','reviewed.json']:
            shutil.copyfile(root/'data'/f,Path('data')/f)
        run(True)
        b=fingerprints()
        assert a==b
    print('Identical verified masks and metadata:',len(a))
if __name__=='__main__':check()
