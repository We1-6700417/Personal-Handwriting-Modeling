"""Read-only inventory. All derived material stays under data/."""
import collections, hashlib, json, re, sys
from pathlib import Path
from PIL import Image

courses = dict(MESO=('中尺度天气学','mesoscale'), STAT=('统计天气预报','statistics'),
               FLUID=('流体力学','fluid'), SYN=('天气学原理','synoptic'))
data=Path('data')
def ranges(folder):
    result=collections.defaultdict(list)
    for f in sorted(folder.glob('*.tex')):
        lines=f.read_text(encoding='utf-8-sig').splitlines()
        starts=[(i,int(m[1])) for i,s in enumerate(lines)
                if (m:=re.match(r'%\s*手[稿写]\s*(\d+)',s))]
        for (i,n),(j,_) in zip(starts,starts[1:]+[(len(lines),0)]):
            result[n].append(dict(file=str(f),first=i+1,last=j))
    return result

def write(file,x):
    Path(file).write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf8')

def run(root):
    data.mkdir(exist_ok=True)
    pages={}
    issues=[]
    for code,(name,course) in courses.items():
        base=root/name
        tex=ranges(base/'复习讲义/chapters')
        paths=[p for p in (base/'图片').iterdir() if p.suffix.lower() in ('.jpg','.jpeg','.png')]
        assert paths
        for f in sorted(paths):
            n=int(re.search(r'(\d+)$',f.stem)[1])
            pid=f'{code}_{n:03d}'
            assert pid not in pages
            try:
                with Image.open(f) as im:
                    im.load()
                    w,h=im.size
                    fmt=im.format
                    orientation=im.getexif().get(274,1)
                sha=hashlib.sha256(f.read_bytes()).hexdigest()
                if not tex[n] or orientation!=1:
                    issues.append([pid,'mapping or orientation',orientation])
                pages[pid]=dict(page_id=pid,course_id=course,image_path=str(f),width=w,height=h,
                    sha256=sha,format=fmt,tex=tex[n],split='test' if int(sha[:8],16)%5==0 else 'train')
            except OSError as exc:
                issues.append([pid,str(exc)])
        rows=[r for k,r in pages.items() if k.startswith(code)]
        print(code,len(rows),collections.Counter(r['format'] for r in rows),
              [(min(r[k] for r in rows),max(r[k] for r in rows)) for k in ['width','height']])
    write(data/'pages.json',dict(sorted(pages.items())))
    write(data/'issues.json',issues)
    print('unique',len(set(p['sha256'] for p in pages.values())),'issues',issues)

if __name__=='__main__':
    run(Path(sys.argv[1]).resolve())
