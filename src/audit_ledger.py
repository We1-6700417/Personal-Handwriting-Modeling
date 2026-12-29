"""Independent round trip, native-resolution overlays and a local review report."""
import base64
import sys
import zlib
from collections import Counter
from pathlib import Path
import numpy as np
from PIL import Image
from .batch import read

def audit(root):
    summary=read(root/'manifest.json')
    lines=['# 中尺度天气学逐页视觉复核','',
           '青色为 GPT 视觉已接受的前景，橙色为待复核区域。点击页号查看原分辨率覆盖图。',
           '每页同名 JSON 中的 samples 与 regions 独立。区域可能是多个字符或非文字，不代表剩余字符数。','',
           '|页面|字符|待复核区域|前景覆盖率|划分|','|---|---:|---:|---:|---|']
    totals=Counter()
    unique=set()
    for row in summary['pages']:
        pid=row['page']
        data=read(root/f'{pid}.json')
        page=data['page']
        a=np.asarray(Image.open(page['image_path']).convert('L'))
        layer=np.zeros_like(a)
        for code,items in enumerate([data['samples'],data['regions']],1):
            for item in items:
                key=item['sample_id' if code==1 else 'region_id']
                if key in unique or not key.startswith(pid+'_'):raise ValueError(key)
                unique.add(key)
                if item['annotation_status']!=('verified' if code==1 else 'pending'):raise ValueError(key)
                if code==1:
                    if item['sha256']!=page['sha256'] or item['split']!=page['split']:raise ValueError(key)
                else:totals[item['reason']]+=1
                x,y,X,Y=item['bounding_box']
                raw=zlib.decompress(base64.b64decode(item['mask']))
                mask=np.unpackbits(np.frombuffer(raw,np.uint8))[:(X-x)*(Y-y)].reshape(Y-y,X-x)>0
                patch=layer[y:Y,x:X]
                if patch[mask].any() or mask.sum()!=item['pixels']:raise ValueError(key)
                patch[mask]=code
        if not np.array_equal(layer>0,a<155) or (layer==1).sum()!=row['covered']:raise ValueError(pid)
        rgb=np.array([[255,255,255],[0,94,111],[213,79,0]],np.uint8)[layer]
        Image.fromarray(rgb).save(root/f'{pid}.png')
        lines.append(f"|[{pid}]({pid}.png)|{row['verified']}|{row['regions']}|{row['covered']/row['ink']:.2%}|{page['split']}|")
    lines.extend(['','## 待复核区域分组','']+[f'- {k} · {v}' for k,v in totals.most_common()])
    (root/'review.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    print('validated',len(unique),totals)
    pages=read(Path('data/pages.json'))
    for key in sorted(set(p['course_id'] for p in pages.values())):
        ps=[p for p in pages.values() if p['course_id']==key]
        print(key,len(ps),[(min(p[k] for p in ps),max(p[k] for p in ps)) for k in ['width','height']])

if __name__=='__main__':audit(Path(sys.argv[1]))
