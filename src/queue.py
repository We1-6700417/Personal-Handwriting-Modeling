"""Static offline review queue. Source data and accepted labels are never written."""
import base64
import csv
import hashlib
import io
import sys
import zlib
from collections import Counter
from html import escape
from pathlib import Path

import numpy as np
from PIL import Image
from .batch import read


def thumbnail(im,row):
    x,y,X,Y=row['bounding_box']
    bits=np.frombuffer(zlib.decompress(base64.b64decode(row['mask'])),np.uint8)
    mask=np.unpackbits(bits,count=(Y-y)*(X-x)).reshape(Y-y,X-x).astype(bool)
    if int(mask.sum())!=row['pixels']:raise ValueError(row['region_id'])
    a=np.asarray(im.crop((x-65,y-35,X+65,Y+35)))
    rgb=np.repeat((a//2+127)[:,:,None],3,axis=2)
    rgb[35:-35,65:-65][mask]=[167,40,0]
    t=Image.fromarray(rgb)
    t.thumbnail((500,210))
    b=io.BytesIO()
    t.save(b,format='PNG')
    return base64.b64encode(b.getvalue()).decode()


def build(root):
    manifest=read(root/'manifest.json')
    nav=' '.join(f'<a href="q{i}.html">{i:02d}</a>' for i in range(1,23))
    start="""<!doctype html><html lang="zh"><meta charset="utf-8"><title>中尺度 · 待复核区域</title>
<style>body{max-width:1240px;margin:auto;padding:20px;background:#f4f6f6;color:#183248;font:16px system-ui}
nav{line-height:2}a{color:#006762;padding:4px}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(290px,1fr));gap:14px}
article{background:white;padding:12px;border-radius:6px}img{max-width:100%;margin:auto;display:block}
article:target{outline:3px solid #c74a20}small{color:#546070}</style><nav>""" + nav + '</nav>'
    queue=[]
    count=Counter()
    for i,page in enumerate(manifest['pages'],1):
        pid=page['page']
        src=root/f'{pid}.json'
        digest=hashlib.sha256(src.read_bytes()).hexdigest()
        data=read(src)
        image=Path(data['page']['image_path'])
        if hashlib.sha256(image.read_bytes()).hexdigest()!=data['page']['sha256']:raise ValueError(pid)
        im=Image.open(image).convert('L')
        parts=[start,f'<h2>{pid} · {page["regions"]} 区</h2>',
               f'<a href="index.html">总表</a> <a href="proof{i}.png">字符校样</a> <a href="{pid}.png">像素覆盖</a>',
               '<p>红色为单个待核区域，灰色为原稿上下文。点编号可复制定位链接。分组沿用候选来源，可能包含多字或非文字。</p><main>']
        for r in sorted(data['regions'],key=lambda v:-v['pixels']):
            key=r['region_id']
            box=r['bounding_box']
            location=f'q{i}.html#{key}'
            reason=r['reason']
            count[reason]+=1
            queue.append(dict(id=key,source_sha256=digest,box=box,reason=reason,
                              pixels=r['pixels'],link=location,action='',note=''))
            parts.append(f'<article id="{key}"><a href="#{key}">{key}</a> · {r["pixels"]} px<br>'
                         f'<small>{escape(reason)} · {box}</small>'
                         f'<img alt="{key}" src="data:image/png;base64,{thumbnail(im,r)}"></article>')
        (root/f'q{i}.html').write_text(''.join(parts)+'</main></html>',encoding='utf8')
    if len(queue)!=sum(p['regions'] for p in manifest['pages']) or len(set(q['id'] for q in queue))!=len(queue):
        raise ValueError('inconsistent queue')
    with (root/'queue.csv').open('x',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(queue[0]))
        writer.writeheader()
        writer.writerows(queue)
    with (root/'index.html').open('w',encoding='utf8') as f:
        f.write(start+'<h1>中尺度天气学 · 逐页复核</h1><p>点上方页码查看区域。'
                '复核意见可另存一份 <a href="queue.csv">CSV</a> 填写 action 和 note，不自动入库。</p>')
        f.write('<p>共 '+str(len(queue))+' 个待复核区域，按各页像素数降序排列。区域数量不等于字符数量。</p>')
        for k,n in count.most_common():f.write(f'<p>{escape(k)} · {n}</p>')
        f.write('</html>')
    print(count)


if __name__=='__main__':build(Path(sys.argv[1]))
