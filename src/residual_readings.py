"""Attach contextual readings to frozen regions, without promoting glyphs."""
import sys
from collections import Counter
from html import escape
from pathlib import Path
from .batch import read,write
from .freeze import digest

categories = dict(A='主体已分离，剩余结构线或交界笔画',B='可辨认的粘连字符',
                  C='可辨认但字形残缺或重叠',D='辨读存疑',E='零散墨迹或标点')


def parse(text,expected):
    result = {}
    for line in text.splitlines():
        i,code,context,note = line.split(maxsplit=3)
        i = int(i)
        if i in result or code not in categories:
            raise ValueError(line)
        result[i] = dict(category=code,context=context,note=note,geometry_eligible=False)
    if set(result)!=set(expected):
        raise ValueError('review indices differ')
    return result


def run(root,notes,out):
    frozen = read(root/'checkpoint.json')['files']
    rows = [r for r in read(root/'focus.json') if r['remaining']]
    decisions = parse(notes.read_text(encoding='utf8'),[r['index'] for r in rows])
    counts = Counter(d['category'] for d in decisions.values())
    html = ['<!doctype html><html lang="zh"><meta charset="utf-8"><title>剩余墨迹辨读</title>',
            '<style>body{max-width:970px;margin:auto;padding:24px;font:17px/1.6 system-ui;color:#153445}img{max-width:100%}article{border-top:1px solid #add;padding:10px}a{color:#00645c}</style>',
            f'<h1>中尺度天气学 · 剩余 {len(rows)} 区辨读</h1>',
            '<p>公式用来定位上下文。左起为原稿、原区域、已分离字形、剩余墨迹。仅对最右侧橙色部分分类。所有剩余墨迹均排除在几何统计之外。</p>']
    for code in 'BCDAE':
        html.append(f'<a href="#{code}">{code}　{categories[code]} · {counts[code]}</a><br>')
    for name in ['focus.json']+[f"focus{r['index']}.png" for r in rows]:
        if digest(root/name)!=frozen[name]:
            raise ValueError(name)
    for code in 'BCDAE':
        html.append(f'<h2 id="{code}">{code}　{categories[code]}</h2>')
        for r in rows:
            i = r['index']
            d = decisions[i]
            if d['category']!=code:
                continue
            r.update(d)
            html.append(f'<article id="r{i}"><b>#{i}　{r["region_id"]}　{escape(d["context"])}</b>　余 {r["remaining"]} px'
                        f'<p>{escape(d["note"])}</p><img src="../{root.name}/focus{i}.png" alt="区域 {i}"></article>')
    out.mkdir(exist_ok=False)
    write(out/'readings.json',dict(source=frozen['focus.json'],categories=categories,rows=rows))
    (out/'index.html').write_text(''.join(html)+'</html>',encoding='utf8')
    print(counts,sum(r['remaining'] for r in rows))


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
