"""Review proposals by ID or add a box on the full page. Outputs remain local."""
import argparse,json
from pathlib import Path
from PIL import Image,ImageDraw
from .annotations import connect,put
from .segment import sheet
from .catalog import write

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--page')
    p.add_argument('--id')
    p.add_argument('--box',nargs=4,type=int)
    p.add_argument('--label',default='')
    p.add_argument('--status',choices=['pending','verified','rejected'],default='pending')
    p.add_argument('--contact',type=int,default=0)
    args=p.parse_args()
    db=connect()
    pages=json.loads(Path('data/pages.json').read_text(encoding='utf8'))
    if args.id:
        row=db.execute('select * from samples where sample_id=?',(args.id,)).fetchone()
        pid=args.page or row['page_id']
        box=args.box or json.loads(row['bounding_box'])
        with db:
            put(db,pages[pid],args.id,box,args.label,args.status,'human')
    elif args.page:
        im=Image.open(pages[args.page]['image_path']).convert('RGB')
        d=ImageDraw.Draw(im)
        for sid,b,status in db.execute('select sample_id,bounding_box,annotation_status from samples where page_id=?',(args.page,)):
            x,y,X,Y=json.loads(b)
            d.rectangle((x,y,X-1,Y-1),outline={'pending':'blue','verified':'green','rejected':'red'}[status])
            d.text((x,Y),sid.split('_')[-1],fill='red')
        im.save('outputs/review.png')
    else:
        rows=db.execute("select page_id,bounding_box,sample_id from samples where annotation_status='pending' order by sample_id limit 240 offset ?",(args.contact,)).fetchall()
        if rows:
            sheet([(pid,json.loads(b)) for pid,b,_ in rows],pages,'outputs/review.png')
            write('outputs/review.json',[r[2] for r in rows])
if __name__=='__main__':main()
