"""Use an existing deferred mask as a word window. No extra pixels are admitted."""
import json
import numpy as np
from PIL import Image
from .batch import folder,connect,read,sys,Path
from .pixels import selected
from .windows import crop,render

def build(index,notes,prefix):
    dest=folder/notes.stem
    dest.mkdir(exist_ok=False)
    rows=read(index/'index.json')
    db=connect()
    masks={}
    items=[]
    page=None
    for i,word in read(notes).items():
        old,label=rows[int(i)]
        row=db.execute("select * from samples where sample_id=? and annotation_status='pending'",(old,)).fetchone()
        if not row or row['character_label']!=label:raise ValueError(old)
        if page!=row['page_id']:
            page=row['page_id']
            im=Image.open(row['image_path']).convert('L')
        a,b,c,d=json.loads(row['bounding_box'])
        m=selected(db,old,np.asarray(im.crop((a,b,c,d)))<155)
        size=[c-a,d-b]
        for j,char,(x,y,X,Y),t in crop(m,[0,0,*size],size,word):
            if char=='?':continue
            key=f'{page}_{prefix}{int(i):04d}_{j}'
            items.append([key,[x+a,y+b,X+a,Y+b],char])
            masks[key]=t
    db.close()
    render(dest,items,masks)

if __name__=='__main__':build(folder/sys.argv[1],Path(sys.argv[2]),sys.argv[3])
