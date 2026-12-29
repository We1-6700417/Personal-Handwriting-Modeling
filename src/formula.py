"""Split a visually selected fraction at its strongest near-horizontal rule."""
import numpy as np
from .batch import folder,Path,read,sys,write
from .windows import crop,render

def layers(mask,description):
    if '|' not in description:
        yield mask,description
        return
    top,bottom=description.split('|')
    h,w=mask.shape
    # Score lines by foreground votes within one pixel. Preserve the rule as pending.
    Y,X=np.indices(mask.shape)
    best=-1
    for delta in range(-min(10,w//5),min(10,w//5)+1):
        rise=np.rint(np.arange(w)*delta/w).astype(int)
        votes=np.bincount((Y-rise+10)[mask],minlength=h+21)
        scores=np.convolve(votes,[1,2,1],'same')
        k=scores.argmax()
        if scores[k]>best:
            best=scores[k]
            baseline=k-10+rise
    for t,word in ((mask&(Y<baseline-1),top),(mask&(Y>baseline+1),bottom)):
        if t.any() and word:yield t,word

def extract(mask,text):
    for layer,word in layers(mask,text):
        yy,xx=np.where(layer)
        h,w=mask.shape
        rect=[xx.min(),yy.min(),xx.max()+1,yy.max()+1]
        if rect[2]-rect[0]<len(word)*2:continue
        for _,char,box,t in crop(layer,rect,[w,h],word):
            if char!='?':yield char,box,t

def build(root,source,prefix):
    dest=folder/source.stem
    dest.mkdir(exist_ok=False)
    items=[]
    masks={}
    parents={}
    for n,notes in read(source).items():
        boxes=read(root/f'{n}.json')
        with np.load(root/f'{n}.npz') as src:
            for i,text in notes.items():
                a,b,_,_=boxes[int(i)]
                for j,(c,(x,y,X,Y),m) in enumerate(extract(src[i],text)):
                    sid=f'MESO_{int(n):03d}_{prefix}{int(i):03d}_{j}'
                    items.append([sid,[x+a,y+b,X+a,Y+b],c])
                    masks[sid]=m
                    parents[sid]=[root.name,n,i,text]
    write(dest/'parents.json',parents)
    render(dest,items,masks)

if __name__=='__main__':build(folder/sys.argv[1],Path(sys.argv[2]),sys.argv[3])
