"""Image axes x right, y down. Area is pixel count, perimeter uses boundary centres."""
import cv2
import numpy as np

def measure(mask):
    a=mask.astype(np.uint8)
    y,x=np.nonzero(a)
    if not x.size: raise ValueError('empty mask')
    contours,h=cv2.findContours(a,cv2.RETR_TREE,cv2.CHAIN_APPROX_NONE)
    rings=[]
    for i,c in enumerate(contours):
        j=i
        depth=0
        while h[0,j,3]>=0:
            j=int(h[0,j,3])
            depth+=1
        rings.append((depth,int(h[0,i,3]),c[:,0,:].astype(float)))
    holes=sum(d%2 for d,_,_ in rings)
    p=sum(cv2.arcLength(c,True) for c in contours)
    m=cv2.moments(a,binaryImage=True)
    angle=.5*np.arctan2(2*m['mu11'],m['mu20']-m['mu02'])
    if m['mu20']==m['mu02'] and not m['mu11']: angle=None
    f=dict(area=x.size,perimeter=p,aspect=(np.ptp(x)+1)/(np.ptp(y)+1),
           cx=x.mean(),cy=y.mean(),axis_rad=angle,complexity=p*p/(4*np.pi*x.size),
           components=len(rings)-holes,holes=holes,euler=len(rings)-2*holes)
    f.update({f'hu{i+1}':v for i,v in enumerate(cv2.HuMoments(m).ravel())})
    return f,rings
