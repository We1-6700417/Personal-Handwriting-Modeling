"""Generate review-only hypotheses with vertical 8-connected low-ink seams."""
import numpy as np
from .cuts import cuts

def separate(mask,k):
    h,w=mask.shape
    edges=cuts(mask,k)
    groups=np.ones(mask.shape,int)
    for a,b,c in zip(edges,edges[1:],edges[2:]):
        lo,hi=(a+b)//2+1,(b+c)//2+1
        x=np.arange(lo,hi)
        cost=mask[:,x].astype(float)+mask[:,x-1]+.12*((x-b)*k/w)**2
        back=[]
        for y in range(1,h):
            prev=np.pad(cost[y-1],1,constant_values=np.inf)
            choices=np.stack((prev[:-2]+.01,prev[1:-1],prev[2:]+.01))
            cost[y]+=choices.min(0)
            back.append(choices.argmin(0)-1)
        j=cost[-1].argmin()
        for y in reversed(range(h)):
            groups[y,j+lo:]+=1
            if y:j+=back[y-1][j]
    return groups*mask
