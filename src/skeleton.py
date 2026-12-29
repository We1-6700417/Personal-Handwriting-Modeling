"""Undirected pixel graph. Never guess the pairing at a junction."""
import numpy as np
from scipy.ndimage import distance_transform_edt
from skimage.morphology import skeletonize

def trace(mask):
    a=np.pad(mask.astype(bool),1)
    sk=skeletonize(a)[1:-1,1:-1]
    dist=distance_transform_edt(a)[1:-1,1:-1]
    graph={tuple(p):set() for p in np.argwhere(sk).tolist()}
    for y,x in graph:
        for dy,dx in [(0,1),(1,0),(1,1),(1,-1)]:
            q=y+dy,x+dx
            if q not in graph: continue
            if dx and dy and ((y,q[1]) in graph or (q[0],x) in graph):continue
            graph[y,x].add(q)
            graph[q].add((y,x))
    seen=set()
    paths=[]
    for start in sorted(graph,key=lambda v:len(graph[v])==2):
        for nxt in sorted(graph[start]):
            if (start,nxt) in seen:continue
            path=[start]
            v=start
            while True:
                seen.update(((v,nxt),(nxt,v)))
                path.append(nxt)
                if nxt==start or len(graph[nxt])!=2:break
                v,nxt=nxt,next(iter(graph[nxt]-{v}))
            paths.append(np.array(path)[:,::-1])
    deg=np.array(list(map(len,graph.values())))
    return dict(endpoints=int(sum(deg==1)),junction_pixels=int(sum(deg>2)),
                isolated=int(sum(deg==0)),branches=len(paths),
                width_px=float(np.median(2*dist[sk]))),paths,sk,dist
