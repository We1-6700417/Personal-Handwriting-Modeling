"""Coordinate order follows the graph traversal, not writing direction."""
import numpy as np
from scipy.ndimage import gaussian_filter1d

SIGMA=1.5
MIN_LENGTH=12

def resample(p,closed):
    s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]
    t=np.linspace(0,s[-1],int(np.ceil(s[-1]))+int(not closed),endpoint=not closed)
    return np.stack([np.interp(t,s,v) for v in p.T],axis=1),t

def derivative(p,h,closed):
    if closed:return (np.roll(p,-1,axis=0)-np.roll(p,1,axis=0))/(2*h)
    return np.gradient(p,h,axis=0,edge_order=2)

def curve(path):
    closed=np.array_equal(path[0],path[-1])
    a,s=resample(path,closed)
    if np.linalg.norm(np.diff(path,axis=0),axis=1).sum()<MIN_LENGTH:return None
    a=gaussian_filter1d(a,SIGMA,axis=0,mode='wrap' if closed else 'nearest')
    b,s=resample(np.vstack([a,a[0]]) if closed else a,closed)
    if len(s)<MIN_LENGTH:return None
    v=derivative(b,s[1],closed)
    w=derivative(v,s[1],closed)
    speed=np.linalg.norm(v,axis=1)
    if speed.min()<.2:return None
    T=v/speed[:,None]
    normal=np.c_[-T[:,1],T[:,0]]
    k=(v[:,0]*w[:,1]-v[:,1]*w[:,0])/speed**3
    theta=np.unwrap(np.arctan2(T[:,1],T[:,0]))
    sl=slice(None) if closed else slice(3,-3)
    return np.column_stack([s,b,T,normal,k,theta])[sl]
