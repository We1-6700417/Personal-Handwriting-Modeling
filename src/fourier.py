"""Complex Fourier series on one closed contour, including negative orders."""
import numpy as np

N=128
ORDERS=(2,4,8,16,32)
freq=np.abs(np.fft.fftfreq(N)*N)

def reconstruct(c,k):
    return np.fft.ifft(np.where(freq<=k,c,0))*N

def describe(points):
    z=points[:,0]+1j*points[:,1]
    z=np.r_[z,z[0]]
    s=np.r_[0,np.cumsum(np.abs(np.diff(z)))]
    if s[-1]==0: raise ValueError('point contour')
    z=np.interp(np.arange(N)*s[-1]/N,s,z)
    center=z.mean()
    scale=np.sqrt(np.mean(abs(z-center)**2))
    u=(z-center)/scale
    c=np.fft.fft(u)/N
    energy=abs(c)**2
    stats=dict(low=energy[(freq>0)&(freq<=4)].sum(),
               mid=energy[(freq>4)&(freq<=12)].sum(),high=energy[freq>12].sum())
    for k in ORDERS:
        stats[f'rmse{k}']=np.sqrt(np.mean(abs(reconstruct(c,k)-u)**2))
    return c,center,scale,stats
