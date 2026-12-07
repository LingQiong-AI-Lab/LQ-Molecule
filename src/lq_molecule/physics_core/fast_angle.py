"""Ordered elementwise angle arithmetic; NumPy retains its arccos implementation."""
import numpy as np
from numba import njit

@njit(cache=True, fastmath=False)
def angle_parts(x, ids):
    n=len(ids);un=np.empty((n,3));vn=np.empty((n,3));ru=np.empty(n);rv=np.empty(n);co=np.empty(n)
    for i in range(n):
        for j in range(3):
            un[i,j]=x[ids[i,0],j]-x[ids[i,1],j]
            vn[i,j]=x[ids[i,2],j]-x[ids[i,1],j]
        ru[i]=max(np.sqrt((un[i,0]*un[i,0]+un[i,1]*un[i,1])+un[i,2]*un[i,2]),1e-12)
        rv[i]=max(np.sqrt((vn[i,0]*vn[i,0]+vn[i,1]*vn[i,1])+vn[i,2]*vn[i,2]),1e-12)
        for j in range(3):
            un[i,j]=un[i,j]/ru[i]
            vn[i,j]=vn[i,j]/rv[i]
        c=(un[i,0]*vn[i,0]+un[i,1]*vn[i,1])+un[i,2]*vn[i,2]
        co[i]=min(max(c,-1+1e-10),1-1e-10)
    return un,vn,ru,rv,co

def install_angle_kernel(geo):
    def values(x):
        un,vn,ru,rv,co=angle_parts(x,geo.angles)
        return np.arccos(co),un,vn,ru,rv,co
    # Compile before timed work, never lower numerical precision or enable fastmath.
    original=geo.angle_values
    rng=np.random.default_rng(819)
    x=rng.normal(size=(len(geo.heavy),3))
    assert all(np.array_equal(a,b) for a,b in zip(original(x),values(x)))
    geo.angle_values=values
