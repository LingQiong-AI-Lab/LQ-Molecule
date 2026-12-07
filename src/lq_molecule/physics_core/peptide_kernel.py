"""Analytic reverse derivative of the original projected-vector dihedral hinge."""
import numpy as np
from numba import njit
@njit(cache=True,fastmath=False)
def peptide_loss_gradient(p):
    grad=np.zeros_like(p);loss=0.
    for i in range(len(p)):
        b0=p[i,0]-p[i,1];b1=p[i,2]-p[i,1];b2=p[i,3]-p[i,2]
        norm=np.sqrt((b1*b1).sum());den=max(norm,1e-12);t=b1/den
        d0=(b0*t).sum();d2=(b2*t).sum();v=b0-d0*t;w=b2-d2*t
        c=(v*w).sum();s=(np.cross(t,v)*w).sum();angle=np.arctan2(s,c)
        absolute=abs(angle);dev=min(absolute,np.pi-absolute);e=max(dev-np.deg2rad(40.),0.)
        loss+=e*e
        if e==0.:continue
        da=2*e*(1. if angle>=0 else -1.)*(1. if absolute<=np.pi/2 else -1.)
        denom=c*c+s*s
        dc=-s/denom*da;ds=c/denom*da
        gv=dc*w+ds*np.cross(w,t);gw=dc*v+ds*np.cross(t,v)
        gt=ds*np.cross(v,w)
        gb0=gv-t*(t*gv).sum();gt-=d0*gv+b0*(t*gv).sum()
        gb2=gw-t*(t*gw).sum();gt-=d2*gw+b2*(t*gw).sum()
        gb1=(gt-t*(t*gt).sum())/den if norm>=1e-12 else gt/den
        grad[i,0]=gb0;grad[i,1]=-gb0-gb1;grad[i,2]=gb1-gb2;grad[i,3]=gb2
    return loss,grad
