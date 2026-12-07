"""JIT-accelerated coupled geometric constraint solver with per-angle bounds."""
import numpy as np,time
from numba import njit

@njit(cache=True, fastmath=False)
def scatter_add(g, ids, values):
    for i in range(len(ids)):
        for j in range(3):
            g[ids[i],j] += values[i,j]

@njit(cache=True, fastmath=False)
def cross3(a,b):
    out=np.empty_like(a)
    for i in range(len(a)):
        out[i,0]=a[i,1]*b[i,2]-a[i,2]*b[i,1]
        out[i,1]=a[i,2]*b[i,0]-a[i,0]*b[i,2]
        out[i,2]=a[i,0]*b[i,1]-a[i,1]*b[i,0]
    return out

from scipy.optimize import minimize

class FastCoupledMixin:
    def coupled(self,x,anchor,budget):
     geo=self.geometry;calls=0;start=time.monotonic()
     inner=np.minimum(.14,np.maximum(geo.at-.01,geo.at*.5))
     angle_lower=geo.theta-inner;angle_upper=geo.theta+inner
     bond_lower=geo.lengths*.89;bond_upper=geo.lengths*1.11
     def fun(flat):
      nonlocal calls
      calls+=1;y=flat.reshape(-1,3);g=np.zeros_like(y);delta=y-anchor
      value=.0001*float((delta*delta).sum());g+=.0002*delta
      a,b=geo.bonds.T;v=y[a]-y[b];d=np.maximum(np.linalg.norm(v,axis=1),1e-12)
      error=d-np.clip(d,bond_lower,bond_upper)
      value+=float(error@error);gg=2*error[:,None]*v/d[:,None];scatter_add(g,a,gg);scatter_add(g,b,-gg)
      angles,un,vn,ru,rv,co=geo.angle_values(y);err=angles-np.clip(angles,angle_lower,angle_upper)
      value+=float(err@err);si=np.sqrt(np.maximum(1-co*co,1e-12))
      ga=(co[:,None]*un-vn)/(ru*si)[:,None];gc=(co[:,None]*vn-un)/(rv*si)[:,None];gb=-ga-gc
      for idx,gg in zip(geo.angles.T,(ga,gb,gc)):scatter_add(g,idx,2*err[:,None]*gg)
      pairs=geo.bad_clashes(y)
      if len(pairs):
       a,b=pairs.T;v=y[a]-y[b];d=np.maximum(np.linalg.norm(v,axis=1),1e-10);err=d-1.09
       value+=float(err@err);gg=2*err[:,None]*v/d[:,None];scatter_add(g,a,gg);scatter_add(g,b,-gg)
      a,b,c,d=self.chiral.T;u=y[b]-y[a];v=y[c]-y[a];w=y[d]-y[a]
      vol=np.einsum('ij,ij->i',cross3(u,v),w);err=np.minimum(vol*self.sign-self.minvolume-.01,0)
      value+=float(err@err)
      gb=cross3(v,w);gc=cross3(w,u);gd=cross3(u,v);ga=-gb-gc-gd
      for idx,gg in zip((a,b,c,d),(ga,gb,gc,gd)):scatter_add(g,idx,2*(err*self.sign)[:,None]*gg)
      # Envelope derivative of least-squares best-fit base plane; invariant to rigid motion.
      for ix in getattr(self,'base_groups',[]):
       a=y[ix]-y[ix].mean(0);_,_,v=np.linalg.svd(a,full_matrices=False);normal=v[-1];distance=a@normal
       value+=2.*float(distance@distance);scatter_add(g,ix,4.*distance[:,None]*normal)
      length=np.maximum(np.linalg.norm(delta,axis=1),1e-10);over=np.maximum(length-(budget-.0001),0)
      value+=100.*float(over@over);g+=200*over[:,None]*delta/length[:,None]
      return value,g.ravel()
     res=minimize(fun,x.ravel(),jac=True,method='L-BFGS-B',options=dict(maxiter=500,maxls=30,ftol=1e-13,gtol=1e-7,maxcor=12))
     y=res.x.reshape(-1,3);delta=y-anchor;length=np.linalg.norm(delta,axis=1)
     y=anchor+delta*np.minimum(1.,budget/np.maximum(length,1e-12))[:,None]
     return y,dict(method='coupled_hinge_constraints',iterations=int(res.nit),evaluations=calls,seconds=time.monotonic()-start,optimizer_success=bool(res.success),after=geo.quality(y),budget_A=budget)

