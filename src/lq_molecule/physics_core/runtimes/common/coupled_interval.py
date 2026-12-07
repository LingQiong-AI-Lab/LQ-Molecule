"""Coupled geometric constraint solver with per-angle tolerance bounds."""
import numpy as np,time
from scipy.optimize import minimize

class IntervalCoupledMixin:
    def coupled(self,x,anchor,budget):
     geo=self.geometry;calls=0;start=time.monotonic()
     def fun(flat):
      nonlocal calls
      calls+=1;y=flat.reshape(-1,3);g=np.zeros_like(y);delta=y-anchor
      value=.0001*float((delta*delta).sum());g+=.0002*delta
      a,b=geo.bonds.T;v=y[a]-y[b];d=np.maximum(np.linalg.norm(v,axis=1),1e-12)
      error=d-np.clip(d,geo.lengths*.89,geo.lengths*1.11)
      value+=float(error@error);gg=2*error[:,None]*v/d[:,None];np.add.at(g,a,gg);np.add.at(g,b,-gg)
      angles,un,vn,ru,rv,co=geo.angle_values(y);inner=np.minimum(.14,np.maximum(geo.at-.01,geo.at*.5));err=angles-np.clip(angles,geo.theta-inner,geo.theta+inner)
      value+=float(err@err);si=np.sqrt(np.maximum(1-co*co,1e-12))
      ga=(co[:,None]*un-vn)/(ru*si)[:,None];gc=(co[:,None]*vn-un)/(rv*si)[:,None];gb=-ga-gc
      for idx,gg in zip(geo.angles.T,(ga,gb,gc)):np.add.at(g,idx,2*err[:,None]*gg)
      pairs=geo.bad_clashes(y)
      if len(pairs):
       a,b=pairs.T;v=y[a]-y[b];d=np.maximum(np.linalg.norm(v,axis=1),1e-10);err=d-1.09
       value+=float(err@err);gg=2*err[:,None]*v/d[:,None];np.add.at(g,a,gg);np.add.at(g,b,-gg)
      a,b,c,d=self.chiral.T;u=y[b]-y[a];v=y[c]-y[a];w=y[d]-y[a]
      vol=np.einsum('ij,ij->i',np.cross(u,v),w);err=np.minimum(vol*self.sign-self.minvolume-.01,0)
      value+=float(err@err)
      gb=np.cross(v,w);gc=np.cross(w,u);gd=np.cross(u,v);ga=-gb-gc-gd
      for idx,gg in zip((a,b,c,d),(ga,gb,gc,gd)):np.add.at(g,idx,2*(err*self.sign)[:,None]*gg)
      # Envelope derivative of least-squares best-fit base plane; invariant to rigid motion.
      for ix in getattr(self,'base_groups',[]):
       a=y[ix]-y[ix].mean(0);_,_,v=np.linalg.svd(a,full_matrices=False);normal=v[-1];distance=a@normal
       value+=2.*float(distance@distance);np.add.at(g,ix,4.*distance[:,None]*normal)
      length=np.maximum(np.linalg.norm(delta,axis=1),1e-10);over=np.maximum(length-(budget-.0001),0)
      value+=100.*float(over@over);g+=200*over[:,None]*delta/length[:,None]
      return value,g.ravel()
     res=minimize(fun,x.ravel(),jac=True,method='L-BFGS-B',options=dict(maxiter=500,maxls=30,ftol=1e-13,gtol=1e-7,maxcor=12))
     y=res.x.reshape(-1,3);delta=y-anchor;length=np.linalg.norm(delta,axis=1)
     y=anchor+delta*np.minimum(1.,budget/np.maximum(length,1e-12))[:,None]
     return y,dict(method='coupled_hinge_constraints',iterations=int(res.nit),evaluations=calls,seconds=time.monotonic()-start,optimizer_success=bool(res.success),after=geo.quality(y),budget_A=budget)

