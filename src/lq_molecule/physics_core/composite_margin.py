"""Reserve the measured final soft move inside the existing 16 A total bound.

No change to physical thresholds or denoising schedule. The internal strict
radius is conservative: ||strict-soft|| + ||soft-original|| <= 16 A.
"""
import numpy as np
from scipy.optimize import minimize
from inner_feasible_solver import FeasiblePoint
class CompositeMarginMixin:
 def objective(self,y,anchor,budget):
  value,g=super().objective(y,anchor,budget)
  cap=getattr(self,'_composite_cap',16.)
  if cap<16.:
   delta=y-anchor;length=np.maximum(np.linalg.norm(delta,axis=1),1e-12);over=np.maximum(length-(cap-1e-4),0.)
   value+=100.*float(over@over);g+=200.*over[:,None]*delta/length[:,None]
  return value,g
 def geometric(self,x,anchor=None):
  anchor=np.asarray(x,float).copy() if anchor is None else anchor.copy()
  y,r=super().geometric(x,anchor);cap=getattr(self,'_composite_cap',16.)
  if cap>=16.:return y,r
  if np.linalg.norm(y-anchor,axis=1).max()<=cap-1e-5:
   r['budget_A']=min(r['budget_A'],cap);r['composite_reserved_strict_radius_A']=cap;return y,r
  records=[]
  seeds=[('joint_result',y),('local_fragment_result',self.fragment_seed(y)[0]),('local_fragment_proposal',self.fragment_seed(anchor)[0])]
  for name,seed in seeds:
   delta=seed-anchor;length=np.linalg.norm(delta,axis=1);seed=anchor+delta*np.minimum(1.,(cap-1e-4)/np.maximum(length,1e-12))[:,None]
   calls=0
   def fun(flat):
    nonlocal calls
    calls+=1;z=flat.reshape(-1,3);v,g=self.objective(z,anchor,cap);d=z-anchor
    return v-.0001*float((d*d).sum()),(g-.0002*d).ravel()
   def callback(flat):
    z=flat.reshape(-1,3)
    if np.linalg.norm(z-anchor,axis=1).max()<=cap-1e-5 and self.geometry.quality(z)['passed']:raise FeasiblePoint(z)
   try:
    res=minimize(fun,seed.ravel(),jac=True,method='L-BFGS-B',callback=callback,options=dict(maxiter=3000,maxls=30,ftol=1e-14,gtol=1e-8,maxcor=16));z=res.x.reshape(-1,3);termination=str(res.message)
   except FeasiblePoint as e:z=e.x;termination='composite_feasible'
   q=self.geometry.quality(z);move=float(np.linalg.norm(z-anchor,axis=1).max());records.append(dict(start=name,quality=q,max_move_A=move,calls=calls,termination=termination))
   if q['passed'] and move<=cap-1e-5:return z,dict(attempts=[],budget_A=cap,max_move_A=move,composite_reserved_strict_radius_A=cap,composite_recovery=dict(original=r,attempts=records))
  error=RuntimeError('COMPOSITE_RESERVED_RADIUS_INFEASIBLE');error.receipt=dict(cap_A=cap,attempts=records);error.last_y=z.copy();raise error
