"""Failure-only local connected-fragment warm starts around violated residues."""
import numpy as np,time
from scipy.optimize import minimize
from inner_feasible_solver import FeasiblePoint
from feasibility_restore import FeasibilityRestoreMixin

class FragmentRecoveryMixin(FeasibilityRestoreMixin):
 def geometric(self,x,anchor=None):
  try:return super().geometric(x,anchor)
  except RuntimeError as e:
   if str(e)!='FEASIBILITY_RESTORE_INFEASIBLE':raise
   failed=e.last_y.copy();prior=e.receipt
  anchor=np.asarray(x,float).copy() if anchor is None else anchor.copy()
  self._initializing_base=True
  warm_start_error=None
  try:init_xyz,base=self.base_geometry(x,anchor)
  except RuntimeError as error:
   if not str(error).startswith('FRAGMENT_GEOMETRY_INFEASIBLE:'):raise
   warm_start_error=str(error);init_xyz=failed.copy();base={'unavailable':warm_start_error}
  finally:self._initializing_base=False
  attempts=[];budget=16.
  # Restart the feasibility objective from the base geometric initialization.
  seeds=[('base_geometric_start' if warm_start_error is None else 'failed_iterate_after_base_start_rejected',init_xyz,[])]
  # When a stationary peptide/steric branch is trapped, use ONLY short connected
  # residue fragments around actual violations as alternative initial guesses.
  g=self.geometry;bad=set();d=np.linalg.norm(failed[g.bonds[:,0]]-failed[g.bonds[:,1]],axis=1)
  bad.update(g.bonds[abs(d-g.lengths)>g.bt*g.lengths].ravel().tolist())
  bad.update(g.angles[abs(g.angle_values(failed)[0]-g.theta)>g.at].ravel().tolist())
  pairs=self.pairs(failed)
  if len(pairs):
   i,j=pairs.T;dist=np.linalg.norm(failed[i]-failed[j],axis=1);bad.update(pairs[dist<self.hard_r[i,j]].ravel().tolist())
  centers=sorted(set(int(self.resids[i]) for i in bad));resgraph={int(k):set() for k in np.unique(self.resids)}
  for a,b in g.bonds:
   ra,rb=int(self.resids[a]),int(self.resids[b])
   if ra!=rb:resgraph[ra].add(rb);resgraph[rb].add(ra)
  for radius in [1,2]:
   y=init_xyz.copy();used=set()
   for c in centers:
    group={c};front={c}
    for _ in range(radius):front={v for u in front for v in resgraph[u]}-group;group.update(front)
    # Each fragment is connected and at most five residues; never a whole chain.
    if len(group)>5 or group & used:continue
    ix=np.flatnonzero(np.isin(self.resids,list(group)))
    if len(ix)<3:continue
    a=self.observed[ix];b=y[ix];ac=a.mean(0);bc=b.mean(0);u,_,vh=np.linalg.svd((a-ac).T@(b-bc));fix=np.eye(3);fix[-1,-1]=np.linalg.det(u@vh);y[ix]=(a-ac)@(u@fix@vh)+bc;used.update(group)
   if used:seeds.append((f'local_connected_fragment_radius_{radius}',y,sorted(used)))
  for name,y,residues in seeds:
   delta=y-anchor;length=np.linalg.norm(delta,axis=1);y=anchor+delta*np.minimum(1.,budget/np.maximum(length,1e-12))[:,None]
   calls=0;iterations=0;start=time.monotonic()
   def fun(flat):
    nonlocal calls
    calls+=1;z=flat.reshape(-1,3);v,grad=self.objective(z,anchor,budget);delta=z-anchor
    return v-.0001*float((delta*delta).sum()),(grad-.0002*delta).ravel()
   def callback(flat):
    nonlocal iterations
    iterations+=1;z=flat.reshape(-1,3);q=self.geometry.quality(z)
    if q['passed'] and np.linalg.norm(z-anchor,axis=1).max()<=budget-1e-5:raise FeasiblePoint(z)
   try:
    result=minimize(fun,y.ravel(),jac=True,method='L-BFGS-B',callback=callback,options=dict(maxiter=3000,maxls=30,ftol=1e-14,gtol=1e-8,maxcor=16));y=result.x.reshape(-1,3);iterations=int(result.nit);termination=str(result.message)
   except FeasiblePoint as result:y=result.x;termination='hard_feasible'
   delta=y-anchor;length=np.linalg.norm(delta,axis=1);y=anchor+delta*np.minimum(1.,budget/np.maximum(length,1e-12))[:,None];q=self.geometry.quality(y)
   attempts.append(dict(start=name,fragment_residues=residues,iterations=iterations,calls=calls,seconds=time.monotonic()-start,termination=termination,after=q))
   record=dict(method='failure_only_local_fragment_recovery',prior_failure=prior,base_start_error=warm_start_error,attempts=attempts,thresholds_changed=False,budget_A=budget,max_move_A=float(np.linalg.norm(y-anchor,axis=1).max()))
   if q['passed']:return y,dict(attempts=[],budget_A=budget,max_move_A=record['max_move_A'],recovery=record)
  error=RuntimeError('FRAGMENT_RECOVERY_INFEASIBLE');error.receipt=record;error.last_y=y.copy();raise error
