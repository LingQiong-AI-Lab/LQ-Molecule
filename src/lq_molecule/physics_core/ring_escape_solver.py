"""Failure-only deterministic ring-normal translation warm starts for entangled cyclic groups."""
import time
import numpy as np
from scipy.optimize import minimize
from inner_feasible_solver import FeasiblePoint
from fragment_recovery import FragmentRecoveryMixin

class RingEscapeMixin(FragmentRecoveryMixin):
 def ring_groups(self):
  if hasattr(self,'_escape_rings'):return self._escape_rings
  # An edge belongs to a cycle iff removing it leaves its endpoints connected.
  # Search within each residue; this covers molecular rings without assuming
  # atom names, aromaticity labels, or a particular ligand parameterization.
  g=self.geometry;adj={i:set() for i in range(len(self.heavy))}
  for a,b in g.bonds:
   if self.resids[a]==self.resids[b]:adj[int(a)].add(int(b));adj[int(b)].add(int(a))
  ringadj={}
  for a in adj:
   for b in adj[a]:
    if b<a:continue
    seen={a};todo=[a]
    while todo and b not in seen:
     u=todo.pop()
     for v in adj[u]:
      if (u==a and v==b) or (u==b and v==a) or v in seen:continue
      seen.add(v);todo.append(v)
    if b in seen:ringadj.setdefault(a,set()).add(b);ringadj.setdefault(b,set()).add(a)
  groups=[];seen=set()
  for a in sorted(ringadj):
   if a in seen:continue
   component={a};todo=[a];seen.add(a)
   while todo:
    u=todo.pop()
    for v in ringadj[u]-seen:seen.add(v);component.add(v);todo.append(v)
   if len(component)>=3:groups.append(np.array(sorted(component),dtype=int))
  self._escape_rings=groups;return groups
 def escape(self,anchor,failed):
  budget=16.;g=self.geometry;pairs=self.pairs(failed);bad=set()
  if len(pairs):
   i,j=pairs.T;bad.update(pairs[np.linalg.norm(failed[i]-failed[j],axis=1)<self.hard_r[i,j]].ravel().tolist())
  d=np.linalg.norm(failed[g.bonds[:,0]]-failed[g.bonds[:,1]],axis=1)
  bad.update(g.bonds[abs(d-g.lengths)>g.bt*g.lengths].ravel().tolist())
  rings=[ix for ix in self.ring_groups() if set(ix)&bad]
  records=[]
  # Use all implicated ring residues together; individual translations are also
  # considered if several independent rings were implicated.
  groups=[]
  for ix in rings:
   resid=int(self.resids[ix[0]])
   if any(resid==v[0] for v in groups):continue
   centered=failed[ix]-failed[ix].mean(0);_,_,vh=np.linalg.svd(centered,full_matrices=False)
   groups.append((resid,np.flatnonzero(self.resids==resid),vh[-1]))
  seeds=[]
  for distance in [3.,-3.,5.,-5.,7.,-7.]:
   if groups:
    y=failed.copy()
    for resid,ix,normal in groups:y[ix]+=distance*normal
    seeds.append((f'ring_residue_normal_{distance:+g}',y,[v[0] for v in groups]))
  if len(groups)>1:
   for resid,ix,normal in groups[:4]:
    for distance in [4.,-4.]:
     y=failed.copy();y[ix]+=distance*normal;seeds.append((f'single_ring_{resid}_{distance:+g}',y,[resid]))
  for name,y,residues in seeds:
   delta=y-anchor;length=np.linalg.norm(delta,axis=1);y=anchor+delta*np.minimum(1.,budget/np.maximum(length,1e-12))[:,None]
   start=time.monotonic();calls=0;nit=0
   def fun(flat):
    nonlocal calls
    calls+=1;z=flat.reshape(-1,3);v,grad=self.objective(z,anchor,budget);dd=z-anchor
    return v-.0001*float((dd*dd).sum()),(grad-.0002*dd).ravel()
   def callback(flat):
    nonlocal nit
    nit+=1;z=flat.reshape(-1,3)
    if np.linalg.norm(z-anchor,axis=1).max()<=budget-1e-5 and self.geometry.quality(z)['passed']:raise FeasiblePoint(z)
   try:
    res=minimize(fun,y.ravel(),jac=True,method='L-BFGS-B',callback=callback,options=dict(maxiter=3000,maxls=30,ftol=1e-14,gtol=1e-8,maxcor=16));y=res.x.reshape(-1,3);termination=str(res.message)
   except FeasiblePoint as res:y=res.x;termination='hard_feasible'
   delta=y-anchor;length=np.linalg.norm(delta,axis=1);y=anchor+delta*np.minimum(1.,budget/np.maximum(length,1e-12))[:,None];q=self.geometry.quality(y)
   records.append(dict(start=name,residues=residues,iterations=nit,calls=calls,seconds=time.monotonic()-start,termination=termination,after=q))
   if q['passed']:return y,records
  error=RuntimeError('RING_ESCAPE_INFEASIBLE');error.receipt=dict(ring_groups=[x.tolist() for x in rings],attempts=records);error.last_y=failed.copy();raise error
 def geometric(self,x,anchor=None):
  try:return super().geometric(x,anchor)
  except RuntimeError as error:
   if str(error)!='FRAGMENT_RECOVERY_INFEASIBLE':raise
   failed=error.last_y.copy();prior=error.receipt
  anchor=np.asarray(x,float).copy() if anchor is None else anchor.copy()
  y,attempts=self.escape(anchor,failed)
  move=float(np.linalg.norm(y-anchor,axis=1).max())
  return y,dict(attempts=[],budget_A=16.,max_move_A=move,recovery=dict(method='failure_only_ring_escape',prior_failure=prior,attempts=attempts,thresholds_changed=False,budget_A=16.,max_move_A=move,initial_guess_only=True))

RecoveryMixin = RingEscapeMixin
