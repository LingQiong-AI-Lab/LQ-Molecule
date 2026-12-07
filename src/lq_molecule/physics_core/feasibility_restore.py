"""Failure-only feasible-point restoration within the 16 A proposal trust region."""
import time
import numpy as np
from scipy.optimize import minimize
from inner_feasible_solver import FeasiblePoint

class FeasibilityRestoreMixin:
 def coupled(self,x,anchor,budget):
  y,r=super().coupled(x,anchor,budget);self._last_coupled_y=y.copy();return y,r
 def geometric(self,x,anchor=None):
  self._last_coupled_y=None
  try:return super().geometric(x,anchor)
  except RuntimeError as error:
   if not (str(error)=='INNER_JOINT_INFEASIBLE' or str(error).startswith('FRAGMENT_GEOMETRY_INFEASIBLE:')):raise
   original_error=str(error);prior=getattr(error,'receipt',{})
   y=getattr(error,'last_y',None)
   if y is None:y=self._last_coupled_y
   if y is None:y=np.asarray(x,float).copy() # failure-only feasible search starts from the unchanged proposal
  anchor=np.asarray(x,float).copy() if anchor is None else anchor.copy();budget=16.;attempts=[]
  last=y.copy()
  for mode in ['last_iterate','local_fragment_last','local_fragment_proposal']:
   residues=[]
   if mode=='local_fragment_last':y,residues=self.fragment_seed(last)
   elif mode=='local_fragment_proposal':y,residues=self.fragment_seed(anchor)
   d=y-anchor;l=np.linalg.norm(d,axis=1);y=anchor+d*np.minimum(1.,budget/np.maximum(l,1e-12))[:,None]
   calls=0;iterations=0;start=time.monotonic()
   def fun(flat):
    nonlocal calls
    calls+=1;z=flat.reshape(-1,3);v,g=self.objective(z,anchor,budget);d=z-anchor
    # Remove only the soft displacement preference, not the displacement bound.
    v-=.0001*float((d*d).sum());g-=.0002*d
    return v,g.ravel()
   def callback(flat):
    nonlocal iterations
    iterations+=1;z=flat.reshape(-1,3)
    if np.linalg.norm(z-anchor,axis=1).max()>budget-1e-5:return
    q=self.geometry.quality(z)
    if q['passed'] and q['max_pair_LJ_kJmol']<=90.+1e-5 and (q['max_peptide_planar_deviation_deg'] or 0.)<=40.+1e-6:raise FeasiblePoint(z)
   early=False
   try:
    res=minimize(fun,y.ravel(),jac=True,method='L-BFGS-B',callback=callback,options=dict(maxiter=3000,maxls=30,ftol=1e-14,gtol=1e-8,maxcor=16))
    y=res.x.reshape(-1,3);iterations=int(res.nit);termination=str(res.message)
   except FeasiblePoint as res:y=res.x;early=True;termination='inner_feasible'
   d=y-anchor;l=np.linalg.norm(d,axis=1);y=anchor+d*np.minimum(1.,budget/np.maximum(l,1e-12))[:,None]
   q=self.geometry.quality(y);last=y.copy()
   attempts.append(dict(start=mode,fragment_seed_resids=residues,iterations=iterations,calls=calls,seconds=time.monotonic()-start,early_feasible=early,termination=termination,after=q))
   record=dict(method='failure_only_feasibility_restore',original_error=original_error,original_attempts=prior,attempts=attempts,budget_A=budget,max_move_A=float(np.linalg.norm(y-anchor,axis=1).max()),soft_anchor_preference_removed_only_in_recovery=True,thresholds_changed=False,original_proposal_anchor=True)
   if q['passed']:return y,dict(attempts=[],budget_A=budget,max_move_A=record['max_move_A'],recovery=record)
  error=RuntimeError('FEASIBILITY_RESTORE_INFEASIBLE');error.receipt=record;error.last_y=y.copy();raise error
