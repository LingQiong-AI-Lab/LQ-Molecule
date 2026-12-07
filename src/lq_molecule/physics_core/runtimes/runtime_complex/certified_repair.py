"""Geometry-first inference repair; targets use FF and observed 0 ns only.

No reference MD is read here. Hard failure is explicit, never sample replacement.
Hydrogen repulsion is a numerical preparation objective, not physical energy.
"""
import time
import numpy as np
import torch
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from repair import RestrainedRepair, RepairConfig
from adaptive_repair import ObservedProjector

class CertifiedRepair(RestrainedRepair):
 def __init__(self,bundle):
  super().__init__(bundle,RepairConfig(hydrogen_iterations=0,bonded_iterations=0,full_iterations=0,heavy_restraint_eV_A2=100.))
  self.geometry=ObservedProjector(bundle)
  self.geometry.max_sweeps=500
  self.hmask=np.zeros(len(self.data['atomic_numbers']),bool);self.hmask[self.h]=True
  self.parent=np.array([self.completion.parent[int(h)] for h in self.h])
  self.hlength=np.linalg.norm(self.data['reference_A'][self.h]-self.data['reference_A'][self.parent],axis=1)
  self.ff_bonds=self.overlap_relaxer.bonds

 def geometric(self,x,anchor=None):
  anchor=np.asarray(x,float).copy() if anchor is None else anchor.copy()
  y=np.asarray(x,float).copy();attempts=[]
  for budget in [.15,.5,2.,4.]:
   self.geometry.budget=budget
   y,r=self.geometry.project(y,anchor)
   attempts.append(r)
   if r['after']['passed']:break
  if not r['after']['passed']:
   raise RuntimeError('HEAVY_GEOMETRY_INFEASIBLE:'+str(r['after']))
  return y,dict(attempts=attempts,budget_A=budget,max_move_A=float(np.linalg.norm(y-anchor,axis=1).max()))

 def hydrogen_prepare(self,full):
  # Heavy atoms stay exactly fixed. H bond lengths and bonded angles resist
  # collapse while finite repulsion removes initial singular force evaluations.
  original=full.copy();b=self.overlap_relaxer.bonds;l=self.overlap_relaxer.lengths
  a=self.overlap_relaxer.angles;t=self.overlap_relaxer.theta
  hb=self.hmask[b].any(1);ha=self.hmask[a].any(1);b=b[hb];l=l[hb];a=a[ha];t=t[ha]
  calls=0
  def objective(v):
   nonlocal calls
   calls+=1;x=original.copy();x[self.h]=v.reshape(-1,3);g=np.zeros_like(x);e=0.
   u=x[b[:,0]]-x[b[:,1]];d=np.maximum(np.linalg.norm(u,axis=1),1e-10);err=d-l
   e+=100.*float(err@err);z=200.*err[:,None]*u/d[:,None]
   np.add.at(g,b[:,0],z);np.add.at(g,b[:,1],-z)
   i,j,k=a.T;u=x[i]-x[j];v1=x[k]-x[j];ru=np.maximum(np.linalg.norm(u,axis=1),1e-10);rv=np.maximum(np.linalg.norm(v1,axis=1),1e-10)
   un=u/ru[:,None];vn=v1/rv[:,None];co=np.clip((un*vn).sum(1),-1+1e-9,1-1e-9);si=np.sqrt(1-co*co)
   err=np.arccos(co)-t;e+=2.*float(err@err)
   ga=(co[:,None]*un-vn)/(ru*si)[:,None];gc=(co[:,None]*vn-un)/(rv*si)[:,None];gb=-ga-gc
   for idx,gg in [(i,ga),(j,gb),(k,gc)]:np.add.at(g,idx,4*err[:,None]*gg)
   pairs=np.asarray([p for p in sorted(cKDTree(x).query_pairs(.95)) if p not in self.excluded and self.hmask[list(p)].any()],int).reshape(-1,2)
   if len(pairs):
    i,j=pairs.T;u=x[i]-x[j];d=np.maximum(np.linalg.norm(u,axis=1),1e-10);err=d-.95
    e+=100.*float(err@err);z=200*err[:,None]*u/d[:,None];np.add.at(g,i,z);np.add.at(g,j,-z)
   return e,g[self.h].ravel()
  before,_=objective(original[self.h].ravel())
  res=minimize(objective,original[self.h].ravel(),jac=True,method='L-BFGS-B',options=dict(maxiter=100,maxls=15,ftol=1e-8,gtol=1e-3,maxcor=8))
  x=original.copy();x[self.h]=res.x.reshape(-1,3)
  if self.close_contacts(x):raise RuntimeError('HYDROGEN_PREPARATION_UNRESOLVED:'+str(self.close_contacts(x)))
  return x,dict(auxiliary_only=True,evaluations=calls,iterations=int(res.nit),objective_before=before,objective_after=float(res.fun),max_h_bond_relative_error=float(np.max(abs(np.linalg.norm(x[self.h]-x[self.parent],axis=1)-self.hlength)/self.hlength)))

 def project_certified(self,x,physical=True):
  start=time.monotonic();ncall=self.calls;anchor=np.asarray(x,float)
  if not physical:
   # Noisy intermediate EDM states need not be feasible clean conformers.
   # A bounded partial correction is explicit; only final outputs are certified.
   self.geometry.budget=.15;previous=self.geometry.max_sweeps;self.geometry.max_sweeps=40
   try:y,partial=self.geometry.project(anchor)
   finally:self.geometry.max_sweeps=previous
   return y,dict(projection_applied=True,energy_evaluated=False,intermediate_only=True,fully_feasible=partial['after']['passed'],geometry=partial,chosen_heavy_budget_A=.15,max_move_A=partial['max_move_A'],evaluations=0,seconds=time.monotonic()-start)
  y,geometry=self.geometric(anchor)
  full=self.completion(torch.tensor(y,dtype=torch.float64)).numpy()
  full,hreceipt=self.hydrogen_prepare(full)
  before,grad=self.evaluate(full,verify=True)
  if not np.isfinite(before):raise RuntimeError('NONFINITE_INITIAL_REAL_ENERGY')
  # A short physical step. Keep a single original-proposal displacement budget.
  self.config.max_atom_move_A=geometry['budget_A'];initial=full.copy()
  def fun(v):return_tuple=self.regularized(v.reshape(-1,3),y,7);return return_tuple[0],return_tuple[1].ravel()
  res=minimize(fun,initial.ravel(),jac=True,method='L-BFGS-B',options=dict(maxiter=6,maxls=10,ftol=1e-7,gtol=1e-2,maxcor=5))
  proposed=res.x.reshape(-1,3);accepted=False
  for fraction in [1.,.5,.25,.125,0.]:
   candidate=initial+fraction*(proposed-initial)
   if np.linalg.norm(candidate[self.heavy]-anchor,axis=1).max()>geometry['budget_A']+1e-8:continue
   if not self.geometry.quality(candidate[self.heavy])['passed']:continue
   energy,gradient=self.evaluate(candidate,verify=True)
   if np.isfinite(energy) and energy<=before+1e-8:
    full=candidate;after=energy;grad=gradient;accepted=fraction>0;break
  else:raise RuntimeError('NO_VALID_PHYSICAL_CANDIDATE')
  self.last_full=full.copy();out=full[self.heavy].copy()
  assert self.geometry.quality(out)['passed'] and np.isfinite(grad).all()
  return out,dict(projection_applied=True,energy_evaluated=True,method='geometry_first_shortFF',geometry=geometry,hydrogen_preparation=hreceipt,
   physical_step_accepted=accepted,energy_before_eV=before,energy_eV=after,max_force_component_eV_A=float(abs(grad).max()),
   chosen_heavy_budget_A=geometry['budget_A'],max_move_A=float(np.linalg.norm(out-anchor,axis=1).max()),evaluations=self.calls-ncall,seconds=time.monotonic()-start)
