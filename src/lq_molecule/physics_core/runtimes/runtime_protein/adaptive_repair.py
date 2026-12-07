"""Adaptive local hydrogen and heavy-atom relaxation within bounded displacement.

Force-field bonded targets; ligand-angle targets from the already observed
chemistry template at 0 ns (never future MD). Total proposal-anchored budgets
are .15, .5, then 2 A. Every chosen budget and correction is reported.
"""
import time
import numpy as np,torch,openmm as mm
from openmm import unit
from scipy.spatial import cKDTree
from scipy.optimize import minimize
from repair import RestrainedRepair,RepairConfig
from geometry_projector import GeometryProjector

class ObservedProjector(GeometryProjector):
 def __init__(self,bundle):
  super().__init__(bundle,bond_tolerance=.12,angle_tolerance=.15,max_sweeps=240,budget=.15)
  self.forcefield_theta=self.theta.copy()
  self.theta=self.angle_values(self.data['reference_A'][self.heavy])[0]
  inv={int(v):k for k,v in enumerate(self.heavy)};self.zero_excluded=set()
  system=mm.XmlSerializer.deserialize((self.bundle/'complex.xml').read_text())
  for f in system.getForces():
   if isinstance(f,mm.NonbondedForce):
    for k in range(f.getNumExceptions()):
     a,b,q,s,e=f.getExceptionParameters(k)
     if a in inv and b in inv and q.value_in_unit(unit.elementary_charge**2)==0 and e.value_in_unit(unit.kilojoule_per_mole)==0:self.zero_excluded.add(tuple(sorted((inv[a],inv[b]))))
 def bad_clashes(self,x):
  pairs=[]
  for p in sorted(cKDTree(x).query_pairs(self.cd)):
   if p not in self.excluded or (p not in self.zero_excluded and np.linalg.norm(x[p[0]]-x[p[1]])<.65):pairs.append(p)
  return np.asarray(pairs,int).reshape(-1,2)
 def adaptive_project(self,x,anchor):
  attempts=[]
  for budget in [.15,.5,2.]:
   self.budget=budget;y,r=self.project(x,anchor=anchor);r['target_source']='FF_bonds_observed_0ns_ligand_angles';attempts.append(r)
   if r['after']['passed']:break
  return y,dict(attempts=attempts,budget_A=budget,after=r['after'],max_move_A=r['max_move_A'],
   seconds=sum(z['seconds'] for z in attempts),target_source='FF_bonds_observed_0ns_ligand_angles',max_angle_target_vs_FF_rad=float(abs(self.theta-self.forcefield_theta).max()))

class AdaptiveRepair(RestrainedRepair):
 def __init__(self,bundle):
  super().__init__(bundle,RepairConfig(hydrogen_iterations=12,bonded_iterations=12,full_iterations=8,max_atom_move_A=.15))
  self.geometry=ObservedProjector(bundle)
 def project_adaptive(self,x):
  tic=time.monotonic();anchor=np.asarray(x,float);calls=self.calls
  y,physical=super().project(anchor);oldfull=self.last_full.copy();oldenergy,_=self.evaluate(oldfull,verify=True)
  corrected,geometry=self.geometry.adaptive_project(y,anchor)
  # Transport the already relaxed hydrogen orientations with their bonded
  # frames. Rebuilding from the template discarded that work and created H-H
  # overlaps in the first preflight; retain the failed evidence separately.
  full=oldfull.copy();full[self.heavy]=corrected;overlap=None
  def basis(x,a,b,c):
   e1=x[b]-x[a];e1=e1/max(np.linalg.norm(e1),1e-12);e3=np.cross(e1,x[c]-x[a]);n=np.linalg.norm(e3)
   if n<1e-8:raise FloatingPointError('Degenerate transported H frame')
   e3=e3/n;return np.stack([e1,np.cross(e3,e1),e3],axis=1)
  for h,a,b,c,_ in self.completion.frames:
   full[h]=corrected[a]+basis(corrected,a,b,c)@(basis(y,a,b,c).T@(oldfull[h]-y[a]))
  if self.close_contacts(full):
   previous=self.overlap_relaxer.config.heavy_budget_A;self.overlap_relaxer.config.heavy_budget_A=0.
   try:full,overlap=self.overlap_relaxer.repair(full)
   finally:self.overlap_relaxer.config.heavy_budget_A=previous
  initial=full.copy();before,_=self.evaluate(initial,verify=True)
  def fun(v):
   z=initial.copy();z[self.h]=v.reshape(-1,3);e,g=self.evaluate(z);return e,g[self.h].ravel()
  result=minimize(fun,initial[self.h].ravel(),jac=True,method='L-BFGS-B',options=dict(maxiter=8,maxls=10,ftol=1e-7,gtol=1e-2,maxcor=5))
  candidate=initial.copy();candidate[self.h]=result.x.reshape(-1,3);after,grad=self.evaluate(candidate,verify=True)
  if np.isfinite(after) and after<=before+1e-8:full=candidate
  else:after,grad=self.evaluate(full,verify=True)
  assert np.isfinite(after) and np.isfinite(grad).all() and not self.close_contacts(full)
  maxmove=float(np.linalg.norm(corrected-anchor,axis=1).max());assert maxmove<=geometry['budget_A']+1e-8
  self.last_full=full.copy()
  return corrected,dict(projection_applied=True,energy_evaluated=True,method='shortFF_adaptive_observed_geometry',physical=physical,geometry=geometry,
   final_geometry=self.geometry.quality(corrected),pre_relax=overlap,chosen_heavy_budget_A=geometry['budget_A'],
   energy_before_geometry_eV=oldenergy,energy_eV=after,geometry_energy_delta_eV=after-oldenergy,max_force_component_eV_A=float(abs(grad).max()),
   max_move_A=maxmove,evaluations=self.calls-calls,seconds=time.monotonic()-tic,verification_platform='Reference')
