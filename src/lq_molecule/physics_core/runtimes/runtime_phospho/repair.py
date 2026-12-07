"""Finite restrained GAFF2/ff14SB projection on the actual proposed coordinates.
All-atom energies, independent hydrogen coordinates, no single-frame RMS scaling.
Heavy atoms have isotropic restraints and a per-call displacement bound.
This is local minimization, not MD or a claim of equilibrium sampling.
"""
from pathlib import Path
from dataclasses import dataclass,asdict
import json,time,os
import numpy as np
import torch
from scipy.optimize import minimize
import openmm as mm
from openmm import unit
from hydrogens import HydrogenCompletion
from overlap_relax import LocalOverlapRelaxer,OverlapConfig,OverlapRepairError

@dataclass
class RepairConfig:
 hydrogen_iterations:int=40
 bonded_iterations:int=40
 full_iterations:int=30
 heavy_restraint_eV_A2:float=50.
 max_atom_move_A:float=.15
 barrier_eV_A2:float=100000.
 platform:str='CPU'
 overlap_hydrogen_budget_A:float=1.5
 overlap_max_seconds:float=15.
 overlap_polish_iterations:int=40

class LocalHydrogens(HydrogenCompletion):
 """Frames use direct heavy neighbors, or one adjacent bond for terminal groups."""
 def __init__(self,reference_A,atomic_numbers,bonds,heavy_indices):
  self.ref=torch.tensor(reference_A,dtype=torch.float64);self.z=np.asarray(atomic_numbers);self.heavy=np.asarray(heavy_indices,dtype=int)
  assert set(self.heavy)==set(np.flatnonzero(self.z!=1));self.inverse={int(a):i for i,a in enumerate(self.heavy)}
  graph={i:set() for i in range(len(self.z))}
  for a,b in np.asarray(bonds)[:,:2]:graph[int(a)].add(int(b));graph[int(b)].add(int(a))
  self.frames=[];self.parent={}
  for h in np.flatnonzero(self.z==1):
   parents=[a for a in graph[h] if self.z[a]!=1];assert len(parents)==1;a=parents[0];self.parent[int(h)]=a
   near=sorted(v for v in graph[a] if self.z[v]!=1);candidates=[]
   for b in near:
    for c in near:
     if c!=b:candidates.append((a,b,c))
   if not candidates:
    for b in near:
     candidates += [(a,b,c) for c in sorted(graph[b]) if c!=a and self.z[c]!=1]
   candidates=[v for v in candidates if float(torch.linalg.cross(self.ref[v[1]]-self.ref[v[0]],self.ref[v[2]]-self.ref[v[0]]).norm())>1e-3]
   if not candidates:raise ValueError('Cannot build a bonded local H frame')
   a,b,c=candidates[0];basis=self.basis(self.ref[a],self.ref[b],self.ref[c]);local=basis.T@(self.ref[h]-self.ref[a]);self.frames.append((int(h),*[self.inverse[v] for v in [a,b,c]],local))

class RestrainedRepair:
 def __init__(self,bundle,config=None):
  self.config=config or RepairConfig();self.bundle=Path(bundle);d=dict(np.load(self.bundle/'topology.npz'));self.data=d
  m=json.loads((self.bundle/'metadata.json').read_text());assert m['atom_mapping_verified'] and m['charges_verified'];assert m.get('ligand_forcefield')=='gaff-2.11' or (m.get('nucleic_forcefield') in ('amber14/RNA.OL3.xml','amber14/DNA.bsc1.xml','amber14/DNA.OL15.xml') and m.get('nucleic_mapping_verified')) or (m.get('protein_only_verified') is True and m.get('ligand_forcefield') is None and (m.get('protein_forcefield')=='amber14/protein.ff14SB.xml' or (m.get('protein_forcefield')=='amber/ff14SB.xml' and m.get('additional_forcefields')==['amber/phosaa14SB.xml'] and (self.bundle/'PHOSPHO_TEMPLATE_PROVENANCE.json').exists())) and len(d.get('ligand_indices',[]))==0)
  self.heavy=d['heavy_indices'];self.h=np.flatnonzero(d['atomic_numbers']==1);self.completion=LocalHydrogens(d['reference_A'],d['atomic_numbers'],d['bonds'],self.heavy)
  system=mm.XmlSerializer.deserialize((self.bundle/'complex.xml').read_text())
  if system.usesPeriodicBoundaryConditions():raise ValueError('This local rescue requires the existing nonperiodic, unwrapped chemistry bundle')
  for f in system.getForces():
   if isinstance(f,(mm.HarmonicBondForce,mm.HarmonicAngleForce)):f.setForceGroup(0)
   elif isinstance(f,mm.PeriodicTorsionForce):f.setForceGroup(1)
   elif isinstance(f,mm.NonbondedForce):f.setForceGroup(2)
   else:raise ValueError('Unreviewed force type: '+type(f).__name__)
  self.system=system;self.integrator=mm.VerletIntegrator(.001)
  props={'Threads':'2'} if self.config.platform=='CPU' else {}
  self.context=mm.Context(system,self.integrator,mm.Platform.getPlatformByName(self.config.platform),props)
  self.reference_integrator=mm.VerletIntegrator(.001)
  self.reference_context=mm.Context(system,self.reference_integrator,mm.Platform.getPlatformByName('Reference')) if self.config.platform!='Reference' else self.context
  self.excluded=set()
  for f in system.getForces():
   if isinstance(f,mm.NonbondedForce):
    for k in range(f.getNumExceptions()):
     a,b,q,s,e=f.getExceptionParameters(k)
     if q.value_in_unit(unit.elementary_charge**2)==0 and e.value_in_unit(unit.kilojoule_per_mole)==0:self.excluded.add(tuple(sorted((int(a),int(b)))))
  self.calls=0;self.reference_fallbacks=0;self.overlap_rejections=0
  bonds=[];lengths=[];angles=[];theta=[]
  for f in system.getForces():
   if isinstance(f,mm.HarmonicBondForce):
    for k in range(f.getNumBonds()):
     a,b,r,force=f.getBondParameters(k);bonds.append((int(a),int(b)));lengths.append(r.value_in_unit(unit.angstrom))
   elif isinstance(f,mm.HarmonicAngleForce):
    for k in range(f.getNumAngles()):
     a,b,c,t,force=f.getAngleParameters(k);angles.append((int(a),int(b),int(c)));theta.append(t.value_in_unit(unit.radian))
  self.overlap_relaxer=LocalOverlapRelaxer(d['atomic_numbers'],bonds,lengths,angles,theta,d['reference_A'],self.excluded,OverlapConfig(heavy_budget_A=self.config.max_atom_move_A,hydrogen_budget_A=self.config.overlap_hydrogen_budget_A,max_seconds=self.config.overlap_max_seconds))
 def close_contacts(self,full,cutoff=.5):
  from scipy.spatial import cKDTree
  return [(int(i),int(j),float(np.linalg.norm(full[i]-full[j]))) for i,j in cKDTree(full).query_pairs(cutoff) if (i,j) not in self.excluded]
 def evaluate(self,full,groups=7,verify=False):
  full=np.asarray(full,dtype=float)
  if not np.isfinite(full).all():raise FloatingPointError('Nonfinite input coordinates')
  # An infeasible line-search trial is rejected before OpenMM. +inf is a
  # domain boundary, never reported as a physical energy or accepted result.
  if self.close_contacts(full):
   self.overlap_rejections+=1
   return float('inf'),np.zeros_like(full)
  context=self.reference_context if verify else self.context
  context.setPositions(np.asarray(full)*.1*unit.nanometer)
  s=context.getState(getEnergy=True,getForces=True,groups=groups)
  e=s.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)/96.4853321233
  grad=-s.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole/unit.nanometer)/964.853321233
  if not np.isfinite(e) or not np.isfinite(grad).all():
   if not verify and self.config.platform!='Reference':
    self.reference_fallbacks+=1
    return self.evaluate(full,groups,verify=True)
   if os.environ.get('LQ_PHYSICS_DIAGNOSTIC_DIR'):
    out=Path(os.environ['LQ_PHYSICS_DIAGNOSTIC_DIR']);out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out/'failed_force_evaluation.npz',full_A=full,groups=groups,verify=verify,energy=e,gradient=grad)
   raise FloatingPointError('Nonfinite real force field')
  self.calls+=1;return float(e),np.asarray(grad)
 def regularized(self,full,anchor,groups,verify=False):
  e,g=self.evaluate(full,groups,verify);delta=full[self.heavy]-anchor;c=self.config
  e+=.5*c.heavy_restraint_eV_A2*float((delta**2).sum());g[self.heavy]+=c.heavy_restraint_eV_A2*delta
  norm=np.linalg.norm(delta,axis=1);over=np.maximum(norm-c.max_atom_move_A,0)
  e+=.5*c.barrier_eV_A2*float((over**2).sum());g[self.heavy]+=c.barrier_eV_A2*over[:,None]*delta/np.maximum(norm[:,None],1e-15)
  return e,g
 def bounded_candidate(self,x,anchor):
  c=self.config;y=x.copy();delta=y[self.heavy]-anchor;norm=np.linalg.norm(delta,axis=1);bounded=delta*np.minimum(1.,c.max_atom_move_A/np.maximum(norm,1e-15))[:,None]
  correction=bounded-delta;y[self.heavy]=anchor+bounded
  # Move attached H together with the small final heavy-bound correction.
  for h,parent in self.completion.parent.items():y[h]+=correction[self.completion.inverse[parent]]
  return y
 def hydrogen_contacts(self,full):
  from scipy.spatial import cKDTree
  distances=[float(np.linalg.norm(full[i]-full[j])) for i,j in cKDTree(full).query_pairs(1.) if (i,j) not in self.excluded and (self.data['atomic_numbers'][i]==1 or self.data['atomic_numbers'][j]==1)]
  return dict(interacting_H_pairs_under_1A=len(distances),minimum_under_1A=min(distances) if distances else None)
 def project(self,heavy):
  tic=time.monotonic();startcalls=self.calls;startfallbacks=self.reference_fallbacks;anchor=np.asarray(heavy,dtype=float)
  assert anchor.shape==(len(self.heavy),3) and np.isfinite(anchor).all()
  full=self.completion(torch.tensor(anchor,dtype=torch.float64)).numpy();stages=[];contacts_before=self.hydrogen_contacts(full)
  pre_relax=None;original_full=full.copy()
  if self.close_contacts(full):
   # Rescue the actual input, then hand off to the unchanged real force field.
   # Failure is explicit and diagnostic; never return an unchanged success.
   try:full,pre_relax=self.overlap_relaxer.repair(full)
   except OverlapRepairError as exc:
    if os.environ.get('LQ_PHYSICS_DIAGNOSTIC_DIR'):
     out=Path(os.environ['LQ_PHYSICS_DIAGNOSTIC_DIR']);out.mkdir(parents=True,exist_ok=True)
     (out/'overlap_failure.json').write_text(json.dumps(exc.receipt,indent=2,allow_nan=False))
     np.save(out/'overlap_input_allatom.npy',original_full)
    raise
  initial_rejections=self.overlap_rejections
  for name,groups,iterations,hydrogen_only in [('hydrogen',7,self.config.hydrogen_iterations,True),('bonded',1,self.config.bonded_iterations,False),('full',7,self.config.full_iterations,False)]:
   if iterations<=0:continue
   initial=full.copy()
   def fun(v):
    y=initial.copy() if hydrogen_only else v.reshape(-1,3)
    if hydrogen_only:y[self.h]=v.reshape(-1,3)
    e,g=self.regularized(y,anchor,groups)
    return e,(g[self.h] if hydrogen_only else g).ravel()
   z=initial[self.h].ravel() if hydrogen_only else initial.ravel();before,_=fun(z)
   res=minimize(fun,z,jac=True,method='L-BFGS-B',options=dict(maxiter=iterations,maxls=25,ftol=1e-10,gtol=1e-3,maxcor=10))
   candidate=initial.copy() if hydrogen_only else res.x.reshape(-1,3)
   if hydrogen_only:candidate[self.h]=res.x.reshape(-1,3)
   candidate=self.bounded_candidate(candidate,anchor)
   before,_=self.regularized(initial,anchor,groups,verify=True)
   after,_=self.regularized(candidate,anchor,groups,verify=True);accepted=bool(np.isfinite(before) and np.isfinite(after) and after<=before+1e-8 and not self.close_contacts(candidate))
   backtrack_fraction=1.;geometry_rejected=False
   if pre_relax is not None:
    # A finite force-field step can still distort local geometry. Backtrack
    # against both real energy and geometry, rather than accepting it and
    # discovering damage only after all three stages have finished.
    geometry_rejected=not self.overlap_relaxer.quality(original_full,candidate)['passed']
    accepted=accepted and not geometry_rejected
    if not accepted:
     proposed=candidate.copy()
     for fraction in (.5,.25,.125,.0625,.03125,.015625):
      trial=initial+fraction*(proposed-initial)
      if self.close_contacts(trial) or not self.overlap_relaxer.quality(original_full,trial)['passed']:continue
      trial_energy,_=self.regularized(trial,anchor,groups,verify=True)
      if np.isfinite(trial_energy) and trial_energy<=before+1e-8:
       candidate=trial;after=trial_energy;accepted=True;backtrack_fraction=fraction;break
   if accepted:full=candidate
   stages.append(dict(stage=name,objective_before=before if np.isfinite(before) else None,objective_after=after if np.isfinite(after) else None,accepted=bool(accepted),backtrack_fraction=backtrack_fraction if accepted else None,rejection_reason=None if accepted else ('GEOMETRY_GUARD' if geometry_rejected else 'INFEASIBLE_OVERLAP_TRIAL' if not np.isfinite(after) else 'OBJECTIVE_INCREASE'),verification_platform='Reference',optimizer_success=bool(res.success),optimizer_message=str(res.message),iterations=int(res.nit),evaluations=int(res.nfev),hydrogen_contacts=self.hydrogen_contacts(full)))
  if pre_relax is not None:
   # Finish with short, checked real-force steps in the rescued neighborhood.
   # Large quasi-Newton steps may be clipped by geometry acceptance, leaving
   # residual repulsion. This bounded polish cannot alter distant atoms.
   active=np.asarray(pre_relax['active_atoms'],int)
   polish_before,_=self.regularized(full,anchor,7,verify=True);polish_after=polish_before;polish_steps=0
   for k in range(self.config.overlap_polish_iterations):
    current,grad=self.regularized(full,anchor,7,verify=True)
    local_grad=np.zeros_like(grad);local_grad[active]=grad[active]
    norm=float(np.linalg.norm(local_grad,axis=1).max())
    if norm<1e-3:break
    improved=False
    for fraction in (1.,.5,.25,.125,.0625,.03125):
     trial=self.bounded_candidate(full-.02*fraction*local_grad/norm,anchor)
     if self.close_contacts(trial) or not self.overlap_relaxer.quality(original_full,trial)['passed']:continue
     value,_=self.regularized(trial,anchor,7,verify=True)
     if np.isfinite(value) and value<current-1e-9:
      full=trial;polish_after=value;polish_steps+=1;improved=True;break
    if not improved:break
   pre_relax['real_force_polish']=dict(iterations=polish_steps,max_iterations=self.config.overlap_polish_iterations,objective_before=polish_before,objective_after=polish_after,physical_force_field=True)
  shift=full[self.heavy]-anchor;maxmove=float(np.linalg.norm(shift,axis=1).max());assert maxmove<=self.config.max_atom_move_A+1e-9
  assert not self.close_contacts(full), "Final overlap guard failed"
  if pre_relax is not None:
   quality=self.overlap_relaxer.quality(original_full,full)
   pre_relax['post_force_field_quality']=quality
   if not quality['passed']:
    raise OverlapRepairError(dict(status='POST_FORCE_FIELD_GEOMETRY_REJECTED',pre_relax=pre_relax))
  self.last_full=full.copy()
  return full[self.heavy].copy(),dict(projection_applied=True,status='EVALUATED_REAL_FORCE_FIELD',energy_evaluated=True,pre_relax=pre_relax,overlap_trial_rejections=self.overlap_rejections-initial_rejections,minimum_allowed_interacting_distance_A=.5,stages=stages,hydrogen_contacts_before=contacts_before,max_move_A=maxmove,rms_move_A=float(np.sqrt((shift**2).mean())),seconds=time.monotonic()-tic,evaluations=self.calls-startcalls,nonfinite_cpu_reference_fallbacks=self.reference_fallbacks-startfallbacks,config=asdict(self.config))
