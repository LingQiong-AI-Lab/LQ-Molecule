"""Force-field-target local geometric projection. Never reads future/reference MD.

Coordinates and atom order match the native heavy atom input to RestrainedRepair.
Each call has ONE anchor and ONE total per-atom displacement budget.
"""
from pathlib import Path
import time
import numpy as np
import openmm as mm
from openmm import unit
from scipy.spatial import cKDTree

class GeometryProjector:
 def __init__(self,bundle,bond_tolerance=.12,angle_tolerance=.20,clash_distance=1.08,max_sweeps=120,budget=.15):
  self.bundle=Path(bundle);self.data=dict(np.load(self.bundle/'topology.npz'));self.heavy=self.data['heavy_indices']
  inv={int(a):i for i,a in enumerate(self.heavy)};system=mm.XmlSerializer.deserialize((self.bundle/'complex.xml').read_text())
  ligand=set(map(int,self.data['ligand_indices'])) if 'ligand_indices' in self.data else set()
  if not ligand and 'geometry_indices' not in self.data:
   import json
   source=json.loads((self.bundle/'source.json').read_text());ligand=set(source['ligand_indices'])
  geometry_atoms=set(map(int,self.data['geometry_indices'])) if 'geometry_indices' in self.data else ligand
  b=[];r=[];ang=[];theta=[]
  for force in system.getForces():
   if isinstance(force,mm.HarmonicBondForce):
    for k in range(force.getNumBonds()):
     a,c,d,_=force.getBondParameters(k)
     if a in inv and c in inv:b.append((inv[a],inv[c]));r.append(d.value_in_unit(unit.angstrom))
   elif isinstance(force,mm.HarmonicAngleForce):
    for k in range(force.getNumAngles()):
     a,c,d,t,_=force.getAngleParameters(k)
     if all(v in inv and v in geometry_atoms for v in (a,c,d)):
      ang.append((inv[a],inv[c],inv[d]));theta.append(t.value_in_unit(unit.radian))
  self.bonds=np.asarray(b,int);self.lengths=np.asarray(r);self.angles=np.asarray(ang,int).reshape(-1,3);self.theta=np.asarray(theta)
  self.bt=bond_tolerance;self.at=angle_tolerance;self.cd=clash_distance;self.max_sweeps=max_sweeps;self.budget=budget
  self.graph=[set() for _ in self.heavy]
  for a,b in self.bonds:self.graph[a].add(b);self.graph[b].add(a)
  self.excluded=set()
  for i in range(len(self.heavy)):
   visited={i};front={i}
   for _ in range(3):front={v for u in front for v in self.graph[u]}-visited;visited|=front
   self.excluded.update((i,j) for j in visited if j>i)
  self.calls=0
 def bad_clashes(self,x):
  return np.asarray([p for p in sorted(cKDTree(x).query_pairs(self.cd)) if p not in self.excluded],int).reshape(-1,2)
 def angle_values(self,x):
  a,b,c=self.angles.T;u=x[a]-x[b];v=x[c]-x[b]
  ru=np.maximum(np.linalg.norm(u,axis=1),1e-12);rv=np.maximum(np.linalg.norm(v,axis=1),1e-12)
  un=u/ru[:,None];vn=v/rv[:,None];cos=np.clip((un*vn).sum(1),-1+1e-10,1-1e-10)
  return np.arccos(cos),un,vn,ru,rv,cos
 def quality(self,x):
  dist=np.linalg.norm(x[self.bonds[:,0]]-x[self.bonds[:,1]],axis=1)
  error=np.abs(dist-self.lengths)/self.lengths;ae=np.abs(self.angle_values(x)[0]-self.theta)
  clashes=self.bad_clashes(x)
  return dict(passed=bool(np.isfinite(x).all() and (error<=self.bt+1e-6).all() and (ae<=self.at+1e-6).all() and len(clashes)==0),
   bad_bonds=int((error>self.bt+1e-6).sum()),bad_angles=int((ae>self.at+1e-6).sum()),clashes=len(clashes),
   max_bond_relative_error=float(error.max()),max_angle_error_rad=float(ae.max()) if len(ae) else 0.)
 def project(self,x,anchor=None):
  start=time.monotonic();self.calls+=1;x=np.asarray(x,dtype=float).copy();anchor=x.copy() if anchor is None else np.asarray(anchor,float)
  assert x.shape==anchor.shape==(len(self.heavy),3) and np.isfinite(x).all()
  before=self.quality(x);active=set();sweeps=0
  # A necessary (not sufficient) feasibility test for independent bonds.
  ad=np.linalg.norm(anchor[self.bonds[:,0]]-anchor[self.bonds[:,1]],axis=1)
  infeasible=np.maximum(ad-self.lengths*(1+self.bt),self.lengths*(1-self.bt)-ad)>2*self.budget+1e-8
  for sweep in range(self.max_sweeps):
   if sweep==0 and before['passed']:break
   delta=np.zeros_like(x);count=np.zeros(len(x))
   a,b=self.bonds.T;v=x[a]-x[b];d=np.maximum(np.linalg.norm(v,axis=1),1e-12)
   e=d-np.clip(d,self.lengths*(1-self.bt),self.lengths*(1+self.bt));ix=np.flatnonzero(abs(e)>1e-9)
   if len(ix):
    move=-.5*e[ix,None]*v[ix]/d[ix,None]
    for ids,m in ((a[ix],move),(b[ix],-move)):np.add.at(delta,ids,m);np.add.at(count,ids,1);active.update(ids.tolist())
   values,un,vn,ru,rv,cos=self.angle_values(x);e=values-np.clip(values,self.theta-self.at,self.theta+self.at);ix=np.flatnonzero(abs(e)>1e-9)
   if len(ix):
    sin=np.sqrt(np.maximum(1-cos[ix]**2,1e-12))
    ga=(cos[ix,None]*un[ix]-vn[ix])/(ru[ix]*sin)[:,None]
    gc=(cos[ix,None]*vn[ix]-un[ix])/(rv[ix]*sin)[:,None];gb=-ga-gc
    scale=-e[ix]/np.maximum((ga*ga+gb*gb+gc*gc).sum(1),1e-12)
    for ids,g in zip(self.angles[ix].T,(ga,gb,gc)):np.add.at(delta,ids,scale[:,None]*g);np.add.at(count,ids,1);active.update(ids.tolist())
   pairs=self.bad_clashes(x)
   if len(pairs):
    a,b=pairs.T;v=x[a]-x[b];d=np.linalg.norm(v,axis=1)
    # Deterministic nonzero direction for an exactly coincident pair.
    zero=d<1e-12;v[zero]=[1.,0.,0.];d[zero]=1e-12
    u=v/np.maximum(np.linalg.norm(v,axis=1),1e-12)[:,None];move=.5*(self.cd-d+1e-4)[:,None]*u
    for ids,m in ((a,move),(b,-move)):np.add.at(delta,ids,m);np.add.at(count,ids,1);active.update(ids.tolist())
   x+=.95*delta/np.maximum(count,1)[:,None]
   shift=x-anchor;n=np.linalg.norm(shift,axis=1);x=anchor+shift*np.minimum(1.,self.budget/np.maximum(n,1e-15))[:,None]
   sweeps=sweep+1
   if sweeps%5==0 and self.quality(x)['passed']:break
  after=self.quality(x);shift=np.linalg.norm(x-anchor,axis=1)
  assert shift.max()<=self.budget+1e-10
  return x,dict(method='active_geometric_projection',before=before,after=after,sweeps=sweeps,active_atoms=len(active),
   max_move_A=float(shift.max()),rms_move_A=float(np.sqrt(np.mean(shift**2))),seconds=time.monotonic()-start,
   infeasible_bonds=int(infeasible.sum()),budget_A=self.budget,target_source=('Amber_nucleic_bonds_observed0_angles' if 'nucleic_indices' in self.data else 'GAFF2_ff14SB_equilibrium_only'),
   bond_tolerance=self.bt,angle_tolerance=self.at,clash_distance_A=self.cd)
