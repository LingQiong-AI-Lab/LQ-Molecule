"""Bounded local fragment warm starts for difficult constraint intersections.

Templates are observed 0 ns residues, used only after local projection fails.
No whole-structure replacement, future trajectory, or rejected-frame deletion.
"""
import json,numpy as np
from stereochem_repair import StereochemRepair

class FragmentSeededRepair(StereochemRepair):
 def __init__(self,bundle):
  super().__init__(bundle)
  source=json.loads((self.bundle/'source.json').read_text());self.resids=np.asarray(source['resindices'])[self.heavy]
  self.observed=self.data['reference_A'][self.heavy]
  self.geometry.max_sweeps=80
  self.base_groups=[]
  if 'nucleic_indices' in self.data:
   names=self.data['atom_names'][self.heavy]
   for resid in np.unique(self.resids):
    indices=np.flatnonzero(self.resids==resid)
    base=np.array([i for i in indices if "'" not in names[i] and names[i] not in ('P','OP1','OP2','OP3')],int)
    if len(base)>=3:self.base_groups.append(base)
   previous=self.geometry.quality
   def nucleic_quality(x):
    q=previous(x);errors=[]
    for ix in self.base_groups:
     a=x[ix]-x[ix].mean(0);_,_,v=np.linalg.svd(a,full_matrices=False);errors.append(float(np.max(abs(a@v[-1]))))
    q.update(base_max_out_of_plane_A=max(errors,default=0.),base_planarity_violations=sum(v>.15+1e-6 for v in errors))
    q['passed']=q['passed'] and q['base_planarity_violations']==0
    return q
   self.geometry.quality=nucleic_quality

 def fragment_seed(self,x):
  g=self.geometry;y=x.copy();bad=set()
  d=np.linalg.norm(x[g.bonds[:,0]]-x[g.bonds[:,1]],axis=1)
  bad.update(g.bonds[abs(d-g.lengths)>g.bt*g.lengths].ravel().tolist())
  bad.update(g.angles[abs(g.angle_values(x)[0]-g.theta)>g.at].ravel().tolist())
  bad.update(self.chiral[self.volumes(x)*self.sign<self.minvolume].ravel().tolist())
  bad.update(g.bad_clashes(x).ravel().tolist())
  residues=np.unique(self.resids[list(bad)]) if bad else []
  for resid in residues:
   ix=np.flatnonzero(self.resids==resid)
   if len(ix)<3:continue
   a=self.observed[ix];b=x[ix];ac=a.mean(0);bc=b.mean(0)
   u,_,vh=np.linalg.svd((a-ac).T@(b-bc));fix=np.eye(3);fix[-1,-1]=np.linalg.det(u@vh);rot=u@fix@vh
   y[ix]=(a-ac)@rot+bc
  return y,list(map(int,residues))
 def geometric(self,x,anchor=None):
  anchor=np.asarray(x,float).copy() if anchor is None else anchor.copy();y=np.asarray(x,float).copy();attempts=[]
  for budget in [.15,.5,2.,4.]:
   self.geometry.budget=budget;y,r=self.geometry.project(y,anchor);attempts.append(r)
   if r['after']['passed']:return y,dict(attempts=attempts,budget_A=budget,max_move_A=float(np.linalg.norm(y-anchor,axis=1).max()))
   if budget>=2 and r['infeasible_bonds']==0:
    y,r=self.coupled(y,anchor,budget);attempts.append(r)
    if r['after']['passed']:return y,dict(attempts=attempts,budget_A=budget,max_move_A=float(np.linalg.norm(y-anchor,axis=1).max()))
  seed,residues=self.fragment_seed(y)
  for budget in [8.,16.]:
   self.geometry.budget=budget
   y,r=self.coupled(seed,anchor,budget);r['fragment_seed_resids']=residues;attempts.append(r)
   if r['after']['passed']:return y,dict(attempts=attempts,budget_A=budget,max_move_A=float(np.linalg.norm(y-anchor,axis=1).max()),fragment_seed_resids=residues)
   seed=y
  raise RuntimeError('FRAGMENT_GEOMETRY_INFEASIBLE:'+str(self.geometry.quality(y)))
