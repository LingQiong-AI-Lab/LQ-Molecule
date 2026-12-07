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
  rescued,r=self.bounded_overlap_forcefield(anchor);attempts.append(r)
  if rescued is not None:
   return rescued,dict(attempts=attempts,budget_A=2.,max_move_A=float(np.linalg.norm(rescued-anchor,axis=1).max()),method='bounded_local_overlap_then_real_force_field')
  rescued=self.direct_constraint_rescue(anchor)
  if rescued is not None:
   return rescued,dict(attempts=attempts,budget_A=16.,max_move_A=float(np.linalg.norm(rescued-anchor,axis=1).max()),method='direct_bond_angle_chirality_rescue')
  raise RuntimeError('FRAGMENT_GEOMETRY_INFEASIBLE:'+str(self.geometry.quality(y)))
 def bounded_overlap_forcefield(self,anchor):
  # Secondary local overlap relaxation followed by bounded GAFF2/ff14SB minimization (2 A heavy-atom limit).
  from overlap_relax import OverlapRepairError
  saved=(self.config.max_atom_move_A,self.config.hydrogen_iterations,self.config.bonded_iterations,self.config.full_iterations,self.overlap_relaxer.config.heavy_budget_A)
  note='not_run';repaired=None
  try:
   self.config.max_atom_move_A=2.
   self.config.hydrogen_iterations=12
   self.config.bonded_iterations=12
   self.config.full_iterations=8
   self.overlap_relaxer.config.heavy_budget_A=2.
   try:
    repaired,_=self.project(np.asarray(anchor,float));note='evaluated_real_force_field'
   except (OverlapRepairError,AssertionError,RuntimeError,FloatingPointError,ValueError) as exc:
    note=type(exc).__name__
  finally:
   self.config.max_atom_move_A,self.config.hydrogen_iterations,self.config.bonded_iterations,self.config.full_iterations,self.overlap_relaxer.config.heavy_budget_A=saved
  if repaired is None:
   return None,dict(fallback_scheme=note,after=dict(passed=False))
  move=float(np.linalg.norm(repaired-anchor,axis=1).max())
  if not self.geometry.quality(repaired)['passed'] or move>2.+1e-6:
   return None,dict(fallback_scheme=note,after=dict(passed=False),max_move_A=move)
  return repaired,dict(fallback_scheme=note,after=dict(passed=True),max_move_A=move)
 def _clip_budget(self,y,anchor,budget):
  delta=y-anchor;n=np.linalg.norm(delta,axis=1)
  return anchor+delta*np.minimum(1.,budget/np.maximum(n,1e-12))[:,None]
 def _bond_passes(self,y,anchor,budget,passes):
  g=self.geometry;y=np.asarray(y,float).copy();bonds=g.bonds;lengths=g.lengths
  for _ in range(passes):
   dist=np.linalg.norm(y[bonds[:,0]]-y[bonds[:,1]],axis=1);rel=np.abs(dist-lengths)/lengths;order=np.argsort(-rel)
   if rel[order[0]]<=g.bt:break
   for k in order:
    if rel[k]<=g.bt:break
    a,b=int(bonds[k,0]),int(bonds[k,1]);v=y[a]-y[b];d=float(np.linalg.norm(v))
    if d<1e-8:v=np.array([1.,0.,0.]);d=1.
    need=d-float(lengths[k])
    ra=max(budget-float(np.linalg.norm(y[a]-anchor[a])),0.);rb=max(budget-float(np.linalg.norm(y[b]-anchor[b])),0.)
    if ra+rb<1e-8:continue
    take_a=min(ra,abs(need)*ra/(ra+rb));take_b=min(rb,abs(need)-take_a);u=v/d;sign=1. if need>0 else -1.
    y[a]=y[a]-sign*take_a*u;y[b]=y[b]+sign*take_b*u
  return self._clip_budget(y,anchor,budget)
 def _angle_passes(self,y,anchor,budget,passes=20):
  g=self.geometry
  if len(g.angles)==0:return y
  y=y.copy()
  for _ in range(passes):
   values,un,vn,ru,rv,cos=g.angle_values(y)
   err=values-np.clip(values,g.theta-.5*g.at,g.theta+.5*g.at)
   if np.max(np.abs(err))<1e-6:break
   moved=False
   for k in np.argsort(-np.abs(err)):
    if abs(err[k])<1e-6:break
    sin=max((1-float(cos[k])**2)**.5,1e-6)
    ga=(float(cos[k])*un[k]-vn[k])/(float(ru[k])*sin);gc=(float(cos[k])*vn[k]-un[k])/(float(rv[k])*sin);gb=-ga-gc
    scale=-float(err[k])/max(float(ga@ga+gb@gb+gc@gc),1e-8);trial=y.copy()
    for idx,vec in zip(map(int,g.angles[k]),(ga,gb,gc)):trial[idx]=trial[idx]+.5*scale*vec
    trial=self._clip_budget(trial,anchor,budget)
    dist=np.linalg.norm(trial[g.bonds[:,0]]-trial[g.bonds[:,1]],axis=1)
    if np.max(np.abs(dist-g.lengths)/g.lengths)<=g.bt+1e-6:y=trial;moved=True
   if not moved:break
  return y
 def _subtree(self,root,blocked):
  graph=self.geometry.graph;seen=set(blocked);stack=[root];nodes=[]
  while stack:
   u=stack.pop()
   if u in seen:continue
   seen.add(u);nodes.append(u);stack.extend(graph[u])
  return nodes
 def _bonds_angles_ok(self,y):
  g=self.geometry
  dist=np.linalg.norm(y[g.bonds[:,0]]-y[g.bonds[:,1]],axis=1)
  if np.max(np.abs(dist-g.lengths)/g.lengths)>g.bt+1e-6:return False
  if len(g.angles) and np.max(np.abs(g.angle_values(y)[0]-g.theta))>g.at+1e-6:return False
  return True
 def _local_ok(self,y):
  if not self._bonds_angles_ok(y):return False
  if len(self.chiral) and np.any(self.volumes(y)*self.sign<self.minvolume-1e-6):return False
  return True
 def _chiral_reference(self,y,anchor,budget,limit=400):
  if len(self.chiral)==0:return y
  y=y.copy();tried=set();obs=self.observed
  for _ in range(80):
   vol=self.volumes(y);bad=np.flatnonzero(vol*self.sign<self.minvolume-1e-6)
   if len(bad)==0:break
   best=None
   for row in bad:
    a,b,c,d=map(int,self.chiral[row])
    for leaf,others in ((d,(b,c)),(c,(b,d)),(b,(c,d))):
     if (int(row),leaf) in tried:continue
     nodes=self._subtree(leaf,{a})
     if best is None or len(nodes)<best[0]:best=(len(nodes),int(row),a,leaf,others,nodes)
   if best is None:break
   size,row,a,leaf,others,nodes=best;tried.add((row,leaf))
   if size>limit:continue
   src=obs[[a,others[0],others[1]]];dst=y[[a,others[0],others[1]]]
   sc,dc=src.mean(0),dst.mean(0);u,_,vh=np.linalg.svd((src-sc).T@(dst-dc));fix=np.eye(3);fix[-1,-1]=np.linalg.det(u@vh);rot=u@fix@vh
   target=(obs[leaf]-sc)@rot+dc
   normal=np.cross(dst[1]-dst[0],dst[2]-dst[0]);nrm=float(np.linalg.norm(normal))
   normal=normal/nrm if nrm>1e-8 else np.zeros(3)
   for boost in (0.,.6):
    trial=y.copy();delta=target-y[leaf]+boost*float(self.sign[row])*normal
    for atom in nodes:trial[atom]=trial[atom]+delta
    trial=self._clip_budget(trial,anchor,budget)
    trial=self._bond_passes(trial,anchor,budget,8);trial=self._angle_passes(trial,anchor,budget,12)
    if self.volumes(trial)[row]*self.sign[row]<self.minvolume[row]-1e-6:continue
    if not self._bonds_angles_ok(trial):continue
    if len(self.geometry.bad_clashes(trial))>len(self.geometry.bad_clashes(y)):continue
    y=trial;break
  return y
 def _bad_chiral_count(self,y):
  if len(self.chiral)==0:return 0
  return int(np.count_nonzero(self.volumes(y)*self.sign<self.minvolume-1e-6))
 def _mirror_centers(self,y,anchor,budget):
  # Reflect every substituent of one inverted center through a plane containing
  # that center. Atoms already in the plane stay put, so this inverts the center
  # without mirroring the rest of the protein.
  if len(self.chiral)==0:return y
  y=y.copy();tried=set()
  for _ in range(30):
   bad=self._bad_chiral_count(y)
   if bad==0:break
   centers=[];vol_rows=np.flatnonzero(self.volumes(y)*self.sign<self.minvolume-1e-6)
   for row in vol_rows:
    c=int(self.chiral[row,0])
    if c not in centers:centers.append(c)
   progressed=False
   for center in centers:
    if center in tried:continue
    neighbors=sorted(int(v) for v in self.geometry.graph[center])
    if len(neighbors)<3:tried.add(center);continue
    nodes=[]
    for leaf in neighbors:nodes.extend(self._subtree(leaf,{center}))
    if len(set(nodes))>400:tried.add(center);continue
    normal=np.cross(y[neighbors[0]]-y[center],y[neighbors[1]]-y[center]);nrm=float(np.linalg.norm(normal))
    if nrm<1e-8:tried.add(center);continue
    normal=normal/nrm;trial=y.copy()
    for atom in set(nodes):trial[atom]=trial[atom]-2*np.dot(trial[atom]-y[center],normal)*normal
    trial=self._clip_budget(trial,anchor,budget)
    trial=self._bond_passes(trial,anchor,budget,8);trial=self._angle_passes(trial,anchor,budget,10)
    if self._bad_chiral_count(trial)<bad and self._bonds_angles_ok(trial) and len(self.geometry.bad_clashes(trial))<=len(self.geometry.bad_clashes(y)):
     y=trial;progressed=True;break
    tried.add(center)
   if not progressed:break
  return y
 def _lift_flat(self,y,anchor,budget):
  # A center can have the right bond lengths and still be too flat. Move its
  # smallest substituent perpendicular to the other two, then put that substituent
  # back on its ideal bond length so the correction is not pulled flat again.
  if len(self.chiral)==0:return y
  y=y.copy();tried=set();bonds=self.geometry.bonds;lengths=self.geometry.lengths
  for _ in range(20):
   before=self._bad_chiral_count(y)
   if before==0:break
   best=None
   for row in np.flatnonzero(self.volumes(y)*self.sign<self.minvolume-1e-6):
    center=int(self.chiral[row,0])
    for leaf in map(int,self.chiral[row,1:]):
     if (center,leaf) in tried:continue
     nodes=self._subtree(leaf,{center})
     if len(nodes)<=40 and (best is None or len(nodes)<best[0]):best=(len(nodes),center,leaf,nodes,int(row))
   if best is None:break
   _,center,leaf,nodes,row=best;tried.add((center,leaf))
   others=[i for i in map(int,self.chiral[row]) if i not in (center,leaf)]
   normal=np.cross(y[others[0]]-y[center],y[others[1]]-y[center]);nrm=float(np.linalg.norm(normal))
   if nrm<1e-8:continue
   normal=normal/nrm
   hit=np.where(((bonds[:,0]==center)&(bonds[:,1]==leaf))|((bonds[:,0]==leaf)&(bonds[:,1]==center)))[0]
   if len(hit)==0:continue
   ideal=float(lengths[hit[0]]);accepted=False
   for direction in (1.,-1.):
    for step in (.4,.8,1.2):
     trial=y.copy()
     for atom in nodes:trial[atom]=trial[atom]+direction*step*normal
     vector=trial[leaf]-trial[center];vector=vector/max(float(np.linalg.norm(vector)),1e-8)*ideal
     shift=trial[center]+vector-trial[leaf]
     for atom in nodes:trial[atom]=trial[atom]+shift
     trial=self._clip_budget(trial,anchor,budget)
     if self._bad_chiral_count(trial)<before and self._bonds_angles_ok(trial) and len(self.geometry.bad_clashes(trial))<=len(self.geometry.bad_clashes(y)):
      y=trial;accepted=True;break
    if accepted:break
  return y
 def _clash_resolve(self,y,anchor,budget):
  # Separate the closest pair farther than the clash limit, because bond repair
  # pulls about 0.06 A back. Give the whole move to whichever atom still has room.
  g=self.geometry;y=y.copy()
  for _ in range(16):
   pairs=g.bad_clashes(y)
   if len(pairs)==0:break
   dist=np.linalg.norm(y[pairs[:,0]]-y[pairs[:,1]],axis=1);a,b=map(int,pairs[int(np.argmin(dist))])
   room=np.maximum(budget-np.linalg.norm(y[[a,b]]-anchor[[a,b]],axis=1),0.)
   gap=1.35-float(dist.min())
   if room.sum()<1e-6 or gap<=0:break
   take=np.minimum(room,gap*room/room.sum());v=y[a]-y[b];u=v/np.linalg.norm(v)
   trial=y.copy();trial[a]=trial[a]+take[0]*u;trial[b]=trial[b]-take[1]*u
   trial=self._clip_budget(trial,anchor,budget)
   trial=self._bond_passes(trial,anchor,budget,6);trial=self._angle_passes(trial,anchor,budget,8)
   if self._bonds_angles_ok(trial) and len(g.bad_clashes(trial))<len(pairs):y=trial
   else:break
  return y
 def _bond_minimize(self,y,anchor,budget):
  from scipy.optimize import minimize
  g=self.geometry
  def fun(flat):
   z=flat.reshape(-1,3);delta=z-anchor;value=1e-4*float((delta*delta).sum());grad=2e-4*delta
   a,b=g.bonds.T;v=z[a]-z[b];d=np.maximum(np.linalg.norm(v,axis=1),1e-12);error=d-g.lengths
   value+=float(error@error);gg=2*error[:,None]*v/d[:,None];np.add.at(grad,a,gg);np.add.at(grad,b,-gg)
   length=np.maximum(np.linalg.norm(delta,axis=1),1e-10);over=np.maximum(length-(budget-1e-4),0)
   value+=100.*float(over@over);grad+=200*over[:,None]*delta/length[:,None]
   return value,grad.ravel()
  res=minimize(fun,np.asarray(y,float).ravel(),jac=True,method='L-BFGS-B',options=dict(maxiter=250,maxls=20,ftol=1e-14,gtol=1e-8))
  return self._clip_budget(res.x.reshape(-1,3),anchor,budget)
 def direct_constraint_rescue(self,anchor):
  # Used only after both primary coupled projection and bounded overlap minimization fail. Bonds are closed one at a time, using whatever displacement each
  # atom still has inside 16 A. Ligand angles are corrected without reopening those
  # bonds. A wrong heavy-atom stereochemical center is repaired by moving its smallest
  # substituent branch to the orientation in the observed 0 ns structure. A move is
  # kept only when the same geometry check still passes.
  anchor=np.asarray(anchor,float).copy();budget=16.
  y=self._bond_passes(anchor,anchor,budget,80);y=self._angle_passes(y,anchor,budget,25)
  y=self._chiral_reference(y,anchor,budget);y=self._mirror_centers(y,anchor,budget);y=self._lift_flat(y,anchor,budget)
  y=self._angle_passes(y,anchor,budget,10);y=self._clash_resolve(y,anchor,budget)
  y=self._mirror_centers(y,anchor,budget);y=self._lift_flat(y,anchor,budget);y=self._angle_passes(y,anchor,budget,8)
  if self.geometry.quality(y)['bad_bonds']:
   alt=self._bond_minimize(anchor,anchor,budget);alt=self._angle_passes(alt,anchor,budget,15)
   alt=self._chiral_reference(alt,anchor,budget);alt=self._mirror_centers(alt,anchor,budget);alt=self._clash_resolve(alt,anchor,budget)
   if self.geometry.quality(alt)['passed']:y=alt
  q=self.geometry.quality(y);move=float(np.linalg.norm(y-anchor,axis=1).max())
  if q['passed'] and move<=budget+1e-6:return y
  return None
