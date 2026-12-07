"""Initial-structure local completion of model-unrepresented ACE/NME heavy atoms."""
import json
from pathlib import Path
import numpy as np
class CapCompletion:
 def __init__(self,bundle):
  bundle=Path(bundle);d=dict(np.load(bundle/'topology.npz'));self.ref=d['reference_A'][d['heavy_indices']]
  self.observed=np.load(bundle/'observed_to_heavy.npy');self.spec=json.loads((bundle/'cap_completion.json').read_text())
  assert len(set(self.observed))==len(self.observed)
  caps=[i for g in self.spec['groups'] for i in g['cap_heavy_indices']]
  assert set(self.observed).isdisjoint(caps) and set(self.observed)|set(caps)==set(range(len(self.ref))) and len(set(caps))==len(caps)
  self.inverse={int(v):i for i,v in enumerate(self.observed)}
  for g in self.spec['groups']:
   assert len(g['anchor_heavy_indices'])==3 and all(i in self.inverse for i in g['anchor_heavy_indices'])
 def complete(self,x):
  x=np.asarray(x,float);assert x.shape==(len(self.observed),3) and np.isfinite(x).all()
  full=self.ref.copy();full[self.observed]=x
  for g in self.spec['groups']:
   ix=g['anchor_heavy_indices'];a=self.ref[ix];b=x[[self.inverse[i] for i in ix]];ac=a.mean(0);bc=b.mean(0)
   assert np.linalg.norm(np.cross(b[1]-b[0],b[2]-b[0]))>1e-8,'Degenerate terminal backbone; cannot complete cap'
   u,_,vt=np.linalg.svd((a-ac).T@(b-bc));fix=np.eye(3);fix[-1,-1]=np.linalg.det(u@vt);rot=u@fix@vt
   cap=g['cap_heavy_indices'];full[cap]=(self.ref[cap]-ac)@rot+bc
  assert np.array_equal(full[self.observed],x)
  return full
