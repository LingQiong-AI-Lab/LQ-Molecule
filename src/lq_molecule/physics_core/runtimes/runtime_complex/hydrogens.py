"""Differentiable fixed-topology hydrogen completion from local heavy-atom frames.
No protonation or chemical identity is inferred during diffusion. A prevalidated
all-atom reference, exact heavy mapping and bond graph are required.
"""
import numpy as np,torch
class HydrogenCompletion:
 def __init__(self,reference_A,atomic_numbers,bonds,heavy_indices):
  self.ref=torch.tensor(reference_A,dtype=torch.float64);self.z=np.asarray(atomic_numbers);self.heavy=np.asarray(heavy_indices,dtype=int)
  assert set(self.heavy)==set(np.flatnonzero(self.z!=1)),'Every non-hydrogen must map exactly once'
  self.inverse={int(a):i for i,a in enumerate(self.heavy)};graph={i:set() for i in range(len(self.z))}
  for a,b in np.asarray(bonds)[:,:2]:graph[int(a)].add(int(b));graph[int(b)].add(int(a))
  self.frames=[]
  for h in np.flatnonzero(self.z==1):
   parents=[a for a in graph[h] if self.z[a]!=1];assert len(parents)==1,'Hydrogen must have one bonded heavy parent'
   a=parents[0];seen={a};frontier={a}
   for _ in range(4):
    frontier={v for u in frontier for v in graph[u] if self.z[v]!=1}-seen;seen|=frontier
   near=sorted(seen-{a},key=lambda b:float((self.ref[b]-self.ref[a]).square().sum()))
   chosen=None
   for b in near:
    for c in near:
     if b!=c and float(torch.linalg.cross(self.ref[b]-self.ref[a],self.ref[c]-self.ref[a]).norm())>1e-3:chosen=(a,b,c);break
    if chosen:break
   if chosen is None:raise ValueError('No noncollinear bonded heavy frame; explicit special-species handling required')
   a,b,c=chosen;basis=self.basis(self.ref[a],self.ref[b],self.ref[c]);local=basis.T@(self.ref[h]-self.ref[a]);self.frames.append((int(h),*[self.inverse[v] for v in chosen],local))
 @staticmethod
 def basis(a,b,c):
  e1=b-a;e1=e1/torch.linalg.vector_norm(e1).clamp_min(1e-12);e3=torch.linalg.cross(e1,c-a);norm=torch.linalg.vector_norm(e3)
  if float(norm)<1e-8:raise FloatingPointError('Degenerate hydrogen frame')
  e3=e3/norm;e2=torch.linalg.cross(e3,e1);return torch.stack([e1,e2,e3],dim=-1)
 def __call__(self,heavy):
  full=heavy.new_zeros((len(self.z),3));full[self.heavy]=heavy
  for h,a,b,c,local in self.frames:full[h]=heavy[a]+self.basis(heavy[a],heavy[b],heavy[c])@local.to(heavy)
  return full
class CompletedPotential:
 def __init__(self,potential,completion):self.potential=potential;self.completion=completion
 def energy_forces(self,xyz_A):
  with torch.enable_grad():
   x=torch.tensor(xyz_A,dtype=torch.float64,requires_grad=True);full=self.completion(x);energy,forces=self.potential.energy_forces(full.detach().numpy())
   pulled,=torch.autograd.grad(full,x,grad_outputs=torch.as_tensor(forces,dtype=full.dtype))
  return energy,pulled.detach().numpy()
