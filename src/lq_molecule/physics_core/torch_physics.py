"""Differentiable coordinate hinge objective with force-field typed interaction radii.

No force-field fitting, no reference trajectory access, no network gradients.
Neighbor selection is detached; omitted pairs have identically zero penalty.
"""
import math
import numpy as np
import torch

class SoftPhysicsObjective:
    def __init__(self,path,device='cuda',dtype=torch.float64):
        d=dict(np.load(path,allow_pickle=False));self.p={}
        for k,v in d.items():
            if k=='reference':continue
            self.p[k]=torch.tensor(v,device=device,dtype=torch.long if v.dtype.kind in 'iu' else dtype)
        self.dtype=dtype;self.device=device

    @torch.no_grad()
    def neighbors(self,x,skin=0.):
        b,n,_=x.shape;rr=self.p['inner_r'];out=[]
        # Direct pair distances avoid cancellation of squared norms.
        for start in range(0,n,128):
            end=min(start+128,n)
            dist=torch.cdist(x[:,start:end],x,compute_mode='donot_use_mm_for_euclid_dist')
            valid=(dist<rr[None,start:end]+skin)&(rr[None,start:end]>0)
            valid&=(torch.arange(start,end,device=x.device)[:,None]<torch.arange(n,device=x.device)[None,:])[None]
            ids=valid.nonzero();ids[:,1]+=start;out.append(ids)
        return torch.cat(out,0)

    def terms(self,y,anchor,budget,pairs):
        p=self.p;delta=y-anchor;terms={};norm=lambda z:torch.linalg.vector_norm(z,dim=-1).clamp_min(1e-12)
        terms['anchor']=.0001*delta.square().sum((1,2))
        a,b=p['bonds'].T;dist=norm(y[:,a]-y[:,b]);bt=p['bt']-.002
        err=dist-torch.clamp(dist,min=p['lengths']*(1-bt),max=p['lengths']*(1+bt));terms['bond']=err.square().sum(1)
        a,b,c=p['angles'].T;u=y[:,a]-y[:,b];v=y[:,c]-y[:,b]
        co=((u/norm(u)[...,None])*(v/norm(v)[...,None])).sum(-1).clamp(-1+1e-12,1-1e-12)
        angle=torch.acos(co);inner=torch.maximum(p['at']-.003,p['at']*.9)
        err=angle-torch.clamp(angle,min=p['theta']-inner,max=p['theta']+inner);terms['angle']=err.square().sum(1)
        a,b,c,d=p['chiral'].T;u=y[:,b]-y[:,a];v=y[:,c]-y[:,a];w=y[:,d]-y[:,a]
        vol=(torch.linalg.cross(u,v)*w).sum(-1);err=(vol*p['sign']-p['minvolume']-.01).clamp(max=0);terms['chiral']=err.square().sum(1)
        f,i,j=pairs.T;dist=norm(y[f,i]-y[f,j]);err=(dist-p['inner_r'][i,j]).clamp(max=0)
        terms['repulsion']=y.new_zeros(y.shape[0]).index_add(0,f,err.square())
        q=y[:,p['peptides']];b0=q[:,:,0]-q[:,:,1];b1=q[:,:,2]-q[:,:,1];b2=q[:,:,3]-q[:,:,2]
        b1=b1/norm(b1)[...,None];v=b0-(b0*b1).sum(-1)[...,None]*b1;w=b2-(b2*b1).sum(-1)[...,None]*b1
        om=torch.atan2((torch.linalg.cross(b1,v)*w).sum(-1),(v*w).sum(-1));dev=torch.minimum(om.abs(),math.pi-om.abs())
        terms['peptide']=(dev-math.radians(40)).clamp(min=0).square().sum(1)
        plane=y.new_zeros(y.shape[0])
        for key,ix in p.items():
            if key.startswith('plane_'):
                z=y[:,ix]-y[:,ix].mean(1,keepdim=True)
                # Envelope derivative: no SVD gradient through fitted normal.
                normal=torch.linalg.svd(z.detach(),full_matrices=False)[2][:,-1]
                plane=plane+2*(z*normal[:,None]).sum(-1).square().sum(1)
        terms['plane']=plane
        terms['budget']=100*(norm(delta)-(budget-1e-4)).clamp(min=0).square().sum(1)
        return terms

    def __call__(self,y,anchor,budget,pairs):
        return sum(self.terms(y,anchor,budget,pairs).values())

    def correct(self,clean,budget,iterations=16):
        # Works even when the denoiser is wrapped in inference_mode/no_grad.
        with torch.inference_mode(False),torch.enable_grad(),torch.autocast(device_type='cuda',enabled=False):
            x=clean.detach().to(dtype=self.dtype).clone();y=x.clone();pairs=self.neighbors(x,skin=2*budget)
            initial=self(y,x,budget,pairs).detach();cur=initial
            accepted=0
            for _ in range(iterations):
                y.requires_grad_(True);loss=self(y,x,budget,pairs)
                grad=torch.autograd.grad(loss.sum(),y)[0]
                if not torch.isfinite(grad).all():raise RuntimeError('NONFINITE_PHYSICS_GRADIENT')
                with torch.no_grad():
                    direction=-grad
                    scale=(.025/torch.linalg.vector_norm(direction,dim=-1).amax(1).clamp_min(1e-12)).clamp(max=.1)
                    direction*=scale[:,None,None]
                    best=y.detach();best_loss=loss.detach()
                    for ls in range(5):
                        proposal=y.detach()+direction*(.5**ls);d=proposal-x
                        proposal=x+d*(budget/torch.linalg.vector_norm(d,dim=-1).clamp_min(1e-12)).clamp(max=1)[...,None]
                        value=self(proposal,x,budget,pairs);ok=value<best_loss
                        best=torch.where(ok[:,None,None],proposal,best);best_loss=torch.where(ok,value,best_loss)
                    accepted+=int((best_loss<loss.detach()).sum());y=best.detach();cur=best_loss
            d=y-x
            assert torch.linalg.vector_norm(d,dim=-1).max()<=budget+1e-8
            assert torch.all(cur<=initial+1e-9)
            receipt=dict(initial_loss=float(initial.sum()),final_loss=float(cur.sum()),accepted_frame_updates=accepted,
                         max_clean_correction_A=float(torch.linalg.vector_norm(d,dim=-1).max()),neighbor_pairs=len(pairs),iterations=iterations)
            return d.to(dtype=clean.dtype),receipt
