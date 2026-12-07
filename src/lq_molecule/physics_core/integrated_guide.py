"""Clean-coordinate physical gradients incorporated into the EDM update."""
import time
import torch
from openmm_runner import StrictStepGuide
from torch_physics import SoftPhysicsObjective

class IntegratedGuide(StrictStepGuide):
    def __init__(self,*args,parameter_path,config,**kwargs):
        super().__init__(*args,**kwargs)
        self.objective=SoftPhysicsObjective(parameter_path);self.config=config;self.spent=None

    def reset_window(self):
        super().reset_window();self.spent=None

    def correct(self,noisy,clean,proposed,sigma,observed_frame_mask=None,edm_coefficient=None):
        # Apply strict terminal projection on active steps prior to soft guidance.
        result,receipt=super().correct(noisy,clean,proposed,sigma,observed_frame_mask)
        step=self.denoise_step;c=self.config
        if step not in c['steps'] or float(sigma)>c['max_sigma']:
            return result,receipt
        assert step not in self.active_steps,'Soft/strict budgets must not be independently reset at the same step'
        assert edm_coefficient is not None and 0<float(edm_coefficient)<=2
        start=time.monotonic();mask=torch.as_tensor(self.mask,device=clean.device)
        sub=clean[...,mask,:];shape=sub.shape;x=sub.reshape(-1,shape[-2],3)
        indices=[i for i in range(len(x)) if observed_frame_mask is None or not observed_frame_mask[i]]
        ix=torch.tensor(indices,device=x.device);perm=torch.as_tensor(self.perm,device=x.device)
        inverse=torch.as_tensor(self.inv_perm,device=x.device)
        clean_observed=x[ix][:,perm]
        # Activation ramps with denoising step; accumulated path has a fixed cap.
        ramp=(step-min(c['steps'])+1)/(max(c['steps'])-min(c['steps'])+1)
        budget=c['clean_step_budget_A']*ramp
        correction,details=self.objective.correct(clean_observed,budget,c['iterations'])
        shift=correction[:,inverse]*float(edm_coefficient)
        if self.spent is None:self.spent=torch.zeros_like(shift[...,0])
        remaining=(c['total_path_budget_A']-self.spent).clamp(min=0)
        length=torch.linalg.vector_norm(shift,dim=-1)
        shift=shift*(remaining/length.clamp_min(1e-12)).clamp(max=1)[...,None]
        self.spent+=torch.linalg.vector_norm(shift,dim=-1)
        assert self.spent.max()<=c['total_path_budget_A']+1e-6
        target=result[...,mask,:].reshape(-1,shape[-2],3).clone();target[ix]+=shift
        result=result.clone();result[...,mask,:]=target.reshape(shape)
        if observed_frame_mask is not None:
            obs=torch.tensor(observed_frame_mask,device=result.device,dtype=torch.bool)
            assert torch.equal(result.reshape(len(x),result.shape[-2],3)[obs],proposed.reshape(len(x),proposed.shape[-2],3)[obs])
        assert torch.equal(result[...,~mask,:],proposed[...,~mask,:])
        receipt.update(soft_active=True,edm_coefficient=float(edm_coefficient),soft=details,
                       max_applied_shift_A=float(torch.linalg.vector_norm(shift,dim=-1).max()),
                       max_cumulative_path_A=float(self.spent.max()),guide_seconds=time.monotonic()-start)
        return result,receipt
