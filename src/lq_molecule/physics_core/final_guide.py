"""Continuous late denoising soft guidance paired with certified terminal projection.

Intermediate noisy proposals are not treated as final molecular structures.
Final composite soft+strict displacement retains the original 16A outer bound.
"""
import torch
from integrated_guide import IntegratedGuide
from openmm_runner import StrictStepGuide

class DenoiseFinalGuide:
    def __init__(self,service,mask,active_steps,n_step,**kwargs):
        config=kwargs['config']
        self.service=service
        self.soft=IntegratedGuide(service,mask,[],n_step,**kwargs)
        strict_kwargs={k:v for k,v in kwargs.items() if k not in ('config','parameter_path')}
        self.active_steps=set(active_steps)
        assert n_step in self.active_steps
        self.strict=StrictStepGuide(service,mask,active_steps,n_step,**strict_kwargs)
        self.mask=mask;self.n_step=n_step

    @property
    def denoise_step(self):return self.soft.denoise_step

    def reset_window(self):
        self.soft.reset_window();self.strict.reset_window()

    def correct(self,noisy,clean,proposed,sigma,observed_frame_mask=None,edm_coefficient=None):
        guided,sr=self.soft.correct(noisy,clean,proposed,sigma,observed_frame_mask,edm_coefficient)
        if self.denoise_step in self.active_steps:
            ids=torch.as_tensor(self.mask,device=guided.device)
            shift=(guided-proposed)[...,ids,:].reshape(-1,int(ids.sum()),3)
            margins=torch.linalg.vector_norm(shift,dim=-1).amax(1)
            indices=[i for i in range(len(margins)) if observed_frame_mask is None or not observed_frame_mask[i]]
            self.service.composite_soft_max_move_A=margins[indices].detach().cpu().tolist()
            assert max(self.service.composite_soft_max_move_A)<=.4001
        final,receipt=self.strict.correct(noisy,clean,guided,sigma,observed_frame_mask)
        assert self.soft.denoise_step==self.strict.denoise_step
        receipt.update({k:v for k,v in sr.items() if k not in ('step','active','sigma')})
        if self.denoise_step in self.active_steps:
            ids=torch.as_tensor(self.mask,device=final.device)
            d=(final-proposed)[...,ids,:].reshape(-1,int(ids.sum()),3)
            moves=torch.linalg.vector_norm(d,dim=-1).amax(1)
            indices=[i for i in range(len(moves)) if observed_frame_mask is None or not observed_frame_mask[i]]
            moves=moves[indices]
            assert torch.isfinite(final).all() and moves.max()<=16.+1e-5,'Composite final move exceeds original outer trust region'
            ladder=[.15,.5,2.,4.,8.,16.]
            receipt['composite_final_moves_A']=moves.tolist()
            receipt['composite_final_budgets_A']=[next(b for b in ladder if m<=b+1e-5) for m in moves.tolist()]
            receipt['strict_policy']='certified energy and geometry acceptance at final step; composite displacement audited against original proposal'
        return final,receipt
