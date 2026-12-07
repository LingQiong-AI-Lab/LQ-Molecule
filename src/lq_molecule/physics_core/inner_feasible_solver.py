"""Joint local solver with early termination once inner physical guards are satisfied."""
import time
import numpy as np
from scipy.optimize import minimize
class FeasiblePoint(Exception):
    def __init__(self,x):self.x=x.copy()
class InnerFeasibleMixin:
    def geometric(self,x,anchor=None):
        # Compute base geometric initialization, then run joint local solve.
        anchor=np.asarray(x,float).copy() if anchor is None else anchor.copy();x=np.asarray(x,float)
        if self.geometry.quality(x)['passed']:
            return x.copy(),dict(attempts=[],budget_A=.15,max_move_A=0.,method='already_jointly_feasible')
        self._initializing_base=True
        try:y,base=self.base_geometry(x,anchor)
        finally:self._initializing_base=False
        if self.geometry.quality(y)['passed']:return y,base
        attempts=[]
        for budget in [.15,.5,2.,4.,8.,16.]:
            if budget+1e-8<base['max_move_A']:continue
            start=time.monotonic();calls=0;iterations=0;early=False
            def fun(flat):
                nonlocal calls
                calls+=1;v,g=self.objective(flat.reshape(-1,3),anchor,budget);return v,g.ravel()
            def callback(flat):
                nonlocal iterations
                iterations+=1;z=flat.reshape(-1,3)
                if np.linalg.norm(z-anchor,axis=1).max()>budget-1e-5:return
                q=self.geometry.quality(z)
                if q['passed'] and q['max_pair_LJ_kJmol']<=90.+1e-5 and q['max_peptide_planar_deviation_deg']<=40.+1e-6:raise FeasiblePoint(z)
            try:
                result=minimize(fun,y.ravel(),jac=True,method='L-BFGS-B',callback=callback,options=dict(maxiter=600,maxls=30,ftol=1e-14,gtol=1e-8,maxcor=16))
                y=result.x.reshape(-1,3);iterations=int(result.nit);success=bool(result.success)
            except FeasiblePoint as result:y=result.x;early=True;success=False
            d=y-anchor;length=np.linalg.norm(d,axis=1);y=anchor+d*np.minimum(1.,budget/np.maximum(length,1e-12))[:,None]
            q=self.geometry.quality(y);attempts.append(dict(budget_A=budget,iterations=iterations,calls=calls,seconds=time.monotonic()-start,optimizer_success=success,early_feasible=early,after=q))
            if q['passed']:return y,dict(attempts=base['attempts'],joint_attempts=attempts,budget_A=budget,max_move_A=float(np.linalg.norm(y-anchor,axis=1).max()),method='joint_inner_feasible')
        error=RuntimeError('INNER_JOINT_INFEASIBLE');error.receipt=dict(base=base,joint_attempts=attempts);error.last_y=y.copy();raise error
