import numpy as np
from fast_coupled import scatter_add,cross3
from peptide_kernel import peptide_loss_gradient

class FastObjectiveMixin:
    def objective(self,y,anchor,budget):
        geo=self.geometry;g=np.zeros_like(y);delta=y-anchor
        val=.0001*float((delta*delta).sum());g+=.0002*delta
        a,b=geo.bonds.T;v=y[a]-y[b];d=np.maximum(np.linalg.norm(v,axis=1),1e-12)
        bt=geo.bt-.002;err=d-np.clip(d,geo.lengths*(1-bt),geo.lengths*(1+bt))
        val+=float(err@err);z=2*err[:,None]*v/d[:,None];scatter_add(g,a,z);scatter_add(g,b,-z)
        av,un,vn,ru,rv,co=geo.angle_values(y);inner=np.maximum(geo.at-.003,geo.at*.9);err=av-np.clip(av,geo.theta-inner,geo.theta+inner)
        val+=float(err@err);si=np.sqrt(np.maximum(1-co*co,1e-12));ga=(co[:,None]*un-vn)/(ru*si)[:,None];gc=(co[:,None]*vn-un)/(rv*si)[:,None]
        for ix,gg in zip(geo.angles.T,(ga,-ga-gc,gc)):scatter_add(g,ix,2*err[:,None]*gg)
        a,b,c,d=self.chiral.T;u=y[b]-y[a];v=y[c]-y[a];w=y[d]-y[a];vol=(cross3(u,v)*w).sum(1)
        err=np.minimum(vol*self.sign-self.minvolume-.01,0);val+=float(err@err)
        gb=cross3(v,w);gc=cross3(w,u);gd=cross3(u,v)
        for ix,gg in zip((a,b,c,d),(-gb-gc-gd,gb,gc,gd)):scatter_add(g,ix,2*(err*self.sign)[:,None]*gg)
        p=self.pairs(y)
        if len(p):
            i,j=p.T;v=y[i]-y[j];d=np.maximum(np.linalg.norm(v,axis=1),1e-12);err=np.minimum(d-self.inner_r[i,j],0)
            val+=float(err@err);gg=2*err[:,None]*v/d[:,None];scatter_add(g,i,gg);scatter_add(g,j,-gg)
        if len(self.peptides):
            loss,pg=peptide_loss_gradient(y[self.peptides])
            val+=float(loss);scatter_add(g,self.peptides.ravel(),pg.reshape(-1,3))
        for ix in getattr(self,'base_groups',[]):
            a=y[ix]-y[ix].mean(0);_,_,v=np.linalg.svd(a,full_matrices=False);normal=v[-1];d=a@normal;val+=2*float(d@d);scatter_add(g,ix,4*d[:,None]*normal)
        length=np.maximum(np.linalg.norm(delta,axis=1),1e-12);over=np.maximum(length-(budget-1e-4),0)
        val+=100*float(over@over);g+=200*over[:,None]*delta/length[:,None]
        return val,g

