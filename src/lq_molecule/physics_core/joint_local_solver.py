"""Joint local nonbonded repulsion and peptide-planarity constraint solver."""
import time
import numpy as np
import torch
import openmm as mm
from openmm import unit
from openmm.app import PDBxFile
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from expanded_constraints import ExpandedConstraintRepair

class JointLocalPhysicsSolver(ExpandedConstraintRepair):
    def __init__(self,bundle):
        super().__init__(bundle)
        self.base_quality=self.geometry.quality
        self._initializing_base=False
        nb=next(f for f in self.system.getForces() if isinstance(f,mm.NonbondedForce))
        assert nb.getNonbondedMethod()==mm.NonbondedForce.NoCutoff
        inverse={int(a):i for i,a in enumerate(self.heavy)};n=len(self.heavy)
        sig=[];eps=[]
        for a in self.heavy:
            _,s,e=nb.getParticleParameters(int(a));sig.append(s.value_in_unit(unit.angstrom));eps.append(e.value_in_unit(unit.kilojoule_per_mole))
        sig=np.asarray(sig);eps=np.asarray(eps)
        self.pair_sigma=(sig[:,None]+sig[None,:])*.5
        self.pair_epsilon=np.sqrt(eps[:,None]*eps[None,:])
        for k in range(nb.getNumExceptions()):
            a,b,_,s,e=nb.getExceptionParameters(k)
            if a in inverse and b in inverse:
                i,j=inverse[a],inverse[b]
                self.pair_sigma[i,j]=self.pair_sigma[j,i]=s.value_in_unit(unit.angstrom)
                self.pair_epsilon[i,j]=self.pair_epsilon[j,i]=e.value_in_unit(unit.kilojoule_per_mole)
        def radius(energy):
            ep=self.pair_epsilon
            z=.5*(1+np.sqrt(1+energy/np.maximum(ep,1e-30)))
            return np.where(ep>0,self.pair_sigma/z**(1/6),0.)
        self.hard_r=radius(100.);self.inner_r=radius(90.)
        self.cutoff=float(self.inner_r.max()+.05)
        if 'atom_names' in self.data:
            names=self.data['atom_names'];resids=self.data['resindices']
        elif (self.bundle/'source.json').exists() and 'names' in __import__('json').loads((self.bundle/'source.json').read_text()):
            source=__import__('json').loads((self.bundle/'source.json').read_text())
            assert np.array_equal(source['atomic_numbers'],self.data['atomic_numbers'])
            assert np.max(abs(np.asarray(source['positions'])-self.data['reference_A']))<.002
            names=np.asarray(source['names']);resids=np.asarray(source['resindices'])
            assert len(names)==len(resids)==len(self.data['atomic_numbers'])
        else:
            cif=PDBxFile(str(self.bundle/'complex.cif'));atoms=list(cif.topology.atoms())
            assert len(atoms)==len(self.data['atomic_numbers'])
            assert np.array_equal([a.element.atomic_number for a in atoms],self.data['atomic_numbers'])
            assert np.max(abs(np.asarray(cif.positions.value_in_unit(unit.angstrom))-self.data['reference_A']))<.002
            names=np.array([a.name for a in atoms]);resids=np.array([a.residue.index for a in atoms])
        lig=set(self.data.get('ligand_indices',self.data.get('ligand_all_indices',np.empty(0,int))).tolist())
        residues={}
        for a in self.heavy:
            if int(a) not in lig:residues.setdefault(int(resids[a]),{})[str(names[a])]=int(a)
        bonds={tuple(sorted(map(int,e))) for e in self.data['bonds']};quart=[]
        for a,b in self.data['bonds']:
            if names[a]=='N' and names[b]=='C':a,b=b,a
            if names[a]!='C' or names[b]!='N' or a in lig or b in lig or resids[a]==resids[b]:continue
            ra=residues.get(int(resids[a]),{});rb=residues.get(int(resids[b]),{})
            if 'CA' not in ra or 'CA' not in rb:continue
            q=[ra['CA'],int(a),int(b),rb['CA']]
            if all(tuple(sorted((i,j))) in bonds for i,j in zip(q[:-1],q[1:])) and all(i in inverse for i in q):quart.append([inverse[i] for i in q])
        self.peptides=np.asarray(quart,int).reshape(-1,4)
        self.integration_metadata.update(revision='1.0.0',max_pair_LJ_kJmol=100.,max_peptide_planar_deviation_deg=45.,no_initial_torsion_lock=True)
        def quality(x):
            q=self.base_quality(x)
            if self._initializing_base:return q
            extra=self.local_quality(x);q.update(extra);q['passed']=bool(q['passed'] and extra['local_physics_passed'])
            return q
        self.geometry.quality=quality

    def pairs(self,x):
        p=cKDTree(x).query_pairs(self.cutoff,output_type='ndarray').reshape(-1,2)
        if len(p):p=p[self.pair_epsilon[p[:,0],p[:,1]]>0]
        return p

    def omega(self,x):
        if not len(self.peptides):return np.empty(0)
        p=x[self.peptides];b0=p[:,0]-p[:,1];b1=p[:,2]-p[:,1];b2=p[:,3]-p[:,2]
        b1=b1/np.maximum(np.linalg.norm(b1,axis=1)[:,None],1e-12)
        v=b0-(b0*b1).sum(1)[:,None]*b1;w=b2-(b2*b1).sum(1)[:,None]*b1
        return np.arctan2((np.cross(b1,v)*w).sum(1),(v*w).sum(1))

    def local_quality(self,x):
        p=self.pairs(x);max_e=0.;bad=0;mind=0.
        if len(p):
            i,j=p.T;d=np.linalg.norm(x[i]-x[j],axis=1);s6=(self.pair_sigma[i,j]/np.maximum(d,1e-10))**6;e=4*self.pair_epsilon[i,j]*(s6*s6-s6)
            max_e=float(max(0,e.max()));bad=int((e>100.+1e-5).sum());mind=float((d-self.hard_r[i,j]).min())
        omega=self.omega(x);dev=np.minimum(abs(omega),np.pi-abs(omega));tw=int((dev>np.deg2rad(45)+1e-7).sum())
        return dict(max_pair_LJ_kJmol=max_e,nonbonded_repulsive_pairs=bad,minimum_typed_distance_margin_A=mind,peptide_twists=tw,max_peptide_planar_deviation_deg=float(np.rad2deg(dev.max())) if len(dev) else None,local_physics_passed=bad==0 and tw==0)

    def objective(self,y,anchor,budget):
        geo=self.geometry;g=np.zeros_like(y);delta=y-anchor
        val=.0001*float((delta*delta).sum());g+=.0002*delta
        a,b=geo.bonds.T;v=y[a]-y[b];d=np.maximum(np.linalg.norm(v,axis=1),1e-12)
        bt=geo.bt-.002;err=d-np.clip(d,geo.lengths*(1-bt),geo.lengths*(1+bt))
        val+=float(err@err);z=2*err[:,None]*v/d[:,None];np.add.at(g,a,z);np.add.at(g,b,-z)
        av,un,vn,ru,rv,co=geo.angle_values(y);inner=np.maximum(geo.at-.003,geo.at*.9);err=av-np.clip(av,geo.theta-inner,geo.theta+inner)
        val+=float(err@err);si=np.sqrt(np.maximum(1-co*co,1e-12));ga=(co[:,None]*un-vn)/(ru*si)[:,None];gc=(co[:,None]*vn-un)/(rv*si)[:,None]
        for ix,gg in zip(geo.angles.T,(ga,-ga-gc,gc)):np.add.at(g,ix,2*err[:,None]*gg)
        a,b,c,d=self.chiral.T;u=y[b]-y[a];v=y[c]-y[a];w=y[d]-y[a];vol=(np.cross(u,v)*w).sum(1)
        err=np.minimum(vol*self.sign-self.minvolume-.01,0);val+=float(err@err)
        gb=np.cross(v,w);gc=np.cross(w,u);gd=np.cross(u,v)
        for ix,gg in zip((a,b,c,d),(-gb-gc-gd,gb,gc,gd)):np.add.at(g,ix,2*(err*self.sign)[:,None]*gg)
        p=self.pairs(y)
        if len(p):
            i,j=p.T;v=y[i]-y[j];d=np.maximum(np.linalg.norm(v,axis=1),1e-12);err=np.minimum(d-self.inner_r[i,j],0)
            val+=float(err@err);gg=2*err[:,None]*v/d[:,None];np.add.at(g,i,gg);np.add.at(g,j,-gg)
        # Local autograd only for peptide quartets; no derivative through
        # dynamic neighbor selection. Hinge is identically zero outside cutoff.
        if len(self.peptides):
            p=torch.tensor(y[self.peptides],dtype=torch.float64,requires_grad=True)
            b0=p[:,0]-p[:,1];b1=p[:,2]-p[:,1];b2=p[:,3]-p[:,2]
            b1=b1/torch.clamp(torch.linalg.vector_norm(b1,dim=1,keepdim=True),min=1e-12)
            v=b0-(b0*b1).sum(1,keepdim=True)*b1;w=b2-(b2*b1).sum(1,keepdim=True)*b1
            angle=torch.atan2((torch.linalg.cross(b1,v)*w).sum(1),(v*w).sum(1))
            dev=torch.minimum(angle.abs(),np.pi-angle.abs());e=torch.clamp(dev-np.deg2rad(40),min=0)
            loss=(e*e).sum();loss.backward();val+=float(loss.detach());np.add.at(g,self.peptides.ravel(),p.grad.numpy().reshape(-1,3))
        for ix in getattr(self,'base_groups',[]):
            a=y[ix]-y[ix].mean(0);_,_,v=np.linalg.svd(a,full_matrices=False);normal=v[-1];d=a@normal;val+=2*float(d@d);np.add.at(g,ix,4*d[:,None]*normal)
        length=np.maximum(np.linalg.norm(delta,axis=1),1e-12);over=np.maximum(length-(budget-1e-4),0)
        val+=100*float(over@over);g+=200*over[:,None]*delta/length[:,None]
        return val,g

    def base_geometry(self, coordinates, anchor):
        """Use the expanded backend geometry to seed the joint solve."""
        return ExpandedConstraintRepair.geometric(self, coordinates, anchor)

    def geometric(self,x,anchor=None):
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
            start=time.monotonic();calls=0
            def fun(flat):
                nonlocal calls
                calls+=1;value,grad=self.objective(flat.reshape(-1,3),anchor,budget);return value,grad.ravel()
            result=minimize(fun,y.ravel(),jac=True,method='L-BFGS-B',options=dict(maxiter=600,maxls=30,ftol=1e-14,gtol=1e-8,maxcor=16))
            y=result.x.reshape(-1,3);d=y-anchor;length=np.linalg.norm(d,axis=1);y=anchor+d*np.minimum(1.,budget/np.maximum(length,1e-12))[:,None]
            q=self.geometry.quality(y);attempts.append(dict(budget_A=budget,iterations=int(result.nit),calls=calls,seconds=time.monotonic()-start,optimizer_success=bool(result.success),after=q))
            if q['passed']:
                return y,dict(attempts=base['attempts'],joint_attempts=attempts,budget_A=budget,max_move_A=float(np.linalg.norm(y-anchor,axis=1).max()),method='joint_local_physics')
        error=RuntimeError('JOINT_GEOMETRY_INFEASIBLE');error.receipt=dict(base=base,joint_attempts=attempts);raise error
