"""Integrated geometric and stereochemical constraint hierarchy with protein angle bounds."""
import numpy as np
from fragment_repair import FragmentSeededRepair
from protein_angle_extension import ProteinAngleRepairExtension

from coupled_interval import IntervalCoupledMixin

class ExpandedConstraintRepair(IntervalCoupledMixin, FragmentSeededRepair):
    def __init__(self, bundle):
        super().__init__(bundle)
        self.native_geometric_function = type(self).geometric.__qualname__
        self.native_physical_function = type(self).project_certified.__qualname__
        native_geo = self.geometry
        native_quality = native_geo.quality
        extension = ProteinAngleRepairExtension(bundle, protein_tolerance=.25, geometry_only=True)
        # Retain native clash exclusions, protein/cap adapters, and native
        # projector settings; extend only the bonded-angle constraint table.
        n = len(native_geo.angles)
        assert np.array_equal(native_geo.angles, extension.original_angles)
        assert np.array_equal(native_geo.theta, extension.original_theta)
        native_geo.angles = extension.geometry.angles.copy()
        native_geo.theta = extension.geometry.theta.copy()
        native_geo.at = extension.angle_tolerances.copy()
        # Intersect the original FF interval with an interval around the
        # observed initial-structure angle. No future coordinates or case labels.
        ff_theta = native_geo.theta.copy()
        init_theta = native_geo.angle_values(self.data['reference_A'][self.heavy])[0]
        lower = np.maximum(ff_theta[n:] - .25, init_theta[n:] - .25)
        upper = np.minimum(ff_theta[n:] + .25, init_theta[n:] + .25)
        if not np.all(upper > lower):
            raise ValueError('INITIAL_FF_PROTEIN_ANGLE_INTERVALS_DISJOINT')
        native_geo.theta[n:] = (lower + upper) / 2
        native_geo.at[n:] = (upper - lower) / 2
        extension.angle_tolerances = native_geo.at.copy()
        # Union old stereochemistry and expanded heavy-atom stereochemistry.
        rows = {tuple(map(int,row)): (float(s),float(v)) for row,s,v in
                zip(self.chiral,self.sign,self.minvolume)}
        for row,s,v in zip(extension.chiral,extension.sign,extension.minvolume):
            key=tuple(map(int,row))
            if key in rows:
                assert rows[key][0] == float(s)
                rows[key]=(float(s),max(rows[key][1],float(v)))
            else: rows[key]=(float(s),float(v))
        self.chiral=np.array(list(rows),int).reshape(-1,4)
        self.sign=np.array([v[0] for v in rows.values()])
        self.minvolume=np.array([v[1] for v in rows.values()])
        extension.geometry=native_geo
        extension.chiral=self.chiral;extension.sign=self.sign;extension.minvolume=self.minvolume
        self._expanded=extension
        def quality(x):
            q=extension.expanded_quality(x)
            old=native_quality(x)
            av = native_geo.angle_values(x)[0]
            q['protein_bad_angles'] = int((np.abs(av[n:] - native_geo.theta[n:]) > native_geo.at[n:] + 1e-6).sum())
            q['forcefield_protein_bad_angles'] = int((np.abs(av[n:] - ff_theta[n:]) > .25 + 1e-6).sum())
            q['initial_protein_bad_angles'] = int((np.abs(av[n:] - init_theta[n:]) > .25 + 1e-6).sum())
            q['native_constraints_passed']=bool(old['passed'])
            q['passed']=bool(q['passed'] and old['passed'] and q['forcefield_protein_bad_angles']==0 and q['initial_protein_bad_angles']==0)
            return q
        native_geo.quality=quality
        self.integration_metadata=dict(revision='1.0.0',original_geometric=self.native_geometric_function,
            original_physical=self.native_physical_function,ligand_angles=n,
            protein_angles=extension.protein_angle_count,chirality_constraints=len(self.chiral),
            coupled_angle_inner_rule='min(0.14, max(tolerance-0.01, tolerance*0.5))', protein_ff_tolerance_rad=.25, protein_initial_tolerance_rad=.25,
            target_source='intersection_FF_and_initial_structure_only',
            minimum_effective_protein_tolerance_rad=float(native_geo.at[n:].min()),
            single_original_proposal_anchor=True,standalone_polish=False,budgets_A=[.15,.5,2.,4.,8.,16.])

    def _bonds_angles_ok(self,y):
        # Native direct-rescue helper assumed a scalar angle tolerance.
        # Keep its semantics while applying the per-angle ligand/protein limits.
        g=self.geometry
        d=np.linalg.norm(y[g.bonds[:,0]]-y[g.bonds[:,1]],axis=1)
        return bool(np.all(np.abs(d-g.lengths)/g.lengths<=g.bt+1e-6) and
                    np.all(np.abs(g.angle_values(y)[0]-g.theta)<=g.at+1e-6))
