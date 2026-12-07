"""Protein heavy-atom bond-angle constraint extension and bounded coordinate polish."""
import time
import json
import types
from pathlib import Path
from itertools import combinations
import numpy as np
import openmm as mm
from openmm import unit
from scipy.optimize import minimize
from fragment_repair import FragmentSeededRepair
from adaptive_repair import ObservedProjector


def scatter(gradient, indices, values):
    """Sparse additive scatter with deterministic per-component reduction."""
    for component in range(3):
        gradient[:, component] += np.bincount(
            indices, weights=values[:, component], minlength=len(gradient))


class ProteinAngleRepairExtension(FragmentSeededRepair):
    def __init__(self, bundle, protein_tolerance=.25, geometry_only=False):
        self.geometry_only = bool(geometry_only)
        if not geometry_only:
            super().__init__(bundle)
        else:
            # Identical geometric state, without constructing unused OpenMM
            # contexts or H completion for a heavy-only post-processing test.
            self.bundle = Path(bundle)
            self.data = dict(np.load(self.bundle / 'topology.npz'))
            self.heavy = self.data['heavy_indices']
            self.geometry = ObservedProjector(bundle)
            inverse = {int(v): k for k, v in enumerate(self.heavy)}
            graph = [set() for _ in self.data['atomic_numbers']]
            for a, b in self.data['bonds'][:, :2]:
                graph[int(a)].add(int(b))
                graph[int(b)].add(int(a))
            rows = []
            for center, neighbors in enumerate(graph):
                if len(neighbors) == 4 and center in inverse:
                    for triple in combinations(sorted(neighbors), 3):
                        if all(v in inverse for v in triple):
                            rows.append([inverse[center], *[inverse[v] for v in triple]])
            self.chiral = np.asarray(rows, int).reshape(-1, 4)
            reference = self.data['reference_A'][self.heavy]
            vol = self.volumes(reference)
            self.chiral = self.chiral[np.abs(vol) > .1]
            vol = self.volumes(reference)
            self.sign = np.sign(vol)
            self.minvolume = np.minimum(np.abs(vol) * .2, .5)
        geo = self.geometry
        self.original_angles = geo.angles.copy()
        self.original_theta = geo.theta.copy()
        self.ligand_angle_count = len(geo.angles)
        known = {tuple(sorted((int(a), int(c))) + [int(b)])
                 for a, b, c in geo.angles}
        inverse = {int(v): k for k, v in enumerate(self.heavy)}
        system = mm.XmlSerializer.deserialize((self.bundle / 'complex.xml').read_text())
        protein, targets = [], []
        for force in system.getForces():
            if isinstance(force, mm.HarmonicAngleForce):
                for j in range(force.getNumAngles()):
                    a, b, c, theta, strength = force.getAngleParameters(j)
                    if not all(int(v) in inverse for v in (a, b, c)):
                        continue
                    row = tuple(inverse[int(v)] for v in (a, b, c))
                    key = tuple(sorted((row[0], row[2])) + [row[1]])
                    if key in known:
                        continue
                    if strength.value_in_unit(unit.kilojoule_per_mole / unit.radian**2) <= 0:
                        continue
                    known.add(key)
                    protein.append(row)
                    targets.append(theta.value_in_unit(unit.radian))
        self.protein_angle_count = len(protein)
        geo.angles = np.concatenate((geo.angles, np.asarray(protein, int).reshape(-1, 3)))
        geo.theta = np.concatenate((geo.theta, targets))
        # Per-angle bounds preserve the existing ligand limit exactly.
        self.angle_tolerances = np.r_[np.full(self.ligand_angle_count, geo.at),
                                      np.full(len(protein), protein_tolerance)]
        self.protein_tolerance = float(protein_tolerance)
        geo.at = self.angle_tolerances
        geo.quality = self.expanded_quality
        # The legacy coupled solver uses a scalar +/-0.14 interval. It remains
        # conservative but is bypassed by the bounded polish below.

    def expanded_quality(self, x):
        geo = self.geometry
        lengths = np.linalg.norm(x[geo.bonds[:, 0]] - x[geo.bonds[:, 1]], axis=1)
        be = np.abs(lengths / geo.lengths - 1)
        ae = np.abs(geo.angle_values(x)[0] - geo.theta)
        cv = self.volumes(x) * self.sign
        clashes = geo.bad_clashes(x)
        nb = int((be > geo.bt + 1e-6).sum())
        na = int((ae > self.angle_tolerances + 1e-6).sum())
        nc = int((cv < self.minvolume - 1e-6).sum())
        return dict(passed=bool(np.isfinite(x).all() and nb == na == nc == len(clashes) == 0),
                    bad_bonds=nb, bad_angles=na, chiral_violations=nc, clashes=len(clashes),
                    protein_bad_angles=int((ae[self.ligand_angle_count:] >
                        self.protein_tolerance + 1e-6).sum()),
                    ligand_bad_angles=int((ae[:self.ligand_angle_count] >
                        self.angle_tolerances[:self.ligand_angle_count] + 1e-6).sum()),
                    max_bond_relative_error=float(be.max()),
                    max_angle_error_rad=float(ae.max()) if len(ae) else 0.)

    def objective(self, flat, anchor, budget):
        """Hinge constraints with analytic gradient and proposal displacement cost."""
        geo = self.geometry
        y = flat.reshape(-1, 3)
        delta = y - anchor
        value = .0001 * float((delta * delta).sum())
        grad = .0002 * delta
        a, b = geo.bonds.T
        v = y[a] - y[b]
        length = np.maximum(np.linalg.norm(v, axis=1), 1e-12)
        error = length - np.clip(length, geo.lengths * (1 - geo.bt + .015),
                                geo.lengths * (1 + geo.bt - .015))
        active = np.flatnonzero(error)
        value += float(error @ error)
        z = 2 * error[active, None] * v[active] / length[active, None]
        scatter(grad, a[active], z)
        scatter(grad, b[active], -z)
        values, un, vn, ru, rv, cosine = geo.angle_values(y)
        inner = self.angle_tolerances - .025
        error = values - np.clip(values, geo.theta - inner, geo.theta + inner)
        active = np.flatnonzero(error)
        value += float(error @ error)
        sine = np.sqrt(np.maximum(1 - cosine[active]**2, 1e-12))
        ga = (cosine[active, None] * un[active] - vn[active]) / (ru[active] * sine)[:, None]
        gc = (cosine[active, None] * vn[active] - un[active]) / (rv[active] * sine)[:, None]
        for index, direction in zip(geo.angles[active].T, (ga, -ga - gc, gc)):
            scatter(grad, index, 2 * error[active, None] * direction)
        pairs = geo.bad_clashes(y)
        if len(pairs):
            a, b = pairs.T
            v = y[a] - y[b]
            d = np.maximum(np.linalg.norm(v, axis=1), 1e-12)
            error = d - (geo.cd + .015)
            value += float(error @ error)
            z = 2 * error[:, None] * v / d[:, None]
            scatter(grad, a, z)
            scatter(grad, b, -z)
        if len(self.chiral):
            a, b, c, d = self.chiral.T
            u, v, w = y[b] - y[a], y[c] - y[a], y[d] - y[a]
            volume = np.einsum('ij,ij->i', np.cross(u, v), w)
            error = np.minimum(volume * self.sign - self.minvolume - .015, 0)
            value += float(error @ error)
            gb, gc, gd = np.cross(v, w), np.cross(w, u), np.cross(u, v)
            active = np.flatnonzero(error)
            for idx, direction in zip((a, b, c, d), (-gb-gc-gd, gb, gc, gd)):
                scatter(grad, idx[active],
                        2 * (error[active] * self.sign[active])[:, None] * direction[active])
        length = np.maximum(np.linalg.norm(delta, axis=1), 1e-12)
        over = np.maximum(length - (budget - 1e-4), 0)
        value += 100 * float(over @ over)
        grad += 200 * over[:, None] * delta / length[:, None]
        return value, grad.ravel()

    def polish_existing(self, x, budgets=(.15, .35, .75), max_seconds=45., max_iterations=300):
        """Return explicit status. Failed attempts never become certified frames."""
        begin = time.monotonic()
        anchor = np.asarray(x, dtype=float).copy()
        before = self.expanded_quality(anchor)
        attempts = []
        if before['passed']:
            return anchor, dict(status='PASS_UNCHANGED', before=before, after=before,
                                attempts=[], max_move_A=0., rms_move_A=0.,
                                seconds=time.monotonic()-begin, physical_energy_evaluated=False)
        y = anchor.copy()
        for budget in budgets:
            calls = 0
            state = {'steps': 0, 'feasible': None}
            class Feasible(Exception): pass
            class Deadline(Exception): pass
            def fun(flat):
                nonlocal calls
                calls += 1
                if time.monotonic() - begin > max_seconds:
                    raise Deadline()
                return self.objective(flat, anchor, budget)
            def callback(flat):
                state['steps'] += 1
                if state['steps'] % 5:
                    return
                z = flat.reshape(-1, 3)
                shift = z - anchor
                z = anchor + shift * np.minimum(1., budget / np.maximum(
                    np.linalg.norm(shift, axis=1), 1e-15))[:, None]
                if self.expanded_quality(z)['passed']:
                    state['feasible'] = z.copy()
                    raise Feasible()
            try:
                result = minimize(fun, y.ravel(), jac=True, callback=callback, method='L-BFGS-B',
                                  options=dict(maxiter=max_iterations, maxls=25, ftol=1e-13,
                                               gtol=1e-7, maxcor=10))
                y = result.x.reshape(-1, 3)
                reason = str(result.message)
            except Feasible:
                y = state['feasible']
                reason = 'explicit_constraint_early_stop'
            except Deadline:
                attempts.append(dict(budget_A=budget, calls=calls, reason='TIME_LIMIT'))
                break
            shift = y - anchor
            y = anchor + shift * np.minimum(1., budget / np.maximum(
                np.linalg.norm(shift, axis=1), 1e-15))[:, None]
            quality = self.expanded_quality(y)
            attempts.append(dict(budget_A=budget, calls=calls, iterations=state['steps'],
                                 reason=reason, after=quality))
            if quality['passed']:
                shift = np.linalg.norm(y-anchor, axis=1)
                return y, dict(status='PASS_REPAIRED', before=before, after=quality,
                              attempts=attempts, max_move_A=float(shift.max()),
                              rms_move_A=float(np.sqrt(np.mean(shift**2))),
                              seconds=time.monotonic()-begin, physical_energy_evaluated=False)
        return anchor, dict(status='FAILED_UNREPAIRED', before=before, after=before,
                            attempts=attempts, max_move_A=0., rms_move_A=0.,
                            seconds=time.monotonic()-begin, physical_energy_evaluated=False)

    def polish_with_rescue(self, x, budgets=(.15, .35, .75)):
        """Two finite solve stages; no constraint or displacement relaxation."""
        y, first = self.polish_existing(x, budgets=budgets, max_iterations=300)
        if first['status'].startswith('PASS'):
            return y, first
        y, second = self.polish_existing(x, budgets=budgets, max_iterations=1200)
        second['initial_attempt'] = first
        second['seconds'] += first['seconds']
        second['solver_rescue'] = '1200 iterations after unresolved 300-iteration solve'
        return y, second

    def geometric(self, x, anchor=None):
        # Geometry integration hook.
        if anchor is not None and not np.array_equal(x, anchor):
            raise ValueError('Expanded angle solver requires the original proposal as its single anchor')
        y, receipt = self.polish_existing(x)
        if not receipt['status'].startswith('PASS'):
            exc = RuntimeError('PROTEIN_ANGLES_INFEASIBLE')
            exc.receipt = receipt
            raise exc
        used = receipt['attempts'][-1]['budget_A'] if receipt['attempts'] else .15
        receipt['budget_A'] = used
        return y, receipt

    def project_certified(self, x, physical=True):
        if self.geometry_only:
            raise RuntimeError('Geometry-only mode must call polish_existing; no physical certification')
        return super().project_certified(x, physical=physical)


def attach_protein_angle_constraints(repair, protein_tolerance=.25):
    """Attach to an initialized repair instance, including protein/cap adapters.

    Original H completion and real-force-field evaluation stay on the native
    instance. Final force-field candidate acceptance uses expanded quality.
    Only this supplied instance is changed; no source/global monkey patch.
    """
    extension = CertifiedRepairV6ProteinAngles(repair.bundle, protein_tolerance, geometry_only=True)
    original_project = extension.geometry.project
    def project_serializable(x, anchor=None):
        y, receipt = original_project(x, anchor)
        if isinstance(receipt.get('angle_tolerance'), np.ndarray):
            receipt['angle_tolerance'] = receipt['angle_tolerance'].tolist()
        return y, receipt
    extension.geometry.project = project_serializable
    repair.geometry = extension.geometry
    repair._protein_angle_extension = extension
    def geometric(instance, x, anchor=None):
        return instance._protein_angle_extension.geometric(x, anchor)
    repair.geometric = types.MethodType(geometric, repair)
    return repair
