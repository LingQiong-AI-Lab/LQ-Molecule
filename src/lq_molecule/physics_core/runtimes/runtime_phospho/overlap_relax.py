"""Bounded local de-overlap before a real force-field calculation.

Coordinates are Angstrom. This finite, auxiliary geometry objective is NOT
GAFF/Amber energy. No charge/topology changes, dynamics, or random kicks.
"""
from dataclasses import dataclass, asdict
from itertools import combinations
import time
import numpy as np
import torch
from scipy.spatial import cKDTree


@dataclass
class OverlapConfig:
    trigger_A: float = 0.5
    handoff_A: float = 0.6
    hydrogen_handoff_A: float = 0.85
    heavy_budget_A: float = 0.15
    hydrogen_budget_A: float = 1.5
    step_A: float = 0.04
    iterations_per_stage: int = 100
    max_seconds: float = 15.0
    max_active_atoms: int = 192
    bond_relative_tolerance: float = 0.20
    angle_tolerance_rad: float = 0.35


class OverlapRepairError(RuntimeError):
    def __init__(self, receipt):
        self.receipt = receipt
        super().__init__(receipt['status'])


class LocalOverlapRelaxer:
    def __init__(self, atomic_numbers, bonds, bond_lengths_A, angles,
                 angle_targets_rad, reference_A, excluded, config=None):
        self.config = config or OverlapConfig()
        c = self.config
        if not (0 < c.trigger_A < c.handoff_A <= c.hydrogen_handoff_A < 1.0 and c.heavy_budget_A >= 0
                and c.hydrogen_budget_A > 0 and c.step_A > 0
                and c.iterations_per_stage > 0 and c.max_seconds > 0):
            raise ValueError('Invalid overlap configuration')
        self.z = np.asarray(atomic_numbers, int)
        self.bonds = np.asarray(bonds, int).reshape(-1, 2)
        self.lengths = np.asarray(bond_lengths_A, float)
        self.angles = np.asarray(angles, int).reshape(-1, 3)
        self.theta = np.asarray(angle_targets_rad, float)
        self.reference = np.asarray(reference_A, float)
        self.excluded = {tuple(sorted(map(int, p))) for p in excluded}
        self.graph = [set() for _ in self.z]
        for a, b in self.bonds:
            self.graph[a].add(b); self.graph[b].add(a)
        # Preserve tetrahedral orientation; planar centres are not constrained.
        centres = []
        for a, neighbors in enumerate(self.graph):
            if len(neighbors) == 4:
                for n in combinations(sorted(neighbors), 3):
                    centres.append((a, *n))
        self.chiral = np.asarray(centres, int).reshape(-1, 4)
        volumes = self.volumes(self.reference)
        keep = np.abs(volumes) > 0.1
        self.chiral = self.chiral[keep]
        self.signs = np.sign(volumes[keep])

    def contacts(self, x, cutoff=None):
        cutoff = self.config.trigger_A if cutoff is None else cutoff
        return [(i, j, float(np.linalg.norm(x[i]-x[j])))
                for i, j in sorted(cKDTree(x).query_pairs(cutoff))
                if (i, j) not in self.excluded]

    def volumes(self, x):
        if not len(self.chiral):
            return np.empty(0)
        a, b, c, d = self.chiral.T
        return np.sum(np.cross(x[b]-x[a], x[c]-x[a])*(x[d]-x[a]), axis=1)

    def unresolved(self, x):
        c = self.config
        return [(i,j,d) for i,j,d in self.contacts(x,c.hydrogen_handoff_A)
                if d < (c.hydrogen_handoff_A if self.z[i]==1 or self.z[j]==1 else c.handoff_A)]

    def geometry(self, x):
        a, b = self.bonds.T
        lengths = np.linalg.norm(x[a]-x[b], axis=1)
        a, b, d = self.angles.T
        u, v = x[a]-x[b], x[d]-x[b]
        cosine = np.sum(u*v, axis=1) / np.maximum(
            np.linalg.norm(u, axis=1)*np.linalg.norm(v, axis=1), 1e-15)
        return (np.abs(lengths/self.lengths-1),
                np.abs(np.arccos(np.clip(cosine, -1, 1))-self.theta),
                self.volumes(x)*self.signs)

    def quality(self, before, after):
        old_b, old_a, old_v = self.geometry(before)
        new_b, new_a, new_v = self.geometry(after)
        c = self.config
        # Existing defects are reported, and may not get materially worse.
        bad_b = np.flatnonzero(new_b > np.maximum(c.bond_relative_tolerance, old_b)+1e-4)
        bad_a = np.flatnonzero(new_a > np.maximum(c.angle_tolerance_rad, old_a)+1e-4)
        flipped = np.flatnonzero((old_v > .01) & (new_v <= .01))
        return dict(passed=not (len(bad_b) or len(bad_a) or len(flipped)),
                    worsened_bond_indices=bad_b.tolist(),
                    worsened_angle_indices=bad_a.tolist(),
                    flipped_chiral_indices=flipped.tolist(),
                    bond_violations_before=int((old_b > c.bond_relative_tolerance).sum()),
                    bond_violations_after=int((new_b > c.bond_relative_tolerance).sum()),
                    angle_violations_before=int((old_a > c.angle_tolerance_rad).sum()),
                    angle_violations_after=int((new_a > c.angle_tolerance_rad).sum()))

    def repair(self, coordinates_A):
        start = time.monotonic(); c = self.config
        anchor = np.asarray(coordinates_A, float).copy()
        if anchor.shape != (len(self.z), 3) or not np.isfinite(anchor).all():
            raise ValueError('Expected finite N x 3 coordinates')
        initial = self.contacts(anchor)
        # A distant pre-existing 0.7 A contact must not turn this local rescue
        # into an impossible global 0.85 A repair. Preserve its clearance;
        # demand the new handoff margin for the actual severe overlaps and
        # any newly created close pair.
        previous_clearance = {(i,j):d-1e-8 for i,j,d in self.unresolved(anchor)
                              if d >= c.trigger_A}
        def unresolved(x):
            return [(i,j,d) for i,j,d in self.unresolved(x)
                    if (i,j) not in previous_clearance or d < previous_clearance[(i,j)]]
        receipt = dict(method='local_finite_repulsion_then_real_force_field',
                       config=asdict(c), physical_energy_evaluated=False,
                       initial_contacts=initial, stages=[])
        if not initial:
            receipt.update(status='NOT_NEEDED', seconds=time.monotonic()-start)
            return anchor, receipt
        budgets = np.where(self.z == 1, c.hydrogen_budget_A, c.heavy_budget_A)
        impossible = [(i, j, d) for i, j, d in initial
                      if d+budgets[i]+budgets[j] <
                      (c.hydrogen_handoff_A if self.z[i]==1 or self.z[j]==1 else c.handoff_A)]
        def fail(reason, x):
            receipt.update(status=reason, remaining_contacts=unresolved(x),
                           seconds=time.monotonic()-start)
            raise OverlapRepairError(receipt)
        if impossible:
            receipt['infeasible_pairs'] = impossible
            fail('DISPLACEMENT_BUDGET_INFEASIBLE', anchor)
        # Only collision atoms and one bonded shell can move. Attached H move
        # with their heavy parent; all other coordinates remain bitwise fixed.
        core = {a for i, j, _ in initial for a in (i, j)}
        active = core | {b for a in core for b in self.graph[a]}
        active |= {b for a in list(active) for b in self.graph[a] if self.z[b] == 1}
        active = np.array(sorted(active), int)
        if len(active) > c.max_active_atoms:
            fail('LOCAL_REGION_BUDGET_EXCEEDED', anchor)
        receipt['active_atoms'] = active.tolist()
        active_mask = np.zeros(len(anchor), bool); active_mask[active] = True
        # Conservative swept-volume neighbor list: all pairs that could become
        # close within either atom's total displacement budget are included.
        search_radius = 1.4+2*float(budgets.max())
        pairs = np.array(sorted(p for p in cKDTree(anchor).query_pairs(search_radius)
                                if p not in self.excluded and
                                (active_mask[p[0]] or active_mask[p[1]])), int).reshape(-1, 2)
        bonds = self.bonds[np.any(active_mask[self.bonds], axis=1)]
        btargets = self.lengths[np.any(active_mask[self.bonds], axis=1)]
        angles = self.angles[np.any(active_mask[self.angles], axis=1)]
        atargets = self.theta[np.any(active_mask[self.angles], axis=1)]
        chiralmask = np.any(active_mask[self.chiral], axis=1)
        chiral, signs = self.chiral[chiralmask], self.signs[chiralmask]
        valid_chiral = self.volumes(anchor)[chiralmask]*signs > .01
        chiral, signs = chiral[valid_chiral], signs[valid_chiral]
        def ten(v): return torch.as_tensor(v, dtype=torch.float64)
        bt, at, sg = ten(btargets), ten(np.cos(atargets)), ten(signs)
        base = ten(anchor)
        pair_targets = ten(np.where(np.any(self.z[pairs] == 1, axis=1), 1.0, 1.4))
        def objective(x, repulsion, gradient=False):
            t = ten(x).requires_grad_(gradient)
            d = t[pairs[:, 0]]-t[pairs[:, 1]]
            distances = torch.sqrt((d*d).sum(1)+1e-12)
            energy = .5*repulsion*torch.relu(pair_targets-distances).square().sum()
            u = t[bonds[:, 0]]-t[bonds[:, 1]]
            lengths = torch.sqrt((u*u).sum(1)+1e-12)
            energy = energy + 100.*(lengths-bt).square().sum()
            u, v = t[angles[:, 0]]-t[angles[:, 1]], t[angles[:, 2]]-t[angles[:, 1]]
            cosine = (u*v).sum(1)/torch.sqrt((u*u).sum(1)*(v*v).sum(1)+1e-12)
            energy = energy + 20.*(cosine-at).square().sum()
            if len(chiral):
                a, b, cc, d = chiral.T
                volume = (torch.linalg.cross(t[b]-t[a], t[cc]-t[a])*(t[d]-t[a])).sum(1)*sg
                energy = energy + 100.*torch.relu(.05-volume).square().sum()
            delta = t-base
            weights = ten(np.where(self.z == 1, .2, 25.))
            energy = energy + (weights[:, None]*delta.square()).sum()
            value = float(energy.detach())
            if gradient:
                energy.backward()
                return value, t.grad.numpy()
            return value
        def project(x, movable):
            y = anchor.copy()
            delta = x[movable]-anchor[movable]
            norms = np.linalg.norm(delta, axis=1)
            delta *= np.minimum(1., budgets[movable]/np.maximum(norms, 1e-15))[:, None]
            y[movable] += delta
            return y
        # Deterministic sphere directions break exact-coincidence symmetry.
        # Select by the full local objective, including the surrounding atoms,
        # so a kick toward a crowded region is disfavoured.
        index = np.arange(48); zz = 1-2*(index+.5)/48
        phi = index*np.pi*(3-np.sqrt(5))
        directions = np.column_stack((np.sqrt(1-zz*zz)*np.cos(phi),
                                       np.sqrt(1-zz*zz)*np.sin(phi), zz))
        x = anchor.copy(); total_iterations = 0; kicks = []
        for stage, movable, repulsion in [
                ('hydrogen_only', active[self.z[active] == 1], 40.),
                ('local_heavy_and_hydrogen', active, 80.)]:
            if not len(movable): continue
            stage_start = objective(x, repulsion)
            for i, j, d in self.contacts(x, .05):
                candidates = [a for a in (i, j) if a in movable]
                candidates.sort(key=lambda a: (self.z[a] != 1, a))
                best, best_e, atom = x, objective(x, repulsion), None
                for a in candidates:
                    for direction in directions:
                        if time.monotonic()-start > c.max_seconds:
                            fail('LOCAL_RELAX_TIME_BUDGET', x)
                        trial = x.copy(); trial[a] += .02*direction
                        trial = project(trial, movable)
                        value = objective(trial, repulsion)
                        if value < best_e:
                            best, best_e, atom = trial, value, int(a)
                if atom is not None:
                    x = best; kicks.append(dict(pair=[i, j], atom=atom, step_A=.02))
            for iteration in range(c.iterations_per_stage):
                if time.monotonic()-start > c.max_seconds:
                    fail('LOCAL_RELAX_TIME_BUDGET', x)
                total_iterations += 1
                value, grad = objective(x, repulsion, True)
                if not np.isfinite(value) or not np.isfinite(grad).all():
                    fail('NONFINITE_AUXILIARY_OBJECTIVE', x)
                grad[~np.isin(np.arange(len(x)), movable)] = 0
                norm = float(np.linalg.norm(grad, axis=1).max())
                if norm < 1e-10: break
                accepted = False
                for scale in (1., .5, .25, .125, .0625, .03125):
                    trial = project(x-c.step_A*scale*grad/norm, movable)
                    if objective(trial, repulsion) < value-1e-10:
                        x = trial; accepted = True; break
                if not unresolved(x) and self.quality(anchor, x)['passed']:
                    break
                if not accepted: break
            receipt['stages'].append(dict(stage=stage, iterations=iteration+1,
                auxiliary_objective_before=stage_start,
                auxiliary_objective_after=objective(x, repulsion)))
            if not unresolved(x) and self.quality(anchor, x)['passed']:
                break
        receipt.update(directional_seeds=kicks, iterations=total_iterations,
                       quality=self.quality(anchor, x))
        if unresolved(x): fail('OVERLAP_UNRESOLVED', x)
        if not receipt['quality']['passed']: fail('GEOMETRY_GUARD_REJECTED', x)
        movements = np.linalg.norm(x-anchor, axis=1)
        receipt.update(status='RESOLVED_FOR_FORCE_FIELD',
                       final_contacts=unresolved(x),
                       preexisting_sub_handoff_contacts_preserved=len(previous_clearance),
                       changed_atoms=np.flatnonzero(movements > 1e-12).tolist(),
                       max_heavy_move_A=float(movements[self.z != 1].max(initial=0)),
                       max_hydrogen_move_A=float(movements[self.z == 1].max(initial=0)),
                       seconds=time.monotonic()-start)
        return x, receipt
