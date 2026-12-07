"""Default force-field solver for the backend selected by solver_factory."""
from composite_margin import CompositeMarginMixin
from fast_coupled import FastCoupledMixin
from fast_objective import FastObjectiveMixin
from inner_feasible_solver import InnerFeasibleMixin
from joint_local_solver import JointLocalPhysicsSolver
from ring_escape_solver import RingEscapeMixin


class CertifiedPhysicsSolver(
    CompositeMarginMixin,
    RingEscapeMixin,
    InnerFeasibleMixin,
    FastObjectiveMixin,
    FastCoupledMixin,
    JointLocalPhysicsSolver,
):
    """Apply the displacement cap around the existing joint solve and recovery chain.

    The inner solve runs first. On its expected failure, recover feasibility,
    then try a local fragment warm start, then a ring escape. The displacement
    cap wraps the entire sequence. The two fast mixins provide the objective
    and coupled geometry operations used throughout.
    """
