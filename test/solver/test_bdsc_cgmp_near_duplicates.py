"""The cgmp's column at the trial point must survive a near-copy.

A leaf keeps the columns it generated at earlier trial points while the
master's cuts are unchanged (see test_bdsc_cgmp_reuse.py). The first
column of each round is the one at the current trial point x_hat, and it
is what bounds the cgmp:

    alpha - beta^T x_hat - rho (1 + tau) <= q(y_bar) - rho.

When x_hat is a hair away from an earlier trial point, the cut manager's
similarity test used to judge the new column a duplicate of the carried
one and deactivate it. The carried column bounds beta only along x_old,
so with x_hat beyond every remaining column the LP is unbounded in
beta -> -inf. This came up in an sddpsc run of a battery model, where two
successive trial points of a stage differed by 8e-7; the numbers in
test_the_captured_columns_solve are that cgmp, as captured.
"""

import pyomo.environ as pyo
import pytest

from pyodsp.alg.bm.bm import BundleMethod
from pyodsp.alg.bm.cuts import CutList, OptimalityCut
from pyodsp.alg.params import BM_DUMMY_BOUND
from pyodsp.dec.bdsc.alg_leaf_pyomo import BdScAlgLeafPyomo
from pyodsp.dec.bdsc.master_creator import MasterCreator
from pyodsp.dec.bdsc.message import BdScDnMessage
from pyodsp.solver.pyomo_solver import PyomoSolver, SolverConfig

SOLVER = "appsi_highs"

# the stage-5 leaf's cgmp at the failing call: trial point, rho, the four
# columns carried over from earlier trial points (coeffs, rhs, value when
# generated), and the first column at x_hat
X_HAT = 3.750431197758495
RHO = -31.809797218981288
Q_BAR = -64.89025931335868
CARRIED = [
    ({0: 31.809797218981288, 1: -3.7504303765035076}, -64.89025931335868, -64.89025931335868),
    ({0: 32.340058900437434, 1: -3.0869565217391304}, -64.89025931335868, -11.479479995955032),
    ({0: 31.809797218981288, 1: -1.32}, 50.91888731856946, 50.91888731856946),
    ({0: 2.1331773884798793, 1: -2.0}, 0.0, 131.0831876247219),
]


def column(coeffs, rhs, value):
    return OptimalityCut(coeffs=dict(coeffs), rhs=rhs, objective_value=value, info={})


def cgmp(deduplicate):
    """Built as BdScAlgLeafPyomo._create_row_generation_master builds it."""
    master = MasterCreator(SolverConfig(SOLVER)).create([X_HAT], RHO)
    bm = BundleMethod(master, 100, purgeable=False, deduplicate=deduplicate)
    bm.set_logger(node_id="cgmp", depth=0, level=0)
    bm.build(1, [BM_DUMMY_BOUND])
    master.model._theta[0].setlb(None)
    bm.add_cuts([CutList([column(*c) for c in CARRIED])])
    first = column({0: -RHO, 1: -X_HAT}, Q_BAR, Q_BAR)
    bm.add_cuts([CutList([first])])
    return bm


def active_rows(bm):
    return list(bm.cpm.solver.model.component_data_objects(pyo.Constraint, active=True))


def test_the_captured_columns_solve():
    bm = cgmp(deduplicate=False)

    assert len(active_rows(bm)) == 5
    status, solution, _ = bm.run_step(None)

    assert solution is not None
    # bounded by the column at x_hat: alpha - beta x_hat - rho (1 + tau)
    alpha = bm.cpm.get_theta_value(0)
    tau, beta = solution[0], solution[1]
    assert alpha - beta * X_HAT - RHO * (1 + tau) <= Q_BAR - RHO + 1e-6


def test_deduplicating_them_drops_the_bounding_column():
    # documents the failure the cgmp now opts out of
    bm = cgmp(deduplicate=True)

    assert len(active_rows(bm)) == 4
    with pytest.raises(ValueError, match="invalid solver status"):
        bm.run_step(None)


def make_leaf():
    model = pyo.ConcreteModel()
    model.x = pyo.Var(domain=pyo.Reals, bounds=(-100, 100))
    model.s = pyo.Var(domain=pyo.Reals, bounds=(0, 100))
    model.obj = pyo.Objective(expr=model.s, sense=pyo.minimize)
    model.con = pyo.Constraint(expr=model.s >= model.x)
    leaf = BdScAlgLeafPyomo(
        PyomoSolver(model, SolverConfig(SOLVER), [model.x]), SolverConfig("ipopt"), 20
    )
    leaf.set_logger(idx=0, depth=1, level=0)
    leaf.build()
    return leaf


def message(x):
    return BdScDnMessage(
        solution=[x], rho=1.0, cut_list=None, subobj_bounds=[-1e9], objective=0.0
    )


def test_the_leaf_keeps_its_column_at_a_nearby_trial_point():
    leaf = make_leaf()
    leaf.pass_dn_message(message(5.0))
    leaf.get_up_message()

    near = 5.0 + 1e-7
    leaf.pass_dn_message(message(near))
    leaf.get_up_message()

    # a column at x_hat has coefficient -x_hat on beta (index 1)
    at_x_hat = [
        info
        for group in leaf.cgmp.cpm.get_cuts()
        for info in group
        if info.constraint.active and info.cut.coeffs.get(1) == pytest.approx(-near, abs=1e-12)
    ]
    assert at_x_hat
