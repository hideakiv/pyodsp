"""A user-supplied CGSP oracle in place of the leaf's own MILP.

The Caroe-Schultz instance of test_sddpsc_regression.py, driven through the
lattice, with the cut-generation subproblem solved by an exact enumeration
oracle: it must reach the same bound, without ever solving the leaves'
models. A loose oracle (a valid but weaker lower bound) must still give a
valid bound, and an oracle whose bound exceeds its own point is refused.
"""

import logging

import pyomo.environ as pyo
import pytest

from pyodsp.dec.bdsc.alg_leaf_pyomo import BdScAlgLeafPyomo
from pyodsp.dec.bdsc.oracle import CgspEvaluation, CgspOracle, CgspPoint, CgspPricing
from pyodsp.dec.node.dec_node import DecNodeLeaf, DecNodeRoot
from pyodsp.dec.sddpsc.alg_leaf_pyomo import SddpScAlgLeafPyomo
from pyodsp.dec.sddpsc.alg_root_bm import SddpScAlgRootBm
from pyodsp.dec.sddpsc.run import SddpScRun
from pyodsp.solver.pyomo_solver import PyomoSolver, SolverConfig

SOLVER = "appsi_highs"
R = 2
CS_OPTIMUM = 0.2031
LB = 1 / 4 - 1 / 32 / (1 + R / 2)


def h_of(s):
    delta = 1 / 32 / (1 + R / 2)
    return delta * s if s <= R / 2 else 1 / 4 - delta * (s - R / 2)


class CaroeSchultzOracle(CgspOracle):
    """Exact CGSP for one scenario: y in {0, 1}, x in [LB, 1], x >= h + y/2,
    cost -2y. For each y, beta*x + tau*theta(x) is convex piecewise linear in
    x, so its minimum over the interval is at an end or where two of
    theta's pieces cross."""

    def __init__(self, h):
        self.h = h
        self.prices = 0

    def evaluate(self, x, context):
        q = min(-2 * y for y in (0, 1) if x[0] >= self.h + y / 2 - 1e-12)
        return CgspEvaluation(value=q, stage_cost=q)

    def _candidates(self, lo, hi, context):
        pieces = [(0.0, context.theta_floor)] + [
            (-cut.coeffs.get(0, 0.0), cut.rhs) for cut in context.parent_cuts
        ]
        xs = {lo, hi}
        for i, (a1, b1) in enumerate(pieces):
            for a2, b2 in pieces[i + 1:]:
                if abs(a1 - a2) > 1e-15:
                    x = (b2 - b1) / (a1 - a2)
                    if lo <= x <= hi:
                        xs.add(x)
        return xs

    def price(self, beta, tau, context):
        self.prices += 1
        best = None
        for y in (0, 1):
            lo, hi = max(LB, self.h + y / 2), 1.0
            if lo > hi:
                continue
            for x in self._candidates(lo, hi, context):
                theta = context.theta([x])
                v = -2 * y + beta[0] * x + tau * theta
                if best is None or v < best[0]:
                    best = (v, x, theta, -2 * y)
        v, x, theta, q = best
        return CgspPricing(lower_bound=v, point=CgspPoint(x=(x,), theta=theta, q=q))


class LooseOracle(CaroeSchultzOracle):
    """Valid but weak: reports a lower bound 0.05 below the true minimum."""

    def price(self, beta, tau, context):
        p = super().price(beta, tau, context)
        return CgspPricing(lower_bound=p.lower_bound - 0.05, point=p.point)


class InconsistentOracle(CaroeSchultzOracle):
    """Claims a lower bound above the value of its own point."""

    def price(self, beta, tau, context):
        p = super().price(beta, tau, context)
        return CgspPricing(lower_bound=p.lower_bound + 1.0, point=p.point)


def nodes(oracle_cls=None):
    root_model = pyo.ConcreteModel()
    root_model.x = pyo.Var(within=pyo.NonNegativeReals, bounds=(LB, 1))
    root_model.obj = pyo.Objective(expr=3 * root_model.x)
    root = DecNodeRoot(
        0,
        SddpScAlgRootBm(PyomoSolver(root_model, SolverConfig(SOLVER), [root_model.x])),
        log_level_root=0,
    )
    leaves, oracles, solvers = [], [], []
    for s in range(1, R + 1):
        model = pyo.ConcreteModel()
        model.x = pyo.Var(within=pyo.NonNegativeReals, bounds=(LB, 1))
        model.y = pyo.Var(within=pyo.Binary)
        model.c1 = pyo.Constraint(expr=-model.y / 2 >= h_of(s) - model.x)
        model.obj = pyo.Objective(expr=-2 * model.y)
        solver = PyomoSolver(model, SolverConfig(SOLVER), [model.x])
        oracle = oracle_cls(h_of(s)) if oracle_cls else None
        alg = SddpScAlgLeafPyomo(solver, SolverConfig("ipopt"), cgsp_oracle=oracle)
        leaf = DecNodeLeaf(s, alg, log_level_leaf=0)
        leaf.set_bound(-2.01)
        root.add_child(s, multiplier=1 / R)
        leaves.append(leaf)
        oracles.append(oracle)
        solvers.append(solver)
    root.set_groups([[leaf.get_idx() for leaf in leaves]])
    return [[root], leaves], oracles, solvers


def run(lattice, tmp_path, max_iteration=200):
    r = SddpScRun(
        lattice, tmp_path, level=logging.WARNING, max_iteration=max_iteration,
        sample_frequency=10, sample_size=10,
    )
    r.run()
    return r.graph.bound


def test_an_exact_oracle_reaches_the_optimum_without_the_milp(tmp_path):
    lattice, oracles, solvers = nodes(CaroeSchultzOracle)
    solves = []
    for solver in solvers:
        original = solver.solve
        solver.solve = lambda original=original: (solves.append(1), original())[1]

    bound = run(lattice, tmp_path)

    assert bound == pytest.approx(CS_OPTIMUM, abs=1e-4)
    assert all(o.prices > 0 for o in oracles)
    assert solves == []  # the leaves' models were never solved


def test_it_agrees_with_the_milp_cgsp(tmp_path):
    with_oracle = run(nodes(CaroeSchultzOracle)[0], tmp_path / "oracle")
    without = run(nodes()[0], tmp_path / "milp")
    assert with_oracle == pytest.approx(without, abs=1e-4)


def test_a_loose_oracle_still_gives_a_valid_bound(tmp_path):
    bound = run(nodes(LooseOracle)[0], tmp_path, max_iteration=20)
    assert bound <= CS_OPTIMUM + 1e-6


def test_an_inconsistent_oracle_is_refused(tmp_path):
    with pytest.raises(ValueError, match="exceeds the value"):
        run(nodes(InconsistentOracle)[0], tmp_path, max_iteration=20)


def test_the_oracle_needs_the_row_generation_master():
    model = pyo.ConcreteModel()
    model.x = pyo.Var(bounds=(0, 1))
    model.obj = pyo.Objective(expr=model.x)
    with pytest.raises(ValueError, match="cut_master='bm'"):
        BdScAlgLeafPyomo(
            PyomoSolver(model, SolverConfig(SOLVER), [model.x]),
            SolverConfig("ipopt"),
            cut_master="pbm",
            cgsp_oracle=CaroeSchultzOracle(0.0),
        )
