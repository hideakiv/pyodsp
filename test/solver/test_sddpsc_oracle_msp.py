"""MultistageProgram(method="sddpsc", cgsp_oracle=...): a factory supplies an
oracle for every node's leaf role, including an inner stage whose CGSP
carries the next stage's cost-to-go.

The unit store of test_sddpsc_msp.py: buy one unit (binary) at stage 0 and
at stage 1, the level carrying over, then sell up to the level held at a
random price. The oracle enumerates it exactly, so the run must match the
one that solves each chain model as a MILP.
"""

import logging

import pyomo.environ as pyo
import pytest

from pyodsp.dec.bdsc.oracle import CgspEvaluation, CgspOracle, CgspPoint, CgspPricing
from pyodsp.model.msp import MultistageProgram

SOLVER = "appsi_highs"
SELL = [
    {"name": "low", "probability": 0.5, "price": 1.5},
    {"name": "high", "probability": 0.5, "price": 2.5},
]
BUY = [
    {"name": "a", "probability": 0.5, "buy": 0.0},
    {"name": "b", "probability": 0.5, "buy": 0.25},
]


class StoreOracle(CgspOracle):
    """Exact CGSP of the store at one node. The chain makes the levels
    0..min(t, 2) reachable at stage t - 1; an inner stage buys u in {0, 1}
    and pays its cost-to-go on the new level, the last stage sells y <= level."""

    def __init__(self, node):
        self.node = node
        self.future_cuts_seen = 0

    def _options(self, level, context):
        """(q, stage cost) for every feasible decision from `level`."""
        if self.node.is_last:
            price = self.node["price"]
            return [(-price * y, -price * y) for y in range(3) if y <= level + 1e-9]
        buy = self.node["buy"]
        return [
            (buy * u + context.theta_future([level + u]), buy * u)
            for u in (0, 1)
            if level + u <= 2 + 1e-9
        ]

    def evaluate(self, x, context):
        q, stage = min(self._options(x[0], context))
        return CgspEvaluation(value=q, stage_cost=stage)

    def price(self, beta, tau, context):
        if context.future_cuts is not None:
            seen = sum(len(group) for group in context.future_cuts)
            self.future_cuts_seen = max(self.future_cuts_seen, seen)
        best = None
        for level in range(min(self.node.stage, 2) + 1):
            theta = context.theta([level])
            for q, _ in self._options(level, context):
                v = q + beta[0] * level + tau * theta
                if best is None or v < best[0]:
                    best = (v, level, theta, q)
        v, level, theta, q = best
        return CgspPricing(lower_bound=v, point=CgspPoint(x=(float(level),), theta=theta, q=q))


def store(tmp_path, **kw):
    msp = MultistageProgram(
        "store", sense="min", solver=SOLVER, output_dir=tmp_path, max_iteration=100,
        sample_frequency=10, sample_size=10, method="sddpsc", stage_bound=-5.0,
        log_level=logging.CRITICAL, **kw,
    )

    @msp.stage(state=["x"])
    def stage(m, state, node):
        if node.is_last:
            m.y = pyo.Var(within=pyo.NonNegativeIntegers, bounds=(0, 2))
            m.sell = pyo.Constraint(expr=m.y <= state.x)
            return -node["price"] * m.y
        m.u = pyo.Var(within=pyo.Binary)
        m.x = pyo.Var(bounds=(0, 2))
        m.step = pyo.Constraint(expr=m.x == state.x + m.u)
        return (1.0 if node.is_first else node["buy"]) * m.u

    msp.set_initial_state(x=0.0)
    msp.set_stage_realizations([BUY, SELL])
    return msp


def test_an_oracle_factory_matches_the_milp_run(tmp_path):
    made = []
    oracles = {}

    def factory(node):
        made.append(node.idx)
        oracles[node.idx] = StoreOracle(node)
        return oracles[node.idx]

    with_oracle = store(tmp_path / "oracle", cgsp_oracle=factory).solve()
    without = store(tmp_path / "milp").solve()

    assert sorted(made) == ["1-0", "1-1", "2-0", "2-1"]  # every leaf role, once
    assert with_oracle.bound == pytest.approx(without.bound, abs=1e-6)
    assert with_oracle.bound == pytest.approx(-2.875, abs=1e-4)
    assert with_oracle.first_stage["x"] == pytest.approx(without.first_stage["x"])
    # the inner stage's oracles were told about the next stage's cost-to-go
    assert all(oracles[idx].future_cuts_seen > 0 for idx in ("1-0", "1-1"))


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"cgsp_oracle": StoreOracle}, "only applies"),
        ({"method": "sddpsc", "cgsp_oracle": object()}, "must be a factory"),
    ],
)
def test_bad_oracle_arguments_are_refused(kwargs, match):
    with pytest.raises(ValueError, match=match):
        MultistageProgram("x", **kwargs)
