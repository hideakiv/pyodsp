"""A user-supplied solver for the cut-generation subproblem (CGSP).

Benders with scaled cuts (bdsc) and SDDP with scaled cuts (sddpsc) build
each cut by row generation: a cut-generation master (CGMP) proposes
(beta, tau), and the CGSP

    m(beta, tau) = min { q(y) + beta^T x + tau * theta : (x, theta, y) in S^phi }

answers. By default the CGSP is the leaf's own Pyomo model, solved as a MILP
with the coupling variables free. Many applications have structure that
solves it far faster -- a dynamic program, an enumeration, a decomposition.
A `CgspOracle` plugs such a solver in without touching the rest of the
algorithm: the leaf still owns the model, the CGMP, the rho fixed point and
the messages, and only asks the oracle where it would otherwise solve the
model.

What S^phi is. The leaf's feasible set (for sddpsc: the lookback chain,
coupling on the incoming state x), together with the parent's outer
approximation on theta,

    theta >= context.theta_floor,
    theta >= cut.rhs - sum_j cut.coeffs[j] * x[j]   for cut in context.parent_cuts,

and, at an inner sddpsc stage, the next stage's cost-to-go on the outgoing
state x_out, one theta_fut[g] per group g,

    theta_fut[g] >= context.future_floors[g],
    theta_fut[g] >= cut.rhs - sum_j cut.coeffs[j] * x_out[j]   for cut in context.future_cuts[g].

q(y) is the stage's own cost plus sum_g theta_fut[g]. Positions j follow the
leaf's coupling variables (for MultistageProgram: the flattened state, in
the order of `state_labels`), and the outgoing state uses the same order.
Everything is in the minimize sense pyodsp works in internally: a maximize
model has been negated before the oracle sees it.

Validity is all the algorithm needs, and exactness is what makes cuts
strong:

- `price` must return a *valid lower bound* on m(beta, tau). The scaled cut
  is then valid. An exact value gives the cut the leaf would get from its
  own model; a looser bound gives a valid but weaker cut.
- A point returned by `price` must be *feasible* for S^phi; it becomes a
  column of the CGMP. Its value q + beta^T x + tau * theta must be at least
  the returned lower bound -- the leaf checks this and raises otherwise.
  Returning no point ends the row generation for this trial point.
- `evaluate` must return the cost q of a feasible point with x fixed to the
  given state -- ideally the minimum -- and the stage's own cost within it.
  The first column of every row generation is built from it, and the second
  number is what a sampled path pays at this stage.

The oracle reads the cuts afresh from `context` on every call; it must not
cache them across calls, since they change between trial points.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

__all__ = [
    "CgspCut",
    "CgspContext",
    "CgspPoint",
    "CgspEvaluation",
    "CgspPricing",
    "CgspOracle",
]


@dataclass(frozen=True)
class CgspCut:
    """theta >= rhs - sum_j coeffs[j] * x[j]."""

    coeffs: Dict[int, float]
    rhs: float

    def value(self, x: Sequence[float]) -> float:
        """The cut's right-hand side at x: the least theta it allows."""
        return self.rhs - sum(c * x[j] for j, c in self.coeffs.items())


@dataclass(frozen=True)
class CgspContext:
    """The cuts that define S^phi at the moment of the call."""

    parent_cuts: Tuple[CgspCut, ...]
    theta_floor: float
    future_cuts: Optional[Tuple[Tuple[CgspCut, ...], ...]] = None
    future_floors: Optional[Tuple[float, ...]] = None

    def theta(self, x: Sequence[float]) -> float:
        """The least theta S^phi allows at incoming state x."""
        return max([self.theta_floor] + [cut.value(x) for cut in self.parent_cuts])

    def theta_future(self, x_out: Sequence[float]) -> float:
        """The least sum of theta_fut S^phi allows at outgoing state x_out
        (0 at a stage without a future term)."""
        if self.future_cuts is None:
            return 0.0
        assert self.future_floors is not None
        return sum(
            max([floor] + [cut.value(x_out) for cut in group])
            for group, floor in zip(self.future_cuts, self.future_floors)
        )


@dataclass(frozen=True)
class CgspPoint:
    """A point of S^phi: incoming state x, theta, and its recourse cost q."""

    x: Tuple[float, ...]
    theta: float
    q: float


@dataclass(frozen=True)
class CgspEvaluation:
    """q at a fixed incoming state, and the stage's own cost within it."""

    value: float
    stage_cost: float


@dataclass(frozen=True)
class CgspPricing:
    """A valid lower bound on m(beta, tau), and optionally a feasible point."""

    lower_bound: float
    point: Optional[CgspPoint] = None


class CgspOracle(ABC):
    """Solve the CGSP of one leaf. See the module docstring for the contract."""

    @abstractmethod
    def evaluate(self, x: Sequence[float], context: CgspContext) -> CgspEvaluation:
        """min q over S^phi with the incoming state fixed to x."""

    @abstractmethod
    def price(
        self, beta: Sequence[float], tau: float, context: CgspContext
    ) -> CgspPricing:
        """A valid lower bound on min q + beta^T x + tau * theta over S^phi,
        and (optionally) a feasible point."""
