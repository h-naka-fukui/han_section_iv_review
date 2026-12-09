"""Project sublevel sets of the paper's rational Lyapunov function onto the coordinate axes.

Write the function in Eq. (55) as N / D and define V(c) = {x : N(x) - c D(x) <= 0}.
Enclose the coordinate ranges using interval evaluation with outward rounding and branch and bound.
Use interval evaluation to verify feasibility of points from floating-point nonlinear
optimization before using them to improve the inner bounds.

The vertex-wise SOS script uses Interval, Box2D, and interval_exp to enclose the
x₂ coordinates at each candidate level. Use project_coordinate_bounds from this module
to enclose both coordinates.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import heapq
import math
from typing import Iterable, Literal


EndpointKind = Literal["lower", "upper"]


# ---------------------------------------------------------------------------
# Interval arithmetic with outward rounding and derivative bounds
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Interval:
    """Closed floating-point interval with outward rounding for arithmetic operations."""

    lo: float
    hi: float

    def __post_init__(self) -> None:
        if self.lo > self.hi:
            raise ValueError(f"invalid interval [{self.lo}, {self.hi}]")

    @staticmethod
    def point(x: float) -> "Interval":
        # Widen both endpoints to the adjacent representable values to enclose the rounded coefficient.
        return Interval(math.nextafter(x, -math.inf), math.nextafter(x, math.inf))

    def add(self, other: "Interval") -> "Interval":
        return Interval(
            math.nextafter(self.lo + other.lo, -math.inf),
            math.nextafter(self.hi + other.hi, math.inf),
        )

    def sub(self, other: "Interval") -> "Interval":
        return Interval(
            math.nextafter(self.lo - other.hi, -math.inf),
            math.nextafter(self.hi - other.lo, math.inf),
        )

    def mul(self, other: "Interval") -> "Interval":
        products = (
            self.lo * other.lo,
            self.lo * other.hi,
            self.hi * other.lo,
            self.hi * other.hi,
        )
        return Interval(
            math.nextafter(min(products), -math.inf),
            math.nextafter(max(products), math.inf),
        )

    def pow_int(self, exponent: int) -> "Interval":
        if exponent < 0:
            raise ValueError("negative interval powers are not supported")
        if exponent == 0:
            return Interval(1.0, 1.0)
        if exponent == 1:
            return self

        values = (self.lo**exponent, self.hi**exponent)
        if exponent % 2 == 0 and self.lo <= 0.0 <= self.hi:
            # If the original interval contains zero, the minimum of an even power is zero.
            upper = max(abs(self.lo), abs(self.hi)) ** exponent
            return Interval(0.0, math.nextafter(upper, math.inf))
        return Interval(
            math.nextafter(min(values), -math.inf),
            math.nextafter(max(values), math.inf),
        )


def interval_exp(interval: Interval) -> Interval:
    """Return an outward-rounded enclosure of exp(x) over a finite interval."""

    # Since exp increases monotonically, evaluate it at both endpoints and round outward.
    return Interval(
        math.nextafter(math.exp(interval.lo), -math.inf),
        math.nextafter(math.exp(interval.hi), math.inf),
    )


def _trig_range(
    interval: Interval,
    fn,
    critical_offset: float,
) -> Interval:
    # Evaluate the endpoints and any candidate extrema in the interval. Extrema are π apart,
    # so sin and cos can share the procedure with different critical_offset values.
    if not math.isfinite(interval.lo) or not math.isfinite(interval.hi):
        return Interval(-1.0, 1.0)

    period = 2.0 * math.pi
    if interval.hi - interval.lo >= period:
        return Interval(-1.0, 1.0)

    values = [fn(interval.lo), fn(interval.hi)]
    k_min = math.ceil((interval.lo - critical_offset) / math.pi)
    k_max = math.floor((interval.hi - critical_offset) / math.pi)
    for k in range(k_min, k_max + 1):
        point = critical_offset + k * math.pi
        if interval.lo <= point <= interval.hi:
            values.append(fn(point))

    return Interval(
        math.nextafter(max(-1.0, min(values)), -math.inf),
        math.nextafter(min(1.0, max(values)), math.inf),
    )


def interval_sin(interval: Interval) -> Interval:
    """Return an outward-rounded enclosure of sin(x) over the interval."""

    return _trig_range(interval, math.sin, math.pi / 2.0)


def interval_cos(interval: Interval) -> Interval:
    """Return an outward-rounded enclosure of cos(x) over the interval."""

    return _trig_range(interval, math.cos, 0.0)


def interval_sin_derivative(order: int, interval: Interval) -> Interval:
    """Return an outward-rounded enclosure of the specified derivative of sin over the interval."""

    rem = order % 4
    if rem == 0:
        return interval_sin(interval)
    if rem == 1:
        return interval_cos(interval)
    if rem == 2:
        value = interval_sin(interval)
        return Interval(math.nextafter(-value.hi, -math.inf), math.nextafter(-value.lo, math.inf))

    value = interval_cos(interval)
    return Interval(math.nextafter(-value.hi, -math.inf), math.nextafter(-value.lo, math.inf))


# ---------------------------------------------------------------------------
# State-space boxes and coordinate bound results
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Box2D:
    """Cartesian product of two coordinate intervals. The children cover the original box when split."""

    x1: Interval
    x2: Interval

    def endpoint(self, coord: int, kind: EndpointKind) -> float:
        interval = self.x1 if coord == 0 else self.x2
        return interval.lo if kind == "lower" else interval.hi

    def longest_axis(self) -> int:
        widths = (self.x1.hi - self.x1.lo, self.x2.hi - self.x2.lo)
        return 0 if widths[0] >= widths[1] else 1

    def max_width(self) -> float:
        return max(self.x1.hi - self.x1.lo, self.x2.hi - self.x2.lo)

    def split(self) -> tuple["Box2D", "Box2D"]:
        # Bisect along the wider axis and round outward at the midpoint so the child boxes meet.
        axis = self.longest_axis()
        if axis == 0:
            mid = 0.5 * (self.x1.lo + self.x1.hi)
            left = Interval(self.x1.lo, math.nextafter(mid, math.inf))
            right = Interval(math.nextafter(mid, -math.inf), self.x1.hi)
            return Box2D(left, self.x2), Box2D(right, self.x2)

        mid = 0.5 * (self.x2.lo + self.x2.hi)
        lower = Interval(self.x2.lo, math.nextafter(mid, math.inf))
        upper = Interval(math.nextafter(mid, -math.inf), self.x2.hi)
        return Box2D(self.x1, lower), Box2D(self.x1, upper)


@dataclass(frozen=True)
class RadiusCertificate:
    c: float
    radius: float
    derivative_threshold: float
    quartic_lower_at_radius: float

    def as_dict(self) -> dict[str, float]:
        return {
            "c": self.c,
            "radius": self.radius,
            "derivative_threshold": self.derivative_threshold,
            "quartic_lower_at_radius": self.quartic_lower_at_radius,
        }


@dataclass(frozen=True)
class EndpointProjection:
    """Store inner and outer bounds for one coordinate endpoint and the status of the search."""

    coord: int
    kind: EndpointKind
    inner: float
    outer: float
    eps_projection: float
    converged: bool
    iterations: int
    excluded_boxes: int
    pruned_boxes: int
    feasible_boxes: int
    active_boxes: int

    @property
    def gap(self) -> float:
        if self.kind == "upper":
            return self.outer - self.inner
        return self.inner - self.outer

    def as_dict(self) -> dict[str, float | int | bool | str]:
        return {
            "coord": self.coord,
            "kind": self.kind,
            "inner": self.inner,
            "outer": self.outer,
            "gap": self.gap,
            "eps_projection": self.eps_projection,
            "converged": self.converged,
            "iterations": self.iterations,
            "excluded_boxes": self.excluded_boxes,
            "pruned_boxes": self.pruned_boxes,
            "feasible_boxes": self.feasible_boxes,
            "active_boxes": self.active_boxes,
        }


@dataclass(frozen=True)
class CoordinateProjection:
    """Store the lower and upper bounds on x₁ and x₂, together with the radius of the initial box."""

    c: float
    eps_projection: float
    radius: RadiusCertificate
    x1_lower: EndpointProjection
    x1_upper: EndpointProjection
    x2_lower: EndpointProjection
    x2_upper: EndpointProjection

    @property
    def lower(self) -> tuple[float, float]:
        return (self.x1_lower.outer, self.x2_lower.outer)

    @property
    def upper(self) -> tuple[float, float]:
        return (self.x1_upper.outer, self.x2_upper.outer)

    @property
    def inner_lower(self) -> tuple[float, float]:
        return (self.x1_lower.inner, self.x2_lower.inner)

    @property
    def inner_upper(self) -> tuple[float, float]:
        return (self.x1_upper.inner, self.x2_upper.inner)

    @property
    def converged(self) -> bool:
        return all(
            endpoint.converged
            for endpoint in (
                self.x1_lower,
                self.x1_upper,
                self.x2_lower,
                self.x2_upper,
            )
        )

    def taylor_intervals(self) -> tuple[tuple[float, float], tuple[float, float]]:
        """Return the coordinate interval extended to include zero, I_i_safe(c) = [min(0, L_i_safe), max(0, U_i_safe)]."""
        return (
            (min(0.0, self.lower[0]), max(0.0, self.upper[0])),
            (min(0.0, self.lower[1]), max(0.0, self.upper[1])),
        )

    def as_dict(self) -> dict[str, object]:
        return {
            "c": self.c,
            "eps_projection": self.eps_projection,
            "radius": self.radius.as_dict(),
            "lower": self.lower,
            "upper": self.upper,
            "inner_lower": self.inner_lower,
            "inner_upper": self.inner_upper,
            "taylor_intervals": self.taylor_intervals(),
            "converged": self.converged,
            "endpoints": {
                "x1_lower": self.x1_lower.as_dict(),
                "x1_upper": self.x1_upper.as_dict(),
                "x2_lower": self.x2_lower.as_dict(),
                "x2_upper": self.x2_upper.as_dict(),
            },
        }


# ---------------------------------------------------------------------------
# Sublevel-set polynomial and tests for points and boxes
# ---------------------------------------------------------------------------

# Interpret the unsubscripted term −2x² in Eq. (55) as −2x₂. Construct the coefficients
# of N − cD in rational arithmetic before converting them to intervals.
_N_TERMS: tuple[tuple[tuple[int, int], Fraction], ...] = (
    ((2, 0), Fraction(1)),
    ((0, 2), Fraction(1)),
    ((4, 0), Fraction(1)),
    ((2, 2), Fraction(-1)),
    ((0, 4), Fraction(1)),
)

_D_TERMS: tuple[tuple[tuple[int, int], Fraction], ...] = (
    ((0, 0), Fraction(2)),
    ((1, 0), Fraction(1)),
    ((0, 1), Fraction(-2)),
    ((2, 0), Fraction(2)),
    ((0, 2), Fraction(4)),
)


def _as_fraction(value: float | int | Fraction) -> Fraction:
    if isinstance(value, Fraction):
        return value
    if isinstance(value, int):
        return Fraction(value)
    if not math.isfinite(value):
        raise ValueError("c must be finite")
    return Fraction(str(value))


def _coeff_interval(coeff: Fraction) -> Interval:
    value = float(coeff)
    if value == 0.0:
        return Interval(0.0, 0.0)
    return Interval(math.nextafter(value, -math.inf), math.nextafter(value, math.inf))


def paper_lyapunov_terms() -> tuple[
    tuple[tuple[tuple[int, int], Fraction], ...],
    tuple[tuple[tuple[int, int], Fraction], ...],
]:
    """Return the numerator and denominator in Eq. (55) as sparse monomials with exact rational coefficients."""

    return _N_TERMS, _D_TERMS


def f_polynomial_terms(c: float | int | Fraction) -> tuple[tuple[tuple[int, int], Fraction], ...]:
    """Return the sparse monomials of F_c = N - c D with exact rational coefficients."""

    c_frac = _as_fraction(c)
    terms: dict[tuple[int, int], Fraction] = {}
    for exp, coeff in _N_TERMS:
        terms[exp] = terms.get(exp, Fraction(0)) + coeff
    for exp, coeff in _D_TERMS:
        terms[exp] = terms.get(exp, Fraction(0)) - c_frac * coeff
    return tuple((exp, coeff) for exp, coeff in sorted(terms.items()) if coeff)


def _eval_terms_interval(
    terms: Iterable[tuple[tuple[int, int], Fraction]],
    x1: Interval,
    x2: Interval,
) -> Interval:
    total = Interval(0.0, 0.0)
    powers = (x1, x2)
    for (e1, e2), coeff in terms:
        term = _coeff_interval(coeff)
        term = term.mul(powers[0].pow_int(e1))
        term = term.mul(powers[1].pow_int(e2))
        total = total.add(term)
    return total


def eval_n_interval(x1: Interval, x2: Interval) -> Interval:
    return _eval_terms_interval(_N_TERMS, x1, x2)


def eval_d_interval(x1: Interval, x2: Interval) -> Interval:
    return _eval_terms_interval(_D_TERMS, x1, x2)


def eval_f_interval(c: float | int | Fraction, x1: Interval, x2: Interval) -> Interval:
    return _eval_terms_interval(f_polynomial_terms(c), x1, x2)


def eval_n(x1: float, x2: float) -> float:
    return x1 * x1 + x2 * x2 + x1**4 - x1 * x1 * x2 * x2 + x2**4


def eval_d(x1: float, x2: float) -> float:
    return 2.0 + x1 - 2.0 * x2 + 2.0 * x1 * x1 + 4.0 * x2 * x2


def eval_f(c: float, x1: float, x2: float) -> float:
    return eval_n(x1, x2) - c * eval_d(x1, x2)


def point_is_certified_feasible(c: float | int | Fraction, x1: float, x2: float) -> bool:
    enclosure = eval_f_interval(c, Interval.point(x1), Interval.point(x2))
    return enclosure.hi <= 0.0


def box_is_certified_excluded(c: float | int | Fraction, box: Box2D) -> bool:
    """Return True if interval arithmetic proves the box is disjoint from V(c)."""

    return eval_f_interval(c, box.x1, box.x2).lo > 0.0


# ---------------------------------------------------------------------------
# Radius of an initial box enclosing the entire set
# ---------------------------------------------------------------------------


def _quartic_radius_interval(c: float | int | Fraction, r: Interval) -> Interval:
    # For r = ‖x‖, we have N ≥ r² + r⁴/4 and D ≤ 2 + √5 r + 4r².
    # Evaluate the univariate quartic that bounds N − cD from below.
    c_frac = _as_fraction(c)
    sqrt5 = Interval(math.nextafter(math.sqrt(5.0), -math.inf), math.nextafter(math.sqrt(5.0), math.inf))
    quarter = _coeff_interval(Fraction(1, 4))
    one_minus_4c = _coeff_interval(Fraction(1) - 4 * c_frac)
    minus_c = _coeff_interval(-c_frac)
    minus_2c = _coeff_interval(-2 * c_frac)

    q = quarter.mul(r.pow_int(4))
    q = q.add(one_minus_4c.mul(r.pow_int(2)))
    q = q.add(minus_c.mul(sqrt5).mul(r))
    q = q.add(minus_2c)
    return q


def radius_quartic_interval(c: float | int | Fraction, r: Interval) -> Interval:
    """Evaluate an interval enclosure of the univariate quartic used to bound the radius."""

    return _quartic_radius_interval(c, r)


def certified_radius_bound(c: float | int | Fraction) -> RadiusCertificate:
    """Return a radius R(c) such that [-R, R]^2 contains all of V(c).

    Choose the radius beyond the largest positive root where the quartic is monotonically increasing.
    """

    c_float = float(c)
    c_frac = _as_fraction(c)
    if c_float < 0.0:
        raise ValueError("c must be non-negative")
    if c_float == 0.0:
        return RadiusCertificate(0.0, 0.0, 0.0, 0.0)

    threshold_sq = max(0.0, float((8 * c_frac - 2) / 3))
    threshold = math.nextafter(math.sqrt(threshold_sq), math.inf)
    low = threshold
    high = max(1.0, threshold)

    while _quartic_radius_interval(c_frac, Interval.point(high)).lo <= 0.0:
        high *= 2.0
        if not math.isfinite(high):
            raise RuntimeError("failed to bracket radius quartic root")

    for _ in range(128):
        mid = 0.5 * (low + high)
        if _quartic_radius_interval(c_frac, Interval.point(mid)).lo > 0.0:
            high = mid
        else:
            low = mid

    radius = math.nextafter(max(high, threshold), math.inf)
    q_at_radius = _quartic_radius_interval(c_frac, Interval.point(radius)).lo
    while q_at_radius <= 0.0:
        radius = math.nextafter(radius, math.inf)
        q_at_radius = _quartic_radius_interval(c_frac, Interval.point(radius)).lo
    return RadiusCertificate(c_float, radius, threshold, q_at_radius)


# ---------------------------------------------------------------------------
# Feasible candidates for the coordinate endpoints
# ---------------------------------------------------------------------------


def _sample_points(radius: float) -> list[tuple[float, float]]:
    points = [(0.0, 0.0)]
    for x1 in (-radius, 0.0, radius):
        for x2 in (-radius, 0.0, radius):
            points.append((x1, x2))
    return points


def _try_certify_candidate(
    c: float | int | Fraction,
    point: tuple[float, float],
) -> tuple[float, float] | None:
    x1, x2 = point
    if point_is_certified_feasible(c, x1, x2):
        return point

    # Optimized endpoints tend to lie near F=0, so also try points slightly closer to the known feasible origin.
    # Use points verified to be feasible to update the inner bound.
    # Use interval evaluation to exclude boxes and obtain the outer bound.
    for scale in (
        1.0 - 1e-10,
        1.0 - 1e-9,
        1.0 - 1e-8,
        1.0 - 1e-7,
        1.0 - 1e-6,
        1.0 - 1e-5,
        1.0 - 1e-4,
        1.0 - 1e-3,
        0.99,
        0.95,
        0.9,
        0.75,
        0.5,
    ):
        candidate = (scale * x1, scale * x2)
        if point_is_certified_feasible(c, candidate[0], candidate[1]):
            return candidate
    return None


def _initial_inner_endpoint(
    c: float | int | Fraction,
    radius: float,
    coord: int,
    kind: EndpointKind,
) -> float:
    c_float = float(c)
    best: float | None = None

    def consider(point: tuple[float, float]) -> None:
        nonlocal best
        certified = _try_certify_candidate(c, point)
        if certified is None:
            return
        value = certified[coord]
        if best is None:
            best = value
        elif kind == "upper":
            best = max(best, value)
        else:
            best = min(best, value)

    for point in _sample_points(radius):
        consider(point)

    try:
        from scipy.optimize import minimize
    except Exception:
        return 0.0 if best is None else best

    starts = [(0.0, 0.0)]
    grid = (-0.75 * radius, -0.25 * radius, 0.25 * radius, 0.75 * radius)
    starts.extend((x1, x2) for x1 in grid for x2 in grid if eval_f(c_float, x1, x2) <= 0.0)

    sign = -1.0 if kind == "upper" else 1.0
    bounds = [(-radius, radius), (-radius, radius)]
    constraints = ({"type": "ineq", "fun": lambda x: -eval_f(c_float, float(x[0]), float(x[1]))},)
    for start in starts:
        try:
            result = minimize(
                lambda x: sign * float(x[coord]),
                start,
                method="SLSQP",
                bounds=bounds,
                constraints=constraints,
                options={"ftol": 1e-12, "maxiter": 200, "disp": False},
            )
        except Exception:
            continue
        if result.success and len(result.x) == 2:
            consider((float(result.x[0]), float(result.x[1])))

    return 0.0 if best is None else best


# ---------------------------------------------------------------------------
# Branch and bound over boxes to obtain outer bounds
# ---------------------------------------------------------------------------


def _push_box(
    heap: list[tuple[float, int, Box2D]],
    counter: int,
    box: Box2D,
    coord: int,
    kind: EndpointKind,
) -> int:
    endpoint = box.endpoint(coord, kind)
    priority = endpoint if kind == "lower" else -endpoint
    heapq.heappush(heap, (priority, counter, box))
    return counter + 1


def _peek_endpoint(
    heap: list[tuple[float, int, Box2D]],
    coord: int,
    kind: EndpointKind,
) -> float | None:
    if not heap:
        return None
    return heap[0][2].endpoint(coord, kind)


def _project_endpoint(
    c: float | int | Fraction,
    radius: float,
    coord: int,
    kind: EndpointKind,
    eps_projection: float,
    max_iterations: int,
    min_box_width: float,
) -> EndpointProjection:
    # Process boxes with the outermost endpoints first. Discard boxes that lie entirely
    # outside the set, and use the endpoints of boxes lying entirely inside as feasible candidates.
    inner = _initial_inner_endpoint(c, radius, coord, kind)
    initial = Box2D(Interval(-radius, radius), Interval(-radius, radius))
    heap: list[tuple[float, int, Box2D]] = []
    counter = _push_box(heap, 0, initial, coord, kind)

    excluded = 0
    pruned = 0
    feasible = 0
    iterations = 0

    def gap_to_best() -> float:
        best_endpoint = _peek_endpoint(heap, coord, kind)
        if best_endpoint is None:
            return 0.0
        if kind == "upper":
            return best_endpoint - inner
        return inner - best_endpoint

    while iterations < max_iterations and gap_to_best() > eps_projection:
        _, _, box = heapq.heappop(heap)
        iterations += 1

        endpoint = box.endpoint(coord, kind)
        if kind == "upper" and endpoint <= inner:
            pruned += 1
            continue
        if kind == "lower" and endpoint >= inner:
            pruned += 1
            continue

        f_box = eval_f_interval(c, box.x1, box.x2)
        if f_box.lo > 0.0:
            excluded += 1
            continue

        if f_box.hi <= 0.0:
            feasible += 1
            inner = endpoint if kind == "upper" else endpoint
            continue

        if box.max_width() <= min_box_width:
            counter = _push_box(heap, counter, box, coord, kind)
            break

        left, right = box.split()
        counter = _push_box(heap, counter, left, coord, kind)
        counter = _push_box(heap, counter, right, coord, kind)

    # On termination, include unprocessed boxes in the outer bound. Use the inner–outer gap to check convergence.
    best_endpoint = _peek_endpoint(heap, coord, kind)
    if best_endpoint is None:
        outer = inner
    elif kind == "upper":
        outer = max(inner, best_endpoint)
    else:
        outer = min(inner, best_endpoint)

    converged = (outer - inner <= eps_projection) if kind == "upper" else (inner - outer <= eps_projection)
    return EndpointProjection(
        coord=coord,
        kind=kind,
        inner=inner,
        outer=outer,
        eps_projection=eps_projection,
        converged=converged,
        iterations=iterations,
        excluded_boxes=excluded,
        pruned_boxes=pruned,
        feasible_boxes=feasible,
        active_boxes=len(heap),
    )


def project_coordinate_bounds(
    c: float | int | Fraction,
    *,
    eps_projection: float = 1e-6,
    max_iterations: int = 250_000,
    min_box_width: float | None = None,
) -> CoordinateProjection:
    """Enclose the coordinate projections of V(c) using interval arithmetic.

    The returned lower and upper values are the outer bounds L_i_safe(c) and U_i_safe(c).
    The inner_* values come from verified feasible points and are used for convergence checks and diagnostics.
    """

    if eps_projection <= 0.0:
        raise ValueError("eps_projection must be positive")
    c_float = float(c)
    if c_float < 0.0:
        raise ValueError("c must be non-negative")

    radius = certified_radius_bound(c)
    min_width = eps_projection / 8.0 if min_box_width is None else min_box_width
    endpoints = {
        (0, "lower"): _project_endpoint(c, radius.radius, 0, "lower", eps_projection, max_iterations, min_width),
        (0, "upper"): _project_endpoint(c, radius.radius, 0, "upper", eps_projection, max_iterations, min_width),
        (1, "lower"): _project_endpoint(c, radius.radius, 1, "lower", eps_projection, max_iterations, min_width),
        (1, "upper"): _project_endpoint(c, radius.radius, 1, "upper", eps_projection, max_iterations, min_width),
    }
    return CoordinateProjection(
        c=c_float,
        eps_projection=eps_projection,
        radius=radius,
        x1_lower=endpoints[(0, "lower")],
        x1_upper=endpoints[(0, "upper")],
        x2_lower=endpoints[(1, "lower")],
        x2_upper=endpoints[(1, "upper")],
    )
