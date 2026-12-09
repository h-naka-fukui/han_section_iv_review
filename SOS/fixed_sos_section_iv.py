"""Analyze Han and Althoff's Section IV example using vertex-wise SOS with a fixed Lyapunov function.

Fix the coefficients of V_1 and vary the level c of the sublevel set {V_1 <= c}.
For each candidate, screen with the original ODE, bound the Taylor remainders,
solve the vertex-wise SDPs, and check independent samples. Use --probe-level to check
a single level, or omit it to search for an acceptable level. Results are recorded in JSON.
"""

from __future__ import annotations

import argparse
from contextlib import redirect_stdout
from dataclasses import replace
from fractions import Fraction
import io
from itertools import product
import json
import math
import os
from pathlib import Path
import time

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np

from modules import config
from modules.coordinate_projection import Box2D, Interval, interval_exp
from modules.han_example import build_lyapunov, build_system_polynomials
from modules.mosek_sdp import check_feasibility
from modules.vertex_sos import CertificateSpec, PolynomialVertex, build_certificate_data


# ---------------------------------------------------------------------------
# 1. Model and solver settings
# ---------------------------------------------------------------------------

# Taylor truncation order about the origin and decrease margin after clearing denominators.
K = 5
MARGIN = 1e-6
C_LIMIT = 1.348  # Initial search level, corresponding to k=5 in Table I.
DEFAULT_BUDGET = 180.0
SOLVER_LIMIT = 3.0
# Interpret the unsubscripted term −2x² in the denominator of Eq. (55) as −2x₂.
# Fix this rational function and vary only the level c during the search.
N0, DEN = build_lyapunov()
# Quartic coefficient order is x₁⁴, x₁³x₂, x₁²x₂², x₁x₂³, x₂⁴.
# BASE_GRAM represents the quartic terms in the basis (x₁², x₁x₂, x₂²).
QUARTIC_EXP = [(4-i, i, 0, 0, 0, 0) for i in range(5)]
BASE_GRAM = np.array([[1., 0., -.625], [0., .25, 0.], [-.625, 0., 1.]])


def han_e_from_mu(mu: float, lam: float) -> float:
    """Convert the sublevel-set level to the shared SDP solver's variable e.

    Invert Eq. (48) with e = −μ / (1 + λμ), taking μ = c in this script.
    """

    if lam <= 0.0:
        raise ValueError("lambda must be positive")
    if mu < 0.0:
        raise ValueError("mu must be nonnegative")
    return -float(mu) / (1.0 + float(lam) * float(mu))


# ---------------------------------------------------------------------------
# 2. Pointwise evaluation of the original ODE and Lyapunov function
# ---------------------------------------------------------------------------


def axes_samples(count):
    """Generate state samples on a square grid for the independent check."""
    axis = np.linspace(-4, 4, count)
    return np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)


def theta_samples(rows, columns):
    """Sample θ₂ within the original uncertainty set for each θ₁."""
    # Round the upper bound on θ₂ inward to keep samples inside the disk θ₁² + θ₂² ≤ 3.
    return np.array([(a, b) for a in np.linspace(0., 1., rows)
                     for b in np.linspace(.5, math.nextafter(math.sqrt(3-a*a), 0.), columns)])


def exact_rhs(states, theta):
    """Evaluate the published ODE at each sampled state using the sine and exponential directly."""
    # Use this vector field for screening and the independent check. expm1(y) evaluates exp(y) − 1.
    x, y = states.T
    a, b = theta
    return np.column_stack(((y-a*a*x)/(2+x*x)-b*x*x-5*y**3-np.sin(x),
                            (4*x**3-2*b*y)/(1+y*y)-5*a*y-np.expm1(y)))


def lyapunov(states, coefficients):
    """For each set of quartic coefficients, return V_1 and its gradient at every sampled state."""
    x, y = states.T
    powers = np.array([x**4, x**3*y, x*x*y*y, x*y**3, y**4])
    dx = np.array([4*x**3, 3*x*x*y, 2*x*y*y, y**3, np.zeros_like(x)])
    dy = np.array([np.zeros_like(x), x**3, 2*x*x*y, 3*x*y*y, 4*y**3])
    num = x*x+y*y+coefficients@powers
    den = 2+x-2*y+2*x*x+4*y*y
    val = num/den
    # Use the quotient rule in the form (∇num − V∇den) / den.
    grad = np.stack(((2*x+coefficients@dx-val*(1+4*x))/den,
                     (2*y+coefficients@dy-val*(-2+8*y))/den), axis=-1)
    return val, grad


# ---------------------------------------------------------------------------
# 3. Directional boundaries and numerical area integration
# ---------------------------------------------------------------------------


def quadrature(candidates, coefficients, count, phase=0.):
    """Compute the area by integrating all radial intervals in the set along each direction.

    Store positive real roots in ascending order for each direction and fill unused slots with zeros.
    The roots are used to compute area, sample states, and initialize the search for coordinate bounds.
    """
    angle = (np.arange(count)+phase)*(2*np.pi/count)
    x, y = np.cos(angle), np.sin(angle)
    rays = np.column_stack((x, y))
    level = candidates[:, 0, None]
    a = coefficients @ np.array([x**4, x**3*y, x*x*y*y, x*y**3, y**4])
    # Write V(r·direction) = c as a quartic in each direction. There is no cubic term.
    # Rescale r to suit the root magnitudes and find the roots from the companion matrix eigenvalues.
    b, c, d = 1-level*(2*x*x+4*y*y), -level*(x-2*y), -2*level
    scale = np.maximum.reduce(((-d/a)**.25, np.sqrt(np.abs(b)/a), (np.abs(c)/a)**(1/3)))
    mat = np.zeros((len(candidates), count, 4, 4))
    mat[..., 1, 0] = mat[..., 2, 1] = mat[..., 3, 2] = 1
    mat[..., 0, 3] = -d/a/scale**4
    mat[..., 1, 3] = -c/a/scale**3
    mat[..., 2, 3] = -b/a/scale**2
    eigen = np.linalg.eigvals(mat)
    real = eigen.real*scale[..., None]
    valid = (np.abs(eigen.imag) <= 1e-9*(1+np.abs(eigen.real))) & (real > 1e-10)
    roots = np.sort(np.where(valid, real, np.inf), axis=-1)
    roots[~np.isfinite(roots)] = 0
    # Integrate the included radial intervals starting at the origin, subtracting the gaps between them.
    area = np.pi*np.mean(np.sum(roots**2*np.array([1,-1,1,-1]), axis=-1), axis=-1)
    return area, rays, roots


def single_geometry(level, count, phase=0.):
    return quadrature(np.array([[level]]),
                      np.array([[N0.get(exp, 0.) for exp in QUARTIC_EXP]]), count, phase)
# ---------------------------------------------------------------------------
# 4. Bounds on the sublevel set's x₂ coordinates
# ---------------------------------------------------------------------------


def f_interval(num, level):
    # Compute the coefficients of num − level·DEN in rational arithmetic, then round outward to enclose them in intervals.
    exact = {e: Fraction(v) for e, v in num.items()}
    for exp, coeff in DEN.items():
        exact[exp] = exact.get(exp, 0) - Fraction(level)*Fraction(coeff)
    return [(exp[:2], Interval.point(float(value))) for exp, value in exact.items() if value]


def gram_lower_bound(num):
    """Verify a positive lower bound on the quartic Gram matrix's smallest eigenvalue using rational arithmetic."""
    proposed = BASE_GRAM
    a, b, c, d, e = [Fraction(num.get(exp, 0.)) for exp in QUARTIC_EXP]
    middle = Fraction(float(proposed[1, 1]))
    off13 = (c-middle)/2
    # Use half the smallest eigenvalue as a candidate lower bound. Subtract it from the diagonal
    # and verify positive definiteness by computing the leading principal minors in rational arithmetic.
    bound = Fraction(float(np.linalg.eigvalsh(proposed)[0])/2)
    diag1, diag2, diag3 = a-bound, middle-bound, e-bound
    off12, off23 = b/2, d/2
    determinant = (diag1*diag2*diag3+2*off12*off13*off23
                   -diag1*off23**2-diag2*off13**2-diag3*off12**2)
    if not (bound > 0 and diag1 > 0 and diag1*diag2-off12**2 > 0 and determinant > 0):
        raise ValueError("Could not establish a positive quartic Gram lower bound")
    return bound


def y_enclosure(level, rays, roots):
    # The squared norm of (x₁², x₁x₂, x₂²) is at least (3/4)‖x‖⁴, so the Gram matrix
    # bound gives a radial lower bound on the quartic terms.
    lower = gram_lower_bound(N0)*Fraction(3, 4)
    return project_y(level, N0, lower, rays, roots, quadratic_lower=1)


def project_y(level, num, quartic_lower, rays, roots, *, quadratic_lower):
    """Enclose the x₂ coordinates of the entire sublevel set in an interval.

    Use the numerator bound N(x) ≥ quartic_lower·r⁴ + quadratic_lower·r² to obtain an initial box.
    Subdivide the region outside the candidate interval into boxes and enlarge the interval until interval evaluation excludes that region.
    """
    c = Fraction(level)
    radius = 1
    # Use |x₁ − 2x₂| ≤ 3r and increase radius until num − c·DEN is positive beyond it.
    # The terms on the right decrease with r after division by r⁴, which excludes all points beyond this radius.
    while quartic_lower*radius**4 <= max(0, 4*c-quadratic_lower)*radius**2 + 3*c*radius + 2*c:
        radius *= 2
    square = Interval(-radius, radius)
    poly = f_interval(num, level)
    boundary_y = rays[:, 1]*roots.max(axis=1)

    def excluded(start):
        # If the interval lower bound on num − c·DEN is positive, the entire box is outside the sublevel set.
        # Subdivide boxes with inconclusive bounds, and expand the candidate interval when the subdivision limit is reached.
        pending = [Box2D(square, start)]
        for _ in range(12000):
            if not pending:
                return True
            box = pending.pop()
            value = Interval(0., 0.)
            for (i, j), coefficient in poly:
                value = value.add(coefficient.mul(box.x1.pow_int(i)).mul(box.x2.pow_int(j)))
            if value.lo > 0:
                continue
            if box.max_width() < .002:
                return False
            pending.extend(box.split())
        return not pending

    # Use radial samples to initialize the endpoints. Expand the interval until interval evaluation rules out points beyond it.
    lo = max(-radius, math.floor(20*float(boundary_y.min()))/20-.05)
    hi = min(radius, math.ceil(20*float(boundary_y.max()))/20+.05)
    while lo > -radius and not excluded(Interval(-radius, lo)):
        lo = max(-radius, lo-.15)
    while hi < radius and not excluded(Interval(hi, radius)):
        hi = min(radius, hi+.15)
    return lo, hi


# ---------------------------------------------------------------------------
# 5. Uncertainty vertices and vertex-wise SOS inputs
# ---------------------------------------------------------------------------


def lifted_vertices(strips=2):
    """Split the θ₁ interval evenly and enclose (θ₁, θ₁²) in each interval using two tangents and a chord."""
    if strips not in (2, 4, 8, 16, 32):
        raise ValueError("Use 2, 4, 8, 16, or 32 uncertainty strips")
    vertices = set()
    for index in range(strips):
        low, high = index/strips, (index+1)/strips
        # Use the endpoint tangents and the chord to retain bounds linking θ₁ and θ₁².
        graph_triangle = ((low, low*low), ((low+high)/2, low*high), (high, high*high))
        # Round the θ₂ upper bound at the left endpoint of θ₁ outward to cover the entire interval.
        upper2 = math.nextafter(math.sqrt(3-low*low), math.inf)
        vertices.update((a, square, b) for (a, square), b in product(graph_triangle, (.5, upper2)))
    return sorted(vertices)


# Retain ξ₁ and ξ₂ as variables in the numerators obtained by clearing denominators.
# vertex_spec sets the remainder endpoints for each candidate level before substituting them.
SYSTEM = build_system_polynomials(K, -1., 1., -1., -1., sign_convention="ode_consistent")
FIELDS = (SYSTEM["h_num_1"], SYSTEM["h_num_2"])


def evaluate_vertex(poly, theta1, theta1_squared, theta2, xi1, xi2, scales, axis):
    """Substitute the lifted uncertainty and construct the polynomial in scaled state coordinates."""
    # Substitute the lifted coordinate for θ₁². With xᵢ = scales[i]·zᵢ, multiply each term
    # by the corresponding powers of the scales and divide each vector field component by its coordinate scale.
    value = {}
    for (i,j,a,b,u,v), coefficient in poly.items():
        assert a <= 2
        param = (1., theta1, theta1_squared)[a]*theta2**b*xi1**u*xi2**v
        e = (i,j,0,0,0,0)
        value[e] = value.get(e,0.) + coefficient*param*scales[0]**i*scales[1]**j/scales[axis]
    return {e: coeff for e, coeff in value.items() if coeff}


def spec_for(level, rays, roots, *, strips=2):
    return vertex_spec(N0, y_enclosure(level, rays, roots), rays, roots, strips=strips)


def vertex_spec(num, ybox, rays, roots, *, strips, denominator=DEN):
    """Combine the remainder endpoints with the parameter vertices and return the vector field at each vertex."""
    # Multiplication by the positive common denominator preserves the sign of the time derivative.
    # The Taylor remainder is evaluated between 0 and x₂, so include 0 in the exponential's evaluation interval.
    exp = interval_exp(Interval(min(0.,ybox[0]), max(0.,ybox[1])))
    # The derivatives of 1−exp(x₂) are negative, so the remainder bounds reverse the order of the exp bounds.
    xi2_bounds = (-exp.hi,-exp.lo)
    # Estimate coordinate magnitudes from boundary samples to choose the numerical scaling factors.
    # Use the interval enclosure ybox to bound the Taylor remainder.
    scales = np.maximum(.25, np.max(np.abs(rays*roots.max(axis=1)[:,None]), axis=0))
    vertices = []
    # The polynomial vector field is affine in the lifted coordinates (θ₁, θ₁², θ₂, ξ₁, ξ₂).
    # The default split combines 11 distinct parameter vertices with the remainder endpoints to produce 44 vertices.
    for params, xi1, xi2 in product(lifted_vertices(strips), (-1.,1.), xi2_bounds):
        fields = tuple(evaluate_vertex(poly,*params,xi1,xi2,scales,i) for i,poly in enumerate(FIELDS))
        vertices.append(PolynomialVertex(str((*params,xi1,xi2)), fields))

    def scale_poly(poly):
        return {e:c*scales[0]**e[0]*scales[1]**e[1] for e,c in poly.items()}

    # Apply the decrease margin in terms of the original squared norm ‖x‖², even after scaling.
    return (CertificateSpec(2,scale_poly(num),scale_poly(denominator),tuple(vertices),
                            q_degree=6,decrease_margin=MARGIN,
                            decrease_weights=tuple(scales**2)),
            {"x2_interval":ybox,"xi2_interval":xi2_bounds,"coordinate_scales":scales.tolist()})


# ---------------------------------------------------------------------------
# 6. Sample-based checks using the original ODE
# ---------------------------------------------------------------------------


def screen(level, count, theta, phase, include_grid=False):
    """Check samples for the specified level of the fixed function V_1."""
    coeffs = np.array([[N0.get(exp,0.) for exp in QUARTIC_EXP]])
    def evaluate(points):
        values, gradient = lyapunov(points, coeffs)
        return values[0], gradient[0]
    return screen_geometry(level, single_geometry(level, count, phase), theta, evaluate, include_grid)


def screen_geometry(level, geometry, theta, evaluate, include_grid):
    """Evaluate V̇/‖x‖² at sampled points in the set and return the largest value and its location."""
    _, rays, roots = geometry
    radii = roots[0]
    sections = []
    # In each direction, sample the interior and endpoints of the radial intervals in the set.
    for outer_index in (0, 2):
        outer = radii[:,outer_index]
        inner = np.zeros(len(rays)) if outer_index==0 else radii[:,outer_index-1]
        for fraction in (.08,.22,.45,.65,.84,.96,1.):
            sections.append(rays*(inner+(outer-inner)*fraction)[:,None])
    if include_grid:
        sections.append(axes_samples(127))
    points = np.concatenate(sections)
    values, grad = evaluate(points)
    # Exclude points near the origin to avoid division by zero, then find the maximum V̇/‖x‖² in the set.
    # The vertex-wise SDPs check a sufficient condition over the continuous state and
    # uncertainty sets. This check only covers the sampled points.
    inside = (values <= level*(1+1e-10)) & (np.sum(points**2,axis=1)>1e-12)
    points, grad, values = points[inside],grad[inside],values[inside]
    radius2 = np.sum(points**2,axis=1)
    worst = (-math.inf,None,None)
    for param in theta:
        rate = np.sum(grad*exact_rhs(points,param),axis=1)/radius2
        idx = int(rate.argmax())
        if rate[idx] > worst[0]:
            worst = (float(rate[idx]),idx,param)
    maximum, idx, param = worst
    return {"passed":maximum < -1e-7,"max_vdot_over_radius2":maximum,
            "point":points[idx].tolist(),"theta":param.tolist(),"v":float(values[idx]),
            "vdot":float(maximum*radius2[idx]),"state_count":len(points),"theta_count":len(theta)}


# ---------------------------------------------------------------------------
# 7. Fixed-level acceptance and level search
# ---------------------------------------------------------------------------


def certify(level, deadline, *, strips=2, audit_primal=False):
    """Check a level using the preliminary screen, vertex-wise SDPs, and independent checks.

    Return the solver status at each vertex and whether the candidate was accepted.
    Acceptance requires feasibility at every vertex, decrease on independent samples, and agreement between area estimates.
    """
    started = time.monotonic()
    result = {"level":level,"accepted":False}
    area, rays, roots = single_geometry(level, 1024)
    result["area"] = float(area[0])
    # Reject candidates that fail the original ODE check early. Solve the vertex-wise SDPs for those that pass.
    result["screen"] = screen(level,256,theta_samples(7,7),.137)
    if not result["screen"]["passed"]:
        return result | {"status":"exact_field_rejection","seconds":time.monotonic()-started}
    spec, enclosure = spec_for(level,rays,roots[0],strips=strips)
    result.update(enclosure)
    result["vertex_count"] = len(spec.vertices)
    tests = []
    for vertex in spec.vertices:
        # Check the same level at each vertex and check the remaining time after assembling the SDP.
        remaining = deadline-time.monotonic()
        if remaining <= 0:
            result["status"] = "deadline"
            break
        label, data = build_certificate_data(replace(spec, vertices=(vertex,)))[0]
        remaining = deadline-time.monotonic()
        if remaining <= 0:
            result["status"] = "deadline"
            break
        config.MOSEK_OPTIONS["MSK_DPAR_OPTIMIZER_MAX_TIME"] = min(SOLVER_LIMIT,remaining)
        with redirect_stdout(io.StringIO()):
            response = check_feasibility(data, han_e_from_mu(level,config.LAMBDA), verbose=False,
                                         audit_primal=audit_primal)
        tests.append({"vertex":label,"status":response.status_category,"solver_status":response.status_str,
                      "seconds":response.solve_time,
                      "dimacs":response.dimacs_values, "primal_audit":response.primal_audit})
        result["status"] = response.status_category
        if response.status_category == "error":
            raise RuntimeError(f"MOSEK execution error for {label}: {response.status_str}")
        if response.status_category != "feasible":
            # Reject the candidate if the result at any vertex is infeasible or inconclusive.
            break
    if len(tests)==len(spec.vertices) and result["status"]=="feasible" and time.monotonic()<=deadline:
        # Check decrease on independent samples and compare area estimates at different
        # angular resolutions once every vertex is confirmed feasible.
        audit = screen(level,1024,theta_samples(11,13),.413,include_grid=True)
        a4096 = float(single_geometry(level,4096)[0][0])
        a8192 = float(single_geometry(level,8192,.37)[0][0])
        result["audit"] = audit | {"area8192":a8192,"area_relative_difference":abs(a4096-a8192)/a4096}
        result["area"] = a4096
        result["accepted"] = bool(audit["passed"] and result["audit"]["area_relative_difference"] < .002
                                  and time.monotonic()<=deadline)
        if not result["accepted"]:
            result["status"] = "independent_rejection_or_deadline"
    return result | {"tests":tests,"seconds":time.monotonic()-started}


def search_level(top, lowest, deadline, steps):
    """Lower the level until a candidate is accepted, then try the midpoint between the bounds."""
    checks = []
    def check(level):
        result = certify(level, deadline)
        checks.append(result)
        return result
    hi = top
    best = None
    # Decrease c until the first accepted level, then try midpoints between it and the higher unaccepted level.
    while hi > lowest and time.monotonic() < deadline:
        result = check(hi)
        if result["accepted"]:
            best = result
            break
        next_level = max(lowest, .72*hi)
        if next_level == lowest and time.monotonic()<deadline:
            trial = check(lowest)
            if trial["accepted"]:
                best = trial
            break
        hi = next_level
    if best is None:
        return None,checks
    # Inconclusive trials can set the upper endpoint. The result is the largest level accepted during the search.
    bound_above = next((r["level"] for r in checks[::-1] if not r["accepted"]),top)
    for _ in range(steps):
        if bound_above-best["level"]<.0005 or time.monotonic()>=deadline:
            break
        mid = (bound_above+best["level"])/2
        result = check(mid)
        if result["accepted"]:
            best = result
        else:
            bound_above = mid
    return best,checks


# ---------------------------------------------------------------------------
# 8. Command-line arguments and JSON output
# ---------------------------------------------------------------------------


def configure_solver():
    """Configure the MOSEK thread count and tolerances for the fixed-level search."""
    config.MOSEK_OPTIONS = {**config.MOSEK_OPTIONS,"numThreads":1,
                            "MSK_DPAR_INTPNT_CO_TOL_PFEAS":1e-8,
                            "MSK_DPAR_INTPNT_CO_TOL_DFEAS":1e-8}
    # Disable diagonal relaxation of the residual Gram matrix.
    config.EPS_REGULARIZATION = 0.


def main():
    """Run a fixed-level check or a search and write the trial results to JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--budget", type=float, default=DEFAULT_BUDGET)
    parser.add_argument("--probe-level", type=float)
    args = parser.parse_args()
    if not math.isfinite(args.budget) or args.budget <= 0:
        parser.error("--budget must be finite and positive")
    if args.probe_level is not None and (
        not math.isfinite(args.probe_level) or args.probe_level <= 0
    ):
        parser.error("--probe-level must be finite and positive")

    configure_solver()
    deadline = time.monotonic() + args.budget
    if args.probe_level is not None:
        result = certify(args.probe_level, deadline)
        accepted = result["accepted"]
    else:
        best, checks = search_level(C_LIMIT, 0.035, deadline, 10)
        result = {"best": best, "checks": checks}
        accepted = best is not None

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return 0 if accepted else 2


if __name__ == "__main__":
    raise SystemExit(main())
