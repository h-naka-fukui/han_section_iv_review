"""Build SDP data for fixed-level SOS checks at the uncertainty vertices.

Each input vector field F_j is a state polynomial obtained by substituting the
vertex values and multiplying the ODE by its positive common denominator. Build the
decrease polynomial and Gram bases for the shared SDP assembly. The caller converts the level and runs MOSEK.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil

import numpy as np

from .monomial_basis import generate_theta_basis, generate_x_basis
from .mosek_sdp import precompute_sdp_data
from .poly_dict import (
    PolyDict, poly_add, poly_const, poly_deg_x, poly_mul,
    poly_partial_derivative, poly_scalar_mul, poly_sub,
)


# ---------------------------------------------------------------------------
# Vector fields and certificate inputs
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PolynomialVertex:
    """Store the vector field components after clearing denominators at one uncertainty vertex."""

    label: str
    fields: tuple[PolyDict, ...]


@dataclass(frozen=True)
class CertificateSpec:
    """Store the Lyapunov function, basis degrees, and decrease margin shared by all vertices.

    If the state is scaled as x_i = scale_i*z_i, pass scale_i² in decrease_weights
    to impose a margin based on the original ‖x‖² in the polynomial in z.
    """

    dimension: int
    numerator: PolyDict
    denominator: PolyDict
    vertices: tuple[PolynomialVertex, ...]
    # q_degree and u_degree are the maximum degrees of the multiplier and residual Gram bases.
    q_degree: int = 2
    u_degree: int | None = None
    decrease_margin: float = 0.
    decrease_weights: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        # Check that uncertainty values have been substituted and that the origin is an
        # equilibrium at every vertex before constructing state-only certificates.
        if self.dimension not in (1, 2):
            raise ValueError("The copied Han polynomial backend supports 1 or 2 state variables")
        if not self.vertices or self.q_degree < 1:
            raise ValueError("At least one vertex and q_degree >= 1 are required")
        if any(len(vertex.fields) != self.dimension for vertex in self.vertices):
            raise ValueError("Each vertex needs one polynomial per state variable")
        polynomials = (self.numerator, self.denominator) + tuple(
            field for vertex in self.vertices for field in vertex.fields
        )
        if any(any(any(exponent[2:]) for exponent in poly) for poly in polynomials):
            raise ValueError("Substitute all uncertainty values before constructing vertices")
        if self.dimension == 1 and any(
            any(exponent[1] for exponent in poly) for poly in polynomials
        ):
            raise ValueError("One-state models may use only x1")
        origin = (0, 0, 0, 0, 0, 0)
        if self.numerator.get(origin, 0.0) != 0.0 or self.denominator.get(origin, 0.0) <= 0.0:
            raise ValueError("Require V(0)=0 and a positive denominator at the origin")
        if any(field.get(origin, 0.0) != 0.0 for vertex in self.vertices for field in vertex.fields):
            raise ValueError("The origin must be an equilibrium at every vertex")


# ---------------------------------------------------------------------------
# State monomial bases and decrease polynomial
# ---------------------------------------------------------------------------


def _state_basis(dimension: int, degree: int):
    # Omit the constant so all monomials vanish at the origin. For one state, keep only powers of x₁.
    return [
        exponent for exponent in generate_x_basis(degree, "full")
        if exponent[0] + exponent[1] >= 1
        and (dimension == 2 or exponent[1] == 0)
    ]


def _decrease_polynomial(spec: CertificateSpec, vertex: PolynomialVertex) -> PolyDict:
    """Build w = −H² (∇V·F_j + margin·∑ᵢ weightsᵢ zᵢ²) for V = N/H."""
    # Use the dot product of F_j with the components (N∂H − H∂N) of −H² times the quotient gradient.
    result = poly_const(0.0)
    for index, field in enumerate(vertex.fields):
        factor = poly_sub(
            poly_mul(spec.numerator, poly_partial_derivative(spec.denominator, index)),
            poly_mul(spec.denominator, poly_partial_derivative(spec.numerator, index)),
        )
        result = poly_add(result, poly_mul(factor, field))
    if spec.decrease_margin:
        if spec.decrease_margin < 0:
            raise ValueError("Decrease margin must be nonnegative")
        weights = spec.decrease_weights or (1.,)*spec.dimension
        if len(weights) != spec.dimension or any(w <= 0 for w in weights):
            raise ValueError("Invalid decrease weights")
        r2 = {}
        for axis, weight in enumerate(weights):
            exponent = [0]*6
            exponent[axis] = 2
            r2[tuple(exponent)] = float(weight)
        # If w is nonnegative, V̇ after clearing the ODE denominators is at most −decrease_margin·r2.
        slack = poly_mul(poly_mul(spec.denominator, spec.denominator), r2)
        result = poly_add(result, poly_scalar_mul(slack, -spec.decrease_margin))
    return result


# ---------------------------------------------------------------------------
# SDP data for the SOS conditions
# ---------------------------------------------------------------------------


def build_certificate_data(spec: CertificateSpec, lam: float = 0.1):
    """Return the data needed to match the coefficients of w + q·(vnum + e·vtilde).

    Solve for a separate multiplier q at each vertex. The uncertainty values were
    already substituted, so the SDP's uncertainty basis consists of the constant 1.
    If decrease holds at the same level at every vertex, the affine dependence of the
    vector field extends the condition to the convex hull containing the original uncertainty.
    """
    if not np.isfinite(lam) or lam <= 0:
        raise ValueError("lambda must be finite and positive")
    q_basis = _state_basis(spec.dimension, spec.q_degree)
    # Substituting e = −c/(1+λc) gives vnum + e·vtilde = (vnum − c·vden)/(1+λc).
    # On the sublevel set, this term remains nonpositive when multiplied by the nonnegative SOS multiplier q.
    # Thus, if the residual w + q·(vnum + e·vtilde) is SOS, then w ≥ 0 on the set.
    vtilde = poly_add(spec.denominator, poly_scalar_mul(spec.numerator, lam))
    # With the uncertainty fixed at each vertex, use a state-only basis and omit uncertainty-set multipliers.
    one_theta = generate_theta_basis(0, "full")
    built = []
    for vertex in spec.vertices:
        w = _decrease_polynomial(spec, vertex)
        # The Gram form zᵀQz can represent terms up to twice the basis degree. Account for the product with the multiplier when choosing the residual basis.
        max_degree = max(
            poly_deg_x(w),
            2 * spec.q_degree + poly_deg_x(spec.numerator),
            2 * spec.q_degree + poly_deg_x(vtilde),
        )
        u_degree = spec.u_degree or ceil(max_degree / 2)
        if 2 * u_degree < max_degree:
            raise ValueError("u_degree cannot represent all certificate terms")
        data = precompute_sdp_data(
            u_x_basis=_state_basis(spec.dimension, u_degree),
            u_theta_basis=one_theta,
            q_x_basis=q_basis, q_theta_basis=one_theta,
            s_x_bases=[], s_theta_bases=[],
            w_poly=w, vnum=spec.numerator, vtilde=vtilde, a_tilde=[],
        )
        # Even when the degree is sufficient, check that every required monomial occurs among the basis products.
        if not data.basis_coverage["basis_coverage_ok"]:
            raise RuntimeError(f"SDP basis drops terms for {vertex.label}: {data.basis_coverage}")
        built.append((vertex.label, data))
    return built
