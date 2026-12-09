"""Illustrative example from Section IV of Han and Althoff.

Published equations of motion
  dx1 = (x2 - θ1²·x1)/(2+x1²) - θ2·x1² - 5x2³ - sin(x1)
  dx2 = 1 - (2θ2·x2 - 4x1³)/(1+x2²) - 5θ1·x2 - exp(x2)

For the decomposition ẋ = f(x,θ) + Σ g_i(x,θ)·ζ_i(x) in Eq. (1), the default
ode_consistent setting uses the following coefficients and functions.
  g1 = -1,  ζ1 = sin(x1)
  g2 = +1,  ζ2 = 1 - exp(x2)

The paper_printed option uses g1=g2=1 as stated in the text of Section IV.

Following Eq. (5), expand each ζ_i through degree k and add ξ_i·x_i^{k+1}/(k+1)!.
Bring the components to a common denominator to construct the componentwise quotient ẋ = h_num ⊘ h_den in Eq. (16).

Vertex-wise SOS uses h_num after multiplication by the common denominator D, along with the numerator and denominator in Eq. (55).
This module also constructs w from Eq. (25) for the joint state–uncertainty formulation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Tuple

from .poly_dict import (
    PolyDict,
    poly_const, poly_var, poly_add, poly_sub,
    poly_mul, poly_scalar_mul, poly_partial_derivative, poly_monomial,
    poly_from_dict,
)
from .config import LAMBDA


# ---------------------------------------------------------------------------
# Decomposition and signs of the nonpolynomial terms
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SectionIVConvention:
    """Signs and expressions used to decompose the nonpolynomial terms in Section IV."""

    name: str
    g1_sign: float
    g2_sign: float
    zeta2: str
    xi2: str


_SECTION_IV_CONVENTIONS = {
    "ode_consistent": SectionIVConvention(
        name="ode_consistent",
        g1_sign=-1.0,
        g2_sign=1.0,
        zeta2="1 - exp(x2)",
        xi2="xi2 = -exp(c), c between 0 and x2",
    ),
    "paper_printed": SectionIVConvention(
        name="paper_printed",
        g1_sign=1.0,
        g2_sign=1.0,
        zeta2="1 - exp(x2)",
        xi2="xi2 = -exp(c), c between 0 and x2",
    ),
    "ode_consistent_xi2_positive": SectionIVConvention(
        name="ode_consistent_xi2_positive",
        g1_sign=-1.0,
        g2_sign=-1.0,
        zeta2="exp(x2) - 1",
        xi2="xi2 = exp(c), c between 0 and x2",
    ),
}


def get_section_iv_convention(name: str | None = None) -> SectionIVConvention:
    """Validate the setting and return the signs for the nonpolynomial terms in Section IV."""

    if name is None:
        from . import config as cfg
        convention_name = cfg.SECTION_IV_SIGN_CONVENTION
    else:
        convention_name = name
    try:
        return _SECTION_IV_CONVENTIONS[convention_name]
    except KeyError as exc:
        valid = ", ".join(sorted(_SECTION_IV_CONVENTIONS))
        raise ValueError(
            f"unknown Section IV sign convention {convention_name!r}; "
            f"expected one of: {valid}"
        ) from exc


# ---------------------------------------------------------------------------
# Taylor expansions of the nonpolynomial functions
# ---------------------------------------------------------------------------


def taylor_sin(k: int) -> Tuple[PolyDict, int]:
    """Return the degree-k Taylor polynomial η for sin(x1) and the remainder exponent k+1.

    Write sin(x1) = η(x1) + ξ1·x1^{k+1}/(k+1)!.
    """
    eta: PolyDict = {}
    factorial = 1
    for d in range(1, k + 1, 2):  # Only odd powers occur in the Taylor polynomial for sine.
        # sin(x1) = x1 - x1³/3! + x1⁵/5! - ...
        sign = 1.0 if ((d - 1) // 2) % 2 == 0 else -1.0
        eta[(d, 0, 0, 0, 0, 0)] = sign / math.factorial(d)
    return eta, k + 1


def taylor_one_minus_exp(k: int) -> Tuple[PolyDict, int]:
    """Return the degree-k Taylor polynomial η for 1 - exp(x2) and the remainder exponent k+1.

    Write 1 - exp(x2) = η(x2) + ξ2·x2^{k+1}/(k+1)!.
    """
    eta: PolyDict = {}
    for d in range(1, k + 1):
        # 1 - exp(x2) = -x2 - x2²/2 - x2³/6 - ...
        eta[(0, d, 0, 0, 0, 0)] = -1.0 / math.factorial(d)
    return eta, k + 1


def taylor_exp_minus_one(k: int) -> Tuple[PolyDict, int]:
    """Return the degree-k Taylor polynomial η for exp(x2) - 1 and the remainder exponent k+1.

    Write exp(x2) - 1 = η(x2) + ξ2·x2^{k+1}/(k+1)!.
    """
    eta: PolyDict = {}
    for d in range(1, k + 1):
        eta[(0, d, 0, 0, 0, 0)] = 1.0 / math.factorial(d)
    return eta, k + 1


# ---------------------------------------------------------------------------
# Polynomial representation of the equations of motion and uncertainty
# ---------------------------------------------------------------------------


def build_system_polynomials(
    k: int,
    xi1_lo: float, xi1_hi: float,
    xi2_lo: float, xi2_hi: float,
    sign_convention: str | None = None,
) -> dict:
    """Construct the polynomial data for Taylor truncation order k.

    The result contains the component numerators h_num_1 and h_num_2 and denominators
    h_den_1 and h_den_2, the nine uncertainty inequality polynomials a_tilde, and their count n_a.
    Use the bounds on ξ_i to build a_tilde. Keep ξ_i as variables in the vector field
    numerators so their endpoints can be substituted in the vertex-wise SOS formulation.
    """
    # Exponents are ordered as (x₁, x₂, θ₁, θ₂, ξ₁, ξ₂).
    x1 = poly_var(0)
    x2 = poly_var(1)
    th1 = poly_var(2)
    th2 = poly_var(3)
    xi1 = poly_var(4)
    xi2 = poly_var(5)

    # The default uses g₁ = −1 with ζ₁ = sin(x1) to match −sin(x1) in the published ODE.
    convention = get_section_iv_convention(sign_convention)

    # Split the nonpolynomial terms into Taylor polynomials about the origin and Lagrange remainders.
    eta1, rem_exp1 = taylor_sin(k)
    if convention.zeta2 == "exp(x2) - 1":
        eta2, rem_exp2 = taylor_exp_minus_one(k)
    else:
        eta2, rem_exp2 = taylor_one_minus_exp(k)
    # In Eq. (5), ξ is the (k+1)st derivative at an intermediate point. Divide by the factorial separately.
    rem_fact1 = math.factorial(rem_exp1)
    rem_fact2 = math.factorial(rem_exp2)

    # Denominators of the individual components of the published ODE.
    den1 = poly_add(poly_const(2.0), poly_mul(x1, x1))   # 2 + x1²
    den2 = poly_add(poly_const(1.0), poly_mul(x2, x2))   # 1 + x2²

    # The common denominator is D = (2+x₁²)(1+x₂²).
    # D is positive for all states, so clearing denominators preserves the sign of the Lyapunov derivative.
    lcm = poly_mul(den1, den2)

    # Combine the rational terms of the first component into one fraction with denominator den1.
    # f1 = (x2 - θ1²·x1)/(2+x1²) - θ2·x1² - 5x2³
    # g1 = -1
    # ζ1 = η1 + ξ1·x1^{k+1}/(k+1)!

    A = poly_sub(x2, poly_mul(poly_mul(th1, th1), x1))  # x2 - θ1²·x1
    B = poly_add(
        poly_mul(poly_mul(th2, x1), x1),  # θ2·x1²
        poly_mul(poly_const(5.0), poly_mul(poly_mul(x2, x2), x2))  # 5·x2³
    )
    # f1 = A/den1 - B
    # With denominator den1, the numerator of f1 is A − B·den1.
    num_f1 = poly_sub(A, poly_mul(B, den1))

    # Add the remainder to the sine Taylor polynomial and multiply the result by g₁.
    rem1_poly = poly_monomial((rem_exp1, 0, 0, 0, 0, 0),
                              1.0 / rem_fact1)
    zeta1 = poly_add(eta1, poly_mul(xi1, rem1_poly))
    g1_zeta1 = poly_scalar_mul(zeta1, convention.g1_sign)

    # Express g₁ζ₁ over den1 and add it to the numerator of the first component.
    # dx1 = (num_f1/den1) + g1_zeta1
    #     = [num_f1 + g1_zeta1·den1] / den1
    num_dx1_pre = poly_add(num_f1, poly_mul(g1_zeta1, den1))

    # Repeat for the second component using denominator den2.
    C = poly_sub(
        poly_mul(poly_const(4.0), poly_mul(poly_mul(x1, x1), x1)),  # 4·x1³
        poly_mul(poly_const(2.0), poly_mul(th2, x2))  # 2·θ2·x2
    )
    D = poly_mul(poly_const(5.0), poly_mul(th1, x2))  # 5·θ1·x2
    num_f2 = poly_sub(C, poly_mul(D, den2))

    # Add the remainder to the exponential Taylor polynomial and multiply the result by g₂.
    rem2_poly = poly_monomial((0, rem_exp2, 0, 0, 0, 0),
                              1.0 / rem_fact2)
    zeta2 = poly_add(eta2, poly_mul(xi2, rem2_poly))
    g2_zeta2 = poly_scalar_mul(zeta2, convention.g2_sign)
    num_dx2_pre = poly_add(num_f2, poly_mul(g2_zeta2, den2))

    # Put both components over D. Pass the resulting polynomial numerators h_num to the vertex-wise SOS formulation.
    # LCM/den1 = (den1·den2)/den1 = den2
    # LCM/den2 = (den1·den2)/den2 = den1
    h_num_1 = poly_mul(num_dx1_pre, den2)
    h_num_2 = poly_mul(num_dx2_pre, den1)

    # The shared model returns these uncertainty inequalities. The vertex-wise SOS formulation substitutes the vertices directly.
    a_tilde: List[PolyDict] = []
    # θ1 ≥ 0
    a_tilde.append(th1)
    # 1 - θ1 ≥ 0
    a_tilde.append(poly_sub(poly_const(1.0), th1))
    # θ2 - 0.5 ≥ 0
    a_tilde.append(poly_sub(th2, poly_const(0.5)))
    # 2 - θ2 ≥ 0
    a_tilde.append(poly_sub(poly_const(2.0), th2))
    # 3 - θ1² - θ2² ≥ 0
    a_tilde.append(poly_sub(
        poly_sub(poly_const(3.0), poly_mul(th1, th1)),
        poly_mul(th2, th2)
    ))
    # ξ1 - τ̲₁ ≥ 0
    a_tilde.append(poly_sub(xi1, poly_const(xi1_lo)))
    # τ̄₁ - ξ1 ≥ 0
    a_tilde.append(poly_sub(poly_const(xi1_hi), xi1))
    # ξ2 - τ̲₂ ≥ 0
    a_tilde.append(poly_sub(xi2, poly_const(xi2_lo)))
    # τ̄₂ - ξ2 ≥ 0
    a_tilde.append(poly_sub(poly_const(xi2_hi), xi2))

    return {
        "h_num_1": h_num_1,
        "h_num_2": h_num_2,
        "h_den_1": lcm,
        "h_den_2": lcm,
        "lcm": lcm,
        "a_tilde": a_tilde,
        "n_a": len(a_tilde),
        "sign_convention": convention.name,
    }


# ---------------------------------------------------------------------------
# Lyapunov function in Eq. (55)
# ---------------------------------------------------------------------------


def build_lyapunov(variant: str = "paper") -> Tuple[PolyDict, PolyDict]:
    """Return the Lyapunov numerator vnum and denominator vden.

    The paper option uses Eq. (55) with the unsubscripted denominator term −2x² interpreted as −2x₂.
    The denominator is positive for all states, so V_1 <= c is equivalent to vnum − c·vden <= 0.
    The quadratic option uses x1² + x2² with denominator 1.
    """
    if variant == "quadratic":
        vnum = poly_from_dict({
            (2, 0, 0, 0, 0, 0): 1.0,   # x1²
            (0, 2, 0, 0, 0, 0): 1.0,   # x2²
        })
        vden = poly_const(1.0)
        return vnum, vden

    # Rational Lyapunov function from Eq. (55)
    x1 = poly_var(0)
    x2 = poly_var(1)

    vnum = poly_from_dict({
        (2, 0, 0, 0, 0, 0): 1.0,   # x1²
        (0, 2, 0, 0, 0, 0): 1.0,   # x2²
        (4, 0, 0, 0, 0, 0): 1.0,   # x1⁴
        (2, 2, 0, 0, 0, 0): -1.0,  # -x1²·x2²
        (0, 4, 0, 0, 0, 0): 1.0,   # x2⁴
    })

    # Interpret the unsubscripted −2x² as −2x₂, using the reported function value at the paper's verification point as a guide.
    # Completing the square gives 2(x₁+1/4)² + 4(x₂−1/4)² + 13/8 > 0.
    vden = poly_from_dict({
        (0, 0, 0, 0, 0, 0): 2.0,   # 2
        (1, 0, 0, 0, 0, 0): 1.0,   # x1
        (0, 1, 0, 0, 0, 0): -2.0,  # -2·x2
        (2, 0, 0, 0, 0, 0): 2.0,   # 2·x1²
        (0, 2, 0, 0, 0, 0): 4.0,   # 4·x2²
    })

    return vnum, vden


# ---------------------------------------------------------------------------
# Decrease polynomial w in Eq. (25)
# ---------------------------------------------------------------------------


def compute_w(
    vnum: PolyDict,
    vden: PolyDict,
    h_num_1: PolyDict,
    h_num_2: PolyDict,
    h_den_1: PolyDict,
    h_den_2: PolyDict,
    lcm: PolyDict,
) -> PolyDict:
    """Compute the decrease polynomial w(x, θ̃) in Eq. (25).

    w = (vnum·∇vden - vden·∇vnum)^T · ((h_num ∘ η) · lcm(h_den))
    Each component of η in Eq. (26) is lcm(h_den) / h_den_i.
    In this module the components share a denominator, so η₁ = η₂ = 1.
    In this case, w equals −vden²·D²·V̇. For vertex-wise SOS, vertex_sos.py constructs
    the decrease polynomial from the vector field with a single factor of D.
    """
    # Compute the polynomial components of the numerator and denominator gradients.
    grad_vnum_x1 = poly_partial_derivative(vnum, 0)
    grad_vnum_x2 = poly_partial_derivative(vnum, 1)
    grad_vden_x1 = poly_partial_derivative(vden, 0)
    grad_vden_x2 = poly_partial_derivative(vden, 1)

    # coeff_vec = vnum·∇vden - vden·∇vnum
    coeff1 = poly_sub(
        poly_mul(vnum, grad_vden_x1),
        poly_mul(vden, grad_vnum_x1)
    )
    coeff2 = poly_sub(
        poly_mul(vnum, grad_vden_x2),
        poly_mul(vden, grad_vnum_x2)
    )

    # Both components of the vector field share a denominator, so η₁ = η₂ = 1.
    # These are the values of ηᵢ = lcm(h_den) / h_den_i in Eq. (26) with the common denominator.
    eta1 = poly_const(1.0)
    eta2 = poly_const(1.0)

    # h_combined_i = h_num_i ∘ η_i · lcm
    # Construct ((h_num ∘ η) · lcm(h_den)) in Eq. (25).
    # Since η₁ = η₂ = 1, each component is h_num_i · lcm.
    # The GEVP's w uses the extra LCM factor in Eq. (25). Vertex-wise SOS uses the polynomial numerators h_num directly.
    h_combined_1 = poly_mul(h_num_1, lcm)
    h_combined_2 = poly_mul(h_num_2, lcm)

    # w = coeff1 * h_combined_1 + coeff2 * h_combined_2
    w = poly_add(
        poly_mul(coeff1, h_combined_1),
        poly_mul(coeff2, h_combined_2),
    )

    return w


# ---------------------------------------------------------------------------
# Transformed denominator ṽ = vden + λ·vnum in Eq. (42)
# ---------------------------------------------------------------------------


def compute_vtilde(
    vnum: PolyDict, vden: PolyDict, lam: float = LAMBDA
) -> PolyDict:
    """Compute the transformed denominator ṽ(x) = v_den(x) + λ·v_num(x)."""
    return poly_add(vden, poly_scalar_mul(vnum, lam))
