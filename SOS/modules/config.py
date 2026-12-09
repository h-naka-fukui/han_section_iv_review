"""SDP settings for Han and Althoff's robust domain of attraction estimation.

Define the basis degrees for the joint state–uncertainty formulation and numerical settings for the shared SDP solver.
The vertex-wise SOS script passes basis degrees through CertificateSpec and sets
MOSEK tolerances and diagonal relaxation in configure_solver.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Basis degrees by Taylor truncation order k for the joint state–uncertainty formulation
# ---------------------------------------------------------------------------
# Each setting gives the maximum degree of a multiplier's monomial basis.
#   d_x_q     gives the state basis degree for q (local SOS, φ_l).
#   d_theta_q gives the uncertainty basis degree for q (full monomial basis, φ_p).
#   d_x_s     gives the state basis degree for s_i (local SOS).
#   d_theta_s gives the uncertainty basis degrees of s_i for the nine inequalities ã_i.
#
# Left-hand sides ã₁–ã₉ of the nine uncertainty inequalities
#   ã₁: θ₁,        ã₂: 1-θ₁,     ã₃: θ₂-0.5
#   ã₄: 2-θ₂,      ã₅: 3-θ₁²-θ₂²
#   ã₆: ξ₁-τ̲₁,     ã₇: τ̄₁-ξ₁
#   ã₈: ξ₂-τ̲₂,     ã₉: τ̄₂-ξ₂
#
# The inequalities ã_i are independent of the state x.
# In the uncertainty variables θ̃, ã₅ is quadratic and the others are linear.

DEGREE_SETTINGS: Dict[int, Dict] = {
    1: {
        "d_x_q": 8,       # Gram basis degree. The state degree of q before multiplication by vnum is at most 16.
        "d_theta_q": 1,
        "d_x_s": 8,
        "d_theta_s": [0, 0, 0, 0, 0, 0, 0, 0, 0],
    },
    2: {
        "d_x_q": 2,
        "d_theta_q": 1,
        "d_x_s": 2,
        "d_theta_s": [1, 1, 1, 1, 1, 1, 1, 1, 1],  # Includes ã₅, which is quadratic in the uncertainty variables.
    },
    3: {
        "d_x_q": 3,
        "d_theta_q": 1,
        "d_x_s": 3,
        "d_theta_s": [1, 1, 1, 1, 1, 1, 1, 1, 1],
    },
    4: {
        "d_x_q": 3,
        "d_theta_q": 1,
        "d_x_s": 3,
        "d_theta_s": [1, 1, 1, 1, 1, 1, 1, 1, 1],
    },
    5: {
        "d_x_q": 4,
        "d_theta_q": 1,
        "d_x_s": 4,
        "d_theta_s": [1, 1, 1, 1, 1, 1, 1, 1, 1],
    },
}


# ---------------------------------------------------------------------------
# GEVP settings and bisection based on feasibility at fixed e
# ---------------------------------------------------------------------------
LAMBDA = 0.1  # Positive constant used in ṽ = v_den + λ·v_num. This implementation uses 0.1.

# Bisection on e
E_MIN = -1.0 / LAMBDA + 1e-6  # Start just above −1/λ, where the denominator in the change of variables vanishes.
E_MAX = -1e-8  # Keep e < 0 to obtain μ_k > 0.
BISECTION_TOL = 1e-4
BISECTION_MAX_ITER = 60

# ---------------------------------------------------------------------------
# Published levels and default search settings by order
# ---------------------------------------------------------------------------
REPRODUCTION_TARGET_MU: Dict[int, float] = {
    1: 0.784,
    2: 1.142,
    3: 1.307,
    4: 1.327,
    5: 1.348,
}
REPRODUCTION_MU_TOL = 1e-3
REPRODUCTION_TOTAL_RUNTIME_SECONDS = 12 * 60 * 60

# Deadline for the full reproduction search, expressed on the monotonic clock.
# Use None for ordinary solves.
REPRODUCTION_WALL_CLOCK_DEADLINE: Optional[float] = None

# ---------------------------------------------------------------------------
# Lower and upper bounds on the Taylor remainder coefficients ξ
# ---------------------------------------------------------------------------
# Fixed-level vertex-wise SOS uses ode_consistent to match −sin(x1) in the published
# ODE and bounds the remainder coefficients separately for each candidate level.
# Choose the exponential term ζ₂ together with the sign of its coefficient g₂.
# For each choice below, the remainder follows from the derivatives of the selected ζ₂.
#
# Available decompositions
#   "ode_consistent"              : g1=-1, g2=+1, zeta2=1-exp(x2)
#   "paper_printed"               : g1=+1, g2=+1, zeta2=1-exp(x2)
#   "ode_consistent_xi2_positive" : g1=-1, g2=-1, zeta2=exp(x2)-1
SECTION_IV_SIGN_CONVENTION: str = "ode_consistent"

SECTION_IV_PAPER_INCONSISTENCY_NOTE: str = (
    "Section IV prints g1=g2=1, but the displayed ODE contains -sin(x1). "
    "The default convention uses g1=-1, g2=+1 to match the displayed ODE; "
    "set SECTION_IV_SIGN_CONVENTION='paper_printed' to use the literal printed signs."
)

# The intermediate point c₁ in ξ₁ = sin⁽ᵏ⁺¹⁾(c₁) lies between 0 and x₁.
#      The remainder in Eq. (5) is ξ₁·x₁^(k+1)/(k+1)!. The factorial is applied separately from ξ₁.
#      All sine derivatives lie in [-1, 1].
#      For a fixed sublevel set, its state intervals may give tighter bounds.
XI1_BOUNDS_INITIAL: Tuple[float, float] = (-1.0, 1.0)

# For k=1, the exponential remainder coefficient ξ₂ satisfies 1−exp(x₂) = −x₂ + ξ₂·x₂²/2!.
#     Here ξ₂ = −exp(c), with c between 0 and x₂.
#     This corresponds to ζ₂ = 1−exp(x₂) and g₂ = 1.
#
#     The initial enclosure (−100, 0) gave loose endpoint constraints on ξ₂.
#     In earlier trials of the joint formulation, even the tighter intervals below
#     yielded MOSEK status PRIMAL_INFEASIBLE.
#     The records below are grouped by interval and Taylor truncation order.
#     These results apply to the degrees and bases used in those trials.
#
#        ξ₂ ∈ [−100.0,   0.0 ]  →  INFEASIBLE  (k=1)
#        ξ₂ ∈ [  −5.0,  −0.01]  →  INFEASIBLE  (k=1)
#        ξ₂ ∈ [  −3.0,  −0.05]  →  INFEASIBLE  (k=1, k=2)
#        ξ₂ ∈ [  −2.0,  −0.1 ]  →  INFEASIBLE  (k=1)
#        ξ₂ ∈ [  −1.5,  −0.5 ]  →  INFEASIBLE  (k=1)
#
#     The degree settings, residual basis degree cap, and SMR nullspace dimension
#     were identified as possible factors in those solver outcomes.
#     This interval initializes the procedure that updates the remainder bounds.
#     Recompute the intervals used for the final certificate from the coordinate
#     ranges of the sublevel set V(μₖ).
#     For example, use the coordinate projection bounds L_i(c) and U_i(c).
#
#     −exp(1) ≈ −2.718、−exp(−1) ≈ −0.368。
#     This initial interval encloses the remainder coefficient for |x₂|≤1.
#     The range of x₂ in V(μₖ) depends on μₖ.
XI2_BOUNDS_INITIAL: Tuple[float, float] = (-3.0, -0.05)

# Iteration limit and tolerance for updating the remainder intervals
XI_UPDATE_MAX_ITER = 10
XI_UPDATE_TOL = 1e-3

# Settings for projecting sublevel sets of the rational Lyapunov function in Eq. (55) onto the coordinate axes.
# Enclose each coordinate of V(μₖ) in an interval and use the bounds
# to update the Taylor remainder intervals.
PROJECTION_EPS = 1e-6
PROJECTION_MAX_ITER = 250_000

# ---------------------------------------------------------------------------
# Degree caps for the residual monomial basis
# ---------------------------------------------------------------------------
MAX_D_X_U = 14   # Allow the search to go above the degree-10 baseline for k=1.
MAX_D_THETA_U = 2  # Allow uncertainty degree two, as used in the rational formulation for k≥2.

# ---------------------------------------------------------------------------
# MOSEK options
# ---------------------------------------------------------------------------
MOSEK_OPTIONS: Dict[str, object] = {
    "MSK_IPAR_OPTIMIZER": "MSK_OPTIMIZER_INTPNT",  # Interior-point method
    "MSK_DPAR_INTPNT_CO_TOL_PFEAS": 1e-4,  # Primal feasibility tolerance for large SDPs.
    "MSK_DPAR_INTPNT_CO_TOL_DFEAS": 1e-4,
    "MSK_DPAR_OPTIMIZER_MAX_TIME": 18000.0,  # Time limit for large SDPs with rational Lyapunov functions (5 hours).
}

# ---------------------------------------------------------------------------
# Numerical conditioning settings
# ---------------------------------------------------------------------------
USE_POLYNOMIAL_SCALING: bool = True   # Normalize w, vnum, and ṽ by their largest absolute coefficients.
EPS_REGULARIZATION: float = 1e-8       # Write the residual Gram matrix as Ψ = Ψ_raw + ε·I.
USE_CONSTRAINT_SCALING: bool = True    # Divide each coefficient equality by max(|corresponding coefficient of w|, 1).

# ---------------------------------------------------------------------------
# Lyapunov function selection
# ---------------------------------------------------------------------------
# paper selects the rational function in Eq. (55), with state degrees four in the numerator and two in the denominator.
#   With the common denominators cleared, w has state degree 16 for k=1.
#   This setting recorded 405 terms, with degree 10 as a guide for the residual basis.
# quadratic selects x1² + x2² with denominator 1.
#   w has state degree about 10 and about 150 terms, fitting the residual basis degree cap of 10.
LYAPUNOV_VARIANT: str = "paper"

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
VERBOSE = False
LOG_RAM = True  # Use psutil to record memory usage.
