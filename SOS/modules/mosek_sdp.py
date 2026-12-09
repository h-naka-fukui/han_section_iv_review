"""Assemble Han and Althoff's formulation as a semidefinite program (SDP) and solve it with MOSEK Fusion.

precompute_sdp_data maps Gram matrix entries to their polynomial coefficient
contributions. check_feasibility uses this mapping to send coefficient equalities
and positive semidefinite constraints to MOSEK at fixed e. The vertex-wise SOS code
calls both functions for each candidate and vertex. solve_bisection searches over e in the joint formulation.
If MOSEK reports primal infeasibility and provides a Farkas dual certificate, use the
certificate to examine how each monomial's coefficient equality contributes to it.
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import sparse

from . import config as cfg
from .poly_dict import PolyDict, Exponent, poly_to_coeff_vector
from .monomial_basis import kronecker_expand


# ---------------------------------------------------------------------------
# MOSEK settings, solve time, and status interpretation
# ---------------------------------------------------------------------------


def _ram_mb() -> float:
    try:
        import psutil, os
        return psutil.Process(os.getpid()).memory_info().rss / 1024 / 1024
    except Exception:
        return 0.0


def _status_category_from_string(status_str: str) -> str:
    """Normalize the MOSEK problem status string for downstream checks."""
    if not status_str:
        return "unknown"
    if "PrimalAndDualFeasible" in status_str or "PrimalFeasible" in status_str:
        return "feasible"
    if "PrimalInfeasible" in status_str:
        return "primal_infeasible"
    if "DualInfeasible" in status_str:
        return "dual_infeasible"
    if status_str.startswith("MOSEK error:"):
        return "error"
    if "Unknown" in status_str or status_str == "UNKNOWN":
        return "unknown"
    return "unknown"


def _status_label(category: str) -> str:
    labels = {
        "feasible": "FEASIBLE",
        "primal_infeasible": "PRIMAL_INFEASIBLE",
        "dual_infeasible": "DUAL_INFEASIBLE",
        "unknown": "UNKNOWN",
        "error": "ERROR",
    }
    return labels.get(category, category.upper() if category else "UNKNOWN")


_FUSION_PARAM_ALIASES = {
    "MSK_IPAR_OPTIMIZER": "optimizer",
    "MSK_DPAR_INTPNT_CO_TOL_PFEAS": "intpntCoTolPfeas",
    "MSK_DPAR_INTPNT_CO_TOL_DFEAS": "intpntCoTolDfeas",
    "MSK_DPAR_OPTIMIZER_MAX_TIME": "optimizerMaxTime",
}

_FUSION_PARAM_VALUE_ALIASES = {
    "MSK_OPTIMIZER_INTPNT": "conic",
    "MSK_OPTIMIZER_FREE": "free",
}


def set_fusion_solver_param(model, key: str, value) -> str:
    """Translate parameter names and values to their Fusion equivalents and apply them."""
    fusion_key = _FUSION_PARAM_ALIASES.get(key, key)
    fusion_value = _FUSION_PARAM_VALUE_ALIASES.get(value, value)
    model.setSolverParam(fusion_key, fusion_value)
    return fusion_key


def _diagnose_unknown_reason(
    dimacs_values: Dict[str, Optional[float]],
    elapsed: float,
    timeout: float,
) -> str:
    """Use solver diagnostics and elapsed time to suggest reasons for MOSEK status UNKNOWN.
    """
    reasons = []
    # DIMACS ERROR is a residual used in the termination check.
    error = dimacs_values.get("ERROR")
    if error is not None and error > 1e-4:
        reasons.append(f"high DIMACS ERROR ({error:.2e}) → numerical instability")
    # MU is the complementarity gap.
    mu = dimacs_values.get("MU")
    if mu is not None and mu > 1e-2:
        reasons.append(f"large complementarity gap MU ({mu:.2e}) → slow/no convergence")
    # Indicator of primal feasibility violations.
    p_inf = dimacs_values.get("P_INF")
    if p_inf is not None and p_inf > 1e-4:
        reasons.append(f"primal infeasibility P_INF={p_inf:.2e} → constraints violated")
    # Indicator of dual feasibility violations.
    d_inf = dimacs_values.get("D_INF")
    if d_inf is not None and d_inf > 1e-4:
        reasons.append(f"dual infeasibility D_INF={d_inf:.2e}")
    # Check whether the solve is approaching its time limit.
    if elapsed > 0.9 * timeout:
        reasons.append(f"solve time ({elapsed:.1f}s) near timeout ({timeout:.1f}s)")
    # Consider SDP size if the numerical indicators leave the cause unclear.
    if not reasons:
        reasons.append("no clear DIMACS signal → possibly SDP size/complexity exceeds solver capacity")

    return "; ".join(reasons) if reasons else "unknown reason"


def _bisection_diagnostic_reason(result: "FeasibilityResult") -> str:
    """Explain why the solver status did not allow the bisection interval to be updated."""
    category = result.status_category
    if category == "unknown":
        timeout = float(cfg.MOSEK_OPTIONS.get("MSK_DPAR_OPTIMIZER_MAX_TIME", 18000.0))
        return _diagnose_unknown_reason(result.dimacs_values, result.solve_time, timeout)
    if category == "error":
        return result.status_str or "MOSEK raised an error"
    if category == "dual_infeasible":
        return "dual infeasible does not certify primal infeasibility for bisection"
    return f"{_status_label(category)} is not a decisive bisection status"


def _bisection_log_entry(
    result: "FeasibilityResult",
    decision: str,
    diagnostic: str = "",
) -> dict:
    """Format the result and interval update for the bisection log."""
    entry = {
        "e": result.e_value,
        "feasible": result.feasible,
        "status_str": result.status_str,
        "status_category": result.status_category,
        "time": result.solve_time,
        "decision": decision,
    }
    if diagnostic:
        entry["diagnostic"] = diagnostic
    if result.dimacs_values:
        entry["dimacs_values"] = dict(result.dimacs_values)
    return entry


def _deadline_remaining_seconds() -> Optional[float]:
    deadline = getattr(cfg, "REPRODUCTION_WALL_CLOCK_DEADLINE", None)
    if deadline is None:
        return None
    return float(deadline) - time.monotonic()


def _check_feasibility_with_budget(
    data: "SDPData",
    e_value: float,
    verbose: bool = False,
) -> "FeasibilityResult":
    """Cap the MOSEK time limit at the time remaining before the overall deadline, if set."""
    remaining = _deadline_remaining_seconds()
    if remaining is not None and remaining <= 0.0:
        return FeasibilityResult(
            feasible=False,
            status_str="Reproduction deadline exceeded before MOSEK solve",
            status_category="error",
            e_value=e_value,
        )

    if remaining is None:
        return check_feasibility(data, e_value, verbose=verbose)

    saved_options = cfg.MOSEK_OPTIONS
    options = dict(saved_options)
    configured_timeout = float(options.get("MSK_DPAR_OPTIMIZER_MAX_TIME", remaining))
    options["MSK_DPAR_OPTIMIZER_MAX_TIME"] = max(
        1e-3,
        min(configured_timeout, remaining),
    )
    cfg.MOSEK_OPTIONS = options
    try:
        return check_feasibility(data, e_value, verbose=verbose)
    finally:
        cfg.MOSEK_OPTIONS = saved_options


# ---------------------------------------------------------------------------
# Precomputed SDP data independent of e
# ---------------------------------------------------------------------------


class SDPData:
    """SDP data reused across feasibility checks at different values of e."""

    def __init__(self):
        self.u_x_basis: List[Exponent] = []
        self.u_theta_basis: List[Exponent] = []
        self.u_basis_size: int = 0
        self.q_x_basis: List[Exponent] = []
        self.q_theta_basis: List[Exponent] = []
        self.q_basis_size: int = 0
        self.s_x_bases: List[List[Exponent]] = []
        self.s_theta_bases: List[List[Exponent]] = []
        self.s_basis_sizes: List[int] = []
        self.coeff_map_u: Optional[sparse.csr_matrix] = None
        self.mono_list: List[Exponent] = []
        self.psi_entry_count: int = 0
        self.L_basis: List[sparse.csr_matrix] = []
        self.n_alpha: int = 0
        self.w_coeffs: Optional[np.ndarray] = None
        # Coefficient contributions by Gram matrix entry, retained for compatibility.
        self.q_vnum_map: List[Dict[int, float]] = []
        self.q_vtilde_map: List[Dict[int, float]] = []
        self.s_a_maps: List[List[Dict[int, float]]] = []
        self.n_monomials: int = 0
        self.l_u: int = 0
        self.idx_map_u: Dict[Tuple[int, int], int] = {}
        self.a_tilde: List[PolyDict] = []
        self.null_vecs: Optional[np.ndarray] = None  # Vectors spanning the nullspace of the coefficient map.
        # Coefficient scaling and Gram matrix diagonal shift.
        self.poly_scale: float = 1.0               # Common scaling factor for w, vnum, and vtilde.
        self.psi_diag_contrib: Optional[np.ndarray] = None  # Contribution of the diagonal shift εI to the coefficient equalities, ε·ΣC[:,(i,i)].
        self.constraint_scale_factors: Optional[np.ndarray] = None  # Scaling factor for each coefficient equality.
        self.eps_reg: float = 0.0                  # Diagonal shift ε.
        # Store (matrix entry index, coefficient) pairs for each monomial m.
        # Grouping the entry map by coefficient equality lets the assembly access
        # only the nonzero contributions in each row.
        self.q_vnum_map_rows: List[List[Tuple[int, float]]] = []
        self.q_vtilde_map_rows: List[List[Tuple[int, float]]] = []
        # s_a_maps_rows[i][m] lists the contributions of multiplier s_i to monomial m.
        self.s_a_maps_rows: List[List[List[Tuple[int, float]]]] = []
        # L_alpha_mono_contribs_rows[m] lists the contributions of each α_k to monomial m.
        self.L_alpha_mono_contribs_rows: List[List[Tuple[int, float]]] = []
        self.l_alpha_coeff_residual_max: float = 0.0
        self.basis_coverage: Dict[str, object] = {}
        self.formulation_diagnostics: Dict[str, object] = {}

    @property
    def q_vnum_row_map(self) -> List[List[Tuple[int, float]]]:
        """Coefficient map alias used by existing tests and tools."""
        return self.q_vnum_map_rows

    @property
    def q_vtilde_row_map(self) -> List[List[Tuple[int, float]]]:
        """Coefficient map alias used by existing tests and tools."""
        return self.q_vtilde_map_rows


# ---------------------------------------------------------------------------
# Data types for diagnostics based on Farkas dual certificates
# ---------------------------------------------------------------------------


@dataclass
class FeasibilityResult:
    """Result of a single fixed-e SDP feasibility check.

    If a primal infeasibility certificate is available, farkas_duals holds the dual value of each coefficient equality.
    """

    feasible: bool
    primal_obj: float = 0.0
    solve_time: float = 0.0
    constraint_build_time: float = 0.0
    status_str: str = ""
    status_category: str = ""
    dimacs_values: Dict[str, Optional[float]] = field(default_factory=dict)
    primal_audit: Optional[dict] = None
    # Farkas dual values for the monomial coefficient equalities.
    # Populated when MOSEK reports primal infeasibility and provides the dual values.
    farkas_duals: Optional[np.ndarray] = None
    farkas_available: bool = False
    # Value of e fixed for this check.
    e_value: float = 0.0

    def __post_init__(self) -> None:
        if not self.status_category:
            if self.feasible:
                self.status_category = "feasible"
            else:
                self.status_category = _status_category_from_string(self.status_str)


@dataclass
class MonomialViolation:
    """Contribution of a monomial coefficient equality to the infeasibility certificate.

    The diagnostics highlight equalities with large absolute dual values |y_m|.
    """

    mono_idx: int            # Index of the monomial in mono_list.
    exponent: Exponent       # (e_x1, e_x2, e_th1, e_th2, e_xi1, e_xi2)
    dual_value: float        # Farkas dual value y_m.
    dual_magnitude: float    # |y_m|
    # Breakdown of the constant terms on the right-hand side for this monomial.
    w_contrib: float  = 0.0  # Coefficient of the known decrease polynomial w.
    # Absolute dual value divided by the largest absolute dual value (0–1).
    relative_magnitude: float = 0.0


@dataclass
class FarkasDiagnosis:
    """Diagnostics for primal infeasibility based on the Farkas dual certificate.

    Stores coefficient equalities sorted by absolute dual value, aggregate values, and a breakdown of the constraints.
    """

    e_value: float
    n_constraints: int                     # Total number of monomial coefficient equalities.
    n_nonzero_duals: int                   # Number of equalities with nonzero Farkas dual values.
    max_dual_magnitude: float              # Largest absolute dual value.
    sum_dual_magnitudes: float             # Σ |y_m|
    violations: List[MonomialViolation]     # In descending order of absolute dual value.
    dimacs_values: Dict[str, Optional[float]] = field(default_factory=dict)
    # Number of leading equalities needed to reach 50% and 90% of the sum of absolute dual values.
    top50_count: int = 0
    top90_count: int = 0
    # Main contributions to the right-hand-side constants for the leading equalities.
    dominant_component: str = ""


# ---------------------------------------------------------------------------
# Precomputation for SDP assembly
# ---------------------------------------------------------------------------


def precompute_sdp_data(
    u_x_basis, u_theta_basis,
    q_x_basis, q_theta_basis,
    s_x_bases, s_theta_bases,
    w_poly, vnum, vtilde, a_tilde,
) -> SDPData:
    """Assemble SDPData for reuse in fixed-e solves.

    u_x_basis and u_theta_basis are the Gram bases for the residual.
    q_x_basis and q_theta_basis are the bases for the SOS multiplier q.
    s_x_bases and s_theta_bases are the bases for the SOS multipliers s_i.
    w_poly, vnum, and vtilde are known polynomials. a_tilde contains the left-hand sides ã_i of the uncertainty inequalities.
    Rows correspond to monomials that may occur in the residual, and columns to upper-triangular Gram matrix entries.
    Reuse the same coefficient map when checking a different value of e.
    """
    from collections import defaultdict

    data = SDPData()
    data.u_x_basis = list(u_x_basis)
    data.u_theta_basis = list(u_theta_basis)
    data.l_u = data.u_basis_size = len(u_x_basis) * len(u_theta_basis)
    data.q_x_basis = list(q_x_basis)
    data.q_theta_basis = list(q_theta_basis)
    data.q_basis_size = len(q_x_basis) * len(q_theta_basis)
    data.a_tilde = list(a_tilde)

    for sx, st in zip(s_x_bases, s_theta_bases):
        data.s_x_bases.append(list(sx))
        data.s_theta_bases.append(list(st))
        data.s_basis_sizes.append(len(sx) * len(st))

    from .config import USE_POLYNOMIAL_SCALING, EPS_REGULARIZATION, USE_CONSTRAINT_SCALING as _USE_CS

    # Scale w, vnum, and vtilde by a common positive factor to preserve the sign conditions and coefficient equalities.
    max_w = max((abs(c) for c in w_poly.values()), default=0.0)
    max_vnum = max((abs(c) for c in vnum.values()), default=0.0)
    max_vtilde = max((abs(c) for c in vtilde.values()), default=0.0)
    max_coeff = max(max_w, max_vnum, max_vtilde)

    if USE_POLYNOMIAL_SCALING and max_coeff > 1e-12:
        data.poly_scale = 1.0 / max_coeff
        w_poly = {k: v * data.poly_scale for k, v in w_poly.items()}
        vnum = {k: v * data.poly_scale for k, v in vnum.items()}
        vtilde = {k: v * data.poly_scale for k, v in vtilde.items()}
    else:
        data.poly_scale = 1.0

    # Map upper-triangular entries of the residual Gram matrix Ψ to monomial coefficients.
    # Add exponents for basis products and count both symmetric terms for off-diagonal entries.
    l_ux, l_ut = len(u_x_basis), len(u_theta_basis)
    l_u = data.l_u
    mono_to_entries: Dict[Exponent, List[Tuple[int, float]]] = defaultdict(list)
    p_idx = 0
    for i in range(l_u):
        for j in range(i, l_u):
            data.idx_map_u[(i, j)] = p_idx
            ex_i = kronecker_expand(i, u_x_basis, u_theta_basis)
            ex_j = kronecker_expand(j, u_x_basis, u_theta_basis)
            exp = tuple(ex_i[k] + ex_j[k] for k in range(6))
            coeff = 1.0 if i == j else 2.0
            mono_to_entries[exp].append((p_idx, coeff))
            p_idx += 1
    data.psi_entry_count = p_idx

    data.mono_list = sorted(mono_to_entries.keys())
    mono_index = {m: k for k, m in enumerate(data.mono_list)}
    data.n_monomials = len(data.mono_list)

    rows, cols, vals = [], [], []
    for mono, entries in mono_to_entries.items():
        row = mono_index[mono]
        for p, c in entries:
            rows.append(row); cols.append(p); vals.append(c)
    data.coeff_map_u = sparse.csr_matrix(
        (vals, (rows, cols)), shape=(data.n_monomials, data.psi_entry_count)
    )

    # Arrange the coefficients of the known decrease polynomial w in equality row order.
    data.w_coeffs = np.zeros(data.n_monomials)
    for exp, c in w_poly.items():
        if exp in mono_index:
            data.w_coeffs[mono_index[exp]] = c

    # Compute how entries of Q, the Gram matrix for q, contribute to the coefficients of q·vnum and q·vtilde.
    data.q_vnum_map = _build_multiplier_contrib_map(
        q_x_basis, q_theta_basis, vnum, data.mono_list, mono_index
    )
    data.q_vtilde_map = _build_multiplier_contrib_map(
        q_x_basis, q_theta_basis, vtilde, data.mono_list, mono_index
    )

    # These terms use multipliers for the uncertainty inequalities. The vertex-wise SOS list is empty.
    for sx, st, ai in zip(s_x_bases, s_theta_bases, a_tilde):
        data.s_a_maps.append(
            _build_multiplier_contrib_map(sx, st, ai, data.mono_list, mono_index)
        )

    # Use the nullspace of the coefficient map to find the Gram matrix degrees of freedom that preserve the polynomial.
    data.L_basis, data.n_alpha, data.null_vecs = _build_null_space(
        data.coeff_map_u, data.idx_map_u, data.l_u
    )

    # Precompute the contribution of the diagonal shift εI to each monomial coefficient.
    # Ψ = Ψ_raw + ε·I  ⇒  LHS: Σ_p C[m,p]·Ψ[p] = Σ_p C[m,p]·Ψ_raw[p] + ε·Σ_{i=j} C[m,(i,i)]
    data.eps_reg = EPS_REGULARIZATION
    if EPS_REGULARIZATION > 0.0:
        C_csc = data.coeff_map_u.tocsc()
        diag_cols = [p_idx for (i, j), p_idx in data.idx_map_u.items() if i == j]
        diag_contrib = np.zeros(data.n_monomials, dtype=float)
        for col in diag_cols:
            for ptr in range(C_csc.indptr[col], C_csc.indptr[col + 1]):
                row = C_csc.indices[ptr]
                val = C_csc.data[ptr]
                diag_contrib[row] += val
        data.psi_diag_contrib = data.eps_reg * diag_contrib
    else:
        data.psi_diag_contrib = np.zeros(data.n_monomials, dtype=float)

    # Divide each equality by max(|corresponding coefficient of w|, 1) to scale the rows.
    if _USE_CS:
        w_abs = np.abs(data.w_coeffs)
        data.constraint_scale_factors = 1.0 / np.maximum(w_abs, 1.0)
    else:
        data.constraint_scale_factors = np.ones(data.n_monomials, dtype=float)

    # Group contributions into sparse lists by monomial for row-by-row assembly.
    _build_row_oriented_maps(data)

    data.basis_coverage = _build_basis_coverage(
        q_x_basis, q_theta_basis, s_x_bases, s_theta_bases,
        w_poly, vnum, vtilde, a_tilde, mono_index,
    )
    data.formulation_diagnostics = build_eq49_51_diagnostics(data)

    return data


def _build_multiplier_contrib_map(
    x_basis, theta_basis, poly, mono_list, mono_index,
) -> List[Dict[int, float]]:
    """Map upper-triangular entries of an SOS multiplier's Gram matrix to the coefficients of the product."""
    l_x, l_t = len(x_basis), len(theta_basis)
    l = l_x * l_t
    result: List[Dict[int, float]] = []
    for i in range(l):
        ex_i = kronecker_expand(i, x_basis, theta_basis)
        for j in range(i, l):
            ex_j = kronecker_expand(j, x_basis, theta_basis)
            prod_exp = tuple(ex_i[k] + ex_j[k] for k in range(6))
            contrib: Dict[int, float] = {}
            for pexp, pc in poly.items():
                texp = tuple(prod_exp[k] + pexp[k] for k in range(6))
                if texp in mono_index:
                    m = mono_index[texp]
                    contrib[m] = contrib.get(m, 0.0) + pc
            if i != j:
                contrib = {m: 2.0 * v for m, v in contrib.items()}
            result.append(contrib)
    return result


# ---------------------------------------------------------------------------
# Diagnostics for basis coverage and coefficient equalities
# ---------------------------------------------------------------------------


def _count_poly_terms_outside_basis(poly, mono_index) -> int:
    """Count monomials that the residual basis products cannot represent."""
    return sum(
        1
        for exp, coeff in poly.items()
        if abs(coeff) > 1e-15 and exp not in mono_index
    )


def _count_multiplier_terms_outside_basis(x_basis, theta_basis, poly, mono_index) -> int:
    """Count terms in a multiplier–polynomial product that the residual basis products cannot represent."""
    l_x, l_t = len(x_basis), len(theta_basis)
    l = l_x * l_t
    dropped = 0
    for i in range(l):
        ex_i = kronecker_expand(i, x_basis, theta_basis)
        for j in range(i, l):
            ex_j = kronecker_expand(j, x_basis, theta_basis)
            prod_exp = tuple(ex_i[k] + ex_j[k] for k in range(6))
            for pexp, pc in poly.items():
                if abs(pc) <= 1e-15:
                    continue
                texp = tuple(prod_exp[k] + pexp[k] for k in range(6))
                if texp not in mono_index:
                    dropped += 1
    return dropped


def _build_basis_coverage(
    q_x_basis, q_theta_basis,
    s_x_bases, s_theta_bases,
    w_poly, vnum, vtilde, a_tilde,
    mono_index,
) -> Dict[str, object]:
    """Count terms outside the residual basis coverage before passing the problem to MOSEK."""
    s_dropped = [
        _count_multiplier_terms_outside_basis(sx, st, ai, mono_index)
        for sx, st, ai in zip(s_x_bases, s_theta_bases, a_tilde)
    ]
    counts: Dict[str, object] = {
        "w": _count_poly_terms_outside_basis(w_poly, mono_index),
        "q_vnum": _count_multiplier_terms_outside_basis(
            q_x_basis, q_theta_basis, vnum, mono_index
        ),
        "q_vtilde": _count_multiplier_terms_outside_basis(
            q_x_basis, q_theta_basis, vtilde, mono_index
        ),
        "s_a": s_dropped,
        "r_b": 0,
    }
    total = int(counts["w"]) + int(counts["q_vnum"]) + int(counts["q_vtilde"]) + sum(s_dropped)
    return {
        "dropped_term_counts": counts,
        "dropped_term_total": total,
        "basis_coverage_ok": total == 0,
    }


def coefficient_identity_row_terms(
    data: SDPData,
    mono_idx: int,
    e_value: float,
) -> Dict[str, object]:
    """Return the coefficient equality from Eqs. (49)–(51) for monomial m.

    Extract the terms using the same signs as check_feasibility without constructing Fusion expressions.

        C(Psi)_m = w_m + (q*vnum)_m + e*(q*vtilde)_m
                   - sum_i(s_i*a_i)_m - (r*b)_m + 0*L(alpha)_m

    L(alpha) enters the matrix identity. It is in the nullspace of the coefficient map, so it contributes zero to every polynomial coefficient.
    """
    return {
        "w": float(data.w_coeffs[mono_idx]) if data.w_coeffs is not None else 0.0,
        "q_vnum": list(data.q_vnum_map_rows[mono_idx]),
        "e_q_vtilde": [
            (q_idx, float(e_value) * coeff)
            for q_idx, coeff in data.q_vtilde_map_rows[mono_idx]
        ],
        "s_a": [
            (si, s_idx, -coeff)
            for si, s_rows in enumerate(data.s_a_maps_rows)
            for s_idx, coeff in s_rows[mono_idx]
        ],
        "r_b": [],
        "L_alpha": list(data.L_alpha_mono_contribs_rows[mono_idx]),
    }


def build_eq49_51_diagnostics(data: SDPData) -> Dict[str, object]:
    """Record how the coefficient equalities built from SDPData correspond to Eqs. (49)–(51)."""
    basis_coverage = data.basis_coverage or {
        "dropped_term_counts": {},
        "dropped_term_total": None,
        "basis_coverage_ok": None,
    }
    l_alpha_ok = abs(float(data.l_alpha_coeff_residual_max)) <= 1e-10
    return {
        "paper_equations": "Eq. (49)-(51)",
        "coefficient_identity": (
            "C(Psi)=w+q*vnum+e*q*vtilde-s*a-r*b, with L(alpha) "
            "positive in the matrix identity and zero in coefficients"
        ),
        "term_signs": {
            "w": "+",
            "q_vnum": "+",
            "e_q_vtilde": "+e",
            "s_a": "-",
            "r_b": "- (absent in Section IV: n_b=0)",
            "L_alpha": "+ in matrix identity; zero coefficient effect",
        },
        "section_iv_paper_inconsistency": cfg.SECTION_IV_PAPER_INCONSISTENCY_NOTE,
        "section_iv_sign_convention": getattr(cfg, "SECTION_IV_SIGN_CONVENTION", None),
        "basis_coverage": basis_coverage,
        "l_alpha_coeff_residual_max": float(data.l_alpha_coeff_residual_max),
        "l_alpha_nullspace_ok": l_alpha_ok,
        "formula_sign_basis_ok": (
            bool(basis_coverage.get("basis_coverage_ok")) and l_alpha_ok
        ),
        "mosek_unknown_is_numerical_status_only": True,
    }



# ---------------------------------------------------------------------------
# Reindex Gram matrix contributions by monomial coefficient equality
# ---------------------------------------------------------------------------


def _transpose_entry_map_to_rows(
    entry_map: List[Dict[int, float]],
    n_monomials: int,
) -> List[List[Tuple[int, float]]]:
    """Reindex coefficient contributions from matrix entries to lists keyed by monomial.

    entry_map[e] maps each monomial index to its coefficient contribution from entry e.
    result[m] lists the (entry index, coefficient) pairs that contribute to monomial m.
    """
    row_map: List[List[Tuple[int, float]]] = [[] for _ in range(n_monomials)]
    for entry_idx, contrib in enumerate(entry_map):
        for m, coeff in contrib.items():
            if abs(coeff) > 1e-15:
                row_map[m].append((entry_idx, coeff))
    return row_map


def _build_multiplier_row_map(
    entry_map: List[Dict[int, float]],
    n_monomials: int,
) -> List[List[Tuple[int, float]]]:
    """Compatibility alias for the multiplier coefficient map reindexing function."""
    return _transpose_entry_map_to_rows(entry_map, n_monomials)


def _transpose_s_a_maps_to_rows(
    s_a_maps: List[List[Dict[int, float]]],
    n_monomials: int,
) -> List[List[List[Tuple[int, float]]]]:
    """Group each s_i multiplier's contributions by monomial coefficient equality.

    s_a_maps_rows[i][m] holds the (entry index, coefficient) pairs from s_i that contribute to monomial m.
    """
    result: List[List[List[Tuple[int, float]]]] = []
    for s_maps in s_a_maps:
        result.append(_transpose_entry_map_to_rows(s_maps, n_monomials))
    return result


def _dense_to_rowwise_sparse(
    dense: np.ndarray,
    n_monomials: int,
) -> List[List[Tuple[int, float]]]:
    """Convert a dense coefficient matrix to a sparse list for each monomial row.

    In each row m, retain (column index, coefficient) pairs with absolute coefficients greater than 1e-15.
    """
    result: List[List[Tuple[int, float]]] = []
    for m in range(n_monomials):
        row = dense[m]
        nz = np.where(np.abs(row) > 1e-15)[0]
        result.append([(int(k), float(row[k])) for k in nz])
    return result


def _build_row_oriented_maps(data: SDPData) -> None:
    """Group contributions by monomial and precompute sparse coefficient contributions of L(α).

    Populate q_vnum_map_rows, q_vtilde_map_rows, s_a_maps_rows, and L_alpha_mono_contribs_rows on data.
    """
    n_mono = data.n_monomials

    # Group the contributions from Q by coefficient equality.
    data.q_vnum_map_rows = _transpose_entry_map_to_rows(data.q_vnum_map, n_mono)
    data.q_vtilde_map_rows = _transpose_entry_map_to_rows(data.q_vtilde_map, n_mono)

    # Group the contributions from each S_i by coefficient equality.
    data.s_a_maps_rows = _transpose_s_a_maps_to_rows(data.s_a_maps, n_mono)

    # Apply the coefficient map to L(α) and store its contributions by monomial in sparse form.
    if data.n_alpha > 0 and data.null_vecs is not None and data.coeff_map_u is not None:
        L_alpha_dense = (data.coeff_map_u @ data.null_vecs.T)
        data.l_alpha_coeff_residual_max = (
            float(np.max(np.abs(L_alpha_dense))) if L_alpha_dense.size else 0.0
        )
        data.L_alpha_mono_contribs_rows = _dense_to_rowwise_sparse(
            L_alpha_dense, n_mono
        )
    else:
        data.l_alpha_coeff_residual_max = 0.0
        data.L_alpha_mono_contribs_rows = [[] for _ in range(n_mono)]


def _verify_single_map(
    entry_map: List[Dict[int, float]],
    row_map: List[List[Tuple[int, float]]],
    n_monomials: int,
    name: str,
) -> None:
    """Reconstruct the entry-wise map from the monomial lists and compare it with the original map.

    Raise AssertionError if a difference exceeds the tolerance.
    """
    n_entries = len(entry_map)
    reconstructed: List[Dict[int, float]] = [{} for _ in range(n_entries)]
    for m in range(n_monomials):
        for entry_idx, coeff in row_map[m]:
            reconstructed[entry_idx][m] = (
                reconstructed[entry_idx].get(m, 0.0) + coeff
            )
    for e_idx in range(n_entries):
        orig = entry_map[e_idx]
        recon = reconstructed[e_idx]
        all_keys = set(orig.keys()) | set(recon.keys())
        for k in all_keys:
            v_orig = orig.get(k, 0.0)
            v_recon = recon.get(k, 0.0)
            if abs(v_orig - v_recon) > 1e-12:
                raise AssertionError(
                    f"{name}: mismatch at entry {e_idx}, mono {k}: "
                    f"orig={v_orig:.6e}, recon={v_recon:.6e}"
                )


def verify_row_oriented_maps(data: SDPData, verbose: bool = False) -> Dict:
    """Return summary statistics for comparing the entry-wise and monomial-wise coefficient maps.

    With verbose enabled, compare every coefficient in the maps as well.
    """
    n_mono = data.n_monomials
    stats: Dict = {
        "n_monomials": n_mono,
        "q_vnum": {
            "n_entries": len(data.q_vnum_map),
            "row_nnz_total": sum(len(r) for r in data.q_vnum_map_rows),
            "row_nnz_max": max((len(r) for r in data.q_vnum_map_rows), default=0),
            "n_empty_rows": sum(1 for r in data.q_vnum_map_rows if len(r) == 0),
        },
        "q_vtilde": {
            "n_entries": len(data.q_vtilde_map),
            "row_nnz_total": sum(len(r) for r in data.q_vtilde_map_rows),
            "row_nnz_max": max((len(r) for r in data.q_vtilde_map_rows), default=0),
            "n_empty_rows": sum(1 for r in data.q_vtilde_map_rows if len(r) == 0),
        },
        "s_a": [
            {
                "n_entries": len(data.s_a_maps[i]),
                "row_nnz_total": sum(len(r) for r in data.s_a_maps_rows[i]),
                "row_nnz_max": max((len(r) for r in data.s_a_maps_rows[i]), default=0),
                "n_empty_rows": sum(1 for r in data.s_a_maps_rows[i] if len(r) == 0),
            }
            for i in range(len(data.s_a_maps))
        ],
        "L_alpha": {
            "n_alpha": data.n_alpha,
            "row_nnz_total": sum(len(r) for r in data.L_alpha_mono_contribs_rows),
            "row_nnz_max": max((len(r) for r in data.L_alpha_mono_contribs_rows), default=0),
            "n_empty_rows": sum(1 for r in data.L_alpha_mono_contribs_rows if len(r) == 0),
        },
    }

    if verbose:
        _verify_single_map(data.q_vnum_map, data.q_vnum_map_rows, n_mono, "q_vnum")
        _verify_single_map(data.q_vtilde_map, data.q_vtilde_map_rows, n_mono, "q_vtilde")
        for i in range(len(data.s_a_maps)):
            _verify_single_map(data.s_a_maps[i], data.s_a_maps_rows[i], n_mono,
                               f"s_a[{i}]")

    return stats


# ---------------------------------------------------------------------------
# Nullspace of the coefficient map
# ---------------------------------------------------------------------------


def _build_null_space(
    coeff_map: sparse.csr_matrix,
    idx_map: Dict[Tuple[int, int], int],
    l: int,
    max_null_dim: int = 500,
) -> Tuple[List[sparse.csr_matrix], int, np.ndarray]:
    """Compute the nullspace basis matrices L_k used to construct L(α).

    Each column of the coefficient map represents a Gram matrix entry's contribution to one monomial.
    For k columns that contribute to the same monomial, select one representative. Cancel
    the contribution of each other column against it to obtain k−1 independent nullspace vectors.
    """
    n_p_entries = coeff_map.shape[1]
    if n_p_entries == 0:
        return [], 0, np.zeros((0, 0))

    # Convert to a column-oriented sparse matrix to group columns by their monomial.
    # Read the nonzero row index and coefficient in each column.
    C_csc = coeff_map.tocsc()

    # Collect (column index, coefficient) pairs by monomial row.
    from collections import defaultdict
    row_to_cols: Dict[int, List[Tuple[int, float]]] = defaultdict(list)
    n_rows, n_cols = coeff_map.shape
    for col in range(n_cols):
        for ptr in range(C_csc.indptr[col], C_csc.indptr[col + 1]):
            row = C_csc.indices[ptr]
            val = C_csc.data[ptr]
            row_to_cols[row].append((col, val))

    # Construct nullspace vectors by canceling contributions to the same monomial.
    null_vecs_list: List[np.ndarray] = []
    for row, col_entries in row_to_cols.items():
        if len(col_entries) < 2:
            continue  # A row with only one contributing column yields no nullspace vector.
        # Pair the first column in the group with each remaining column.
        p0, c0 = col_entries[0]
        for pj, cj in col_entries[1:]:
            if len(null_vecs_list) >= max_null_dim:
                break
            # v[p0] = cj, v[pj] = -c0  ⇒  c0*cj + cj*(-c0) = 0
            v = np.zeros(n_p_entries)
            v[p0] = cj
            v[pj] = -c0
            null_vecs_list.append(v)
        if len(null_vecs_list) >= max_null_dim:
            break

    null_dim = len(null_vecs_list)
    if null_dim == 0:
        return [], 0, np.zeros((0, n_p_entries))

    null_vecs = np.stack(null_vecs_list, axis=0)

    # Convert the nullspace vectors into symmetric basis matrices L_k.
    L_basis: List[sparse.csr_matrix] = []
    for k in range(null_dim):
        v = null_vecs[k]
        rows_l, cols_l, data_l = [], [], []
        for (i, j), p_idx in idx_map.items():
            if abs(v[p_idx]) > 1e-14:
                rows_l.append(i); cols_l.append(j); data_l.append(v[p_idx])
                if i != j:
                    rows_l.append(j); cols_l.append(i); data_l.append(v[p_idx])
        Lk = sparse.csr_matrix((data_l, (rows_l, cols_l)), shape=(l, l))
        L_basis.append(Lk)

    return L_basis, null_dim, null_vecs


# ---------------------------------------------------------------------------
# Gram matrix indices and Fusion expression helpers
# ---------------------------------------------------------------------------


def _build_rev_idx_from_flat(l: int) -> Dict[int, Tuple[int, int]]:
    """Build a mapping from flattened upper-triangular indices to matrix indices (i, j)."""
    rev: Dict[int, Tuple[int, int]] = {}
    p = 0
    for i in range(l):
        for j in range(i, l):
            rev[p] = (i, j)
            p += 1
    return rev


def _flat_to_mat(idx: int, l: int) -> Tuple[int, int]:
    """Convert a flattened upper-triangular index to matrix indices (i, j) with i ≤ j.

    This scans the triangle. Use _build_rev_idx_from_flat(l) for repeated lookups.
    """
    p = 0
    for i in range(l):
        for j in range(i, l):
            if p == idx:
                return i, j
            p += 1
    raise ValueError(f"Index {idx} out of range for l={l}")


def _iter_coeff_map_row(
    coeff_map: sparse.spmatrix,
    row_idx: int,
) -> Tuple[Tuple[int, float], ...]:
    """Return the nonzero (column index, value) pairs in a row of the coefficient map."""
    C_csr = coeff_map if sparse.isspmatrix_csr(coeff_map) else coeff_map.tocsr()
    start, end = C_csr.indptr[row_idx], C_csr.indptr[row_idx + 1]
    return tuple(
        (int(C_csr.indices[ptr]), float(C_csr.data[ptr]))
        for ptr in range(start, end)
    )


def _expr_sum(mf, terms):
    """Combine terms into a Fusion sum expression with shallow nesting."""
    terms = list(terms)
    if not terms:
        return mf.Expr.constTerm(0.0)
    if len(terms) == 1:
        return terms[0]
    return mf.Expr.add(terms)


# ---------------------------------------------------------------------------
# SDP feasibility at fixed e
# ---------------------------------------------------------------------------


def check_feasibility(
    data: SDPData,
    e_value: float,
    verbose: bool = False,
    audit_primal: bool = False,
) -> FeasibilityResult:
    """Check SDP feasibility at the fixed value e_value.

    The unknowns are the Gram matrices of the residual and multipliers. At a vertex, solve for Ψ and Q.
    Set audit_primal to recompute the coefficient equality residuals and smallest eigenvalues from the numerical solution.
    If MOSEK reports primal infeasibility and provides a Farkas dual certificate,
    return the dual values of the coefficient equalities in farkas_duals.
    """
    try:
        import mosek.fusion as mf
    except ImportError:
        raise ImportError("MOSEK Fusion API not available.")

    M = mf.Model("HanRoA_feas")

    # Apply the configured MOSEK options.
    for key, value in cfg.MOSEK_OPTIONS.items():
        try:
            set_fusion_solver_param(M, key, value)
        except Exception:
            pass  # Skip unsupported options.
    try:
        M.acceptedSolutionStatus(mf.AccSolutionStatus.Certificate)
    except Exception:
        pass  # Older Fusion versions may lack the option to request infeasibility certificates.

    # Send MOSEK's log to standard output, which the vertex-wise SOS script captures.
    M.setLogHandler(sys.stdout)

    l_u = data.l_u
    l_q = data.q_basis_size
    l_s_list = data.s_basis_sizes
    C = data.coeff_map_u
    if C is None:
        raise ValueError("SDPData.coeff_map_u is not initialized")

    # Declare the Gram matrices of the residual and multipliers as positive semidefinite variables.
    # If a diagonal shift εI is used, move its coefficient contributions to the right-hand side. Vertex-wise SOS uses ε=0.
    Psi = M.variable("Psi", mf.Domain.inPSDCone(l_u))
    Q = M.variable("Q", mf.Domain.inPSDCone(l_q))
    S_vars = [M.variable(f"S_{idx}", mf.Domain.inPSDCone(sz))
              for idx, sz in enumerate(l_s_list)]
    alpha = M.variable("alpha", data.n_alpha)

    # Build lookup tables from flat Gram entry indices to (i, j) for assembling the coefficient equalities.
    # rev_idx indexes entries of Ψ.
    rev_idx: Dict[int, Tuple[int, int]] = {
        p_idx: (i, j) for (i, j), p_idx in data.idx_map_u.items()
    }
    # q_rev_idx indexes entries of Q.
    q_rev_idx = [_flat_to_mat(q_idx, l_q) for q_idx in range(len(data.q_vnum_map))]
    # s_rev_indices[si] indexes entries of S_i.
    s_rev_indices = [
        [_flat_to_mat(s_idx, l_s) for s_idx in range(len(s_maps))]
        for l_s, s_maps in zip(l_s_list, data.s_a_maps)
    ]

    C_csr = C.tocsr()

    # Retrieve the diagonal shift's coefficient contributions and the row scaling factors.
    psi_diag = data.psi_diag_contrib  # ε·Σ_i C[m,(i,i)]
    csf = data.constraint_scale_factors  # Scaling factor for each coefficient equality.

    # Keep references to the coefficient equalities to retrieve Farkas dual values later.
    mono_constraints: list = []

    t_constr_start = time.time()
    # Match the coefficient of each monomial in w + q·vnum + e·q·ṽ − Σsᵢãᵢ from
    # Eqs. (44)–(45) and (49)–(51) to the coefficient represented by Ψ. Fixing e makes the constraints linear.
    for m in range(data.n_monomials):
        # Collect the contributions to monomial m from the residual Gram matrix Ψ on the left-hand side.
        lhs_terms = []
        for col, c_val in _iter_coeff_map_row(C_csr, m):
            if abs(c_val) > 1e-15:
                i, j = rev_idx[col]
                lhs_terms.append(mf.Expr.mul(c_val, Psi.index(i, j)))

        # Start the right-hand side with the known coefficient of w and subtract the diagonal shift contribution.
        rhs_terms = [mf.Expr.constTerm(data.w_coeffs[m] - float(psi_diag[m]))]

        # Add the coefficient of q·vnum.
        for q_idx, c in data.q_vnum_map_rows[m]:
            qi, qj = q_rev_idx[q_idx]
            rhs_terms.append(mf.Expr.mul(c, Q.index(qi, qj)))

        # Add the coefficient of e·q·ṽ. The value of e is fixed for this solve.
        for q_idx, c in data.q_vtilde_map_rows[m]:
            qi, qj = q_rev_idx[q_idx]
            rhs_terms.append(mf.Expr.mul(c * e_value, Q.index(qi, qj)))

        # Add the coefficient of −Σ sᵢ·ãᵢ from the uncertainty inequalities.
        for si, s_rows in enumerate(data.s_a_maps_rows):
            for s_idx, c in s_rows[m]:
                si_mat, sj = s_rev_indices[si][s_idx]
                rhs_terms.append(mf.Expr.mul(-c, S_vars[si].index(si_mat, sj)))

        # Add the Gram nullspace terms. Their contributions cancel under the coefficient map.
        for k, c in data.L_alpha_mono_contribs_rows[m]:
            rhs_terms.append(mf.Expr.mul(c, alpha.index(k)))

        # Set the difference between the two sides to zero.
        lhs = _expr_sum(mf, lhs_terms)
        rhs = _expr_sum(mf, rhs_terms)
        eq_expr = mf.Expr.sub(lhs, rhs)

        # Apply the precomputed row scaling factor to the coefficient equality.
        s_m = float(csf[m])
        if abs(s_m - 1.0) > 1e-14:
            eq_expr = mf.Expr.mul(s_m, eq_expr)

        con = M.constraint(eq_expr, mf.Domain.equalsTo(0.0))
        mono_constraints.append(con)

    t_constr_end = time.time()
    dt_constr = t_constr_end - t_constr_start
    if verbose:
        print(f"  Constraint build time: {dt_constr:.2f}s  "
              f"({data.n_monomials} monomials, "
              f"|Q|={len(data.q_vnum_map)}, "
              f"|S|={[len(sm) for sm in data.s_a_maps]})")

    # With the level fixed, use a constant objective to find Gram matrices satisfying the constraints.
    M.objective(mf.ObjectiveSense.Minimize, mf.Expr.constTerm(0.0))

    t0 = time.time()
    try:
        M.solve()
        elapsed = time.time() - t0

        # Read the MOSEK problem status.
        status = M.getProblemStatus()
        status_str = str(status) if status is not None else "UNKNOWN"
        status_category = _status_category_from_string(status_str)
        if verbose:
            print(f"  MOSEK problem status: {status_str}")

        # Read numerical diagnostics for the interior-point stopping criteria.
        dimacs_keys = [
            ("P_COMP",  "MSK_DINF_INTPNT_DIMACS_P_COMP"),
            ("D_COMP",  "MSK_DINF_INTPNT_DIMACS_D_COMP"),
            ("P_INF",   "MSK_DINF_INTPNT_DIMACS_P_INF"),
            ("D_INF",   "MSK_DINF_INTPNT_DIMACS_D_INF"),
            ("MU",      "MSK_DINF_INTPNT_DIMACS_MU"),
            ("ERROR",   "MSK_DINF_INTPNT_DIMACS_ERROR"),
            # Fusion information item names use camel case.
            # Read the solver's feasibility diagnostics here.
            ("PRIMAL_FEAS", "intpntPrimalFeas"),
            ("DUAL_FEAS", "intpntDualFeas"),
        ]
        dimacs_values = {}
        for short_name, key in dimacs_keys:
            try:
                dimacs_values[short_name] = M.getSolverDoubleInfo(key)
            except Exception:
                dimacs_values[short_name] = None

        if verbose and any(v is not None for v in dimacs_values.values()):
            print(f"  DIMACS error metrics: " +
                  " ".join(f"{k}={v:.2e}" for k, v in dimacs_values.items()
                            if v is not None))

        feasible = status_category == "feasible"
        audit = None
        if feasible and audit_primal:
            # If auditing is enabled, recompute the coefficient residuals and smallest Gram eigenvalues from the numerical solution.
            # Return these as diagnostics and set feasible from the MOSEK status.
            M.acceptedSolutionStatus(mf.AccSolutionStatus.Feasible)
            psi_level = np.asarray(Psi.level()).reshape(l_u, l_u)
            q_level = np.asarray(Q.level()).reshape(l_q, l_q)
            s_levels = [np.asarray(var.level()).reshape(size, size)
                        for var, size in zip(S_vars, l_s_list)]
            alpha_level = np.asarray(alpha.level()) if data.n_alpha else np.zeros(0)
            psi_entries = np.zeros(len(data.idx_map_u))
            for (i, j), index in data.idx_map_u.items():
                psi_entries[index] = psi_level[i, j]
            lhs_values = C @ psi_entries
            rhs_values = data.w_coeffs - psi_diag
            rhs_values = rhs_values.copy()
            for index, terms in enumerate(data.q_vnum_map):
                i, j = q_rev_idx[index]
                for row, coefficient in terms.items():
                    rhs_values[row] += coefficient * q_level[i, j]
            for index, terms in enumerate(data.q_vtilde_map):
                i, j = q_rev_idx[index]
                for row, coefficient in terms.items():
                    rhs_values[row] += e_value * coefficient * q_level[i, j]
            for s_index, maps in enumerate(data.s_a_maps):
                for index, terms in enumerate(maps):
                    i, j = s_rev_indices[s_index][index]
                    for row, coefficient in terms.items():
                        rhs_values[row] -= coefficient * s_levels[s_index][i, j]
            if data.n_alpha:
                rhs_values += (C @ data.null_vecs.T) @ alpha_level
            residual = np.asarray(lhs_values - rhs_values)
            audit = {
                "max_coefficient_residual": float(np.max(np.abs(residual))),
                "max_scaled_residual": float(np.max(np.abs(residual * csf))),
                "psi_min_eigenvalue": float(np.linalg.eigvalsh((psi_level + psi_level.T)/2)[0]),
                "q_min_eigenvalue": float(np.linalg.eigvalsh((q_level + q_level.T)/2)[0]),
                "s_min_eigenvalues": [float(np.linalg.eigvalsh((value + value.T)/2)[0])
                                      for value in s_levels],
            }

        # Retrieve the Farkas dual certificate when MOSEK reports primal infeasibility.
        farkas_duals: Optional[np.ndarray] = None
        farkas_available = False
        if status_category == "primal_infeasible":
            try:
                # Retrieve each coefficient equality's dual value with Fusion's Constraint.dual().
                n_con = len(mono_constraints)
                dual_vals = []
                for con in mono_constraints:
                    try:
                        dual_vals.append(con.dual()[0])
                    except Exception:
                        dual_vals.append(0.0)
                farkas_duals = np.array(dual_vals, dtype=float)
                farkas_available = True
                if verbose:
                    n_nz = int(np.count_nonzero(np.abs(farkas_duals) > 1e-12))
                    max_abs = float(np.max(np.abs(farkas_duals)))
                    print(f"  Farkas certificate: {n_nz}/{len(farkas_duals)} "
                          f"non-zero duals, max |y|={max_abs:.3e}")
            except Exception as ex_dual:
                if verbose:
                    print(f"  Farkas certificate: unavailable "
                          f"({type(ex_dual).__name__}: {ex_dual})")

        # Diagnose possible reasons for status UNKNOWN.
        if status_category == "unknown" and verbose:
            timeout = float(cfg.MOSEK_OPTIONS.get("MSK_DPAR_OPTIMIZER_MAX_TIME", 18000.0))
            reason = _diagnose_unknown_reason(dimacs_values, elapsed, timeout)
            print(f"  UNKNOWN diagnosis: {reason}")

        return FeasibilityResult(
            feasible=feasible,
            primal_obj=0.0,
            solve_time=elapsed,
            constraint_build_time=dt_constr,
            status_str=status_str,
            status_category=status_category,
            dimacs_values=dimacs_values,
            primal_audit=audit,
            farkas_duals=farkas_duals,
            farkas_available=farkas_available,
            e_value=e_value,
        )
    except Exception as ex:
        elapsed = time.time() - t0
        if verbose:
            print(f"  MOSEK error: {ex}")
        return FeasibilityResult(
            feasible=False,
            solve_time=elapsed,
            constraint_build_time=dt_constr,
            status_str=f"MOSEK error: {ex}",
            status_category="error",
            e_value=e_value,
        )
    finally:
        M.dispose()


# ---------------------------------------------------------------------------
# Bisection on e
# ---------------------------------------------------------------------------


def solve_bisection(
    data: SDPData,
    e_min: float,
    e_max: float,
    tol: float = 1e-4,
    max_iter: int = 60,
    verbose: bool = True,
) -> Tuple[float, bool, int, List[dict]]:
    """Approximate the smallest feasible e by bisection.

    Return (e_opt, found_feasible, n_iters, log_entries).
    On UNKNOWN, a solver error, or dual infeasibility, leave primal feasibility undetermined and keep the infeasible endpoint.
    """
    log: List[dict] = []

    if verbose:
        print(f"  Checking feasibility at e_max = {e_max:.6f}...")
    result = _check_feasibility_with_budget(data, e_max, verbose=False)
    result.e_value = e_max
    if verbose:
        print(f"    {_status_label(result.status_category)} "
              f"({result.solve_time:.2f}s)")

    # Bisection requires an upper endpoint confirmed to be feasible. UNKNOWN leaves that endpoint undetermined.
    if result.status_category == "feasible":
        log.append(_bisection_log_entry(result, "upper_bound_feasible"))
    elif result.status_category == "primal_infeasible":
        log.append(_bisection_log_entry(
            result,
            "upper_bound_primal_infeasible",
            "e_max is primal infeasible; no feasible upper bracket",
        ))
        log[-1]["bisection_outcome"] = "no_feasible_upper_bound"
        if verbose:
            print("    No feasible upper bracket: e_max is PRIMAL_INFEASIBLE.")
        return e_max, False, len(log), log
    else:
        diagnostic = _bisection_diagnostic_reason(result)
        log.append(_bisection_log_entry(result, "undecided", diagnostic))
        log[-1]["bisection_outcome"] = "undecided"
        if verbose:
            print(f"    Bisection undecided at e_max: {diagnostic}")
        return e_max, False, len(log), log

    e_lo = e_min
    e_hi = e_max
    e_opt = e_max

    for n_iter in range(max_iter):
        e_mid = (e_lo + e_hi) / 2.0
        if abs(e_hi - e_lo) < tol:
            break

        if verbose:
            print(f"  Iter {n_iter}: e = {e_mid:.8f}...", end=" ", flush=True)

        result = _check_feasibility_with_budget(data, e_mid, verbose=False)
        result.e_value = e_mid

        if verbose:
            print(f"{_status_label(result.status_category)} "
                  f"({result.solve_time:.2f}s)")

        if result.status_category == "feasible":
            log.append(_bisection_log_entry(result, "upper_bound_feasible"))
            e_hi = e_mid
            e_opt = e_mid
        elif result.status_category == "primal_infeasible":
            log.append(_bisection_log_entry(result, "lower_bound_primal_infeasible"))
            e_lo = e_mid
        else:
            # Moving the lower endpoint on an inconclusive result could discard feasible values.
            diagnostic = _bisection_diagnostic_reason(result)
            log.append(_bisection_log_entry(result, "undecided", diagnostic))
            log[-1]["bisection_outcome"] = "undecided"
            if verbose:
                print(f"    Bisection undecided at e={e_mid:.8f}: {diagnostic}")
            return e_opt, False, len(log), log

    if log:
        log[-1]["bisection_outcome"] = "converged"

    return e_opt, True, len(log), log


# ---------------------------------------------------------------------------
# Infeasibility diagnostics based on Farkas dual certificates
# ---------------------------------------------------------------------------


def diagnose_infeasibility(
    data: SDPData,
    result: FeasibilityResult,
    top_k: int = 30,
) -> FarkasDiagnosis:
    """Analyze the Farkas dual certificate for primal infeasibility.

    Rank monomial dual values by magnitude and summarize which coefficient equalities contribute most to the certificate.
    """
    if result.status_category != "primal_infeasible" or result.farkas_duals is None:
        return FarkasDiagnosis(
            e_value=result.e_value,
            n_constraints=0,
            n_nonzero_duals=0,
            max_dual_magnitude=0.0,
            sum_dual_magnitudes=0.0,
            violations=[],
            dimacs_values=result.dimacs_values,
        )

    duals = result.farkas_duals
    abs_duals = np.abs(duals)
    n_constraints = len(duals)
    nonzero_mask = abs_duals > 1e-14
    n_nonzero = int(np.count_nonzero(nonzero_mask))
    max_dual = float(np.max(abs_duals)) if n_nonzero > 0 else 0.0

    # Collect dual values by monomial along with the corresponding coefficient equality data.
    violations: List[MonomialViolation] = []
    for m in range(n_constraints):
        abs_y = abs_duals[m]
        if abs_y < 1e-16:
            continue
        exp = data.mono_list[m]
        w_contrib = float(data.w_coeffs[m])
        violations.append(MonomialViolation(
            mono_idx=m,
            exponent=exp,
            dual_value=float(duals[m]),
            dual_magnitude=abs_y,
            w_contrib=w_contrib,
            relative_magnitude=abs_y / max_dual if max_dual > 0 else 0.0,
        ))

    # Sort by descending absolute dual value.
    violations.sort(key=lambda v: v.dual_magnitude, reverse=True)

    # Compute the cumulative fraction of the sum of absolute dual values.
    sum_dual = float(np.sum(abs_duals))
    cumsum = 0.0
    top50_count = 0
    top90_count = 0
    for v in violations:
        cumsum += v.dual_magnitude
        if cumsum >= 0.5 * sum_dual and top50_count == 0:
            top50_count = violations.index(v) + 1
        if cumsum >= 0.9 * sum_dual and top90_count == 0:
            top90_count = violations.index(v) + 1

    # Summarize the right-hand-side constant terms for the leading equalities.
    top_w_sum = sum(v.w_contrib for v in violations[:top_k])
    if len(violations) > 0 and abs(top_w_sum) > 0.01 * sum_dual:
        component = "w-dominated"
    else:
        component = "multiplier-dominated (q, s_i, or L(α))"

    return FarkasDiagnosis(
        e_value=result.e_value,
        n_constraints=n_constraints,
        n_nonzero_duals=n_nonzero,
        max_dual_magnitude=max_dual,
        sum_dual_magnitudes=sum_dual,
        violations=violations,
        dimacs_values=result.dimacs_values,
        top50_count=top50_count,
        top90_count=top90_count,
        dominant_component=component,
    )


def print_farkas_diagnosis(
    diagnosis: FarkasDiagnosis,
    top_k: int = 30,
    file=None,
) -> None:
    """Print diagnostics based on the Farkas dual certificate.

    Show up to top_k equalities with the largest absolute dual values, along with their distribution and summary statistics.
    """
    if file is None:
        file = sys.stdout

    sep = "=" * 72
    print(f"\n{sep}", file=file)
    print("FARKAS DUAL CERTIFICATE — INFEASIBILITY DIAGNOSIS", file=file)
    print(sep, file=file)
    print(f"  e_value             = {diagnosis.e_value:.8f}", file=file)
    print(f"  Total constraints   = {diagnosis.n_constraints}", file=file)
    pct_nz = 100.0 * diagnosis.n_nonzero_duals / max(diagnosis.n_constraints, 1)
    print(f"  Non-zero Farkas duals = {diagnosis.n_nonzero_duals} "
          f"({pct_nz:.1f}%)", file=file)
    print(f"  Max |y_m|           = {diagnosis.max_dual_magnitude:.4e}", file=file)
    print(f"  Σ |y_m|             = {diagnosis.sum_dual_magnitudes:.4e}", file=file)
    print(f"  Top-50% capture     = {diagnosis.top50_count} constraints", file=file)
    print(f"  Top-90% capture     = {diagnosis.top90_count} constraints", file=file)
    print(f"  Dominant component  = {diagnosis.dominant_component}", file=file)

    # Numerical diagnostics recorded during the solve.
    if diagnosis.dimacs_values:
        print(f"\n  DIMACS error metrics:", file=file)
        for k, v in diagnosis.dimacs_values.items():
            if v is not None:
                print(f"    {k:>6s} = {v:.4e}", file=file)

    # Coefficient equalities with large absolute dual values.
    n_show = min(top_k, len(diagnosis.violations))
    if n_show > 0:
        print(f"\n  Top-{n_show} most violated monomial equations:", file=file)
        print(f"  {'Rank':>4s}  {'|dual|':>10s}  {'Relative':>8s}  "
              f"{'W-contrib':>10s}  {'Exponent (x1,x2,θ1,θ2,ξ1,ξ2)':>s}",
              file=file)
        print(f"  {'─'*4}  {'─'*10}  {'─'*8}  {'─'*10}  {'─'*36}", file=file)
        for rank, v in enumerate(diagnosis.violations[:n_show], 1):
            print(f"  {rank:>4d}  {v.dual_magnitude:>10.4e}  "
                  f"{v.relative_magnitude:>8.4f}  "
                  f"{v.w_contrib:>10.4e}  "
                  f"({v.exponent[0]},{v.exponent[1]},{v.exponent[2]},"
                  f"{v.exponent[3]},{v.exponent[4]},{v.exponent[5]})",
                  file=file)

        # Show dual magnitudes using bar lengths.
        print(f"\n  Dual magnitude distribution (log₁₀ scale):", file=file)
        all_mags = np.array([v.dual_magnitude for v in diagnosis.violations])
        if len(all_mags) > 0:
            log_mags = np.log10(np.maximum(all_mags, 1e-16))
            bins = np.linspace(np.floor(log_mags.min()),
                               np.ceil(log_mags.max()), 21)
            hist, _ = np.histogram(log_mags, bins=bins)
            max_hist = max(hist.max(), 1)
            bar_width = 50
            for i in range(len(hist)):
                if hist[i] == 0:
                    continue
                bar = "█" * max(1, int(hist[i] / max_hist * bar_width))
                print(f"    10^{bins[i]:5.1f} … 10^{bins[i+1]:5.1f}: "
                      f"{bar} ({hist[i]})", file=file)

        # Show the terms that make up the right-hand-side constants of the leading equalities.
        print(f"\n  INTERPRETATION:", file=file)
        if diagnosis.top90_count <= 5:
            print(f"    A very small number of constraints "
                  f"({diagnosis.top90_count}) account for 90% of total",
                  file=file)
            print(f"    dual magnitude → infeasibility is LOCALIZED "
                  f"to specific monomial equations.", file=file)
        elif diagnosis.top90_count <= 50:
            print(f"    {diagnosis.top90_count} constraints account for "
                  f"90% of total dual magnitude.", file=file)
            print(f"    Infeasibility is CONCENTRATED but not extremely sparse.",
                  file=file)
        else:
            print(f"    {diagnosis.top90_count} constraints account for "
                  f"90% of total dual magnitude.", file=file)
            print(f"    Infeasibility is DIFFUSE — many monomial equations "
                  f"contribute.", file=file)

        # Show the average degree of the leading monomials.
        exps = np.array([v.exponent for v in diagnosis.violations[:top_k]])
        if len(exps) > 0:
            avg_exp = exps.mean(axis=0)
            print(f"\n    Average exponent of top-{top_k} violations: "
                  f"x=({avg_exp[0]:.1f},{avg_exp[1]:.1f}), "
                  f"θ=({avg_exp[2]:.1f},{avg_exp[3]:.1f}), "
                  f"ξ=({avg_exp[4]:.1f},{avg_exp[5]:.1f})",
                  file=file)

    print(sep, file=file)


def check_feasibility_with_diagnosis(
    data: SDPData,
    e_value: float,
    verbose: bool = False,
) -> Tuple[FeasibilityResult, Optional[FarkasDiagnosis]]:
    """Check feasibility and diagnose infeasibility if a dual certificate is available.

    Return (result, diagnosis). Set diagnosis when MOSEK reports primal infeasibility and dual values are available.
    """
    result = check_feasibility(data, e_value, verbose=verbose)
    diagnosis = None
    if result.status_category == "primal_infeasible" and result.farkas_available:
        diagnosis = diagnose_infeasibility(data, result)
        if verbose:
            print_farkas_diagnosis(diagnosis, top_k=20)
    return result, diagnosis


# ---------------------------------------------------------------------------
# Converting the optimal e to the sublevel-set level μ_k
# ---------------------------------------------------------------------------


def compute_mu_k(e_opt: float, lam: float = 0.1) -> float:
    """Return μ_k = −e / (1 + λ·e), following Eq. (48)."""
    return -e_opt / (1.0 + lam * e_opt)
