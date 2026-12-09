"""Represent sparse polynomials as dictionaries mapping exponent tuples to coefficients.

Each key is a six-element exponent tuple and each value is a floating-point coefficient.
The variable order is (x1, x2, θ1, θ2, ξ1, ξ2).
For example, 2*x1²*θ2 is represented as {(2, 0, 0, 1, 0, 0): 2.0}.
The all-zero key denotes the constant term. An empty dictionary denotes the zero polynomial.
Keep the same representation after substituting vertex values, with the four uncertainty exponents set to zero.
"""

from __future__ import annotations

from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Type definitions
# ---------------------------------------------------------------------------
Exponent = Tuple[int, int, int, int, int, int]
PolyDict = Dict[Exponent, float]

_ZERO: PolyDict = {}

# ---------------------------------------------------------------------------
# Polynomial construction
# ---------------------------------------------------------------------------


def poly_const(c: float) -> PolyDict:
    """Return the constant polynomial c."""
    if c == 0.0:
        return {}
    return {(0, 0, 0, 0, 0, 0): c}


def poly_var(idx: int) -> PolyDict:
    """Return the monomial for the variable at index idx (0–5)."""
    exp = [0, 0, 0, 0, 0, 0]
    exp[idx] = 1
    return {tuple(exp): 1.0}  # type: ignore[arg-type]


def poly_from_dict(d: Dict[Exponent, float]) -> PolyDict:
    """Construct a polynomial from a dictionary, dropping terms with zero coefficients."""
    return {k: v for k, v in d.items() if v != 0.0}


def poly_monomial(exp: Exponent, coeff: float = 1.0) -> PolyDict:
    """Construct a monomial from the given exponents and coefficient."""
    if coeff == 0.0:
        return {}
    return {exp: coeff}

# ---------------------------------------------------------------------------
# Polynomial arithmetic
# ---------------------------------------------------------------------------


def poly_add(p: PolyDict, q: PolyDict) -> PolyDict:
    """Return the polynomial sum p + q."""
    if not p:
        return dict(q)
    if not q:
        return dict(p)
    result: PolyDict = dict(p)
    for exp, coeff in q.items():
        result[exp] = result.get(exp, 0.0) + coeff
        if result[exp] == 0.0:
            del result[exp]
    return result


def poly_sub(p: PolyDict, q: PolyDict) -> PolyDict:
    """Return the polynomial difference p − q."""
    if not q:
        return dict(p)
    result: PolyDict = dict(p)
    for exp, coeff in q.items():
        result[exp] = result.get(exp, 0.0) - coeff
        if result[exp] == 0.0:
            del result[exp]
    return result


def poly_neg(p: PolyDict) -> PolyDict:
    """Negate the polynomial p."""
    return {k: -v for k, v in p.items()}


def poly_scalar_mul(p: PolyDict, c: float) -> PolyDict:
    """Multiply the polynomial p by the scalar c."""
    if c == 0.0:
        return {}
    return {k: v * c for k, v in p.items()}


def poly_mul(p: PolyDict, q: PolyDict) -> PolyDict:
    """Return p·q, combining like terms by their summed exponents."""
    if not p or not q:
        return {}
    from collections import defaultdict
    result: Dict[Exponent, float] = defaultdict(float)
    for e1, c1 in p.items():
        for e2, c2 in q.items():
            e = (
                e1[0] + e2[0], e1[1] + e2[1],
                e1[2] + e2[2], e1[3] + e2[3],
                e1[4] + e2[4], e1[5] + e2[5],
            )
            result[e] += c1 * c2
    return {k: v for k, v in result.items() if v != 0.0}


# ---------------------------------------------------------------------------
# Partial derivatives
# ---------------------------------------------------------------------------


def poly_partial_derivative(p: PolyDict, var_idx: int) -> PolyDict:
    """Differentiate p with respect to the variable at index var_idx (0–5)."""
    result: PolyDict = {}
    for exp, coeff in p.items():
        e = exp[var_idx]
        if e > 0:
            new_exp = list(exp)
            new_exp[var_idx] = e - 1
            result[tuple(new_exp)] = coeff * e
    return result


# ---------------------------------------------------------------------------
# Degrees and polynomial inspection
# ---------------------------------------------------------------------------


def poly_deg_x(p: PolyDict) -> int:
    """Return the maximum total degree in the state variables x (indices 0 and 1)."""
    if not p:
        return -1
    return max(e[0] + e[1] for e in p)


def poly_deg_theta(p: PolyDict) -> int:
    """Return the maximum total degree in the uncertainty variables θ̃ (indices 2–5)."""
    if not p:
        return -1
    return max(e[2] + e[3] + e[4] + e[5] for e in p)


def poly_has_xi(p: PolyDict) -> bool:
    """Return True if any term of p contains ξ1 or ξ2 (indices 4 and 5)."""
    for exp in p:
        if exp[4] > 0 or exp[5] > 0:
            return True
    return False


def poly_total_deg(p: PolyDict) -> int:
    """Return the maximum total degree in all six variables."""
    if not p:
        return -1
    return max(sum(e) for e in p)


def poly_is_zero(p: PolyDict) -> bool:
    return len(p) == 0


def poly_n_terms(p: PolyDict) -> int:
    return len(p)


# ---------------------------------------------------------------------------
# Coefficient vectors in a specified basis
# ---------------------------------------------------------------------------


def poly_to_coeff_vector(
    p: PolyDict, basis: List[Exponent]
) -> np.ndarray:
    """Return the coefficients of p in basis order, using zeros for absent monomials."""
    coeffs = np.zeros(len(basis), dtype=float)
    for i, exp in enumerate(basis):
        coeffs[i] = p.get(exp, 0.0)
    return coeffs


# ---------------------------------------------------------------------------
# String representation for debugging
# ---------------------------------------------------------------------------

_VAR_NAMES = ["x1", "x2", "θ1", "θ2", "ξ1", "ξ2"]


def poly_to_str(p: PolyDict) -> str:
    """Return a readable string representation of the polynomial."""
    if not p:
        return "0"
    terms = []
    for exp in sorted(p.keys(), key=lambda e: (sum(e), e)):
        c = p[exp]
        if c == 0:
            continue
        parts = []
        for i, e in enumerate(exp):
            if e > 0:
                parts.append(f"{_VAR_NAMES[i]}^{e}" if e > 1 else _VAR_NAMES[i])
        has_vars = bool(parts)
        mon_str = "*".join(parts) if has_vars else "1"
        if not has_vars:
            # Constant term
            if terms:
                terms.append(f"{c:+g}")
            else:
                terms.append(f"{c:g}")
        elif c == 1.0:
            terms.append(f"+{mon_str}" if terms else mon_str)
        elif c == -1.0:
            terms.append(f"-{mon_str}")
        elif terms:
            terms.append(f"{c:+g}*{mon_str}")
        else:
            terms.append(f"{c:g}*{mon_str}")
    s = "".join(terms)
    return s.lstrip("+")
