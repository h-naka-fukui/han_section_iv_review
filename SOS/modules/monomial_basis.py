"""Construct monomial bases for the state x and uncertainty θ̃.

The full basis corresponds to φ_p(n, d) in the paper and includes all monomials of total degree at most d in n variables.
The local basis corresponds to φ_l(n, d) and excludes monomials of total degree zero and one in the selected variables.

Represent each monomial by an exponent tuple in the variable order (x1, x2, θ1, θ2, ξ1, ξ2).
The state x occupies indices 0 and 1, and the uncertainty θ̃ occupies indices 2–5.

In the vertex-wise SOS formulation, substitute the uncertainty values and remove the
constant from the full state basis, leaving x1, x2, and the higher-degree monomials.
"""

from __future__ import annotations

import itertools
from typing import List

from .poly_dict import Exponent

# ---------------------------------------------------------------------------
# Enumerate all monomials of total degree at most max_deg in n_vars variables.
# ---------------------------------------------------------------------------


def _generate_full_basis(
    n_vars: int, max_deg: int, var_offset: int = 0
) -> List[Exponent]:
    """Return all monomials of total degree at most max_deg in n_vars variables as six-element exponent tuples.

    var_offset is the starting variable index, 0 for x or 2 for θ̃.
    """
    basis: List[Exponent] = []
    for d in range(max_deg + 1):
        for combo in itertools.combinations_with_replacement(
            range(var_offset, var_offset + n_vars), d
        ):
            exp = [0, 0, 0, 0, 0, 0]
            for idx in combo:
                exp[idx] += 1
            basis.append(tuple(exp))  # type: ignore[arg-type]
    return basis


def generate_full_basis(n_vars: int, max_deg: int) -> List[Exponent]:
    """Return all monomials of total degree at most max_deg in variables with indices 0 through n_vars-1."""
    if n_vars > 6:
        raise ValueError("At most 6 variables supported")
    return _generate_full_basis(n_vars, max_deg, var_offset=0)


def generate_x_basis(max_deg: int, basis_type: str = "full") -> List[Exponent]:
    """Return the monomial basis for the state x (indices 0 and 1).

    max_deg bounds the total degree. The full basis corresponds to φ_p(2, max_deg).
    The local basis corresponds to φ_l(2, max_deg) and excludes total degrees zero and one.
    """
    raw = _generate_full_basis(2, max_deg, var_offset=0)
    if basis_type == "local":
        # Exclude monomials of total state degree zero or one.
        raw = [e for e in raw if (e[0] + e[1]) >= 2]
    return raw


def generate_theta_basis(max_deg: int, basis_type: str = "full") -> List[Exponent]:
    """Return the monomial basis for the uncertainty θ̃ (indices 2–5).

    max_deg bounds the total degree. The full basis corresponds to φ_p(4, max_deg).
    The local basis excludes total uncertainty degrees zero and one.
    """
    raw = _generate_full_basis(4, max_deg, var_offset=2)
    if basis_type == "local":
        raw = [e for e in raw if (e[2] + e[3] + e[4] + e[5]) >= 2]
    return raw


# ---------------------------------------------------------------------------
# Monomial counts without generating the basis
# ---------------------------------------------------------------------------


def _n_monomials(n_vars: int, max_deg: int) -> int:
    """Count the monomials of total degree at most max_deg in n_vars variables."""
    from math import comb
    return comb(n_vars + max_deg, max_deg)


def basis_size_x(max_deg: int, basis_type: str = "full") -> int:
    if basis_type == "local":
        if max_deg < 2:
            return 0
        return _n_monomials(2, max_deg) - _n_monomials(2, 1)
    return _n_monomials(2, max_deg)


def basis_size_theta(max_deg: int, basis_type: str = "full") -> int:
    if basis_type == "local":
        if max_deg < 2:
            return 0
        return _n_monomials(4, max_deg) - _n_monomials(4, 1)
    return _n_monomials(4, max_deg)


# ---------------------------------------------------------------------------
# Kronecker product indices and exponents for x ⊗ θ̃
# ---------------------------------------------------------------------------


def kronecker_basis_size(
    x_basis: List[Exponent], theta_basis: List[Exponent]
) -> int:
    return len(x_basis) * len(theta_basis)


def kronecker_expand(
    idx: int, x_basis: List[Exponent], theta_basis: List[Exponent]
) -> Exponent:
    """Return the sum of the state and uncertainty exponents for a product-basis index.

    Uncertainty monomials vary fastest within each state monomial. Dividing the index by
    the size of the uncertainty basis gives the state index as quotient and the uncertainty index as remainder.
    """
    n_theta = len(theta_basis)
    ix = idx // n_theta
    it = idx % n_theta
    ex = x_basis[ix]
    et = theta_basis[it]
    return (
        ex[0] + et[0],
        ex[1] + et[1],
        ex[2] + et[2],
        ex[3] + et[3],
        ex[4] + et[4],
        ex[5] + et[5],
    )
