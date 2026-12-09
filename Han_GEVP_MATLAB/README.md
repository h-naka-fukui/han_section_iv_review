# Reproducing Han and Althoff's Section IV example in MATLAB

> This README describes the equation interpretations and implementation choices used in the MATLAB
> reproduction attempt, and compares the results with the values reported in Table I.

---

## 1. Implementation overview

The code fixes the rational Lyapunov function $V_1=v_{\mathrm{num}}/v_{\mathrm{den}}$ from Section IV
and expands the sublevel set $\{x:V_1(x)\le\mu\}$. If $\dot V_1<0$ at every nonzero point in the set
for all admissible parameters, the set is an inner approximation of the robust domain of attraction (RDA).

### 1.1 Inputs, outputs, and modes

The MATLAB implementation is in [han_section_iv_gevp.m](./han_section_iv_gevp.m).
Pass an options structure as `opts` and select a mode with `mode`. The third argument, `target_mu`,
specifies the level to check in `paper` and `target` modes.

```matlab
[result, model] = han_section_iv_gevp(opts, mode, target_mu);
```

`result` contains the results and diagnostic values. In `solve` and `vertex` modes, `result.mu`
contains the accepted level. `model` holds the Gram matrices and monomial bases. In `paper` mode,
it holds the polynomials used for pointwise evaluation.

| Mode | Description |
| --- | --- |
| `inspect` (default) | Builds the model and reports the Gram matrix dimensions, the number of decision variables, and the remainder intervals. |
| `solve` | Solves a generalized eigenvalue problem (GEVP) corresponding to Eq. (49), with state and uncertainty variables treated jointly. |
| `vertex` | Encloses the uncertainty set in a polytope and checks a state-only decrease condition at each vertex. |
| `paper` | Checks whether the published basis can represent the required coefficients and evaluates $\dot V_1$ at a test point for the specified level. |
| `target` | Uses a scalar GEVP to check a necessary condition at the $k=1$ test point for the specified level. |

If `target_mu` is omitted, `paper` uses the Table I value for the selected $k$ and `target` uses the
published $k=1$ value of $0.784$. The `solve`, `vertex`, and `target` modes require LMI Lab from
Robust Control Toolbox. The `inspect` and `paper` modes run in base MATLAB. The implementation was tested
in MATLAB R2023a.

| Option | Purpose | Default |
| --- | --- | --- |
| `k` | Taylor truncation order (1–5) | `5` |
| `cap` | Reference level used to compute the remainder intervals. The accepted level $\mu$ must be below this value. | `1.348` |
| `lambda` | Coefficient in the GEVP change of variables | `0.1` |
| `sign_convention` | Sign convention for the sine term | `'ode_consistent'` |
| `denominator_term` | Interpretation of the denominator in Eq. (55) | `'linear_x2'` |

### 1.2 Notation and correspondence with the paper

| Symbol | Meaning | Equation in the paper |
| --- | --- | --- |
| `vnum` / `vden` | Numerator and denominator of $V_1=v_{\mathrm{num}}/v_{\mathrm{den}}$ | Eq. (55), with the interpretation in §2.3 |
| $\xi_1,\xi_2$ | Lagrange remainder coefficients for $\sin(x_1)$ and $1-e^{x_2}$ | Eq. (5) |
| $\underline{\tau}_i,\overline{\tau}_i$ | Lower and upper bounds on the remainder coefficient | Eqs. (7), (17) |
| $\tilde a_i$ | Inequality constraints on $\theta$ and the remainder coefficients | Eq. (17) |
| $q,s_i$ | Nonnegative sum-of-squares (SOS) multipliers | Eqs. (24), (39) |
| $\tilde v=v_{\mathrm{den}}+\lambda v_{\mathrm{num}}$ | Positive-definite combination used in the change of variables, with $\lambda=0.1$ by default | Eq. (42) |
| $e,\mu$ | GEVP objective variable and sublevel-set level, related by $\mu=-e/(1+\lambda e)$ | Eq. (48) |
| $U_1,U_2$ | Square matrix representation (SMR) matrices used to express $\psi>0$ as $-U_1\prec eU_2$ | Eqs. (46)–(50) |

### 1.3 Solution procedure

#### 1.3.1 `solve`

1. **Bound the Taylor remainders (code §§7, 10, and 11).** `project_sublevel` encloses the coordinate
   projections of $V_1\le\texttt{cap}$ in intervals using box subdivision and outward rounding. Each
   nonpolynomial remainder is written as $\xi_i x_i^{k+1}/(k+1)!$. The range of the $(k+1)$st derivative
   over the corresponding coordinate interval bounds $\xi_i$. The same intervals apply to every
   candidate with $\mu<\texttt{cap}$.
2. **Write the decrease condition as a polynomial inequality (code §7).** Set $d_1=2+x_1^2$ and
   $d_2=1+x_2^2$. Then $\dot V_1<0$ is equivalent to $w>0$ for
   $w=-v_{\mathrm{den}}^2(d_1d_2)^2\dot V_1$. On the region where $V_1\le\mu$ and $\tilde a_i\ge0$,
   the terms with nonnegative SOS multipliers $q,s_i$ are nonpositive. Thus, positivity of
   $\psi=w+q(v_{\mathrm{num}}-\mu v_{\mathrm{den}})-\sum_i s_i\tilde a_i$ away from the origin
   implies $w>0$ there.
3. **Express the SOS conditions in matrix form (code §§6 and 9).** Choose a monomial vector $z$ and
   write each polynomial as $z^\mathsf{T}Mz$. `polynomial_gram` constructs a matrix that matches the
   polynomial coefficients. `gram_kernel` constructs the free component $L(\alpha)$, which can vary
   the Gram matrix while preserving those coefficients. `product_embedding` maps the product basis
   to the common basis.
4. **Solve the GEVP and check the candidate (code §§2 and 5).** With $e=-\mu/(1+\lambda\mu)$, the
   residual condition becomes $U_1+eU_2\succ0$. The matrix $U_1$ combines the Gram matrices for $w$,
   $qv_{\mathrm{num}}$, and $-\sum_i s_i\tilde a_i$, together with $L(\alpha)$, and
   $U_2=H^\mathsf{T}(Q\otimes\operatorname{Gram}(\tilde v))H$. The code requires $Q$, each $S_i$,
   and $U_2$ to be positive definite, then uses `gevp` to minimize $e$ and increase $\mu$.
   After solving, it reconstructs the matrices, checks their smallest eigenvalues, and verifies
   $0<\mu<\texttt{cap}$. For an accepted candidate, `result.status` is `numerically_feasible`.
   The fields `residual_margin` and `cap_margin` report the smallest residual eigenvalue and the
   gap to the upper limit on the level, respectively.

#### 1.3.2 `vertex`

In the lifted coordinates $(\theta_1,\theta_1^2,\theta_2,\xi_1,\xi_2)$, code §3 encloses the
original uncertainty set in the convex hull of 44 vertices. For a fixed state, the decrease
polynomial is affine in these coordinates, so positivity at every vertex implies positivity
throughout the convex hull.

At each vertex, the uncertainty is fixed and the decrease condition is checked using state-only
Gram matrices. The code reuses a Gram solution from the preceding vertex when it also passes the
eigenvalue checks at the current vertex. If every vertex yields an accepted level, the code returns
the smallest of those levels as the common $\mu$.

### 1.4 Implementation choices

1. **Monomial and SMR bases.** Applying the convention in Eq. (37) that excludes state degrees 0
   and 1 to the residual basis would give a Gram polynomial with a minimum state degree of 4.
   We used monomials of state degree at least 1 for $q$ and the residual to represent the $x_1^2$
   term in $w$ (coefficient 16). The basis for $\tilde v$ starts at degree 0 to represent the
   constant term $\tilde v(0)=2$. The basis for each $s_i$ is $[x_1,x_2]$. The uncertainty monomials
   in the state–uncertainty product basis are $1,\theta_1,\theta_2,\xi_1,\xi_2$.
2. **Quadratic bounds on the remainder coefficients.** With the linear endpoint constraints in
   Eq. (17), the residual Gram matrix entry corresponding to $x_1^2\xi_i^2$ was $2eQ_{jj}$,
   which is negative for $e<0$. We therefore added an SOS multiplier for the quadratic
   inequality $(\xi_i-\underline{\tau}_i)(\overline{\tau}_i-\xi_i)\ge0$.
3. **Clearing the common denominator.** Following Eq. (25), `solve` uses the square of the common
   denominator in $w=-v_{\mathrm{den}}^2(d_1d_2)^2\dot V_1$. In `vertex` mode, using a single factor
   lowers the state degree by four. Both forms preserve the sign of the decrease condition because
   the common denominator is positive.
4. **Computing the remainder intervals.** We bound the coordinate projections of the sublevel set
   at `cap` using interval arithmetic with outward rounding, then use those coordinate bounds
   to compute the sine and exponential remainder intervals.

### 1.5 Sections of the MATLAB file

| Code section | Purpose |
| --- | --- |
| §1 Entry point and mode selection | Reads the options and runs the selected mode. |
| §2 GEVP assembly and solution checks | `solve_gram_model` solves the GEVP and checks the smallest eigenvalues and the level bounds. |
| §3 Uncertainty vertices and vertex-wise GEVPs | `solve_vertices` constructs the vertices and finds a level common to all of them. |
| §4 Checks against Table I and the decrease condition | `paper` and `target` check the coefficients supported by the published basis and the decrease condition at test points. |
| §5 LMI Lab matrix assembly and reconstruction | Registers matrix terms for polynomial products and reconstructs them after solving. |
| §6 Model construction | `build_model` selects the monomial bases and prepares the Gram matrix data. |
| §7 Equations of motion and polynomial decrease condition | Builds the decrease polynomial and uncertainty constraints from the ODE and $V_1$. |
| §8 Sparse polynomial operations and evaluation | Adds, multiplies, differentiates, and evaluates polynomials stored as exponents and coefficients. |
| §9 Monomial bases and Gram coefficient matching | Maps monomial coefficients to Gram matrix entries and constructs the free components that preserve the coefficients. |
| §10 Coordinate bounds for the sublevel set | `project_sublevel` encloses the coordinate projections of $V_1\le\texttt{cap}$ in intervals. |
| §11 Taylor remainder bounds and outward rounding | Bounds the derivative ranges and rounds the remainder coefficient bounds outward. |

## 2. System, computational settings, and reproduction results

### 2.1 Reference and reproduction target

- **Reference** — Dongkun Han and Matthias Althoff, “On Estimating the Robust Domain of
  Attraction for Uncertain Non-Polynomial Systems: An LMI Approach.”
- **Example** — Section IV (“An Illustrative Example”) estimates the robust domain of attraction
  of a two-dimensional nonpolynomial system by computing lower bounds $\mu_k$ on the largest
  sublevel-set level that satisfies the Lyapunov decrease condition.
- **Reproduction target** — Use MATLAB LMI Lab's `gevp` to reproduce the Table I lower bounds
  $\mu_k=0.784,\ 1.142,\ 1.307,\ 1.327,\ 1.348$ for $k=1,2,3,4,5$, respectively.

### 2.2 System in Section IV

The published two-dimensional nonpolynomial system is given by

$$
\dot{x}_1 = \frac{x_2 - \theta_1^2 x_1}{2 + x_1^2} - \theta_2 x_1^2 - 5 x_2^3 - \sin(x_1)
$$

$$
\dot{x}_2 = 1 - \frac{2 \theta_2 x_2 - 4 x_1^3}{1 + x_2^2} - 5 \theta_1 x_2 - e^{x_2}
$$

Following the published equations of motion, we use $-\sin(x_1)$ in the first equation. In the
decomposition in Eq. (1), we set $\zeta_1=\sin(x_1)$ and $\zeta_2=1-e^{x_2}$, with $g_1=-1$
and $g_2=1$. The uncertainty set is

$$
\Theta = \{\theta \in \mathbb{R}^2 \mid 0 \le \theta_1 \le 1,\ 0.5 \le \theta_2 \le 2,\ \theta_1^2 + \theta_2^2 \le 3\}.
$$

### 2.3 Interpretation of Eq. (55)

We interpret the unsubscripted term $-2x^2$ in the denominator of Eq. (55) as $-2x_2$ (the default,
`linear_x2`). Completing the square gives the strictly positive denominator
$2(x_1+1/4)^2+4(x_2-1/4)^2+13/8>0$. The `quadratic_x2` option uses $-2x_2^2$ for comparison.

### 2.4 Computational settings relevant to Table I

1. **Remainder bounds and updates.** The remainder intervals in Eq. (8) depend on the state
   intervals. Example 2 uses a quadratic Lyapunov function $v=x^2+y^2$. For the rational
   Lyapunov function $v_1$ in Section IV, we computed the bounds using the procedure in §1.4.
   In `solve` mode, the remainder intervals computed at `cap` are held fixed during the solve.
2. **Monomial bases and uncertainty constraints.** We constructed the GEVP using the bases in
   §1.4. In `solve` mode, we also assign SOS multipliers to the quadratic inequalities that
   describe the remainder intervals. In `vertex` mode, we enclose the uncertainty set in the
   convex hull of the constructed vertices.
3. **GEVP and solver settings.** The default is $\lambda=0.1$, and `solve` passes
   `[1e-3, 100, 0, 0, 0]` to `gevp`. To keep the candidate within the region where the
   remainder bounds apply, we impose $e>-\texttt{cap}/(1+\lambda\texttt{cap})$, which corresponds
   to $\mu<\texttt{cap}$. See §1.3.1 for the numerical checks after solving.

### 2.5 Results and comparison with Table I

#### 2.5.1 Model dimensions ($k=1$, `cap=1.348`, $\lambda=0.1$)

- The Gram matrix dimensions are 220 for the residual, 135 for $q$, and 2 for each $s_i$.
- The model has 31,273 scalar decision variables.
- The coefficient of $x_1^2$ in $w$ is 16 when the uncertainty variables are zero, and $\tilde v(0)=2$.

<a name="check-the-table-i-target-target"></a>

#### 2.5.2 Pointwise evaluation using the original equations of motion

In `target` mode, we used the ODE in §2.2 and the denominator interpretation in §2.3 to
evaluate a point in the sublevel set corresponding to $\mu_1=0.784$ in Table I.

- The state is $x=(-0.46,-0.18)$, the uncertainty parameters are $\theta=(0.01,1.73)$, and the
  remainder coefficients are approximately $(0.1517,-0.9426)$.
- The values are $V_1=0.1153654925$ and $\dot V_1\approx0.0022460833>0$.

Under these settings, strict decrease throughout the sublevel set away from the origin requires
$\mu$ to be below $V_1(x)$ at this point, as recorded in `necessary_mu_upper`.

The `paper` mode also evaluates $V_1$ and $\dot V_1$ at the same point using the original
equations of motion. The following example uses the defaults `cap=1.348`, `lambda=0.1`,
`sign_convention='ode_consistent'`, and `denominator_term='linear_x2'`.

```matlab
opts = struct('k', 1);
r = han_section_iv_gevp(opts, 'paper');
disp(r.target)
```

We also found that $V_1(x)\le0.784$ and $\dot V_1>0$ at $x=(1.5,-1)$ and $\theta=(0.01,1.73)$
under both denominator settings in §2.3.

#### 2.5.3 Result in `vertex` mode

With `k=1` and `cap=0.0972`, the `vertex` mode in MATLAB R2023a returned
$\mu=0.09702201117$. The residual matrices passed the eigenvalue checks at all 44 vertices.
The smallest residual eigenvalue across the vertices was approximately $1.01\times10^{-4}$.

## 3. Additional notes

Sections 2.2–2.3 document the equations of motion used in the implementation and the interpretation
of Eq. (55). Section 2.5.2 gives pointwise evaluations using the original equations and an example
command.

---

*This README describes the implementation in `han_section_iv_gevp.m`. Equation numbers refer
to the original paper unless otherwise indicated.*
