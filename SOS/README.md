# Vertex-wise SOS analysis of Han and Althoff's Section IV example in Python

> The MATLAB implementation has yet to reproduce the values reported in Table I of Han and Althoff's
> Section IV. The Python implementation checks sum-of-squares (SOS) conditions at each uncertainty
> vertex for each candidate level.
> [Section IV and Table I of the original paper](https://mediatum.ub.tum.de/doc/1379699/document.pdf#page=7)

---

## 1. Implementation overview

The code fixes the rational Lyapunov function $V_1=v_{\mathrm{num}}/v_{\mathrm{den}}$ from Section IV
and expands the sublevel set $S_c=\{x:V_1(x)\le c\}$. If $\dot V_1<0$ at every nonzero point in the
set for all admissible parameters, the set is an inner approximation of the robust domain of
attraction (RDA). For each fixed candidate $c$, the code checks the decrease condition at every
vertex of a polytope enclosing the uncertainty set.

### 1.1 Inputs, outputs, and modes

The entry point is `main` in code §8. Supply the path to the output JSON file.
See §2.6 for example commands and the software versions used. [fixed_sos_section_iv.py](fixed_sos_section_iv.py)

| Mode | How to run | JSON output |
| --- | --- | --- |
| Level search (default) | Omit `--probe-level` | `best` contains the result for the largest accepted level, and `checks` records every trial. If no trial is accepted, `best` is `null`. |
| Fixed-level check | Pass `--probe-level c` | `level` is the requested level and `accepted` indicates whether it passed. `screen` records the preliminary check. If those stages run, `tests` records the vertex results and `audit` records the independent checks. |

| Setting | Purpose | Default |
| --- | --- | --- |
| `output` | Path to the output JSON file | Required |
| `--budget` | Time budget for the run, in seconds | `180` |
| `--probe-level` | Positive level $c$ to check | Search if omitted |
| `K` | Taylor truncation order | `5` |
| `C_LIMIT` | Starting level for the search | `1.348` |
| `MARGIN` | Decrease margin coefficient for the system after clearing denominators | `1e-6` |
| `LAMBDA` | Positive coefficient used to convert a fixed level to $e$ | `0.1` |

`K`, `C_LIMIT`, and `MARGIN` are set in the entry script. `LAMBDA` is in the shared
configuration. On normal completion, the exit code is `0` if a result was accepted and `2`
otherwise. [Entry script](fixed_sos_section_iv.py) · [Shared configuration](modules/config.py)

### 1.2 Notation and correspondence with the paper

| Symbol | Meaning in this implementation | Correspondence with the paper |
| --- | --- | --- |
| $v_{\mathrm{num}},v_{\mathrm{den}}$ (`N0`, `DEN`) | Numerator and denominator of the fixed $V_1=v_{\mathrm{num}}/v_{\mathrm{den}}$ | Eq. (55), with the interpretation in §2.3 |
| $\xi_1,\xi_2$ | Lagrange remainder coefficients for $\sin x_1$ and $1-e^{x_2}$ | Eqs. (5), (8), (17) |
| $c$ | Level of the sublevel set $S_c=\{x:V_1(x)\le c\}$ | Corresponds to $\mu$ in Eq. (48) |
| $D,F_j$ | Common denominator $D=(2+x_1^2)(1+x_2^2)$ and the polynomial vector field at vertex $j$ after multiplication by $D$ | Eqs. (16), (25), with the denominator treatment in §1.4 |
| $q_j$ | SOS multiplier at vertex $j$ that depends only on the state $x$ | Corresponds to $q$ in Eqs. (24), (39) |
| $\tilde v,\lambda,e$ | $\tilde v=v_{\mathrm{den}}+\lambda v_{\mathrm{num}}$, $\lambda=0.1$, and $e=-c/(1+\lambda c)$ | Eqs. (42), (48) |

For each fixed candidate $c$, the code solves the coefficient-matching conditions that require
both $q_j$ and the following residual polynomial to be SOS at every vertex.

$$
-v_{\mathrm{den}}^2\bigl(\nabla V_1^\top F_j+10^{-6}\lVert x\rVert^2\bigr)
+ q_j(x)\,\frac{v_{\mathrm{num}}-c\,v_{\mathrm{den}}}{1+\lambda c}.
$$

Substituting $e$ gives $v_{\mathrm{num}}+e\tilde v=(v_{\mathrm{num}}-c\,v_{\mathrm{den}})/(1+\lambda c)$.
On $S_c$, the term with $q_j$ is nonpositive, so nonnegativity of the residual implies
$\nabla V_1^\top F_j\le-10^{-6}\lVert x\rVert^2$. For a fixed state, the vector field after clearing
denominators is affine in $(\theta_1,\theta_1^2,\theta_2,\xi_1,\xi_2)$. The inequality therefore
holds throughout the convex hull of the vertices. For the original ODE, this yields
$\dot V_1\le-10^{-6}\lVert x\rVert^2/D$.
[Vertex-wise SOS constraints](modules/vertex_sos.py) · [Shared SDP solver](modules/mosek_sdp.py)

### 1.3 Solution procedure

#### 1.3.1 Checking a fixed level

1. **Screen the candidate using the original ODE (code §§2, 3, and 6).** Solve a quartic equation
   along each direction to find the positive radii at which $V_1=c$, then sample states in the
   interior and on the boundary of $S_c$. Evaluate $\dot V_1/\lVert x\rVert^2$ using state samples
   along 256 directions and 49 parameter samples in $\Theta$. A candidate proceeds to the
   vertex-wise SDPs if the sampled maximum is below $-10^{-7}$.
2. **Bound the Taylor remainders (code §§4 and 5).** Add $\xi_i x_i^6/6!$ to the fifth-order
   expansion about the origin. Bound the sine remainder coefficient $\xi_1$ by $[-1,1]$. For the
   exponential term, use interval evaluation to enclose the $x_2$ coordinates of $S_c$ in
   $[\ell_2,u_2]$, then round the bounds of
   $[-\exp(\max(0,u_2)),-\exp(\min(0,\ell_2))]$ outward to enclose $\xi_2$. The radial samples
   provide initial guesses for the coordinate bounds, and interval evaluation rules out points
   beyond those bounds.
3. **Construct the uncertainty vertices (code §5).** Split the range of $\theta_1$ into $[0,0.5]$
   and $[0.5,1]$. On each interval $[a,b]$, enclose the curve $(\theta_1,\theta_1^2)$ between the
   two endpoint tangents and the chord. Enlarge the range of $\theta_2$ to
   $[0.5,\sqrt{3-a^2}]$. Combine the 11 distinct parameter vertices with the four endpoint
   combinations for $\xi_1,\xi_2$ to obtain 44 vertices.
4. **Solve an SDP at each vertex (code §7).** Substitute the uncertainty values at the vertex
   and express the decrease polynomial in monomials of the scaled state. `build_certificate_data`
   selects the multiplier and residual bases, and `check_feasibility` passes the coefficient
   equalities and positive semidefinite Gram matrix constraints to MOSEK Fusion. Check
   feasibility at the same $c$ for every vertex.
5. **Check the result independently (code §§3, 6, and 7).** If all vertex problems are feasible,
   recheck the candidate using state samples from 1,024 different directions and a grid, together
   with 143 parameter samples. Accept it if the independent check passes, the relative difference
   between the area estimates from 4,096 and 8,192 directions is below 0.2%, and the run stays
   within its time budget.
   [Entry script](fixed_sos_section_iv.py) · [Vertex-wise SOS conditions](modules/vertex_sos.py)

#### 1.3.2 Level search

`search_level` starts at $c=1.348$ and multiplies $c$ by 0.72 at each step until it finds an
accepted level, with a lower limit of $0.035$. It then makes at most 10 midpoint trials between
the accepted level and a higher level that was not accepted. The search stops when the interval
width falls below $0.0005$ or the time budget is reached. Trials with status `UNKNOWN` can also
supply the upper endpoint. `best` records the largest level accepted during the search.
[Level search implementation](fixed_sos_section_iv.py)

### 1.4 Implementation choices

We used the published ODE and uncertainty set $\Theta$ in §2.2 and interpreted Eq. (55) as
described in §2.3 to obtain $V_1$. To compare with the $k=5$ calculation in Table I, we used a
fifth-order Taylor expansion and started the search at $\mu_5=1.348$.

| Item | Python settings | Rationale |
| --- | --- | --- |
| Level search | Fix the coefficients of $V_1$. For each candidate $c$, set $e=-c/(1+0.1c)$ and check SDP feasibility. | Fixing $e$ makes its product with the SOS multiplier linear in the Gram matrix entries. The outer search adjusts $c$ based on the outcome of each check. |
| Taylor remainder intervals | Use $[-1,1]$ for $\xi_1$. Bound $\xi_2$ by evaluating $-\exp$ on an interval containing the $x_2$ coordinates of $S_c$ and zero, with outward rounding. | The range of the exponential derivative depends on the state interval. Recomputing the bounds for each candidate allows them to tighten as the coordinate range shrinks. |
| Monomial bases | Use state degrees 1–6 for the multiplier and 1–8 for the residual. The Gram matrices have dimensions 27 and 44, with 150 coefficient equalities per vertex. | Degree-one monomials allow the Gram representation to include the quadratic terms of the residual. The multiplier can have degree 12, so its product with the degree-four $v_{\mathrm{num}}$ or $\tilde v$ can have degree 16. The residual basis therefore includes monomials through degree 8. The code checks that all required monomials are representable before solving. |

#### 1.4.1 Why the vertex checks suffice

At a fixed state, the Taylor vector field $F$ after clearing denominators is affine in the lifted
coordinates $p=(\theta_1,\theta_1^2,\theta_2,\xi_1,\xi_2)$. If $p$ is a convex combination
$p=\sum_j\alpha_j p^{(j)}$, with $\alpha_j\ge0$ and $\sum_j\alpha_j=1$, then $\nabla V_1^\top F$
is the weighted average of the values $\nabla V_1^\top F_j$ with the same weights. Imposing the
same decrease condition at every vertex therefore ensures it holds for the original admissible
parameters and remainder coefficients in the convex hull.

The construction splits the range of $\theta_1$ into two intervals and bounds $\theta_1^2$ on
each using the endpoint tangents and the chord. The disk constraint gives an upper bound on
$\theta_2$ for each interval. Combining the 11 distinct parameter vertices with the four
remainder endpoint combinations gives 44 vertices. Substituting the uncertainty values at each
vertex gives 44 separate SDPs in the state variables for checking a candidate level.
[Vertex construction and substitution](fixed_sos_section_iv.py) · [Vertex-wise SOS conditions](modules/vertex_sos.py)

#### 1.4.2 Why one factor of the common denominator suffices

Let $f_{\mathrm{T}}$ denote the vector field after Taylor expansion. Multiplying both ODE
components by the common denominator $D=(2+x_1^2)(1+x_2^2)$ gives the polynomial vector field
$F=D f_{\mathrm{T}}$. The gradient of the rational Lyapunov function has denominator
$v_{\mathrm{den}}^2$, so the derivative $\dot V_{1,\mathrm{T}}=\nabla V_1^\top f_{\mathrm{T}}$ satisfies

$$
-v_{\mathrm{den}}^2D\,\dot V_{1,\mathrm{T}}
=\bigl(v_{\mathrm{num}}\nabla v_{\mathrm{den}}
       -v_{\mathrm{den}}\nabla v_{\mathrm{num}}\bigr)^\top F.
$$

The right-hand side is a polynomial. Since $v_{\mathrm{den}}^2D>0$, its positivity is equivalent
to $\dot V_{1,\mathrm{T}}<0$. Its state degree is four lower than that of the form using
$v_{\mathrm{den}}^2D^2$ in Eq. (25), which reduces the degree of the SOS problem.

To impose strict decrease away from the origin, we require
$\nabla V_1^\top F_j\le-10^{-6}\lVert x\rVert^2$ at each vertex. In the SDP with scaled
coordinates $x_i=\sigma_i z_i$, we use $\lVert x\rVert^2=\sum_i\sigma_i^2z_i^2$ to preserve the
margin in the original coordinates.
[Polynomial form of the ODE](modules/han_example.py) · [Construction of the decrease polynomial](modules/vertex_sos.py)

We used the same uncertainty vertices, basis degrees, and MOSEK settings in a comparison of the
fixed function in Eq. (55) with a Lyapunov function whose quartic numerator terms were optimized.

### 1.5 Python files and code sections

The entry script is `fixed_sos_section_iv.py` in `SOS/`. The supporting modules are in `modules/`.

| Entry script section | Purpose |
| --- | --- |
| §1 Model and solver settings | Defines the fixed $V_1$, Taylor order $k$, decrease margin, and starting level. |
| §2 Pointwise evaluation of the original ODE and Lyapunov function | `exact_rhs` and `lyapunov` evaluate $\dot x$, $V_1$, and $\nabla V_1$ at state samples. |
| §3 Directional boundaries and numerical area integration | Computes the boundary radii along each direction and integrates the area of the sublevel set numerically. |
| §4 Bounds on the sublevel set's $x_2$ coordinates | `project_y` excludes boxes using interval evaluation and returns the coordinate bounds used for the Taylor remainder. |
| §5 Uncertainty vertices and SOS inputs | `lifted_vertices` and `vertex_spec` combine the parameter vertices with the remainder endpoints and construct the vector field at each vertex. |
| §6 Sample-based checks using the original ODE | `screen` checks the decrease condition at state and parameter samples. |
| §7 Fixed-level acceptance and level search | `certify` checks a candidate and `search_level` selects the next candidate. |
| §8 Command-line arguments and JSON output | Reads the selected mode and time budget and saves the trial results. |

| Supporting file | Purpose |
| --- | --- |
| [han_example.py](modules/han_example.py) | Constructs the Taylor polynomials and remainders for the ODE and defines the numerator and denominator in Eq. (55). |
| [coordinate_projection.py](modules/coordinate_projection.py) | Provides interval arithmetic with outward rounding and subdivision of state boxes. |
| [vertex_sos.py](modules/vertex_sos.py) | Builds the decrease polynomial and monomial bases at each vertex. |
| [mosek_sdp.py](modules/mosek_sdp.py) | Matches polynomial coefficients to Gram matrix entries and checks feasibility for a fixed $e$. |
| [config.py](modules/config.py), [monomial_basis.py](modules/monomial_basis.py), and [poly_dict.py](modules/poly_dict.py) | Provide shared solver settings, monomial bases, and sparse polynomial operations, respectively. |

## 2. System, computational settings, and reproduction results

### 2.1 Reference and published values

The example is from Section IV of Dongkun Han and Matthias Althoff, “On Estimating the Robust
Domain of Attraction for Uncertain Non-Polynomial Systems: An LMI Approach,” IEEE CDC 2016.
Table I gives $\mu_k=0.784,\ 1.142,\ 1.307,\ 1.327,\ 1.348$ for $k=1,\ldots,5$, respectively.
The Python search starts at the published $k=5$ level $\mu_5=1.348$. We checked the decrease
condition for the original ODE at the Table I levels $\mu_5=1.348$ and $\mu_1=0.784$.
[Section IV and Table I of the original paper](https://mediatum.ub.tum.de/doc/1379699/document.pdf#page=7)

### 2.2 System in Section IV

$$
\begin{aligned}
\dot x_1 &= \frac{x_2-\theta_1^2x_1}{2+x_1^2}-\theta_2x_1^2-5x_2^3-\sin x_1,\\
\dot x_2 &= \frac{4x_1^3-2\theta_2x_2}{1+x_2^2}-5\theta_1x_2+1-e^{x_2},\\
\Theta &= \{\theta\in\mathbb R^2:\ 0\leq\theta_1\leq1,\; 0.5\leq\theta_2\leq2,\; \theta_1^2+\theta_2^2\leq3\}.
\end{aligned}
$$

We set $\zeta_1=\sin x_1$ and $\zeta_2=1-e^{x_2}$ and use $g_1=-1$ and $g_2=1$ to match
the ODE above. This corresponds to `ode_consistent` in the code.
[Polynomial form of the ODE](modules/han_example.py)

### 2.3 Interpretation of Eq. (55)

We interpret the unsubscripted term $-2x^2$ in the denominator of Eq. (55) as $-2x_2$.
Under this interpretation, the fixed rational Lyapunov function is

$$
V_1(x)=\frac{v_{\mathrm{num}}(x)}{v_{\mathrm{den}}(x)}
=\frac{x_1^2+x_2^2+x_1^4-x_1^2x_2^2+x_2^4}
       {2+x_1-2x_2+2x_1^2+4x_2^2}.
$$

Completing the square gives the strictly positive denominator
$2(x_1+1/4)^2+4(x_2-1/4)^2+13/8>0$, so we represent $S_c$ by
$v_{\mathrm{num}}-c\,v_{\mathrm{den}}\le0$. At the point $(-2.309,-2.863)$ used for verification
in the paper, this implementation gives $V_1\approx1.3391$.
[Model implementation](modules/han_example.py) · [Numerical check of the denominator](../../../tools/audit_han_section_iv_reference.py)

### 2.4 Numerical settings and acceptance criteria

| Item | Python settings |
| --- | --- |
| MOSEK settings | Use one thread and set both primal and dual feasibility tolerances to $10^{-8}$. The diagonal relaxation for the residual Gram matrix is $0$. |
| Time budget | Allow up to 3 seconds per vertex, capped by the time remaining in the run. The default overall budget is 180 seconds. |
| Candidate acceptance | Within the time budget, require feasibility at all 44 vertices, a maximum $\dot V_1/\lVert x\rVert^2$ below $-10^{-7}$ on the independent samples from the original ODE, and a relative difference between the area estimates below 0.2%. |

[Entry script and settings](fixed_sos_section_iv.py)

### 2.5 Results and comparison with Table I

The preliminary check using the original ODE rejected the starting level $c=1.348$, so the
search lowered the level as described in §1.3.2. The largest trial level that met the acceptance
criteria was $c=0.1065222263$. Section 2.5.2 gives a pointwise evaluation using the original
ODE and the $V_1$ defined in §2.3.

#### 2.5.1 Accepted vertex-wise SOS result

| Quantity | Recorded search result |
| --- | ---: |
| Largest accepted level $c$ | 0.1065222263 |
| Area (numerical integration over 4,096 directions) | 0.8408959757 |
| Vertices with feasible SDPs | 44 / 44 |
| Enclosure of $x_2$ (rounded for display) | $[-0.70,0.50]$ |
| Enclosure of the exponential remainder coefficient $\xi_2$ (rounded for display) | $[-1.6487212707,-0.4965853038]$ |
| Independent sample check using the original ODE | 7,377 state samples × 143 parameter samples |
| Maximum $\dot V_1/\lVert x\rVert^2$ over the independent samples | −0.0246489011 |
| Measured search time | 56.9 s |

In the recorded search, $c=1.348$ and $c=0.1162828904$ failed the preliminary check.
The candidate $c=0.1068180040$ passed the preliminary check, then received a MOSEK status of
`UNKNOWN` at the 15th vertex and was recorded as unaccepted. We reran the search and confirmed
that the accepted level, area, feasibility at all 44 vertices, and independent sample checks
matched the recorded results.
[Recorded results in `comparison.han` and `comparison.han_checks`](../../../reports/data/han_section_iv_20261119.json.gz)

#### 2.5.2 Pointwise evaluation using the original equations of motion

Evaluating the ODE in §2.2 and $V_1$ from §2.3 at $x=(-0.46,-0.18)$ and $\theta=(0.01,1.73)$ gives

| Quantity | Value |
| --- | ---: |
| $\theta_1^2+\theta_2^2$ | $2.993<3$ (both parameters also meet their individual bounds) |
| $V_1(x)$ | $0.1153654925$ |
| $\dot V_1(x,\theta)$ (original ODE) | $0.0022460833>0$ |

This point lies in both sublevel sets corresponding to $\mu_1=0.784$ and $\mu_5=1.348$ in Table I.
For the ODE and $V_1$ used here, strict decrease at every nonzero point in the sublevel set for
all admissible parameters requires the level to be below $V_1(x)$ at this point.

Run the following command from the directory containing this README to evaluate $V_1$ and
$\dot V_1$ directly using the sine and exponential terms in the published ODE.

```bash
python -B - <<'PY'
import numpy as np

from fixed_sos_section_iv import N0, QUARTIC_EXP, exact_rhs, lyapunov

states = np.array([[-0.46, -0.18]])
theta = (0.01, 1.73)
coefficients = np.array([[N0.get(exp, 0.0) for exp in QUARTIC_EXP]])
values, gradients = lyapunov(states, coefficients)
vdot = gradients[0, 0] @ exact_rhs(states, theta)[0]
print(f"V_1 = {values[0, 0]:.10f}, Vdot_1 = {vdot:.10f}")
PY
```

### 2.6 Running the code

The code requires Python 3.11, NumPy, SciPy, and MOSEK Fusion with a configured license. Run the
commands below from the directory containing this README. The recorded results used Python
3.11.18, NumPy 2.3.4, SciPy 1.16.2, and MOSEK 11.1.2.

~~~bash
out_dir=$(mktemp -d)
python -B fixed_sos_section_iv.py "$out_dir/sos_search.json" --budget 180
python -B fixed_sos_section_iv.py "$out_dir/sos_probe.json" \
  --probe-level 0.10652222630429978 --budget 180
~~~

In a search result's `best` entry or an accepted fixed-level result, `area` gives the area,
`tests` contains the solver results for all vertices, and `audit` contains the independent check.
For a search, `checks` lists all trials in the order they ran.

## 3. Additional notes

Sections 2.2–2.3 document the equations of motion and the interpretation of Eq. (55).
Section 2.5.2 shows how to evaluate the original equations at a test point. Sections 1.4, 2.4,
and 2.6 describe the vertex-wise SOS formulation, solver settings, and commands.
