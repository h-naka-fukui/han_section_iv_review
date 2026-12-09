# Questions for the Authors

We are trying to reproduce the results reported in Table I for the example in Section IV of your 2016 paper.
If you still have any MATLAB scripts, configuration files, or solver outputs from those runs,
would you be willing to share any of them? [Section IV and Table I](https://archive.air.cit.tum.de/Main/Publications/dongkun16c.pdf#page=7)

## Computational settings for Table I

1. **Taylor expansions and remainder bounds (Eqs. (5)–(8) and (17)).**
   What state ranges and lower and upper bounds on $\xi_1$ and $\xi_2$ did you use for each $k$,
   and how did you compute them? The numerical values for $k=1$ and $k=5$ would be especially helpful.
   If you used coordinate projections, what reference level and projection method did you use?
   If you updated the remainder intervals, what were the initial bounds and how did you update them?

2. **Monomial bases and Gram matrices for the sum-of-squares (SOS) and square matrix
   representation (SMR) formulations (Eqs. (37)–(40), (46), and (50)–(51)).**
   Which monomial bases did you use for $q$, $s_i$, the equality multipliers $r_i$ (if any), the
   residual polynomial, and $\tilde v$? Could you specify the degree ranges in the state and uncertainty
   variables, including whether the bases contained constant and linear monomials? How did you represent
   the terms of $w$ that are quadratic in the state? We would also appreciate any basis reduction rules
   you used, the block structure and dimensions of the Gram matrices, and the number of decision variables.

3. **Generalized eigenvalue problem (GEVP) formulation and search ranges (Eqs. (42), (48), and (49)).**
   What value of $\lambda$ and what search range for $e$ or $\mu$ did you use?
   What constraints kept the candidate level within the region where the remainder bounds were valid?
   How did you solve the problem for each $k$? If you checked feasibility at fixed levels, used bisection,
   or reused solutions from the preceding value of $k$, could you describe the corresponding settings?

4. **Constraints on the uncertainty set and remainder intervals (Eqs. (17), (24), and (39)).**
   How did you handle $\theta_1$, $\theta_2$, $\xi_1$, and $\xi_2$, and which inequalities
   and multipliers did you use? How did you incorporate any linear endpoint constraints or quadratic
   inequalities for the remainder intervals? If you split any intervals, introduced a separate
   variable for $\theta_1^2$, enclosed the uncertainty set in a convex hull, or used a vertex-based
   formulation, could you describe how you did so?

5. **Decrease polynomial and the region on which decrease was imposed (Eqs. (14)–(16), (24), and (25)).**
   How did you construct $w$, and how many factors of the common denominator $D=(2+x_1^2)(1+x_2^2)$
   did you use? How did you choose the state region $\mathcal D$ on which you imposed the decrease
   condition and any additional state constraints on the sublevel set? If you imposed an explicit
   decrease margin, could you specify its term and coefficient?

6. **Solver settings and numerical results.**
   Which toolboxes, solvers, functions, and options did you use in MATLAB R2014a? Could you share
   the initial values, tolerances, iteration limits, any scaling of state variables or matrices,
   and any numerical margins used to enforce positive definiteness? If you used minimum eigenvalues or
   residuals to decide whether to accept a solution, what criteria did you apply? Could you also share
   the unrounded values of $e$ and $\mu_k$ and clarify which steps were included in the computation
   times reported in Table I?

7. **Verification of Theorem 3 and preparation of Fig. 2.**
   Could you share the unrounded verification point and its corresponding parameter values, the order
   of their components, the sign convention for the remainder coefficients, and the value of $k$?
   How did you find the verification point? Which vector field did you use to check $\dot v_1=0$,
   and how did you check the null-space condition in Eq. (52)? How did you choose the parameters
   for the dashed curves in Fig. 2, and under what conditions did you obtain the level $1.273$ for $v_2$?

## Equations of motion and pointwise comparison

In our reproduction attempt, we used $-\sin(x_1)$ in the first equation, as shown in the
equations of motion in Section IV. We interpreted the unsubscripted term $-2x^2$ in the denominator
of Eq. (55) as $-2x_2$.

To help us compare our implementation with yours, could you share the right-hand sides of the
equations of motion used for Table I and the expressions for the numerator and denominator of
the rational Lyapunov function $V_1$? The corresponding MATLAB code would also be helpful.

Under the settings described above, we obtain $V_1(x)\approx0.5045$ and
$\dot V_1(x,\theta)\approx2.2305$ at $x=(1.5,-1)$ and $\theta=(0.01,1.73)$.
Could you share the corresponding values from the original model, if available?
[Pointwise checks in our implementation](Han_GEVP_MATLAB/README.md#check-the-table-i-target-target)
