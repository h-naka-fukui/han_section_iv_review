function [result, model] = han_section_iv_gevp(input, mode, target_mu)
%HAN_SECTION_IV_GEVP Formulate and solve the Section IV example from Han and Althoff.
%% Overview
% Purpose and outputs
%   Fix the rational Lyapunov function V_1 = vnum/vden from Section IV and expand its
%   sublevel set {x : V_1(x) <= μ}. If Vdot_1 < 0 at every nonzero point in the set
%   for all admissible parameters, the set is an inner approximation of the robust domain of attraction.
%   In 'solve' and 'vertex' modes, result.mu holds a level that passed the eigenvalue checks.
%   result holds mode-specific results and diagnostics. model holds the Gram matrices and bases.
%   In 'paper' mode, model holds the polynomials used for pointwise evaluation.
%
% Inputs and modes
%   input is an options structure. k is the Taylor truncation order (1–5), cap is the
%   reference level for the remainder bounds, and lambda is the GEVP change-of-variables coefficient.
%   sign_convention selects the sign of the sine term, and denominator_term selects the interpretation of Eq. (55).
%   Defaults are k=5, cap=1.348, lambda=0.1, 'ode_consistent', and 'linear_x2'.
%   'inspect'  Build the bases and Gram matrices and report matrix dimensions, decision variable counts, and remainder intervals (default).
%   'solve'    Solve the GEVP corresponding to Eq. (49), with state and uncertainty variables treated jointly.
%   'vertex'   Check a state-only decrease condition at each vertex of a polytope enclosing the uncertainty set.
%   'paper'    Check which coefficients the published basis can represent and check decrease at a test point for the specified level.
%   'target'   Use a scalar GEVP to check a necessary condition at the k=1 test point for the specified level.
%   If target_mu is omitted, 'paper' uses the Table I value for the selected k,
%   and 'target' uses 0.784, the published value for k=1. LMI Lab is required in 'solve', 'vertex', and 'target' modes.
%
% Solution procedure in 'solve' mode
%   1. Bound the Taylor remainders (§§7, 10, and 11). Use box subdivision and outward
%      rounding to bound the coordinate projections of V_1 <= cap. Write the remainder
%      of sin(x1) or 1-exp(x2) as ξ_i*x_i^(k+1)/(k+1)! and bound ξ_i by the range of the
%      (k+1)st derivative on that interval. Reuse these bounds for all candidates with μ < cap.
%   2. Express the decrease condition as a polynomial inequality (§7). Substitute the
%      Taylor polynomials and remainders into the ODE, clear the positive denominator factors,
%      and reverse the sign so Vdot_1 < 0 corresponds to w > 0. Write the constraints on θ
%      and ξ as a_i >= 0 and impose positivity of ψ = w + q*(vnum - μ*vden) - sum_i(s_i*a_i).
%      With nonnegative SOS multipliers q and s_i, the multiplier terms are nonpositive
%      wherever V_1 <= μ and a_i >= 0. Thus ψ > 0 away from the origin implies w > 0 there.
%   3. Express the SOS conditions in matrix form (§§6 and 9). Choose a monomial vector z
%      and write the polynomials as z'*M*z. Retain the degrees of freedom that allow the Gram
%      matrices to vary while preserving the coefficients, and require positive definiteness for q, s_i, and the residual.
%   4. Solve the GEVP and check the candidate (§§2 and 5). With vtilde = vden + lambda*vnum
%      and e = -μ/(1 + lambda*μ), the residual condition becomes U1 + e*U2 > 0.
%      Use LMI Lab's gevp to minimize e and increase μ. Reconstruct the matrices and check
%      their smallest eigenvalues and 0 < μ < cap before accepting the candidate.
%
% Solution procedure in 'vertex' mode (§3)
%   Enclose the original uncertainty set in the convex hull of 44 vertices in the lifted
%   coordinates (theta1, theta1^2, theta2, xi1, xi2). For a fixed state, the decrease
%   polynomial is affine in these coordinates, so positivity at the vertices extends to
%   the convex hull. Check the state-only condition at each vertex with the uncertainty fixed.
%   If every vertex yields an accepted level, use the smallest as the common μ.
%   Using one factor of the common denominator lowers the state degree by four relative to 'solve'.
%
% Code sections
%   §1   Read the options and dispatch to the selected mode.
%   §2   Assemble and solve the GEVP, then check the smallest eigenvalues and the level bounds.
%   §3   Construct the uncertainty vertices and find a level common to all of them.
%   §4   Compare the published basis and Table I levels by checking coefficients and evaluating test points.
%   §5   Register matrix terms for polynomial products with LMI Lab and reconstruct them after solving.
%   §6   Select the state and uncertainty monomial bases and prepare the Gram matrix data.
%   §7   Build the decrease polynomial and uncertainty constraints from the ODE and V_1.
%   §8   Add, multiply, differentiate, and evaluate sparse polynomials stored as exponents and coefficients.
%   §9   Match polynomial coefficients to Gram matrix entries and construct the coefficient-preserving degrees of freedom.
%   §10  Bound the coordinate projections of V_1 <= cap.
%   §11  Bound derivative ranges over the coordinate intervals and round the remainder bounds outward.
%
%% Questions for the authors
% To compare with Table I, we first examined k=1. The observations and questions below
% concern the settings used to compute the published values.
%
% 1. Equations of motion in Section IV
% We read the sine term in the first equation as -sin(x1), as written in the published ODE,
% and set the default coefficient of ζ1=sin(x1) to g1=-1.
% We interpreted the unsubscripted term -2x^2 in the denominator of Eq. (55) as -2*x2.
% Completing the square under this interpretation gives
% 2*(x1+1/4)^2 + 4*(x2-1/4)^2 + 13/8, which is positive for all states.
% We therefore represented V_1 <= cap as vnum - cap*vden <= 0.
%
% 2. Remainder bounds in Eqs. (8) and (17)
% To use the same remainder intervals for all candidates with μ < cap, we projected
% V_1 <= cap onto each coordinate axis and used the coordinate bounds to enclose ξ1 and ξ2.
% Each ξ_i is the (k+1)st derivative of the corresponding nonpolynomial term at a point
% between zero and x_i. The coordinate intervals include zero, so we bounded the derivative
% values over those intervals and kept the remainder bounds fixed during the GEVP in 'solve' mode.
% Sections 10–11 bound the coordinates and derivatives using box subdivision and interval
% arithmetic with outward rounding. Which state intervals did you use for Table I, and how
% did you compute the derivative bounds? Did you update the remainder intervals during the solve?
%
% 3. Monomial bases in Eqs. (37)–(39), (46), and (50)–(51)
% Formally setting the uncertainty variables to zero in the bases in Eqs. (37)–(39)
% leaves q with minimum state degree four and makes s_i zero. The residual retains the x1^2 term in w.
% Representing that quadratic term in a Gram matrix requires linear state monomials, so
% we started the state bases for q and the residual at degree one.
% We started the basis for vtilde at degree zero to represent vtilde(0)=2, and used
% only x1 and x2 in the basis for each s_i.
% The uncertainty monomials in the state–uncertainty product basis are
% 1, theta1, theta2, xi1, and xi2.
%
% 4. Remainder constraints in Eqs. (17) and (39)
% The quadratic inequality (ξ - lo)*(hi - ξ) >= 0 also describes the interval [lo, hi].
% In 'solve' mode, we assigned an s_i multiplier to this inequality along with those for the linear endpoint constraints.
% This incorporates a quadratic remainder constraint into the Gram representation while
% preserving the interval defined by the linear constraints.
%
% 5. GEVP settings in Eqs. (42), (48), and (49)
% Following Eq. (42), we set vtilde = vden + lambda*vnum with lambda defaulting to
% 0.1. In 'solve' mode, we passed [1e-3, 100, 0, 0, 0] to gevp and used Eq. (48),
% μ = -e/(1 + lambda*e), to convert the resulting e to a level.
% On 0 < μ < cap, e decreases as μ increases. We minimized e in the GEVP and accepted
% the candidate based on the smallest eigenvalues of the reconstructed matrices.
% To keep the candidate within the region where the remainder bounds apply, we added
% e > -cap/(1 + lambda*cap) to Eq. (49). Did you cap the level in the calculations for
% Table I? What stopping and solution acceptance criteria did you use with gevp?
%
% 6. Vertex-wise GEVPs and denominator factors (code §3 and Eqs. (25) and (49))
% In 'vertex' mode, we used the lifted coordinates (theta1, theta1^2, theta2, xi1, xi2)
% and enclosed the original uncertainty set in the convex hull of 44 vertices. At a fixed
% state, the decrease polynomial is affine in these coordinates. We checked the state-only
% condition at each vertex and used the smallest level across vertices.
% We reused the Gram solution from the preceding vertex when it passed the eigenvalue checks at the current vertex.
% This mode uses one factor of the ODE's common denominator. The 'solve' mode uses its square, as in Eq. (25).
% Both factors are positive and give the same sign condition. The polynomial in 'vertex' mode has state degree four lower.
% For Table I, did you solve Eq. (49) using a state–uncertainty product basis, or did you use
% a reduction such as a vertex formulation? Which denominator factors did you use in the decrease polynomial?
%
% 7. Decrease at a test point for Table I (code §4)
% With the default ODE and interpretation of Eq. (55), at x=(-0.46, -0.18) and theta=(0.01, 1.73)
% we obtain V_1 ≈ 0.11536549 and Vdot_1 ≈ 0.00224608. This point lies in the sublevel
% set for the published level 0.784. Could you confirm the sign of Vdot_1 at this point
% using the ODE and V_1 used to compute the published values?
%
% The following commands evaluate the quantities at this point.
%    opts = struct('k', 1, 'cap', 1.348, 'lambda', 0.1, ...
%        'sign_convention', 'ode_consistent', 'denominator_term', 'linear_x2');
%    r = han_section_iv_gevp(opts, 'paper');
%    disp(r.target)

%% 1. Entry point and mode selection
% Read the arguments and check the published equations, inspect the model, or run the selected solver.
if nargin < 1
    input = struct();
end
if nargin < 2
    mode = 'inspect';
end
mode = validatestring(mode, {'inspect', 'solve', 'target', 'vertex', 'paper'});
% 'paper' mode directly constructs the polynomials used to evaluate the published equations.
% The Gram basis setup and the modes that use LMI Lab follow below.
if strcmp(mode, 'paper')
    if nargin < 3
        target_mu = [];
    end
    [result, model] = check_published_form(input, target_mu);
    return
end
if ~isstruct(input)
    error('han_section_iv_gevp:StructRequired', ...
        'Pass an options struct as the first argument.');
end
model = build_model(input);
order = size(model.w_gram, 1);
q_order = size(model.q_indices, 1);
s_order = size(model.s_indices, 1);
n_inequalities = numel(model.s_grams);
% H copies each monomial from the common basis into the corresponding slots in the product basis.
% If every common monomial appears at least once, H has full column rank. With positive definite
% Q and Gram(vtilde), U2 = H' * kron(Q, Gram(vtilde)) * H is then positive definite as well.
embedding_rank = numel(unique(model.q_indices(:)));
tilde_gram_margin = min(eig(model.tilde_gram));

result = struct( ...
    'status', 'inspected', 'k', model.k, 'cap', model.cap, 'lambda', model.lambda_value, ...
    'sign_convention', model.sign_convention, 'denominator_term', model.denominator_term, ...
    'xi_bounds', model.xi_bounds, ...
    'w_degree', model.w_degree, 'order', order, ...
    'q_order', q_order, 's_order', s_order, ...
    'embedding_rank', embedding_rank, 'tilde_gram_margin', tilde_gram_margin, ...
    'decisions', q_order * (q_order + 1) / 2 + ...
        n_inequalities * s_order * (s_order + 1) / 2 + model.kernel_count, ...
    'w_x1_sq_at_zero_uncertainty', model.w_x1_sq_at_zero_uncertainty, ...
    'vtilde_at_origin', model.vtilde_at_origin);
assert(embedding_rank == order && tilde_gram_margin > 0, ...
    'The product embedding and vtilde Gram must guarantee U2(Q) > 0 for Q > 0.');
if strcmp(mode, 'inspect')
    return
end
if exist('gevp', 'file') == 0
    error('han_section_iv_gevp:ToolboxRequired', ...
        'Solving requires Robust Control Toolbox with LMI Lab gevp.');
end
if strcmp(mode, 'target')
    if nargin < 3
        target_mu = 0.784;
    end
    validateattributes(target_mu, {'numeric'}, {'real', 'scalar', 'finite', 'positive'});
    result.target = target_bound(model, target_mu);
    result.status = result.target.status;
    return
end
if strcmp(mode, 'vertex')
    result.vertex = solve_vertices(model);
    result.status = result.vertex.status;
    result.mu = result.vertex.mu;
    return
end

result = solve_gram_model(model, result, false);
end


%% 2. GEVP assembly and solution checks
% Pass Eq. (49) to LMI Lab using the Gram data and convert a solution that passes the eigenvalue checks to a level μ.
function [result, certificate] = solve_gram_model(model, result, vertex, seed)
% With common basis z, the residual Gram matrix is U1 + e*U2.
% Require q and each s_i to be SOS and the residual to be strictly positive for x ~= 0, where z is nonzero.
% With e = -μ/(1 + lambda*μ), we have vnum + e*vtilde = (vnum - μ*vden)/(1 + lambda*μ).
% When a_i >= 0 and V_1 <= μ, the terms containing q and s_i in
% w + q*(vnum + e*vtilde) - sum_i(s_i*a_i) are nonpositive. A positive residual implies w > 0 and hence Vdot_1 < 0.
certificate = [];
order = size(model.w_gram, 1);
q_order = size(model.q_indices, 1);
s_order = size(model.s_indices, 1);
n_inequalities = numel(model.s_grams);
e_floor = -model.cap / (1 + model.lambda_value * model.cap);
if vertex
    % Aim just below cap and check the preceding vertex's Gram solution using the current W.
    % Reuse the same Gram variables at this vertex if the eigenvalue checks pass.
    goal_mu = 0.9999 * model.cap;
    goal = -goal_mu / (1 + model.lambda_value * goal_mu);
    if ~isempty(seed)
        checked = check_vertex_certificate(result, model, seed, goal, e_floor);
        if ~isempty(checked.mu)
            result = checked;
            certificate = seed;
            return
        end
    end
end

setlmis([]);
% Use lmivar type 1 to allocate full symmetric matrix variables.
% Q is the Gram matrix of q for the sublevel-set constraint, and S(i) is the Gram matrix of s_i for a_i.
[Q, gram_decisions] = lmivar(1, [q_order, 1]);
S = zeros(1, n_inequalities);
for i = 1:n_inequalities
    [S(i), gram_decisions] = lmivar(1, [s_order, 1]);
end

% U1 = W + Gram(q*vnum) - sum_i Gram(s_i*a_i) + L(alpha).
% U2 = H' * kron(Q, Gram(vtilde)) * H.
% A contains the decision-variable terms with the sign of -U1, so -U1 = A - W.
% L(alpha) satisfies z' * L(alpha) * z = 0 identically, so it can vary the Gram matrix
% while preserving the residual coefficients. B stores U2, the matrix multiplied by e.
A = product_terms(Q, model.q_indices, -model.num_gram, order);
for i = 1:n_inequalities
    A = [A; product_terms(S(i), model.s_indices, model.s_grams{i}, order)]; %#ok<AGROW>
end
for i = 1:numel(model.kernel_patterns)
    pattern = full(model.kernel_patterns{i});
    if any(pattern(:))
        %   Use the same scalar decision variable for a free entry and its compensating representative entry.
        alpha_part = lmivar(3, pattern + sign(pattern) * gram_decisions);
        A(end + 1, :) = {alpha_part, -model.kernel_scales(i), 1}; %#ok<AGROW>
    end
end
B = product_terms(Q, model.q_indices, model.tilde_gram, order);

% In LMI Lab, a negative LMI number places the term on the right-hand side. Register
% 0 < Q, 0 < S(i), and 0 < U2 as ordinary LMIs and put the two constraints involving e last.
for matrix = [Q, S]
    positivity = newlmi;
    lmiterm([-positivity, 1, 1, matrix], 1, 1);
end
positive_U2 = newlmi;
add_terms(-positive_U2, B);
if vertex
    %   If the fixed-level problem yields an interior point, use it to initialize LMI Lab.
    %   This allows the search to start near the level cap and avoids starting from a large positive generalized eigenvalue.
    regular = getlmis;
    setlmis(regular);
    fixed = newlmi;
    lmiterm([fixed, 1, 1, 0], -model.w_gram);
    add_terms(fixed, A);
    add_terms(-fixed, B, goal);
    [feasibility, xinit] = feasp(getlmis, [0, 100, 0, 0, 1], -1e-6);
    tinit = goal;
    if isempty(feasibility) || feasibility >= 0 || isempty(xinit) || any(~isfinite(xinit))
        tinit = [];
        xinit = [];
    end
    setlmis(regular);
end

% The last two constraints are linear-fractional LMIs. The first, e > e_floor, enforces
% μ < cap so the estimated sublevel set stays within the region covered by the Taylor remainder bounds.
% The second corresponds to −U1 < e U2 in Eq. (49).
level_cap = newlmi;
lmiterm([level_cap, 1, 1, 0], e_floor);
lmiterm([-level_cap, 1, 1, 0], 1);
paper_lmi = newlmi;
lmiterm([paper_lmi, 1, 1, 0], -model.w_gram);
add_terms(paper_lmi, A);
add_terms(-paper_lmi, B);

lmis = getlmis;
assert(decnbr(lmis) == result.decisions, 'Unexpected LMI Lab decision count.');
if vertex
    [e, xopt] = gevp(lmis, 2, [1e-3, 100, 0, 0, 1], tinit, xinit, goal);
    %   If the solver returns no finite improvement over the fixed-level candidate,
    %   fall back to that candidate and apply the same eigenvalue checks.
    if ~isempty(xinit) && (isempty(e) || ~isfinite(e) || isempty(xopt) || any(~isfinite(xopt)) || e > goal)
        e = goal;
        xopt = xinit;
        result.source = 'fixed_level_seed';
    end
else
    [e, xopt] = gevp(lmis, 2, [1e-3, 100, 0, 0, 0]);
end
result.e = e;
result.mu = [];
result.status = 'no_candidate';
if isempty(xopt) || isempty(e) || ~isfinite(e) || any(~isfinite(xopt))
    return
end

% Reconstruct Q, S(i), U2, and the residual e*U2 + W - A after solving.
% Accept a candidate if each smallest eigenvalue is positive and e_floor < e < 0.
% Set result.mu only when the candidate passes these numerical checks. If a finite
% candidate fails, set 'candidate_not_accepted' and record the eigenvalues.
U2 = evaluate_terms(lmis, xopt, B, order);
A_value = evaluate_terms(lmis, xopt, A, order);
result.gram_margins = arrayfun(@(id) min_eigenvalue(dec2mat(lmis, xopt, id)), [Q, S]);
result.U2_margin = min_eigenvalue(U2);
if vertex && min([result.gram_margins, result.U2_margin]) > 0
    certificate = struct('A', A_value, 'U2', U2, ...
        'gram_margins', result.gram_margins, 'U2_margin', result.U2_margin);
    e = max(e, vertex_feasible_e(model.w_gram, certificate, e_floor));
    source = result.source;
    result = check_vertex_certificate(result, model, certificate, e, e_floor);
    result.source = source;
    return
end
result.residual_margin = min_eigenvalue(e * U2 + model.w_gram - A_value);
result.cap_margin = e - e_floor;
result.status = 'candidate_not_accepted';
if e >= 0 || result.cap_margin <= 0 || ...
        min([result.gram_margins, result.U2_margin, result.residual_margin]) <= 0
    return
end
result.mu = -e / (1 + model.lambda_value * e);
result.status = 'numerically_feasible';
end


function e = vertex_feasible_e(W, certificate, floor)
% For fixed Q and Gram free components, the largest generalized eigenvalue of the pair
% (-U1, U2) is the lower bound on e from -U1 < e*U2. Add 1e-8 to the larger of this
% bound and e_floor to leave a margin at the level cap as well.
U1 = W - certificate.A;
U2 = certificate.U2;
lower = max(eig(-(U1 + U1') / 2, (U2 + U2') / 2));
e = max(floor, lower) + 1e-8;
end


function result = check_vertex_certificate(result, model, certificate, e, floor)
% Q and U2 from the certificate have already passed the checks. W changes across vertices,
% so rebuild the residual with the current W and check the level cap as well.
result.e = e;
result.mu = [];
result.source = 'reused_gram';
result.gram_margins = certificate.gram_margins;
result.U2_margin = certificate.U2_margin;
result.residual_margin = min_eigenvalue(e * certificate.U2 + model.w_gram - certificate.A);
result.cap_margin = e - floor;
result.status = 'candidate_not_accepted';
if e < 0 && result.cap_margin > 0 && result.residual_margin > 0
    result.mu = -e / (1 + model.lambda_value * e);
    result.status = 'numerically_feasible';
end
end


%% 3. Uncertainty vertices and vertex-wise GEVPs
% Solve a state-only GEVP at each vertex of the enclosure to find a level common to all vertices.
function result = solve_vertices(model)
% This mode solves a GEVP at each vertex of the polytope enclosing the uncertainty set.
% In MATLAB R2023a with k=1, cap=0.0972, and the other options at their defaults, all
% 44 vertices passed the eigenvalue checks and yielded the common level μ=0.09702201117.
% Use the polynomial obtained with one factor of the positive common denominator.
% Its sign is opposite to Vdot, and its state degree is four lower than when using the square of the denominator.
[vnum, vden] = lyapunov_polynomials(model.denominator_term);
sin_sign = 2 * strcmp(model.sign_convention, 'paper_printed') - 1;
[~, ~, cleared] = han_polynomials(model.k, sin_sign, vnum, vden, ...
    model.xi_bounds(1, :), model.xi_bounds(2, :), false);
% Treating theta1 and theta1^2 as separate coordinates makes cleared affine in the lifted uncertainty.
% Check that each term has at most one nonconstant uncertainty factor and that its exponent is allowed.
param_powers = cleared(:, 3:6);
assert(all(sum(param_powers > 0, 2) <= 1) && all(param_powers(:, 1) <= 2) && ...
    all(param_powers(:, 2:4) <= 1, 'all'), 'Expected affinity in the lifted uncertainty.');
vertices = lifted_vertices(model.xi_bounds);

degree = ceil(max(sum(cleared(:, 1:2), 2)) / 2);
% Substitute the uncertainty values at the vertex and construct the certificate in a state-only basis.
% Omit the s_i variables and solve for the Gram matrix of q and the residual's free components at each vertex.
q_basis = state_basis(1, degree - 2);
common = state_basis(1, degree);
pairs = gram_pairs(common);
[patterns, scales, kernel_count] = gram_kernel(pairs);
problem = struct('cap', model.cap, 'lambda_value', model.lambda_value, ...
    'num_gram', model.num_gram, 'tilde_gram', model.tilde_gram, ...
    'q_indices', product_embedding(q_basis, model.v_basis, common), ...
    's_grams', {{}}, 's_indices', zeros(0), ...
    'kernel_patterns', {patterns}, 'kernel_scales', scales);
q_order = size(q_basis, 1);
decisions = kernel_count + q_order * (q_order + 1) / 2;
count = size(vertices, 1);
candidates = cell(count, 1);
levels = nan(count, 1);
seed = [];
for i = 1:count
    vertex = vertices(i, :);
    %   For theta1 exponents 0, 1, and 2, use 1, theta1, and theta1^2 from the lifted vertex, respectively.
    %   Use the separate coordinate value supplied by the vertex for the squared term.
    theta1_powers = [1; vertex(1); vertex(2)];
    weights = theta1_powers(param_powers(:, 1) + 1) .* ...
        prod(vertex(3:5) .^ param_powers(:, 2:4), 2);
    w = poly_add([cleared(:, 1:2), zeros(size(cleared, 1), 4), cleared(:, 7) .* weights]);
    problem.w_gram = polynomial_gram(w, pairs);
    [candidate, new_seed] = solve_gram_model(problem, struct('decisions', decisions, ...
        'source', 'gevp'), true, seed);
    if ~isempty(new_seed)
        seed = new_seed;
    end
    candidates{i} = candidate;
    if ~isempty(candidate.mu)
        levels(i) = candidate.mu;
    end
end
result = struct('status', 'vertex_certificate_incomplete', 'mu', [], ...
    'count', count, 'accepted', nnz(isfinite(levels)), 'levels', levels, ...
    'vertices', vertices, 'candidates', {candidates}, 'state_gram_order', size(common, 1), ...
    'decisions_per_vertex', decisions);
if all(isfinite(levels))
    %   The sublevel set for the smallest accepted level lies in every vertex's sublevel set.
    %   At a fixed state, the decrease polynomial is affine in the lifted uncertainty, so positivity
    %   at all vertices extends to their convex hull, which contains the original uncertainty set.
    [result.mu, result.limiting_vertex] = min(levels);
    result.status = 'numerically_feasible';
end
end


function vertices = lifted_vertices(xi_bounds)
% Split the theta1 range into equal intervals. On each interval, enclose (theta1, theta1^2) using the endpoint tangents and the chord.
% The third triangle vertex is where the tangents intersect. If low is the left endpoint,
% the disk constraint implies theta2 <= sqrt(3-low^2), which bounds theta2 throughout the interval.
% Combine each parameter vertex with the four endpoint combinations for xi1 and xi2.
lifted = zeros(12, 3);
for i = 1:2
    low = (i - 1) / 2;
    high = i / 2;
    triangle = [low, low^2; (low + high)/2, low*high; high, high^2];
    upper = adjacent(sqrt(3 - low^2), 1);
    lifted(6*i-5:6*i, :) = [triangle, repmat(0.5, 3, 1); triangle, repmat(upper, 3, 1)];
end
lifted = unique(lifted, 'rows');
[xi1, xi2] = ndgrid(xi_bounds(1, :), xi_bounds(2, :));
vertices = [repelem(lifted, 4, 1), repmat([xi1(:), xi2(:)], size(lifted, 1), 1)];
end


%% 4. Checks against Table I and the decrease condition
% Use the polynomials in 'paper' for pointwise evaluation and the Gram representation in 'target' for a necessary condition.
function [result, model] = check_published_form(options, target_mu)
% Check which coefficients the published basis can represent and evaluate the decrease condition
% at a test point for the specified level. Use the polynomial coefficients directly for pointwise evaluation.
assert(isstruct(options), 'Pass an options struct for paper mode.');
[model, vnum, vden, w, inequalities] = section_polynomials(options, false);
levels = [0.784, 1.142, 1.307, 1.327, 1.348];
if isempty(target_mu)
    target_mu = levels(model.k);
end
validateattributes(target_mu, {'numeric'}, {'real', 'scalar', 'finite', 'positive'});
result = model;
result.status = 'incompatible_printed_bases';
result.mu = [];
result.solver_called = false;
result.inequality_count = numel(inequalities);
result.printed_residual_min_state_degree = 4;
result.printed_vtilde_constant = 0;
% Setting the uncertainty variables to zero makes all s_i in the published basis vanish.
% Since q has minimum state degree four, the quadratic terms of w remain in Eq. (51).
% Setting the uncertainty variables to zero here is a formal step for extracting coefficients.
% The decrease check uses the admissible parameters selected in witness_point below.
assert(model.w_x1_sq_at_zero_uncertainty ~= 0 && model.vtilde_at_origin ~= 0, ...
    'Expected coefficient obstructions for the supported Section IV readings.');

point = witness_point(model);
% Test point for k=1 with -sin(x1) in the ODE and -2*x2 in the denominator in Eq. (55).
% The point x=(-0.46, -0.18) uses theta=(0.01, 1.73), which satisfies the published parameter constraints.
% With the remainder coefficients that recover the original nonpolynomial ODE at this point,
% V_1 ≈ 0.1153654925 < 0.784 and Vdot_1 ≈ 0.0022460833 > 0.
num = polynomial_value(vnum, point);
den = polynomial_value(vden, point);
w_value = polynomial_value(w, point);
min_inequality = min(cellfun(@(a) polynomial_value(a, point), inequalities));
x1 = point(1);
x2 = point(2);
d = (2 + x1^2) * (1 + x2^2);
v1 = num / den;
% excluded_by_witness indicates that the point is in the target sublevel set and Vdot_1 is positive.
% inside_remainder_enclosure records the parameter and remainder bound checks separately.
result.target = struct('mu', target_mu, 'point', point, 'v1', v1, ...
    'v1_dot', -w_value / (den * d)^2, 'w', w_value, ...
    'q_factor', (num - target_mu * den) / (1 + model.lambda_value * target_mu), ...
    'min_inequality', min_inequality, ...
    'inside_remainder_enclosure', min_inequality >= 0, ...
    'excluded_by_witness', v1 <= target_mu && w_value < 0);

model.numerator_polynomial = vnum;
model.denominator_polynomial = vden;
model.decrease_polynomial = w;
model.inequality_polynomials = inequalities;
end


function target = target_bound(model, mu)
% Use the solver's Gram representation to find a necessary upper bound on the level for strict decrease at this point.
% The bound follows from this point alone. Use 'solve' or another full-set check to assess decrease across the sublevel set.
if model.k ~= 1
    error('han_section_iv_gevp:TargetRequiresK1', 'Target checking requires a k=1 export.');
end
point = witness_point(model);
x1 = point(1);
x2 = point(2);
z = monomials(model.common_basis, point);
v = monomials(model.v_basis, point);
a = monomials(model.uncertainty_basis, point);
w = z' * model.w_gram * z;
vnum = v' * model.num_gram * v;
vtilde = v' * model.tilde_gram * v;
vden = vtilde - model.lambda_value * vnum;
ineq = cellfun(@(gram) a' * gram * a, model.s_grams);
e = -mu / (1 + model.lambda_value * mu);
denominator = (2 + x1^2) * (1 + x2^2);
target = struct('status', 'no_applicable_witness', 'mu', mu, 'e', e, ...
    'inside_cap', mu < model.cap, 'witness', point, 'min_inequality', min(ineq), ...
    'w', w, 'v1', vnum / vden, 'v1_dot', -w / (vden * denominator)^2, ...
    'q_factor_at_target', vnum + e * vtilde, ...
    'necessary_e_infimum', [], 'necessary_e_gevp', [], 'necessary_mu_upper', []);
if min(ineq) < 0 || w >= 0 || vnum <= 0 || vden <= 0 || vtilde <= 0
    return
end

% At this point, -sum(s_i*a_i) <= 0, so a positive residual requires
% w + q*(vnum + e*vtilde) > 0. Since q > 0, set t = 1/q to obtain
% -vnum - w*t < e*vtilde. With r = -w*t/vnum > 0, rewrite the scalar LMI as
% r - 1 < e*vtilde/vnum.
% As r approaches zero from above, the lower bound on e approaches -vnum/vtilde.
% Converting back to μ gives μ < vnum/vden, so compare the candidate μ with V_1 at the test point.
setlmis([]);
r = lmivar(1, [1, 1]);
positive = newlmi;
lmiterm([-positive, 1, 1, r], 1, 1);
fractional = newlmi;
lmiterm([fractional, 1, 1, 0], -1);
lmiterm([fractional, 1, 1, r], 1, 1);
lmiterm([-fractional, 1, 1, 0], 1);
e_scale = vnum / vtilde;
target.necessary_e_gevp = e_scale * gevp(getlmis, 1, [1e-7, 100, 0, 0, 1]);
target.necessary_e_infimum = -e_scale;
target.necessary_mu_upper = target.v1;
target.status = 'target_below_witness_bound';
if mu >= target.necessary_mu_upper
    target.status = 'excluded_by_witness';
end
end


function point = witness_point(model)
if strcmp(model.sign_convention, 'paper_printed')
    point = [0.10, 0, 0.40, 1.00, 0, 0];
elseif strcmp(model.denominator_term, 'quadratic_x2')
    point = [1.50, -1, 0.01, 1.73, 0, 0];
else
    point = [-0.46, -0.18, 0.01, 1.73, 0, 0];
end

% Divide the difference between each nonpolynomial term and its Taylor polynomial by x_i^(k+1)/(k+1)!
% to recover the remainder coefficient that matches the original vector field at this point.
% At x2 = 0, the exponential remainder vanishes. Set xi2 to the derivative value -1.
[sin_terms, exp_terms] = taylor_polynomials(model.k);
xi1 = (sin(point(1)) - polynomial_value(sin_terms(1:end-1, :), point)) / ...
    (point(1)^(model.k + 1) / factorial(model.k + 1));
xi2 = -1;
if point(2) ~= 0
    xi2 = (-expm1(point(2)) - polynomial_value(exp_terms(1:end-1, :), point)) / ...
        (point(2)^(model.k + 1) / factorial(model.k + 1));
end
point(5:6) = [xi1, xi2];
end


%% 5. LMI Lab matrix assembly and reconstruction
% Register matrix terms for polynomial products and reconstruct them from the solution's decision variable vector.
function terms = product_terms(variable, indices, factor, order)
% Decompose factor into a sum of signed rank-one matrices.
% Place the eigenvectors scaled by the square roots of the absolute eigenvalues in T using the product-basis indices.
% H' * kron(X, factor) * H is then the sum of T' * X * T terms weighted by the eigenvalue signs.
% Each row of terms stores {LMI Lab variable ID, left coefficient matrix, right coefficient matrix}.
indices = double(indices);
[vectors, values] = eig(factor, 'vector');
terms = cell(0, 3);
n = size(indices, 1);
rows = repmat((1:n)', size(indices, 2), 1);
for col = 1:numel(values)
    if abs(values(col)) <= eps(norm(factor, 2))
        continue
    end
    weights = kron(sqrt(abs(values(col))) * vectors(:, col), ones(n, 1));
    T = sparse(rows, indices(:), weights, n, order);
    terms(end + 1, :) = {variable, sign(values(col)) * T', T}; %#ok<AGROW>
end
end


function add_terms(lmi, terms, scale)
if nargin < 3
    scale = 1;
end
for i = 1:size(terms, 1)
    lmiterm([lmi, 1, 1, terms{i, 1}], scale * terms{i, 2}, terms{i, 3});
end
end


function value = evaluate_terms(lmis, xopt, terms, order)
% Use the coefficient matrices registered with LMI Lab to reconstruct the matrix sum from the decision variable vector.
value = zeros(order);
for i = 1:size(terms, 1)
    matrix = dec2mat(lmis, xopt, terms{i, 1});
    value = value + terms{i, 2} * matrix * terms{i, 3};
end
end


function value = min_eigenvalue(matrix)
value = min(eig((matrix + matrix') / 2));
end


%% 6. Model construction
% Build the state and uncertainty bases and the Gram matrix data from the polynomials and inequalities.
function model = build_model(options)
[model, ~, vden, w, inequalities] = section_polynomials(options, true);
% Choose the common basis degree so its Gram polynomial covers the highest state degree in w.
% The vtilde basis has degree at most two. Set the maximum degree of the q basis two lower
% than that of the common basis so its product with the vtilde basis fits in the common basis.
% The uncertainty basis [1, theta1, theta2, xi1, xi2] yields terms such as
% theta1^2 and xi_i^2 through products in the Gram representation.
q_degree = max(1, ceil(model.w_degree / 2) - 2);
uncertainty_basis = [zeros(5, 2), [zeros(1, 4); eye(4)]];
q_basis = tensor_basis(state_basis(1, q_degree), uncertainty_basis);
common_basis = tensor_basis(state_basis(1, q_degree + 2), uncertainty_basis);
s_basis = state_basis(1, 1);
v_basis = state_basis(0, 2);

% The order of v_basis is [1, x1, x2, x1^2, x1*x2, x2^2].
% The x1^2*x2^2 coefficient -1 in the numerator combines the contribution -1.5 from
% the symmetric entries (4,6) and (6,4) with the contribution 0.5 from entry (5,5).
% The quadratic denominator uses the first three monomials.
% Combine the two as vden + lambda*vnum. The caller checks the smallest eigenvalue.
num_gram = diag([0, 1, 1, 1, 0.5, 1]);
num_gram(4, 6) = -0.75;
num_gram(6, 4) = -0.75;
den_gram = zeros(6);
den_gram(1:3, 1:3) = polynomial_gram(vden, gram_pairs(v_basis(1:3, :)));

common_pairs = gram_pairs(common_basis);
uncertainty_pairs = gram_pairs(uncertainty_basis);
% Select a coefficient-matching Gram matrix for each fixed polynomial,
% then allow a coefficient-preserving free component in the full residual Gram matrix.
[model.kernel_patterns, model.kernel_scales, model.kernel_count] = gram_kernel(common_pairs);
model.w_gram = polynomial_gram(w, common_pairs);
model.num_gram = num_gram;
model.tilde_gram = den_gram + model.lambda_value * num_gram;
model.q_indices = product_embedding(q_basis, v_basis, common_basis);
model.s_indices = product_embedding(s_basis, uncertainty_basis, common_basis);
model.s_grams = cellfun(@(p) polynomial_gram(p, uncertainty_pairs), inequalities, ...
    'UniformOutput', false);
model.common_basis = common_basis;
model.q_basis = q_basis;
model.s_basis = s_basis;
model.v_basis = v_basis;
model.uncertainty_basis = uncertainty_basis;
end


%% 7. Equations of motion in Section IV and polynomial decrease condition
% Build the decrease polynomial from the numerator and denominator in Eq. (55) and the Taylor expansion, and set the uncertainty constraints.
function [model, vnum, vden, w, inequalities] = section_polynomials(options, quadratic_bounds)
defaults = struct('k', 5, 'cap', 1.348, 'lambda', 0.1, ...
    'sign_convention', 'ode_consistent', 'denominator_term', 'linear_x2');
assert(isscalar(options), 'Pass a scalar options struct.');
names = fieldnames(options);
for i = 1:numel(names)
    name = names{i};
    if ~isfield(defaults, name)
        error('han_section_iv_gevp:UnknownOption', 'Unknown option %s.', name);
    end
    defaults.(name) = options.(name);
end
validateattributes(defaults.k, {'numeric'}, {'real', 'scalar', 'integer', '>=', 1, '<=', 5});
validateattributes(defaults.cap, {'numeric'}, {'real', 'scalar', 'finite', 'positive'});
validateattributes(defaults.lambda, {'numeric'}, {'real', 'scalar', 'finite', 'positive'});
k = double(defaults.k);
cap = double(defaults.cap);
lambda = double(defaults.lambda);
sign_convention = validatestring(defaults.sign_convention, ...
    {'ode_consistent', 'paper_printed'});
denominator_term = validatestring(defaults.denominator_term, ...
    {'linear_x2', 'quadratic_x2'});
sin_sign = 2 * strcmp(sign_convention, 'paper_printed') - 1;

[vnum, vden] = lyapunov_polynomials(denominator_term);
% The rows of state_bounds are lower and upper bounds, and its columns correspond to x1 and x2.
% The derivatives of sin depend on the order. All positive-order derivatives of 1-exp equal
% -exp, which decreases monotonically. The upper x2 endpoint gives the lower remainder bound, and the lower endpoint gives the upper bound.
state_bounds = project_sublevel(cap, vnum, vden);
xi1 = sine_derivative_interval(k + 1, state_bounds(:, 1).');
exp_lo = exp_at(state_bounds(1, 2));
exp_hi = exp_at(state_bounds(2, 2));
xi2 = [-exp_hi(2), -exp_lo(1)];
if any(~isfinite(xi2))
    error('han_section_iv_gevp:RemainderOverflow', ...
        'The exponential remainder enclosure exceeds double precision at this cap.');
end

[w, inequalities] = han_polynomials(k, sin_sign, vnum, vden, xi1, xi2, quadratic_bounds);
x1_squared = all(w(:, 1:6) == [2, 0, 0, 0, 0, 0], 2);
model = struct('k', k, 'cap', cap, 'lambda_value', lambda, ...
    'sign_convention', sign_convention, 'denominator_term', denominator_term, ...
    'xi_bounds', [xi1; xi2], 'state_bounds', state_bounds, ...
    'w_degree', max(sum(w(:, 1:2), 2)), ...
    'w_x1_sq_at_zero_uncertainty', sum(w(x1_squared, 7)), ...
    'vtilde_at_origin', polynomial_value(vden, zeros(1, 6)) + ...
        lambda * polynomial_value(vnum, zeros(1, 6)));
end


function [vnum, vden] = lyapunov_polynomials(denominator_term)
% Each sparse polynomial row stores [x1 x2 theta1 theta2 xi1 xi2 coefficient],
% where the first six entries are exponents. Start with [x1 exponent, x2 exponent, coefficient]
% and fill the uncertainty exponent columns with zeros.
vnum = [2, 0, 1; 0, 2, 1; 4, 0, 1; 2, 2, -1; 0, 4, 1];
% By default, interpret the unsubscripted term in the denominator of Eq. (55) as -2*x2.
% With 'quadratic_x2', interpret it as -2*x2^2.
vden = [0, 0, 2; 1, 0, 1; 2, 0, 2];
if strcmp(denominator_term, 'quadratic_x2')
    vden = [vden; 0, 2, 2];
else
    vden = [vden; 0, 1, -2; 0, 2, 4];
end
vnum = [vnum(:, 1:2), zeros(size(vnum, 1), 4), vnum(:, 3)];
vden = [vden(:, 1:2), zeros(size(vden, 1), 4), vden(:, 3)];
end


function [w, inequalities, cleared] = han_polynomials(k, sin_sign, vnum, vden, xi1, xi2, quadratic_bounds)
% Initialize the state (x,y), parameters (a,b), and Taylor remainder coefficients
% (r,s) as monomials in the sparse representation.
vars = [eye(6), ones(6, 1)];
x = vars(1, :);
y = vars(2, :);
a = vars(3, :);
b = vars(4, :);
r = vars(5, :);
s = vars(6, :);
x2 = poly_mul(x, x);
y2 = poly_mul(y, y);
a2 = poly_mul(a, a);
b2 = poly_mul(b, b);
d1 = poly_add(poly_constant(2), x2);
d2 = poly_add(poly_constant(1), y2);

[sin_terms, exp_terms] = taylor_polynomials(k);

% num1 and num2 are the corresponding state derivatives multiplied by d1 and d2.
num1 = poly_add(y, poly_scale(poly_mul(a2, x), -1), ...
    poly_scale(poly_mul(b, x2, d1), -1), ...
    poly_scale(poly_mul(y2, y, d1), -5), ...
    poly_scale(poly_mul(sin_terms, d1), sin_sign));
num2 = poly_add(poly_scale(poly_mul(x2, x), 4), ...
    poly_scale(poly_mul(b, y), -2), poly_scale(poly_mul(a, y, d2), -5), ...
    poly_mul(exp_terms, d2));
% grad1 and grad2 are the components of -vden^2 * grad(V_1) from the quotient rule.
grad1 = poly_add(poly_mul(vnum, poly_derivative(vden, 1)), ...
    poly_scale(poly_mul(vden, poly_derivative(vnum, 1)), -1));
grad2 = poly_add(poly_mul(vnum, poly_derivative(vden, 2)), ...
    poly_scale(poly_mul(vden, poly_derivative(vnum, 2)), -1));
% Use cleared = -vden^2 * (d1*d2) * Vdot in the vertex-wise GEVPs.
% For w as in Eq. (25), multiply by one more factor of d1*d2. Both forms clear
% denominators using positive factors, so Vdot < 0 corresponds to a positive decrease polynomial.
cleared = poly_add(poly_mul(grad1, num1, d2), poly_mul(grad2, num2, d1));
w = poly_mul(cleared, d1, d2);

% Write every constraint as a_i >= 0. The first five cover the theta1 and theta2
% bounds and the disk constraint. The next four are the endpoint constraints for xi1 and xi2.
% If quadratic_bounds is true, add a quadratic constraint for each remainder interval.
inequalities = {a, poly_add(poly_constant(1), poly_scale(a, -1)), ...
    poly_add(b, poly_constant(-0.5)), poly_add(poly_constant(2), poly_scale(b, -1)), ...
    poly_add(poly_constant(3), poly_scale(a2, -1), poly_scale(b2, -1)), ...
    poly_add(r, poly_constant(-xi1(1))), poly_add(poly_constant(xi1(2)), poly_scale(r, -1)), ...
    poly_add(s, poly_constant(-xi2(1))), poly_add(poly_constant(xi2(2)), poly_scale(s, -1))};
if quadratic_bounds
    inequalities(end+1:end+2) = {remainder_quadratic(r, xi1), remainder_quadratic(s, xi2)};
end
end


function [sin_terms, exp_terms] = taylor_polynomials(k)
% Expand sin(x1) and 1-exp(x2) in Taylor series and add the Lagrange remainder.
% In the final row, xi_i represents the (k+1)st derivative at an intermediate point,
% giving a remainder term of xi_i*x_i^(k+1)/(k+1)!.
odd = (1:2:k).';
degree = (1:k).';
sin_terms = [odd, zeros(numel(odd), 5), (-1).^((odd-1)/2) ./ factorial(odd)];
exp_terms = [zeros(k, 1), degree, zeros(k, 4), -1 ./ factorial(degree)];
sin_terms(end + 1, :) = [k+1, 0, 0, 0, 1, 0, 1/factorial(k+1)];
exp_terms(end + 1, :) = [0, k+1, 0, 0, 0, 1, 1/factorial(k+1)];
end


function p = remainder_quadratic(variable, endpoints)
% Expand (xi-lo)*(hi-xi) as -xi^2 + (lo+hi)*xi + c.
% With the rounded linear coefficient fixed, round upward the constant needed for
% nonnegativity at each endpoint and use the larger value for c. The quadratic is concave,
% so nonnegativity at both endpoints implies nonnegativity throughout the interval.
linear = sum(endpoints);
x = endpoints(:);
required = interval_mul([x, x], interval_add([x, x], [-linear, -linear]));
constant = max(required(:, 2));
p = poly_add(poly_constant(constant), poly_scale(variable, linear), ...
    poly_scale(poly_mul(variable, variable), -1));
end


%% 8. Sparse polynomial operations and pointwise evaluation
% Represent each term by its exponents and coefficient for addition, multiplication, differentiation, and evaluation.
function p = poly_constant(value)
p = [zeros(1, 6), value];
end


function p = poly_scale(p, factor)
p(:, 7) = factor * p(:, 7);
end


function p = poly_add(varargin)
% Sum coefficients for identical exponent vectors and drop terms that cancel.
terms = vertcat(varargin{:});
[powers, ~, group] = unique(terms(:, 1:6), 'rows');
coefficients = accumarray(group, terms(:, 7), [size(powers, 1), 1]);
active = coefficients ~= 0;
p = [powers(active, :), coefficients(active)];
end


function p = poly_mul(p, varargin)
% Add exponents and multiply coefficients for each product term. Combine like terms after each polynomial multiplication.
for i = 1:numel(varargin)
    q = varargin{i};
    [left, right] = ndgrid(1:size(p, 1), 1:size(q, 1));
    p = poly_add([p(left(:), 1:6) + q(right(:), 1:6), ...
        p(left(:), 7) .* q(right(:), 7)]);
end
end


function p = poly_derivative(p, coordinate)
p = p(p(:, coordinate) > 0, :);
p(:, 7) = p(:, 7) .* p(:, coordinate);
p(:, coordinate) = p(:, coordinate) - 1;
end


function value = polynomial_value(polynomial, point)
value = polynomial(:, 7).' * monomials(polynomial(:, 1:6), point);
end


function values = monomials(basis, point)
values = prod(point .^ double(basis), 2);
end


%% 9. Monomial bases and Gram coefficient matching
% Match monomial products to Gram matrix entries and construct the coefficient-preserving free components.
function basis = state_basis(first, last)
% For each degree d, order the monomials as x1^d, x1^(d-1)*x2, ..., x2^d.
by_degree = cell(last - first + 1, 1);
for degree = first:last
    x = (degree:-1:0).';
    by_degree{degree-first+1} = [x, degree - x, zeros(degree+1, 4)];
end
basis = vertcat(by_degree{:});
end


function basis = tensor_basis(left, right)
[right_id, left_id] = ndgrid(1:size(right, 1), 1:size(left, 1));
basis = left(left_id(:), :) + right(right_id(:), :);
end


function indices = product_embedding(left, right, common)
% indices(i,j) is the index in the common basis of the product of left(i) and right(j).
% Use this mapping to evaluate a Gram matrix on the product basis in terms of the common basis.
[found, indices] = ismember(tensor_basis(left, right), common, 'rows');
assert(all(found), 'Product monomial absent from the common Gram basis.');
indices = reshape(indices, size(right, 1), size(left, 1)).';
end


function pairs = gram_pairs(basis)
n = size(basis, 1);
% Scan the upper triangle row by row to match the ordering in the reference implementation.
% In z' * G * z, each entry multiplies the monomial z_i*z_j. An off-diagonal value
% appears again at its symmetric position, so count its coefficient contribution twice.
[col, row] = find(tril(true(n)));
[powers, representative, group] = unique(basis(row, :) + basis(col, :), 'rows', 'stable');
pairs = struct('n', n, 'row', row, 'col', col, 'weight', 1 + (row ~= col), ...
    'powers', powers, 'representative', representative, 'group', group);
end


function gram = polynomial_gram(p, pairs)
% Choose one representative entry for each monomial. Divide its coefficient by two for an off-diagonal entry.
% Raise an error if the common basis cannot represent a required product.
[found, group] = ismember(p(:, 1:6), pairs.powers, 'rows');
assert(all(found), 'Polynomial monomial absent from the Gram basis.');
idx = pairs.representative(group);
gram = full(symmetric_entries(pairs, idx, p(:, 7) ./ pairs.weight(idx)));
end


function [patterns, scales, count] = gram_kernel(pairs)
% Use entries other than the representative as free variables and cancel their contribution in the representative.
% For example, if a free entry contributes t times its weight to a monomial, put
% -t * (free entry weight)/(representative weight) in the representative to preserve the coefficient.
% Collect the corrections by position and weight ratio within each group for the LMI Lab type-3 matrix.
[groups, ordered] = sort(pairs.group);
starts = find([true; diff(groups) ~= 0]);
slot = (1:numel(groups)).' - starts(groups);
free = ordered(slot > 0);
count = numel(free);
ids = (1:count).';
rep = pairs.representative(pairs.group(free));
scale = pairs.weight(free) ./ pairs.weight(rep);
[keys, ~, correction_group] = unique([slot(slot > 0), scale], 'rows');
patterns = cell(1, size(keys, 1) + 1);
patterns{1} = symmetric_entries(pairs, free, ids);
for group = 1:size(keys, 1)
    active = correction_group == group;
    patterns{group+1} = symmetric_entries(pairs, rep(active), -ids(active));
end
scales = [1, keys(:, 2).'];
end


function matrix = symmetric_entries(pairs, indices, values)
row = pairs.row(indices);
col = pairs.col(indices);
off = row ~= col;
matrix = sparse([row; col(off)], [col; row(off)], [values; values(off)], pairs.n, pairs.n);
end


%% 10. Coordinate bounds for the sublevel set
% Subdivide an initial box containing V_1 <= cap to enclose the range of each of x1 and x2.
function bounds = project_sublevel(cap, vnum, vden)
% Project the entire set {vnum - cap*vden <= 0} onto each coordinate axis.
% For r = norm(x) >= 1, vnum >= r^4/4 and vden <= 9*r^2, so points with
% r^2 > 36*cap lie outside the set.
% Use this bound to choose an initial box containing the set, then subdivide it to bound each coordinate.
cap_interval = [adjacent(cap, -1), adjacent(cap, 1)];
r = 1;
threshold = adjacent(36 * cap_interval(2), 1);
while r * r < threshold && isfinite(r^4)
    r = 2 * r;
end
if ~isfinite(threshold) || ~isfinite(r^4)
    error('han_section_iv_gevp:ProjectionOverflow', ...
        'The sublevel enclosure exceeds double precision at this cap.');
end

[powers, ~, group] = unique([vnum(:, 1:2); vden(:, 1:2)], 'rows');
n = size(vnum, 1);
count = size(powers, 1);
num = accumarray(group(1:n), vnum(:, 7), [count, 1]);
den = accumarray(group(n+1:end), vden(:, 7), [count, 1]);
% Align the numerator and denominator coefficients by monomial and store the coefficients of vnum - cap*vden as intervals.
coeffs = interval_add([num, num], interval_mul([-den, -den], cap_interval));
bounds = zeros(2);
for coordinate = 1:2
    bounds(1, coordinate) = project_endpoint(r, coordinate, -1, powers, coeffs);
    bounds(2, coordinate) = project_endpoint(r, coordinate, 1, powers, coeffs);
end
end


function endpoint = project_endpoint(radius, coordinate, direction, powers, coeffs)
% Store each box as [x1 lower, x2 lower, x1 upper, x2 upper].
% Maximize direction*coordinate. inner comes from a point confirmed to lie in the set,
% and outer is an upper bound from boxes that may intersect the set.
boxes = [-radius, -radius, radius, radius];
edge = coordinate + 2 * (direction > 0);
inner = 0;  % The origin satisfies the constraint.
outer = radius;
box_count = 0;
for step = 1:80
    box_count = box_count + size(boxes, 1);
    optimistic = direction * boxes(:, edge);
    range = projection_range(boxes, powers, coeffs);
    %   A nonpositive upper bound puts the whole box inside the set. A positive lower bound puts it outside.
    %   Among the remaining boxes, keep only those whose endpoints can improve inner.
    inside = range(:, 2) <= 0;
    inner = max([inner; optimistic(inside)]);
    active = range(:, 1) <= 0 & optimistic > inner;
    boxes = boxes(active, :);
    optimistic = optimistic(active);
    outer = max([inner; optimistic]);
    if outer - inner <= 1e-6 || box_count + 2 * size(boxes, 1) > 250000
        break
    end

    widths = boxes(:, 3:4) - boxes(:, 1:2);
    centers = boxes(:, 1:2) + widths / 2;
    %   Evaluate the midpoint as well and update inner if the point is in the set.
    %   Bisect active boxes along their longest coordinate axis.
    point_range = projection_range([centers, centers], powers, coeffs);
    inner = max([inner; direction * centers(point_range(:, 2) <= 0, coordinate)]);
    active = optimistic > inner;
    boxes = boxes(active, :);
    widths = widths(active, :);
    centers = centers(active, :);
    outer = max([inner; optimistic(active)]);
    if outer - inner <= 1e-6
        break
    end
    [~, split] = max(widths, [], 2);
    lower = sub2ind(size(boxes), (1:size(boxes, 1)).', split);
    upper = lower + 2 * size(boxes, 1);
    middle = centers(lower);
    if any(middle <= boxes(lower) | middle >= boxes(upper))
        break
    end
    first = boxes;
    second = boxes;
    first(upper) = middle;
    second(lower) = middle;
    boxes = [first; second];
end
% Return the outer bound even when the loop stops at the width tolerance or the work limit.
endpoint = direction * outer;
end


function result = projection_range(boxes, powers, coeffs)
% For each box, first bound the required powers of x1 and x2, then sum the intervals for the weighted terms.
n = size(boxes, 1);
x = boxes(:, [1, 3]);
y = boxes(:, [2, 4]);
x2 = interval_square(x);
y2 = interval_square(y);
xp = {ones(n, 2), x, x2, [], interval_square(x2)};
yp = {ones(n, 2), y, y2, [], interval_square(y2)};
result = zeros(n, 2);
for i = 1:size(powers, 1)
    term = interval_mul(xp{powers(i, 1)+1}, yp{powers(i, 2)+1});
    result = interval_add(result, interval_mul(coeffs(i, :), term));
end
end


%% 11. Taylor remainder bounds and outward rounding
% Bound the ranges of the sine and exponential derivatives and round interval endpoints outward.
function value = sine_derivative_interval(order, domain)
% The successive derivatives of sin cycle through sin, cos, -sin, and -cos.
% If the interval contains |x| > 7, use the common bound [-1,1].
% Otherwise, bound the range using the endpoint values and any extrema ±1 that may lie in the interval.
if any(abs(domain) > 7)
    value = [-1, 1];
    return
end
is_cos = mod(order, 2) == 1;
values = [trig_at(domain(1), is_cos); trig_at(domain(2), is_cos)];
half_pi = [adjacent(pi/2, -1), adjacent(pi/2, 1)];
for index = (-3-is_cos):2:(5-is_cos)
    critical = interval_mul([index, index], half_pi);
    if critical(1) <= domain(2) && critical(2) >= domain(1)
        extremum = (-1)^floor(index/2);
        values(end+1, :) = [extremum, extremum]; %#ok<AGROW>
    end
end
value = [max(-1, min(values(:, 1))), min(1, max(values(:, 2)))];
if mod(order, 4) >= 2
    value = -fliplr(value);
end
end


function value = trig_at(point, is_cos)
% For |point| <= 7, the absolute Taylor remainder after truncating at degree 49 or 50 is
% bounded by 7^50/50! or 7^51/51!, respectively. Both bounds are below 1e-20.
term = [point, point];
degree = 1;
if is_cos
    term = [1, 1];
    degree = 0;
end
negative_square = -fliplr(interval_square([point, point]));
value = term;
for next_degree = degree+2:2:50
    term = interval_mul(interval_mul(term, negative_square), ...
        reciprocal_interval(next_degree * (next_degree - 1)));
    value = interval_add(value, term);
end
value = interval_add(value, [-1e-20, 1e-20]);
end


function value = exp_at(point)
% Halve the argument until |point| <= 0.5. In this range the absolute remainder of the
% degree-18 Taylor expansion of exp is bounded by 2*(0.5)^19/19! < 1e-20.
% Apply exp(2*x)=exp(x)^2 by squaring the interval once for each halving
% to recover an enclosure at the original point.
halvings = 0;
while abs(point) > 0.5
    point = point / 2;
    halvings = halvings + 1;
end
term = [1, 1];
value = term;
for degree = 1:18
    term = interval_mul(interval_mul(term, [point, point]), reciprocal_interval(degree));
    value = interval_add(value, term);
end
value = interval_add(value, [-1e-20, 1e-20]);
for i = 1:halvings
    value = interval_square(value);
end
end


function bounds = reciprocal_interval(integer)
reciprocal = 1 / integer;
bounds = [adjacent(reciprocal, -1), adjacent(reciprocal, 1)];
end


function value = interval_add(a, b)
% Round the lower and upper bounds outward to their adjacent floating-point numbers.
value = [adjacent(a(:, 1) + b(:, 1), -1), adjacent(a(:, 2) + b(:, 2), 1)];
end


function value = interval_mul(a, b)
% Take the minimum and maximum of the four endpoint products and round them outward.
products = [a(:, 1).*b(:, 1), a(:, 1).*b(:, 2), a(:, 2).*b(:, 1), a(:, 2).*b(:, 2)];
value = [adjacent(min(products, [], 2), -1), adjacent(max(products, [], 2), 1)];
end


function value = interval_square(a)
limits = abs(a);
lower = min(limits, [], 2);
lower(a(:, 1) <= 0 & a(:, 2) >= 0) = 0;
upper = max(limits, [], 2);
value = [max(0, adjacent(lower.*lower, -1)), adjacent(upper.*upper, 1)];
end


function y = adjacent(x, direction)
% Return the adjacent IEEE 754 double-precision value in the specified direction, including subnormal values.
flat = x(:);
bits = typecast(flat, 'uint64');
nonzero = flat ~= 0 & ~isnan(flat) & flat ~= direction * Inf;
increase = (flat > 0) == (direction > 0);
bits(nonzero & increase) = bits(nonzero & increase) + uint64(1);
bits(nonzero & ~increase) = bits(nonzero & ~increase) - uint64(1);
bits(flat == 0) = bitor(uint64(1), bitshift(uint64(direction < 0), 63));
y = reshape(typecast(bits, 'double'), size(x));
end
