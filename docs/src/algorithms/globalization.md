```@meta
CurrentModule = GeometricSolvers
```

# [Globalization](@id globalization)

A globalization decides how far a step goes along the direction of the method. The package has
five kinds:

- **line searches** ([`Static`](@ref), [`Backtracking`](@ref), [`Bisection`](@ref),
  [`StrongWolfe`](@ref)) search along the direction `d` on the merit
  ``\varphi(\alpha) = \|F(x + \alpha d)\|_2^2``. They serve [`Newton`](@ref) and [`Picard`](@ref),
  and, through a line function of the caller, any smooth objective.
- **damping by natural monotonicity** ([`NaturalMonotonicity`](@ref)) shortens the step along `d`
  too, but tests a trial in the norm of a Newton correction, which a scaling of the equations
  leaves unchanged where the solve keeps every direction. It needs the factor of the Jacobian and
  serves [`Newton`](@ref) only.
- **the filter on block norms** ([`BlockFilter`](@ref)) shortens the step along `d` too, until
  it improves at least one block of the residual against the current iterate, and at least one
  against each earlier iterate that it keeps. It serves [`Newton`](@ref) on an array iterate only.
- **trust-region and damped steps** ([`DogLeg`](@ref), [`LevenbergMarquardt`](@ref)) change the
  direction itself. They serve [`Newton`](@ref) only, which keeps the radius or the damping
  parameter in its state.
- **pseudo-transient continuation** ([`PseudoTransient`](@ref)) changes the direction too: it adds
  a multiple of a mass to the Jacobian, so that the steps follow a flow to its steady state. It
  tests no trial, and serves [`Newton`](@ref) only, which keeps the pseudo-time step in its state.

A line search is scalar code: [`linesearch`](@ref) sees the line only through ``\varphi`` and its
derivative ``\varphi'``, or [`φφ′`](@ref GeometricSolvers.φφ′), which gives both. It allocates
nothing and never throws, so the same search runs on the host and inside a kernel. The slope
``\varphi'(0)`` of a Newton direction is known exactly (``-2\varphi(0)`` for an exact step); for an
inexact or a Picard step it is one Jacobian–vector product. The iteration cap of a search is its
own `maxiter` field.

The example of this page is ``F(x) = \arctan(x)`` from ``x_0 = 3``, where the full Newton step
overshoots and the iterates grow:

```jldoctest globalization
julia> using GeometricSolvers

julia> prob = NonlinearProblem((x, p) -> atan(x));

julia> solve(prob, 3.0, Newton())[2].code === SUCCESS
false
```

## `Static`

[`Static`](@ref)`(α = 1.0)` takes the fixed step `α` and evaluates nothing. It is the default and
the common case inside an integrator, where the start is close to the solution.

## `Backtracking`

[`Backtracking`](@ref)`(; c₁ = 1e-4, p = 0.5, expand = false, nonmonotone = 0, maxiter = 100)` is
the Armijo line search with safeguarded quadratic and cubic interpolation. It shrinks the trial
step until the sufficient decrease condition
``\varphi(\alpha) - \varphi(0) \le c_1 \alpha \varphi'(0)`` holds, with a round-off allowance.
For an inexact step it tests the decrease of the residual norm against the linear residual of the
step instead. It needs one residual evaluation per trial.

With `expand = true` it lengthens an accepted first trial: it extrapolates with the quadratic
through ``\varphi(0)``, ``\varphi'(0)`` and the merit of the best step, by a factor of at most
10 per trial and for at most three trials, and returns the best step. This serves a direction that
is too short, such as an unscaled gradient. An inexact step is not lengthened.

A trial whose merit is not finite gives no model to interpolate. The ``k``-th such trial of a
search multiplies ``\alpha`` by ``10^{-2^{k-1}}``, so after ``k`` of them the step is ``2^k - 1``
decades shorter, but not below the step floor. From a first trial ``D`` decades above the largest
step with a finite merit, ``\lceil \log_2(D + 1) \rceil`` cuts therefore reach a finite merit. The
last cut spans up to ``2^{k-1}`` decades, so the accepted step can lie far below the longest step
that the merit allows. Where the trial directly before the accepted one is not finite, the search
bisects the interval between the two in ``\log \alpha``. Each trial halves the decades between the
ends, and the bisection stops where they differ by at most a factor 10, after about ``k - 1``
trials, or after `maxiter` trials of the search. A trial of the bisection replaces the best step
where its merit is finite and lower and passes the acceptance test; otherwise it is the new upper
end.

```jldoctest globalization
julia> x, status = solve(prob, 3.0, Newton(; globalization = Backtracking()));

julia> status.code === SUCCESS && abs(x) < 1e-8
true
```

### Non-monotone backtracking

Where the level sets of the merit are curved, a full step along the direction can raise the merit
although it makes progress, and a search that asks for a decrease at each step then takes many
short steps. With `nonmonotone = η`, ``0 < \eta < 1``, the acceptance test compares with an average
``C_k`` of the merits ``\varphi_0, \dots, \varphi_k`` of the iterates instead of ``\varphi(0) =
\varphi_k``:

```math
\varphi(\alpha) - C_k \le \min\bigl(0,\; c_1 \alpha \varphi'(0) + \tau\bigr),
```

with ``\tau`` the round-off of ``C_k``. An inexact step, whose linear residual is at most
``\rho \|F(x)\|``, keeps its own test, also with ``C_k`` in the place of ``\varphi(0)``. With
``\rho(\alpha) = |1 - \alpha| + \alpha \rho`` it needs ``\rho(\alpha) < 1`` and

```math
\varphi(\alpha) - C_k \le
    \min\bigl(0,\; ([1 - c_1 (1 - \rho(\alpha))]^2 - 1)\, C_k + \tau\bigr).
```

The average is that of Zhang and Hager (2004), with
``C_0 = \varphi_0`` and ``Q_0 = 1``:

```math
Q_{k+1} = \eta Q_k + 1, \qquad
C_{k+1} = \frac{\eta Q_k C_k + \varphi_{k+1}}{Q_{k+1}}.
```

``C_k`` is a weighted mean in which the merit of the iterate ``i`` has the weight
``\eta^{k-i}``. A small ``\eta`` follows the current merit, and one near 1 weights all merits alike.
The default `nonmonotone = 0` is the monotone search. The interpolation still goes through
``\varphi(0)`` and ``\varphi'(0)``, and `nonmonotone` combines with `expand`. The two numbers
``(C_k, Q_k)`` are part of the state of [`Newton`](@ref) and [`Picard`](@ref), with factor reuse, in
a combinator and under an elimination too; a step that is not taken leaves them. In a combinator,
the average of a member counts the merit after each of its own steps, and the merit of the iterate
that it is given where that differs from the last one. Iterates that the other members pass between
themselves are not counted.

The merit can rise from one iterate to the next, but an accepted step ends below ``C_k``. In a
combinator, another member can raise the merit above the average of a member. The search of that
member then tests against ``\varphi(0)``, as the monotone one does, so its step can end above
``C_k``, but not above ``\varphi(0)``.

Two consequences of the average follow. A step at the round-off floor of the residual is `SUCCESS`
and not `STALLED` while ``C_k`` is far above the merit, so a solve with a tolerance below that floor
can end with `MAXITERS` where the monotone search ends with `STALLED`. And a direction whose full
step overshoots, such as that of a [`Picard`](@ref) iteration that is no contraction, is shortened
later than under the monotone search, so the solve can take more steps.

The example is the gradient of ``100 (x_2 - x_1^2)^2 + (1 - x_1)^2``, whose zero ``(1, 1)`` lies in a
curved valley. From ``(-1.2, 1)`` the monotone search follows the valley in short steps:

```jldoctest globalization
julia> using StaticArrays: SVector

julia> valley = NonlinearProblem((x, p) -> SVector(
           -400 * x[1] * (x[2] - x[1]^2) - 2 * (1 - x[1]), 200 * (x[2] - x[1]^2)));

julia> run(η) = solve(valley, SVector(-1.2, 1.0),
           Newton(; globalization = Backtracking(; nonmonotone = η)); max_iterations = 1000);

julia> (x, monotone), (y, nonmonotone) = run(0), run(0.85);

julia> monotone.code === nonmonotone.code === SUCCESS
true

julia> isapprox(x, [1, 1]; atol = 1e-5) && isapprox(y, [1, 1]; atol = 1e-5)
true

julia> nonmonotone.iterations < monotone.iterations
true
```

## `Bisection`

[`Bisection`](@ref)`(; αmax = 65536.0, maxiter = 100)` brackets a sign change of ``\varphi'`` from
``-`` to ``+`` and bisects it, so a bracketed search returns a minimiser of the merit along the
line, never a maximiser. Where ``\varphi'`` stays negative up to `αmax`, it returns the step
`αmax`, and after `maxiter` trials it ends with `LINESEARCH_FAILED`. It costs one ``\varphi'``
per trial: one for each doubling of the trial step while ``\varphi'`` stays negative, then one
for each bisection. While the lower end of the bracket is ``0``, the bisections grow with
``\log_2 \log_2`` of the ratio of the trial step to the step floor; a bracket with a positive
lower end is bisected to a relative width of ``\sqrt{\varepsilon}``. It can take a step longer
than the trial step.

```jldoctest globalization
julia> x, status = solve(prob, 3.0, Newton(; globalization = Bisection()));

julia> status.code === SUCCESS && abs(x) < 1e-8
true
```

## `StrongWolfe`

[`StrongWolfe`](@ref)`(; c₁ = 1e-4, c₂ = 0.9, αmax = 65536.0, approximate = false, maxiter = 100)`
finds a step that satisfies the strong Wolfe conditions

```math
\varphi(\alpha) - \varphi(0) \le c_1 \alpha \varphi'(0), \qquad
|\varphi'(\alpha)| \le c_2 |\varphi'(0)|,
```

in a bracketing phase, which doubles the trial step, and a zoom phase, which interpolates inside
the bracket. A trial that fails the first condition costs one ``\varphi``, and a trial that
passes it one ``\varphi`` and one ``\varphi'``.

```jldoctest globalization
julia> x, status = solve(prob, 3.0, Newton(; globalization = StrongWolfe()));

julia> status.code === SUCCESS && abs(x) < 1e-8
true
```

With `approximate = true`, a trial whose merit is within the round-off ``\tau`` of ``\varphi(0)`` is
judged by its slope: the approximate Wolfe condition
``\varphi'(\alpha) \le (2 c_1 - 1) \varphi'(0)`` of Hager and Zhang (2005) replaces the first
condition there. The next section uses it.

## A line search on a general objective

The merit of a line search is any smooth function of the step, so a search serves a minimisation
too. A type of the caller defines [`φ`](@ref GeometricSolvers.φ), the objective along the line, and
[`φ′`](@ref GeometricSolvers.φ′), its slope. Where one evaluation gives both, it also defines
[`φφ′`](@ref GeometricSolvers.φφ′), and [`StrongWolfe`](@ref) then evaluates each trial once. The
example is ``f(x) = \sum_i \cosh(x_i) - 10``, whose minimum ``f(0) = -8`` in two dimensions is not
zero:

```jldoctest globalization
julia> import GeometricSolvers: linesearch, φ, φ′, φφ′

julia> f(x) = sum(cosh, x) - 10; ∇f(x) = sinh.(x);

julia> struct Ray{V}
           x::V
           d::V
       end

julia> φ(r::Ray, α) = f(r.x + α * r.d);

julia> φ′(r::Ray, α) = sum(∇f(r.x + α * r.d) .* r.d);

julia> φφ′(r::Ray, α) = (φ(r, α), φ′(r, α));

julia> function descend(search, x)
           for _ in 1:100
               g = ∇f(x)
               sqrt(sum(abs2, g)) ≤ 1e-10 && return x, SUCCESS
               result = linesearch(search, Ray(x, -g), -sum(abs2, g), f(x), 1.0)
               result.code === SUCCESS || return x, result.code
               x += result.α * -g
           end
           return x, sqrt(sum(abs2, ∇f(x))) ≤ 1e-10 ? SUCCESS : MAXITERS
       end;

julia> x, code = descend(StrongWolfe(; approximate = true), [1.0, 0.5]);

julia> code === SUCCESS && maximum(abs, x) < 1e-9
true
```

The third argument is the slope ``\varphi'(0)``, which the caller has from its gradient, and the
fourth the merit ``\varphi(0)``. Near the minimiser the objective changes by about the square of
the gradient, so a test on its values cannot see a decrease once ``\|\nabla f\|`` is below about
``\sqrt{\varepsilon |f|}``, here 4e-8. The same descent without `approximate` ends there with
another return code:

```jldoctest globalization
julia> descend(StrongWolfe(), [1.0, 0.5])[2] === SUCCESS
false
```

A caller runs a non-monotone search with its own iteration: the optional last argument `φ_ref` of
[`linesearch`](@ref) is the reference merit of [`Backtracking`](@ref), and the caller keeps the
average ``C_k`` and its weight ``Q_k``. The search reads the argument whatever the value of
`nonmonotone`. A reference below ``\varphi(0)`` counts as ``\varphi(0)``. With one that is not
finite the search returns `NONFINITE` and evaluates nothing, except where ``\varphi(0)`` is the same
value: the anchor is then checked as in a call without a reference, which costs one ``\varphi'``
where the slope is measured. The other searches ignore the reference. Here the unit step along the
negative gradient from ``(3, 0)`` raises the objective from 1.1 to 549, and the search accepts it
below a reference of 1000:

```jldoctest globalization
julia> x = [3.0, 0.0]; g = ∇f(x); ray = Ray(x, -g); slope = -sum(abs2, g);

julia> linesearch(Backtracking(), ray, slope, f(x), 1.0).α < 1
true

julia> result = linesearch(Backtracking(), ray, slope, f(x), 1.0, Inf, 1000.0);

julia> result.α, result.code === SUCCESS, result.φ > f(x)
(1.0, true, true)

julia> average(η, C, Q, φ₊) = ((η * Q * C + φ₊) / (η * Q + 1), η * Q + 1);

julia> C, Q = average(0.85, 1000.0, 1.0, result.φ);

julia> result.φ < C < 1000
true
```

## `NaturalMonotonicity`

The equations ``F(x) = 0`` and ``D F(x) = 0``, with a nonsingular matrix ``D``, have the same roots
and the same Newton directions. A line search on ``\|F\|`` still takes different steps on the two,
because ``D`` changes the norm that it tests.
[`NaturalMonotonicity`](@ref)`(; λ_min = 1e-4, θ_max = 0.5, maxiter = 20)` is a damping by the
natural monotonicity test of Deuflhard (2011), which measures a trial in the norm of the simplified
Newton correction

```math
\bar d(\alpha) = -J(x)^{-1} F(x + \alpha d), \qquad d = -J(x)^{-1} F(x).
```

``D`` cancels in both, so the steps do not depend on it, up to the round-off of the solves and where
each solve keeps every direction. A trial is accepted when

```math
\theta(\alpha) = \frac{\|\bar d(\alpha)\|_2}{\|d\|_2} \le 1 - (1 - \theta_{\max})\, \alpha,
```

and each trial also gives an estimate of the nonlinearity along the step, which is zero for an
affine ``F``:

```math
h(\alpha) = \frac{2\, \|\bar d(\alpha) - (1 - \alpha) d\|_2}{\alpha^2\, \|d\|_2}.
```

A rejected trial is followed by ``\alpha \leftarrow \max(\lambda_{\min},
\mathrm{clamp}(1/h, \alpha/10, \alpha/2))``. The first step of a solve tries ``\alpha = 1``, and each
later one ``\alpha = \mathrm{clamp}(1/h_0, \lambda_{\min}, 1)`` with the prediction
``h_0 = h\, \|d\| / \|d_{\mathrm{prev}}\|`` from the last accepted trial. A trial costs one evaluation
of `F` and one solve with the factor that the step already holds. A step that rejects the trial at
``\lambda_{\min}``, or the trial number `maxiter`, ends the solve with `LINESEARCH_FAILED`, or returns
`STALLED` where that trial point rounds to ``x``.

The example solves one system as it stands and with its equations scaled by ``2^{10}`` and
``2^{-10}``. The iterations of `NaturalMonotonicity` agree, and the first step of
[`Backtracking`](@ref) depends on the scaling:

```jldoctest globalization
julia> using StaticArrays: SMatrix

julia> F(x, D) = D * SVector(x[1]^2 + x[2]^2 - 2, exp(x[1] - 1) + x[2]^3 - 2);

julia> system, D₁, D₂ = NonlinearProblem(F), SMatrix{2, 2}(1.0, 0, 0, 1),
           SMatrix{2, 2}(2.0^10, 0, 0, 2.0^-10);

julia> steps(globalization, D, n) = solve(system, SVector(2.0, 0.5), Newton(; globalization), D;
           max_iterations = n, f_abstol = 1e-12, f_reltol = 0);

julia> (x, a), (y, b) = steps(NaturalMonotonicity(), D₁, 100), steps(NaturalMonotonicity(), D₂, 100);

julia> a.code === b.code === SUCCESS && a.iterations == b.iterations
true

julia> isapprox(x, [1, 1]; atol = 1e-8) && isapprox(y, [1, 1]; atol = 1e-8)
true

julia> first_step(globalization, D) = steps(globalization, D, 1)[2].stepnorm;

julia> first_step(NaturalMonotonicity(), D₁) ≈ first_step(NaturalMonotonicity(), D₂)
true

julia> first_step(Backtracking(), D₁) ≈ first_step(Backtracking(), D₂)
false
```

The invariance has three limits. The stopping tests of [`Options`](@ref) read ``\|F(x)\|``, so a
scaling can change the step at which a solve ends. The round-off of a solve grows with the
condition of ``D J``, so a [`QRFactorization`](@ref) loses accuracy under a badly scaled ``D``. And
an [`SVDFactorization`](@ref) drops each direction below its cutoff: where it drops one of ``D J`` or
of ``J``, the steps can differ by more than round-off.

`NaturalMonotonicity` needs the factor of the Jacobian at the current iterate. It raises an
`ArgumentError` for `reuse = k`, a [`Refinement`](@ref) or a [`GMRESRefinement`](@ref),
`regularization > 0`, a matrix-free linear method, a [`KroneckerFactorization`](@ref), a
factorisation precision below the element type of the iterate, and a
[`LeastSquaresProblem`](@ref).

## `BlockFilter`

In a coupled system the equations of one field can have other units than those of the next, and the
norm of the whole residual then shows the field with the largest numbers only.
[`BlockFilter`](@ref)`(partition; γ = 1e-4, max_entries = 16, maxiter = 12)` is a filter method after
Gould, Leyffer and Toint (2004). The owner sets of a [`BlockPartition`](@ref) split the residual into
blocks ``F_i``, and the step compares the norms ``θ_i(x) = \|F_i(x)\|_2`` with those of the current
iterate and of earlier iterates, the entries ``θ^{(j)}`` of the filter.

With the scale ``s_i``, the largest ``θ_i`` at the iterates from which the solve has taken a step,
the current one included, a trial passes an entry when at least one block with ``s_i > 0`` satisfies

```math
\frac{θ_i(x + α d)}{s_i} \le
    \frac{θ_i^{(j)}}{s_i} - γ\, \Big\|\big(θ_l^{(j)} / s_l\big)_{s_l > 0}\Big\|_2 .
```

The step tries ``α = 1, 1/2, 1/4, \dots`` along the Newton direction and accepts the first trial whose
block norms are finite and that passes the current iterate and every entry. Each trial costs one
evaluation of `F` and one norm per block. The paper combines its filter with a trust region; the
backtracking, the scales and the margin are the form of this package. The margin is a part of the
norm of all scaled blocks, so a block that is solved, whose norm is zero or round-off, does not let
a trial pass while another block is large.

Before the trials, the norms of the current iterate enter the filter. An entry dominates another one
when it is at most as large in every block, and only entries that no other one dominates stay. Where
the filter is full, the entry with the largest ``\max_i θ_i^{(j)} / s_i`` leaves it first.

The example couples a field of one equation to a field of two, which has the unit `c`. A factor on
all equations of a block cancels in the test, and in the Newton direction where
`regularization = 0` and the solve keeps every direction, which an [`SVDFactorization`](@ref) with a
cutoff need not do. So the steps here do not depend on `c`, up to round-off:

```jldoctest globalization
julia> function fields!(y, x, c)
           y[1] = atan(x[1])
           y[2] = c * (x[2] + 2x[3] - 3 + atan(x[1])) / 10
           y[3] = c * (x[2] - x[3])
           return y
       end;

julia> fields, partition = NonlinearProblem(fields!), BlockPartition([1:1, 2:3], [1:1, 2:3]);

julia> filtered(c, n) = solve(fields, [10.0, 3.0, -4.0],
           Newton(; globalization = BlockFilter(partition)), c; max_iterations = n, f_reltol = 1e-12);

julia> x, status = filtered(1e6, 100);

julia> status.code === SUCCESS && isapprox(x, [0, 1, 1]; atol = 1e-5)
true

julia> all(n -> filtered(1.0, n)[2].stepnorm ≈ filtered(1e6, n)[2].stepnorm, 1:6)
true

julia> solve(fields, [10.0, 3.0, -4.0], Newton(), 1e6)[2].code === SUCCESS
false
```

The stopping tests of [`Options`](@ref) read ``\|F(x)\|`` and not the blocks, so a factor on one block
can change the step at which a solve ends.

An accepted step may raise the norm of the whole residual, because one block decides it. No global
convergence is claimed: the steps that solve one block can move another unknown away from its root,
and the solve can then fail. Where all `maxiter` trials are rejected, the step returns
`LINESEARCH_FAILED`, or `STALLED` where the last trial point rounds to ``x`` or no block norm changes
there by more than its round-off. With `regularization > 0` the direction is not the Newton direction,
and a small step along it need not lower any block.

`BlockFilter` runs on an array iterate, on the host or on a device. It raises an `ArgumentError` for
`reuse = k`, a matrix-free linear method, a [`KroneckerFactorization`](@ref), a
[`LeastSquaresProblem`](@ref), a `Number` or `StaticArray` iterate, which includes every
[`solve_batch!`](@ref), and a partition whose index count is not the length of the iterate.

## `DogLeg`

[`DogLeg`](@ref)`(; radius = nothing)` is the trust-region globalization on the dogleg curve of
Pawlowski, Simonis, Walker and Shadid (2008). The step is the Newton step inside the radius, the
Cauchy step when the Cauchy point lies outside it, and otherwise the point of the radius on the
segment between them. A rejected trial shrinks the radius and chooses again on the same curve,
without a new Jacobian or factorisation. A singular factor gives the Cauchy step, so `DogLeg`
continues where a line search along a Newton direction has no direction.

```jldoctest globalization
julia> x, status = solve(prob, 3.0, Newton(; globalization = DogLeg()));

julia> status.code === SUCCESS && abs(x) < 1e-8
true
```

With a [`GMRES`](@ref) linear solver, `DogLeg` runs on the Arnoldi relation of one unrestarted
cycle without a preconditioner.

## `LevenbergMarquardt`

[`LevenbergMarquardt`](@ref)`(R = Float64; μ₀, μ_min, μ_max, μ_decrease, μ_increase, ρ_accept, scaling, update, residual_power, geodesic, α_geo)`
computes the trial step from the damped model
``(J^\mathsf{H} J + \mu D^\mathsf{T} D)\, \delta = -J^\mathsf{H} F`` and adapts ``\mu`` from the
gain ratio of the actual and the predicted reduction. A rejected trial raises ``\mu`` and solves
again, without a new Jacobian. With [`SVDFactorization`](@ref) and `scaling = :none` each trial
reuses one SVD of ``J``; with the other factorisations, or with `scaling = :diagonal`, the stacked
path reduces `[J | -F]` once per step and each trial eliminates only its own damping rows by Givens
rotations, so ``J^\mathsf{H} J`` is never formed. It serves a [`NonlinearProblem`](@ref), a
[`StationarityProblem`](@ref) and a [`LeastSquaresProblem`](@ref).

```jldoctest globalization
julia> x, status = solve(prob, 3.0, Newton(; globalization = LevenbergMarquardt()));

julia> status.code === SUCCESS && abs(x) < 1e-8
true
```

`scaling = :diagonal` scales the damping by the column norms of ``J``. The stacked path indexes
scalars and runs on a host array only. `LevenbergMarquardt` takes no refinement and no factor
reuse.

Three options change the schedule of ``\mu`` or the step. They are off by default and combine with
each other, with both scalings and with every factorisation that the method takes.

`update = :nielsen` replaces the constant factors `μ_decrease` and `μ_increase` by those of Nielsen
(1999). An accepted step multiplies ``\mu`` by ``\max(1/3, 1 - (2\rho - 1)^3)``, a continuous function
of the gain ratio ``\rho``, and the rejected trials of a step multiply it by 2, 4, 8 and so on.

`residual_power = δ`, with ``1 \le \delta \le 2``, multiplies ``\mu`` after an accepted step by
``(\|F(x_+)\|/\|F(x)\|)^\delta`` too, and clamps it to `[max(μ_min, 4 eps), μ_max]`. At a root where
``J`` is rank-deficient, the constant factors lower ``\mu`` by the same ratio at each step, and the
convergence falls towards a linear one. With the option it is quadratic, where ``\|F(x)\|`` bounds
the distance of ``x`` to the set of the roots, as on the circle of roots of this system:

```jldoctest globalization
julia> circle = NonlinearProblem((F, x, p) -> (F .= (x[1]^2 + x[2]^2 - 1) .* (1, 2); nothing));

julia> steps(lm) = solve(circle, [1.2, 0.5], Newton(; globalization = lm);
           f_abstol = 1e-14, f_reltol = 0)[2];

julia> plain = steps(LevenbergMarquardt(; μ₀ = 100));

julia> power = steps(LevenbergMarquardt(; μ₀ = 100, residual_power = 2));

julia> power.code === SUCCESS && power.iterations < plain.iterations
true
```

The limits of the option:

- The quadratic tail needs that local error bound, up to a constant factor, near the root. It holds
  on the circle above, but a smooth set of roots does not imply it: the roots of
  ``F(x) = (x_1^2, 0)`` form a line, and the tail there is linear. At an isolated singular root, such
  as that of ``x_1^2 = 0``, the tail stays linear too.
- It ends where ``\mu`` meets its lower bound `max(μ_min, 4 eps)`.
- Far from a root, a step that reduces the residual much leaves a small ``\mu``, and the next step can
  reject more trials.
- Yamashita and Fukushima (2001) and Fan and Yuan (2005) prove the quadratic rate for a damping
  proportional to ``\|F\|^\delta``. They are cited for that damping, and not for a theorem on the
  multiplier of this option, which lowers the previous ``\mu``.

`geodesic = true` adds the geodesic acceleration of Transtrum, Machta and Sethna (2011) to the damped
step ``v``. One more evaluation of ``F``, at ``x + v/10``, gives the second derivative ``f_{vv}`` of the
residual along ``v``, and one more solve with the factor of the trial gives the correction
``a = -\tfrac12 (J^\mathsf{H} J + \mu D^\mathsf{T} D)^{-1} J^\mathsf{H} f_{vv}``. Where
``2\|a\| \le \alpha_{geo}\|v\|``, the ratio test of Transtrum and Sethna (2012) with `α_geo = 0.75` by
default, the trial step is ``v + a``, which follows a curved valley. The paper rejects every step that
fails the ratio test. Here the trial then still tests ``v``, and accepts it at ``\rho > 9/10``. This fit
has the residuals of a narrow valley along ``x_2 = x_1^2``:

```jldoctest globalization
julia> valley = LeastSquaresProblem(
           (F, x, p) -> (F .= (1000 * (x[2] - x[1]^2), 1 - x[1], (1 - x[1]) / 2); nothing), 3);

julia> steps(lm) = solve(valley, [-1.2, 1.0], GaussNewton(; globalization = lm);
           f_abstol = 1e-10, f_reltol = 0, max_iterations = 1000)[2];

julia> plain = steps(LevenbergMarquardt(; μ₀ = 1e-2));

julia> geodesic = steps(LevenbergMarquardt(; μ₀ = 1e-2, geodesic = true));

julia> geodesic.code === SUCCESS && 2 * geodesic.iterations < plain.iterations
true
```

## A residual with a limited domain

Some residuals are defined on a part of the space only, such as one with a logarithm, or one on a
map whose Jacobian determinant must keep its sign. Such a residual holds its own predicate and
returns `NaN` times its argument outside:

```julia
residual(x, p) = feasible(x) ? F(x) : NaN * x
```

The product `NaN * x` has the shape of `x`, so this form needs a residual of the same shape. An
in-place residual writes `y .= NaN`, which also serves a [`LeastSquaresProblem`](@ref) with more
residuals than unknowns. This is the whole interface, and no globalization has an option for a
domain: the merit of a point outside is then `NaN`, which fails every comparison of an acceptance
test. So [`Backtracking`](@ref), [`StrongWolfe`](@ref) and [`DogLeg`](@ref) reject a trial outside
as they reject one that raises the merit, and shorten the step.

For a `Float32` scalar or `SVector` `x`, `NaN * x` is a `Float64` value. The type of the residual
then depends on the value of `x`, and the solve allocates; `oftype(first(x), NaN) * x` keeps the
type.

```jldoctest globalization
julia> guarded = NonlinearProblem((x, p) -> x > 0 ? log(x) : NaN * x);

julia> x, status = solve(guarded, 5.0, Newton(; globalization = Backtracking()));

julia> status.code === SUCCESS && isapprox(x, 1; atol = 1e-7)
true
```

The first full Newton step from 5 ends at ``5 - 5 \log 5 \approx -3``, outside the domain.

**The start must lie inside.** A start outside has no merit to compare with, and the solve returns
`NONFINITE`:

```jldoctest globalization
julia> solve(guarded, -5.0, Newton(; globalization = Backtracking()))[2].code === NONFINITE
true
```

**An action returns `NaN` times a sum over its argument, not a constant `NaN`.** A
[`StationarityProblem`](@ref) differentiates its action, and the derivative of a constant is zero.
Outside, the residual of an action with a constant `NaN` is then zero, so a point outside looks like
a stationarity point, and the solve reports `SUCCESS` there. The product `NaN * sum(x)` has the
derivative `NaN`. The example is the action ``\sum_i (x_i \log x_i - x_i)``, with the stationarity
point ``x_i = 1``:

```jldoctest globalization
julia> action(outside) = StationarityProblem(
           (x, p) -> all(>(0), x) ? sum(t -> t * log(t) - t, x) : outside(x));

julia> method = Newton(; globalization = StrongWolfe(), linsolve = MINRESQLP());

julia> x, status = solve(action(x -> NaN * sum(x)), [5.0, 4.0, 6.0], method);

julia> status.code === SUCCESS && isapprox(x, ones(3); atol = 1e-6)
true

julia> x, status = solve(action(x -> eltype(x)(NaN)), [5.0, 4.0, 6.0], method);

julia> status.code === SUCCESS, all(>(0), x)
(true, false)
```

[`Steihaug`](@ref) takes an action in the same form.

Three limits remain. A predicate sees only the points at which it is tested: one that tests the
Jacobian determinant of a map at the quadrature points says nothing about the map between them. The
status does not tell a point outside from an overflow, because the merit is not finite in both
cases; a residual that must tell them apart records it itself. And [`Backtracking`](@ref) does not
reach an edge below its step floor, which for an exact Newton step is `2eps` of the full step:
every trial then lies outside, and the solve ends with `LINESEARCH_FAILED` at the point where that
step starts.

## `PseudoTransient`

[`PseudoTransient`](@ref)`(δ₀; δ_max = 1e12, mass = nothing)` is the pseudo-transient continuation
of Kelley and Keyes (1998) and of Coffey, Kelley and Keyes (2003). Each step solves

```math
\left(J(x_k) + \left(\mu + \frac{1}{\delta_k}\right) M\right) d_k = -F(x_k), \qquad x_{k+1} = x_k + d_k,
```

with the `mass` ``M``, the identity by default, and the `regularization` ``\mu`` of the
[`Newton`](@ref). The pseudo-time step grows as the residual falls,
``\delta_{k+1} = \min(\delta_k \|F(x_k)\| / \|F(x_{k+1})\|, \delta_{\max})``. At a small ``\delta``
the steps follow the flow ``M \dot x = -F(x)``, and at a large one they are Newton steps. Every step
is accepted, so a step evaluates the residual once.

The sign of ``F`` therefore matters: ``F`` and ``-F`` have the same roots, and the method serves a
root that is a stable steady state of the flow. From ``x_0 = 3`` the flow ``\dot x = -\arctan(x)``
ends at the root ``0``, and ``\dot x = \arctan(x)`` leaves it:

```jldoctest globalization
julia> continued = Newton(; globalization = PseudoTransient(1.0));

julia> x, status = solve(prob, 3.0, continued);

julia> status.code === SUCCESS && abs(x) < 1e-6
true

julia> solve(NonlinearProblem((x, p) -> -atan(x)), 3.0, continued)[2].code === SUCCESS
false
```

The mass is a number for a `Number` iterate, and otherwise a vector, which is the diagonal of ``M``,
or a matrix. A zero of the vector, or a zero row of the matrix, marks an algebraic equation of a
differential-algebraic system. Its row of the Jacobian gets no shift, so its sign does not change
the exact shifted step; an inexact matrix-free solve can still take a different step.
This system has the differential equation ``\dot x_1 = x_2^2/4 - x_1`` and the algebraic equation
``x_2^3 + x_2 = x_1 + 2``, which ``x_0 = (-2, 0)`` satisfies:

```jldoctest globalization
julia> dae(s) = NonlinearProblem((F, x, p) -> (F .= (x[1] - x[2]^2 / 4,
           s * (x[2]^3 + x[2] - x[1] - 2)); nothing));

julia> transient(mass) = Newton(; globalization = PseudoTransient(0.1; mass));

julia> ends(s, mass) = solve(dae(s), [-2.0, 0.0], transient(mass); max_iterations = 200)[2].code;

julia> ends(1, [1.0, 0.0]) === ends(-1, [1.0, 0.0]) === SUCCESS
true

julia> ends(-1, nothing) === SUCCESS
false
```

The theory of Coffey, Kelley and Keyes assumes a semi-explicit system of index 1, a start that
satisfies the algebraic equations, a stable steady state and a small ``\delta_0``. The method checks
none of these.

With [`GMRES`](@ref), [`BiCGStab`](@ref) or [`DQGMRES`](@ref) a step takes the product
``v \mapsto J v + (\mu + 1/\delta_k) M v`` and forms no matrix, and the mass can be any object with
the five-argument `mul!`. The preconditioner does not see the shift: one that approximates the
inverse of ``J`` does not approximate that of the shifted matrix at a small ``\delta``.

## How to choose

- Close to the solution, as in the stages of an implicit integrator, [`Static`](@ref) costs
  nothing beyond the Newton step.
- From a distant start, a line search or a trust region makes the merit decrease. A line search
  needs only residual evaluations and slopes along one direction. With `nonmonotone > 0`,
  [`Backtracking`](@ref) lets the merit rise for some steps, which serves a path along a curved
  valley. [`DogLeg`](@ref) and [`LevenbergMarquardt`](@ref) change the direction and continue where
  the Jacobian is singular or ill-conditioned.
- Where the equations have different units or magnitudes, the steps of a method that tests
  ``\|F\|`` depend on their scaling, and those of [`NaturalMonotonicity`](@ref) do not, within the
  limits that its section states. It needs a nonsingular Jacobian and one more solve with the
  factor per trial.
- Where whole blocks of equations have different units, [`BlockFilter`](@ref) tests the blocks one by
  one, and a factor on a block does not change its steps, within the limits that its section states.
  It needs a partition of the equations and no further solve, and the whole residual norm may rise at
  a step.
- Where the root is the stable steady state of a differential equation or of a differential-algebraic
  system, [`PseudoTransient`](@ref) follows its flow from a distant start. It needs the residual
  with the sign of that flow and, for algebraic equations, a mass with zeros. It also runs without a
  Jacobian matrix.
- For a least-squares problem, [`LevenbergMarquardt`](@ref) damps the Gauss–Newton step. Its
  option `geodesic = true` serves a path along a curved valley, for one more evaluation of ``F`` per
  trial, and `residual_power` a tail at a rank-deficient root near which ``\|F\|`` bounds the distance
  to the set of the roots.
- On a device array, the stacked `LevenbergMarquardt` path is refused with an `ArgumentError`,
  because it indexes scalars: only [`SVDFactorization`](@ref) with `scaling = :none` runs there.

The repository's GitHub issues list the problems where a globalization is known to fail.

## References

- T. S. Coffey, C. T. Kelley and D. E. Keyes, *Pseudotransient Continuation and
  Differential-Algebraic Equations*, SIAM Journal on Scientific Computing 25(2), 553–569 (2003).
  [doi:10.1137/S106482750241044X](https://doi.org/10.1137/S106482750241044X)
- P. Deuflhard, *Newton Methods for Nonlinear Problems: Affine Invariance and Adaptive
  Algorithms*, Springer Series in Computational Mathematics, Springer (2011).
  [doi:10.1007/978-3-642-23899-4](https://doi.org/10.1007/978-3-642-23899-4)
- J. Fan and Y. Yuan, *On the Quadratic Convergence of the Levenberg-Marquardt Method without
  Nonsingularity Assumption*, Computing 74(1), 23–39 (2005).
  [doi:10.1007/s00607-004-0083-1](https://doi.org/10.1007/s00607-004-0083-1)
- N. I. M. Gould, S. Leyffer and Ph. L. Toint, *A Multidimensional Filter Algorithm for Nonlinear
  Equations and Nonlinear Least-Squares*, SIAM Journal on Optimization 15(1), 17–38 (2004).
  [doi:10.1137/S1052623403422637](https://doi.org/10.1137/S1052623403422637)
- C. T. Kelley and D. E. Keyes, *Convergence Analysis of Pseudo-Transient Continuation*, SIAM
  Journal on Numerical Analysis 35(2), 508–523 (1998).
  [doi:10.1137/S0036142996304796](https://doi.org/10.1137/S0036142996304796)
- H. B. Nielsen, *Damping Parameter in Marquardt's Method*, Technical Report IMM-REP-1999-05,
  Technical University of Denmark (1999).
- R. P. Pawlowski, J. P. Simonis, H. F. Walker and J. N. Shadid, *Inexact Newton Dogleg
  Methods*, SIAM Journal on Numerical Analysis 46(4), 2112–2132 (2008).
  [doi:10.1137/050632166](https://doi.org/10.1137/050632166)
- M. K. Transtrum, B. B. Machta and J. P. Sethna, *Geometry of nonlinear least squares with
  applications to sloppy models and optimization*, Physical Review E 83(3), 036701 (2011).
  [doi:10.1103/PhysRevE.83.036701](https://doi.org/10.1103/PhysRevE.83.036701)
- M. K. Transtrum and J. P. Sethna, *Improvements to the Levenberg-Marquardt algorithm for
  nonlinear least-squares minimization* (2012).
  [arXiv:1201.5885](https://arxiv.org/abs/1201.5885)
- N. Yamashita and M. Fukushima, *On the Rate of Convergence of the Levenberg-Marquardt Method*,
  Topics in Numerical Analysis, Computing Supplementa, 239–249 (2001).
  [doi:10.1007/978-3-7091-6217-0_18](https://doi.org/10.1007/978-3-7091-6217-0_18)
- W. W. Hager and H. Zhang, *A New Conjugate Gradient Method with Guaranteed Descent and an
  Efficient Line Search*, SIAM Journal on Optimization 16(1), 170–192 (2005).
  [doi:10.1137/030601880](https://doi.org/10.1137/030601880)
- H. Zhang and W. W. Hager, *A Nonmonotone Line Search Technique and Its Application to
  Unconstrained Optimization*, SIAM Journal on Optimization 14(4), 1043–1056 (2004).
  [doi:10.1137/S1052623403428208](https://doi.org/10.1137/S1052623403428208)
