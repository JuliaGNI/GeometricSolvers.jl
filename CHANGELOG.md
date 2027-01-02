# Release Notes

All notable changes to GeometricSolvers.jl.

This package is pre-1.0, so *every* minor release is potentially breaking in the sense of
[SemVer](https://semver.org) for `0.x` versions. The sections below name what actually changed,
so that a compat-only bump can be told apart from an interface change.


## [0.1.13] — 2027-01-02

### New Features

- **`PseudoTransient` solves a `NonlinearProblem`, takes a `mass`, and runs without a Jacobian
  matrix.** Each step solves `(J + (μ + 1/δ) M) d = -F` with the `mass` `M`, so the steps follow the
  flow `M ẋ = -F(x)` to a stable steady state. `PseudoTransient(δ₀; mass)` takes a vector, which is
  the diagonal of `M`, or a matrix, and for a `Number` iterate a number; the default `nothing` is the
  identity, and gives the same results as before. A zero of the mass vector marks an algebraic
  equation of a differential-algebraic system. Before, the method took a `StationarityProblem` only,
  and a factorisation only: `GMRES`, `BiCGStab` and `DQGMRES` now take it too, with the product
  `J v + (μ + 1/δ) M v`, and for them the mass can be any object with the five-argument `mul!`. The
  method runs in R1, R2, R3 and R5, and on a device array. `MINRESQLP`, `KroneckerFactorization`, a
  `LeastSquaresProblem`, `reuse` and a refinement stay refused. The type has the mass as a third
  field and its type as a second parameter; the constructors with two arguments stay. The references
  are Kelley and Keyes (1998, doi:10.1137/S0036142996304796) and Coffey, Kelley and Keyes (2003,
  doi:10.1137/S106482750241044X).

- **Three options of `LevenbergMarquardt`: `update`, `residual_power` and `geodesic`.** They are off by
  default, and the default method gives the same results as before.
  `update = :nielsen` moves the damping by the factors of Nielsen (1999, IMM-REP-1999-05), which vary
  with the gain ratio, instead of `μ_decrease` and `μ_increase`. `residual_power = δ`, `1 ≤ δ ≤ 2`,
  also multiplies the damping after an accepted step by `(‖F(x₊)‖ / ‖F(x)‖)^δ`, so the convergence to
  a rank-deficient root is quadratic where `‖F‖` bounds the distance to the set of the roots, until
  the damping meets its lower bound. An isolated singular root keeps its linear rate.
  `geodesic = true` adds the geodesic acceleration of Transtrum and Sethna (2012, arXiv:1201.5885) to
  the step, for one more evaluation of `F` per trial. A correction that fails the ratio test
  `2‖a‖ ≤ α_geo ‖v‖`, `α_geo = 0.75`, leaves the step without it, which is accepted at a gain ratio
  above 9/10. The options run on every path of the method, in R1, R2 and R3, and on a device array
  with an `SVDFactorization` and `scaling = :none`. The type has three new parameters after `R` and
  `S`; the positional constructors with seven arguments stay.

- **Filter globalization of `Newton` on block norms: `BlockFilter(partition; γ, max_entries, maxiter)`.**
  The owner sets of a `BlockPartition` split the residual into blocks. A step backtracks along the
  Newton direction until, for the current iterate and for each entry of a filter of earlier iterates,
  at least one block norm lies below that of the iterate or entry by a margin, after Gould, Leyffer
  and Toint (2004, doi:10.1137/S1052623403422637). Each block norm is divided by its largest value at
  the iterates of the solve. So a factor on a block leaves the accepted steps unchanged, up to
  round-off, where `regularization = 0` and the linear solve keeps every direction, which an
  `SVDFactorization` with a cutoff need not do. The stopping tests read `‖F(x)‖`, so such a factor
  can still change the step at which a solve ends. An accepted step may raise `‖F(x)‖`, and no global
  convergence is claimed. Each trial costs one evaluation of `F`. It runs on array iterates,
  on the host and on a device, with every factorisation but `KroneckerFactorization`, each where that
  factorisation itself runs. It refuses `reuse`, a matrix-free linear method, a `LeastSquaresProblem`,
  a `Number` or `StaticArray` iterate, and so `solve_batch!`, and a partition of another length than
  the iterate with an `ArgumentError`.

- **Affine-invariant damping of `Newton`: `NaturalMonotonicity(; λ_min, θ_max, maxiter)`.** The new
  globalization is the natural monotonicity test of Deuflhard (2011,
  doi:10.1007/978-3-642-23899-4): it tests a trial step in the norm of the simplified Newton
  correction instead of the norm of the residual. Where the solves with the factor keep every
  direction, a nonsingular scaling `D F(x) = 0` of the equations leaves the steps unchanged, up to
  the round-off of the solves. An `SVDFactorization` whose cutoff drops a direction of `D J` or of
  `J` can change them by more. The stopping tests read `‖F(x)‖`, so a scaling can still change the
  step at which a solve ends. Each trial costs one evaluation of `F` and one more solve with the
  factor of the step. It runs in R1, R2 and R3, on the host and on a device, with every
  factorisation but `KroneckerFactorization`, each where that factorisation itself runs:
  `UMFPACKFactorization`, for one, takes only a host `Vector{Float64}` or `Vector{ComplexF64}` with
  a sparse Jacobian pattern. It refuses `reuse`, a refinement, `regularization > 0`, a matrix-free
  linear method, a factorisation precision below the element type of the iterate and a
  `LeastSquaresProblem` with an `ArgumentError`.

- **Non-monotone backtracking: `Backtracking(; nonmonotone = η)`.** With `0 < η < 1` the search
  tests a step against a weighted average of the merits of the iterates, that of Zhang and Hager
  (2004, doi:10.1137/S1052623403428208), instead of the merit at the start of the step, so the merit
  may rise for some steps, as along a curved valley. `Newton`, `QuasiNewton`, `Picard`,
  `BlockEliminated`, `VariableProjection` and the combinators carry the average in their state. The
  default `nonmonotone = 0` is the monotone search, with the same results as before. `Backtracking`
  has a new field `nonmonotone` before `maxiter` and a third type parameter; the positional
  constructors with `c₁`, `p` and `maxiter` stay.

- **`linesearch` takes a reference merit as an optional seventh argument `φ_ref`.** `Backtracking`
  tests a step against `φ_ref` instead of `φ₀`, so a caller with its own iteration can run a
  non-monotone search. A `φ_ref` below `φ₀` counts as `φ₀`. One that is not finite returns
  `NONFINITE` with no evaluation, except where `φ₀` is the same value: the search then checks the
  anchor as without a reference, which evaluates `φ′(0)` once for a `MeasuredSlope`. The other line
  searches ignore `φ_ref`.

### Bug Fixes

- **Return `NONFINITE` instead of `STALLED` for non-finite `ForwardDiff.Dual` Jacobians and
  unrecovered non-finite trial residuals under `LevenbergMarquardt()`.** Forward-mode AD Jacobian
  extraction (`jacobian_partial` in `jacobian!!` for `ChunkedForwardDiff` and `StaticVector` /
  `Number` iterates) now propagates `NaN` when a residual entry has a non-finite primal value with
  finite partials or drops its `Dual` wrapper as a plain `Real` / `Complex` non-finite value,
  preventing a `ForwardDiff.Dual`-only `NaN`/`Inf` residual from producing a finite zero Jacobian
  while leaving `dual_partial` in `jvp!!` unchanged. In `LevenbergMarquardt()`, hitting `μ_max`
  after non-finite trial residuals that are not recovered by any finite moved trial now returns
  `NONFINITE` rather than `STALLED`, while transient non-finite trials that damping recovers still
  succeed and finite non-decreasing trials still return `STALLED`. The same Jacobian change moves
  the return code of other `Newton` solves on such a residual, with `Static` or a line search: an
  `LUFactorization` or `QRFactorization` step returns `NONFINITE` instead of `SINGULAR`, and an
  `SVDFactorization` step returns `SINGULAR` instead of `STALLED`.

## [0.1.12] — 2026-12-30

### New Features

- **Optional per-step `callback` on `solve!!`, `solve!` and `solve`.** On `NonlinearProblem`,
  `LeastSquaresProblem`, `BlockEliminated`, `VariableProjection`, `BatchEliminated` and
  `Deflated{<:NonlinearProblem}`, passing `callback = (x, Fx, status) -> Bool` invokes the
  callback once after each accepted step (a `SUCCESS` step or a finite nonzero-step
  `LINESEARCH_FAILED` step that is not discarded by returning the step start). When no solver
  stopping test ends the solve, returning `true` stops immediately with `STALLED` through
  `finish!!` before checking `max_iterations`, preserving solver state such as
  `LevenbergMarquardt` damping across steps. Accepted steps that end by a solver stopping test
  invoke `callback` with the closing status without demoting `SUCCESS` to `STALLED`, and a
  non-`Bool` return raises an `ArgumentError`. On a scalar `LeastSquaresProblem`, `callback`
  receives the unwrapped `Number` iterate. `callback` is not stored in `NonlinearSolver` or
  `Options`, can be passed alongside `options`, and compiles away with zero overhead when
  `callback === nothing`. Passing a non-`nothing` `callback` with `ForwardDiff.Dual` inputs or on
  `StationarityProblem`, `Deflated{<:StationarityProblem}`, `Reparametrized`, `Fallback` or
  `Continuation` raises an `ArgumentError` without mutating solver state.

## [0.1.11] — 2026-12-30

### New Features

- **The line searches serve any smooth objective through five public names: `linesearch`,
  `LineSearchResult`, `φ`, `φ′` and `φφ′`.** A caller defines `φ` and `φ′` for a type of its own
  and runs `GeometricSolvers.linesearch` along it; none of the names is exported. The new
  `φφ′(lf, α)` returns the merit and the slope of one evaluation, and `StrongWolfe` evaluates its
  trials through it. Its default method returns `(φ(lf, α), nothing)`, so a line function without
  one keeps its evaluation counts.

- **`Backtracking(; expand = false)` can lengthen an accepted first trial.** With `expand = true`
  it extrapolates by a factor of at most 10 per trial, for at most three trials within `maxiter`
  and the ceiling, and returns the best step. This serves a direction that is too short, such as an
  unscaled gradient. The step of an inexact Newton solve is not lengthened.

- **`StrongWolfe(; approximate = false)` can decide by the slope where the merit shows only
  rounding.** With `approximate = true`, a trial whose merit is within the round-off of `φ(0)` is
  accepted by the approximate Wolfe condition `φ′(α) ≤ (2c₁ − 1) φ′(0)` and the curvature
  condition, and its code is `SUCCESS`. A minimisation can then reach a gradient far below
  `√(eps |f|)`, where a test on values of the objective stops.

  Both options are off by default, and the positional constructors leave them off, so no present
  solve changes. Each option is a type parameter, `Backtracking{R, E}` and `StrongWolfe{R, A}`,
  that is read as `ls.expand` and `ls.approximate`; the stored fields stay as they were.

### Bug Fixes

- **Support non-`BlasFloat` element types in `DenseSVD` (`SVDFactorization`).** Host `DenseSVD` now
  factorises and solves for `BigFloat`, `Complex{BigFloat}`, `Float16`, `ComplexF16`, and other
  non-`BlasFloat` matrices via one-sided round-robin Jacobi sweeps (`generic_dense_svd!`),
  enabling mixed-precision `SVDFactorization(Float16)` at `Float32`, `Float64`, `ComplexF32`, and
  `ComplexF64`, as well as `BigFloat` `VariableProjection` solves with `SVDFactorization()`.
  Half-precision factorisations, solves, null-space residual projections, and
  `LevenbergMarquardt` damped SVD steps accumulate in `Float32` / `ComplexF32` with zero heap
  allocations, and `generic_dense_svd!` honours `rtol = 0` when rotating small columns.

- **Prevent intermediate overflow in same-type wide (`m < n`) and half-precision SVD solves.**
  Same-type `LinearProblem` solves with `m < n` and `DenseSVD` or `DeviceSVD` now shift singular
  values by `divisor_exponent` / `ka_divisor_exponent` and unscale by `t - e` (matching `ldiv!!`),
  and `divisor_exponent` and host SVD coordinate division widen `Float16` / `ComplexF16`
  intermediates to `Float32` / `ComplexF32`, keeping solutions finite when small singular values
  (such as under `rtol = 0`) would otherwise overflow intermediate coordinates `Vᴴ b / σ̂`.

- **Scale-free predicted and actual reductions in `LevenbergMarquardt`.** The gain ratio
  `ρ = ared / pred` is computed in coordinates normalised by `‖F(x)‖₂²` (with power-of-two scaling
  through `scaled_rdot` and `rnorm` outside the safe square range), preventing `pred` from
  underflowing to zero below `√floatmin` (around `1e-154` in `Float64` or `1e-19` in `Float32`)
  and preventing `ared` and `pred` from overflowing to `Inf` above `√floatmax`. Solves with zero
  absolute tolerances or extreme residual scales converge without rejecting every trial and
  stalling, with zero heap allocations on static, scalar and host-array paths and full
  compatibility with device arrays (`AbstractGPUArray`).

- **Validate vector lengths in `ka_svd_backsolve!` and `backsolve!(::DeviceSVD, d)`.**
  `ka_svd_backsolve!` throws `DimensionMismatch` unless `length(r) == m_rows` and
  `length(d) == n` for an `(m_rows, n)` factor before returning on `n == 0` or launching kernels.
  Both the generic `KernelAbstractions` and CUDA `CuVector` methods of `backsolve!(::DeviceSVD, d)`
  validate `length(d) == m_rows` and pass `view(d, 1:n)` for rectangular (`m_rows != n`) factors.

- **Dense, mixed-precision, and KA linear solves validate vector lengths against the factor.**
  `ldiv!!` on `DenseFactor` (same-type and mixed-precision `T ≠ TF`) and the KernelAbstractions
  backsolves (`ka_lu_backsolve!`, `ka_ldlt_backsolve!`, `ka_qr_backsolve!`, and `backsolve_shifted!`
  for `DeviceQR`) now raise `DimensionMismatch` before indexing or branching when `r` or `d` does
  not match the dimensions of `fac.factors`, instead of raising a `TypeError`, silently solving a
  leading subblock, or reading out of bounds.

- **`factorize!!` with `SVDFactorization` handles `0 × 0` static matrices.** It returns an empty
  `StaticSVD` with `info = 0`, `rank = 0`, and `scale_exponent = 0` instead of throwing a
  `BoundsError` on `σ[1]`.

- **`gmres_solve!` returns `converged = false` for a non-finite right-hand-side norm.** A
  non-finite `bnorm` (such as `Inf` or `NaN`) returns immediately after 0 iterations with `d = 0`
  and `converged = false` instead of treating `Inf <= Inf` as converged.

- **Static factor docstrings qualify `isbits` on `TF`.** `StaticLU`, `StaticSVD`, `StaticLDLT`,
  and `StaticRectQR` document that the factor is `isbits` only for an `isbits` factor element type
  `TF` (not `BigFloat`), matching `StaticCholesky`.

- **`solve!` on a `ReparametrizedSolver` now accepts `refactorize = true` to drop a kept factor
  before the next solve.** Added `drop_factor!!` methods for `StaticReparamState` and
  `DenseReparamState` and the `refactorize::Bool = false` keyword on
  `solve!(::ReparametrizedSolver, ...)` mirroring `NonlinearSolver`, so a caller using
  `Newton(; reuse = k, keep_factor = true)` on a reparametrized problem can refresh its kept factor
  when problem parameters change (K150).

- **`GaussNewton` now accepts `best = Val(true)` and `best = Val(false)` with aggressive constant
  propagation.** Forwarded `best` as a `Val` to `Newton` under `Base.@constprop :aggressive`,
  matching `Newton` and `QuasiNewton` so callers passing `Val` or runtime keywords infer a concrete
  `Newton` type instead of raising a `TypeError` (K187).

- **Retired `KNOWN_ISSUES.md` after migrating open entries to GitHub issues, and resolved the
  remaining nonlinear, test, and documentation backlog items.** Updated documentation and test
  references from `KNOWN_ISSUES.md` to their GitHub issue numbers; documented the by-hand CUDA
  vendor suite in `test/gpu/README.md` (K49); drew random matrices in `Float64`/`ComplexF64` before
  converting to `T` in `test/helpers/own_kernel.jl` (K121, K122); generalised matrix-free solver
  wording in docstrings and the regimes manual to `matrix_free` (K136) and updated the Krylov
  keyword comment (K137); matched padded column headers in `test/verification/standard.jl` (K145);
  added `Recording` coverage for `MeasuredSlope()` on rank-truncated `SVDFactorization(TF)` solves
  with `TF != T` (K192); and advanced `st_alloc` past step 1 with state restoration in
  `_r3_broyden_step_alloc_probe` so the allocation probe exercises accelerated Broyden steps
  (K201).

### Changed

- **Allocation assertions across the test suite now take the minimum of five warm readings through
  `min_allocated`.** Added `min_allocated` in `test/helpers/allocations.jl` (one warm-up call
  followed by the minimum of `n` readings, default 5), delegated `allocations` in
  `test/helpers/matrix.jl` to it, removed all bare `@allocated` calls inside `@test` and duplicate
  local `allocations` helpers across the 52 test files that check allocations, and reset mutated
  inputs before each reading in stateful `solve!`, `solve!!`, `step!!`, and in-place `factorize!!`
  probes. Existing `Base.JLOptions().check_bounds` guards and positive allocation controls are
  preserved.

- **Added `ExplicitImports.jl` quality checks in `test/quality/explicit_imports.jl`.** The
  `quality` test group now runs `test_explicit_imports` on `GeometricSolvers` and on the four
  extensions whose trigger packages are in `test/Project.toml` (`IntervalArithmetic`, `Metal`,
  `SparseMatrixColorings`, and `Sparspak`), enforcing no implicit imports, no stale imports, and
  explicit owner-annotated allowlists for non-public names.


## [0.1.10] — 2026-12-17

### New Features

- **`linear_solver_type(method, T)` is public: the type of the `LinearSolver` that
  `init(LinearProblem(A), method)` returns for a square `A::Matrix{T}`.** A downstream package can
  now give a field that holds such a solver a concrete type before any matrix exists, without
  rebuilding the type parameters of `LinearSolver` and of the dense factors itself, which is where
  a mixed precision such as `LUFactorization(Float32)` on a `Float64` matrix gave a wrong
  right-hand-side buffer type. The factor part of the type is asserted by every square dense factor
  that `init_linear` builds on a host `Vector`, so that the function and the constructor cannot
  differ. The name is not exported; reach it as `GeometricSolvers.linear_solver_type`. It covers
  the five dense factorisations, with and without a factorisation precision; a rectangular matrix,
  a static matrix and a device array are not covered.

## [0.1.9] — 2026-12-13

### Bug Fixes

- **A solve whose parameters hold an array type with no element type no longer throws
  `UndefVarError: E not defined in static parameter matching`.** The walk that looks for
  `ForwardDiff.Dual` types in the parameters unwrapped a field type such as `Vector` (that is,
  `Vector{T} where T`) to its body and called `eltype` on it, which throws for the free `T`. It now
  reads the element type as the first parameter of the array's `AbstractArray` supertype: a free
  element type holds no dual, and an array type with a free dimension and a dual element type, such
  as a field `a::Array{T}` of a parameter struct with `T` a `Dual`, is still detected. A
  variational integrator of NonlinearIntegrators met it on a two-degree-of-freedom problem.

## [0.1.8] — 2026-12-12

### New Features

- **`GMRESWorkspace`, `GMRESInfo`, `init_gmres_workspace` and `gmres_solve!` are public.**
  Downstream packages call `gmres_solve!` directly for matrix-free linear solves outside a
  `Newton`, with their own product and right preconditioner. These names are not exported; reach
  them as `GeometricSolvers.name`. Their docstrings now state the contract of a direct call: the
  solve starts from `d = 0`, `ws.d` holds the direction and the next call overwrites it,
  `apply_preconditioner!` writes `M⁻¹ v` in place, `GMRESInfo.iterations` counts the Arnoldi
  products only, and `GMRESInfo.resnorm` is the Givens estimate of the last cycle except on a
  basis stored in another type, where it is the true residual. The API page lists them under the
  matrix-free Krylov solves instead of the internals. A new test solves a complex system with a
  dense skew-Hermitian part, `N = 16` and `N = 128`, in `Float32` and `Float64`, through these names
  with a callable-struct operator and a diagonal right preconditioner, and checks that a warm
  solve allocates nothing.

### Bug Fixes

- **`gmres_solve!` throws `ArgumentError` for `restart < 1`.** A direct call with `restart ≤ 0`
  ran no Arnoldi step and restarted without end; only the `GMRES` constructor checked the value,
  and a direct call does not pass through it. The guard runs before any product.

- **The linear inner solve of `VariableProjection(linear_inner = true)` no longer reports an inner
  failure for an affine residual whose `‖Φ(y*)‖` overflows (K200).** The affinity check forms the
  gradient `Φᴴ r` (plus `λ y*` with `inner_regularization = λ > 0`) in units of a power of two
  `2ᵉ` near `max(1, ‖Φ‖_F + λ)`. Where that sum overflowed, `2ᵉ` was 1, so the products of
  `Φᴴ r` were formed unscaled: for `r = (M y − 4, M y + 4, z)` with `M = 1.5 · 2¹²⁷` in `Float32`,
  the exact gradient at `y* = 0` is `−4M + 4M = 0`, but the computed products were `−Inf` and
  `Inf`, their sum `NaN`, and the check missed. Now a norm of finite entries above `floatmax`
  enters through the largest real or imaginary part of an entry times `√n`, or `√(2n)` for complex
  entries, for `n` entries, as in the Tikhonov bound, so `2ᵉ` follows `‖Φ‖_F` up to that factor.
  The check without regularisation compares `‖Φᴴ r‖ / max(1, ‖Φ‖_F)` with
  `√ε max(1, ‖r(0, z)‖)`, and its divisor is also formed in units of `2ᵉ`: it stays finite where
  `‖Φ‖_F` overflows, and can then be up to `√(2n)` times `‖Φ‖_F`. Before, a finite gradient
  divided by the overflowed `‖Φ‖_F` was zero, and such a gradient passed whatever its size.
  - **Who is affected:** a caller whose inner Jacobian `Φ(y*)` has a Frobenius norm above
    `floatmax`. An affine residual there now passes, with and without regularisation, and a
    residual that is not affine still misses.


## [0.1.7] — 2026-12-11

### New Features

- **Tikhonov regularisation (`inner_regularization`) on `VariableProjection(linear_inner = true)`.**
  Passing a non-negative real `inner_regularization = λ` solves the regularised linear inner
  problem `min_y ½‖r(y, z)‖₂² + ½λ‖y‖₂²` via the SVD filter `σᵢ / (σᵢ² + λ)` across R1 (`StaticSVD`,
  `StaticRectSVD`) and R3 (`DenseSVD`, `DeviceSVD`), together with the regularised Kaufman
  (first-term approximation, which differs from the true reduced gradient by `O(λ)` when `λ > 0`)
  and Golub–Pereyra reduced Jacobians. With `inner_regularization > 0` the inner SVD uses the
  default cutoff of `SVDFactorization` whatever `rtol` it was given: a static or device factor
  (`StaticSVD`, `StaticRectSVD`, `DeviceSVD`) discards the singular values below it, and a dense
  host factor (`DenseSVD`) keeps every singular value in the filter. A rank-deficient `Φ` is
  regularised instead of counting as an inner failure. When `inner_regularization = nothing` (the
  default), the unregularised path is unchanged with zero overhead. `VariableProjection` gains a
  ninth type parameter `IR`, the type of the new field `inner_regularization`. The default
  constructor `VariableProjection{P, YI, ZI, LS, JM, LI, M, IO}(…)` with eight type parameters and
  six fields is therefore gone; the keyword constructor `VariableProjection(prob, inner; …)` is
  unchanged.

### Bug Fixes

- **On Julia 1.14 and 1.15, `init` and `solve` no longer raise `MethodError: no method matching
  _collect_dual_types!(::Vector{DataType}, ::TypeVar, ::IdSet{Any})` for an iterate or a
  parameter whose type holds a field of an abstract `UnionAll` type**, such as the
  `AbstractFFTs.ScaledPlan` field of an FFTW plan. The walk that looks for `ForwardDiff.Dual`
  types took each type as `::Type{T}`. On these Julia versions, a method specialised that way at
  the body of a `UnionAll`, such as `ScaledPlan{T, P, N}`, evaluates `fieldtype(T, i) isa Type`
  as `true` for the field type `P`, a `TypeVar`, and the walk then called itself with the
  `TypeVar`. The walk now takes the type as a value and skips a free type variable.
  - **Who is affected:** a caller whose parameters hold such a field, as the parameters of the
    implicit midpoint step of Magnetohydrodynamics do. Every solve of such a caller failed on
    Julia 1.14, a primal solve too, because `init` checks the parameter type for duals.
- **The same walk reads the element type of a `Vararg` in a tuple type**, so a field of type
  `Tuple{Vararg{<:ForwardDiff.Dual}}` counts as a dual input. Before, the `Vararg` branch never
  matched, and the walk skipped the element type.
- **The affinity check of a regularised `VariableProjection(linear_inner = true)` no longer
  accepts an inner solution far from the minimiser, and its verdict no longer depends on the
  scale of the problem (K199).** With `inner_regularization = λ > 0`, the one linear inner solve
  is followed by a check that the inner problem was affine in `y`. The check divided the gradient
  `‖Φᴴ r + λ y*‖` by `max(1, ‖Φ‖ + λ)` and compared it with `√ε max(1, ‖r(0, z)‖)`, which for a
  large `λ` and a large residual was far too loose: in `Float64`, `r = (y + 2⁴⁰ y³ − 2¹⁰⁰, z)`
  with `λ = 2¹⁰⁰` accepted `y* = 1`. The floor `max(1, …)` also let a cubic residual that
  missed at scale 1 pass at the scale `2⁻⁴⁰`, and in `Float32` at `2⁴⁰`. The bound is now
  `√ε (‖Φ‖_F ‖r‖ + (‖Φ‖_F² + λ) ‖y*‖)`, with `Φ = Φ(y*)`, `r = r(y*, z)` and `ε` of the coarser
  of the working and the factor precision, formed in units of a power of two and each product from
  the significands and exponents of its factors. A norm of finite entries above `floatmax` enters
  as a finite bound at most `√(2n)` times larger, for `n` entries (in `Float16` up to about `2³²`
  real or `2³¹` complex entries), so that a term overflows only where its exact value, times these
  factors, exceeds `floatmax`. For an affine `r`, the backward stability of the SVD bounds the
  computed gradient by `O(ε)` times this bracket where no product of the scaled computation
  overflows, and `√ε` leaves room for the dimension constants. The gradient is formed as
  `Φᴴ (r / 2ᵉ) + (λ / 2ᵉ) y*`, with `2ᵉ ≤ max(1, ‖Φ‖_F + λ) < 2ᵉ⁺¹` where that sum is finite and
  `2ᵉ = 1` where it overflows. Where a product of this computation overflows, the gradient is not
  finite and the check misses (K200, for a `‖Φ‖` above `floatmax`). The bound scales with `r`,
  `y` and `λ` as the gradient does. An absolute term proportional to `nextfloat(0)` of the working
  type covers the rounding of subnormal values, and a gradient that is not finite misses. The
  unregularised path (`inner_regularization` `nothing` or zero) is unchanged.
  - **Who is affected:** a caller with `inner_regularization > 0` whose inner residual is not
    affine in `y`. Such a solve can now report the inner miss in `status.step_failures` where the
    old bound accepted it. Affine residuals still pass, with `λ` far above `‖Φ‖` and a large
    residual, and with `λ` far below `σ_min²` on a consistent system.

### Changed

- **The JET assertions of the test suite are skipped on a Julia where JET does not load.** JET
  0.12 loads empty stubs on Julia 1.14 and 1.15, and each JET call there raised "Full JET
  functionality is not available", so about twenty test files errored on the `pre` and
  `nightly` jobs. The test helper `test/helpers/jet.jl` defines the macro `@jet`, which runs its
  JET assertions where `JET.JET_AVAILABLE` holds and records one skipped test otherwise (issue
  #8). The 19 guards that test files wrote by hand, as `if … else @test_skip … end`, also go
  through `@jet` now. This closes K87 of `KNOWN_ISSUES.md`.


## [0.1.6] — 2026-12-07

### New Features

- **`fallback_member` is public** (not exported). A caller that reads which member of a
  `Fallback` gave the result of a solve, as GeometricBrackets does, now uses a declared part of
  the API instead of an internal name.


## [0.1.5] — 2026-12-06

### Bug Fixes

- **A `Newton` whose factor precision `TF` is wider than the working precision `T` no longer
  runs the mixed-precision remedy chain.** Before, every `TF` other than `T` counted as mixed: a
  step whose factor failed or whose refinement failed in `TF`, or two slow steps, ran the remedy
  chain of the page *Mixed precision* and then refactorised the Jacobian in `T`, which is narrower
  than `TF`. The status then read `promoted == true` with one step failure, and for
  `SVDFactorization(Float32)` or `SVDFactorization(Float64)` at `T = Float16` under
  `Backtracking()` the refactorisation raised `MethodError: no method matching
  factorize!!(::DenseSVD{Matrix{Float16}, …}, ::SVDFactorization{Float16, Nothing},
  ::Matrix{Float16})`. Only a `TF` narrower than `T`, `eps(real(TF)) > eps(real(T))`, is a
  mixed-precision solve now. A wider `TF` takes the step of a solve in `T`: one factorisation in
  `TF` and one solve per step, no refinement stage, no promotion and no factor slot in `T`
  (`promoted_factors` is `nothing`), and a `refinement` keyword has no effect on the step there.
  - **Who is affected:** a caller with a factor wider than its iterate, such as a `Float16`
    integrator with `SVDFactorization(Float32)`. A `TF` equal to or narrower than `T` solves as
    before.
- **A fresh `Newton` step with a factor wider than the iterate takes `ExactStep()`, as one with
  `TF = T` does, so a line search other than `Static` takes one product of `J` fewer per step.**
  Before, `newton_stepkind` gave `ExactStep()` only where `TF === T`, so a fresh step with a wider
  LU factor or a full-rank wider SVD factor took `MeasuredSlope()` and evaluated the slope `φ′(0)`
  with a Jacobian-vector product. On `x .^ 2 .- 2` from `T[1, 1]` under `Backtracking()`, a
  `LUFactorization(Float64)` at `T = Float32` took 6 dual residual calls in 3 steps on `98ca768`,
  where `LUFactorization(Float32)` takes 3; it now takes 3. Fixes known issue K191.
  - **Who is affected:** a caller with a factor wider than its iterate under a line search other
    than `Static`.

- **A `Newton` solve with a `BigFloat` or `Complex{BigFloat}` iterate and the default Jacobian
  (`AutoForwardDiff`, the own chunked forward mode) no longer throws `UndefRefError: access to
  undefined reference` (K106 of `KNOWN_ISSUES.md`, removed with this fix).** Before,
  `solve(NonlinearProblem(f!), BigFloat[1.5, 2.5], Newton(), BigFloat[2, 9])` with
  `f!(r, x, p) = (r .= x .^ 3 .- p; nothing)` threw at the first Jacobian, for every dense factor
  (`LUFactorization`, `LDLTFactorization`, `CholeskyFactorization`) through `jacobian!!`, and for
  a matrix-free `Newton(; linsolve = GMRES())` through `jvp!!`. `prepare_ad` and `prepare_jvp` in
  `src/ad/chunked.jl` built the dual buffers with `similar(x, Dual…)`; a `BigFloat` dual is not a
  bits type, so the elements were undefined references, and the seeding broadcast of `jacobian!!`
  and `jvp!!` reads every element. The buffers are now filled with zero when they are prepared.
  The per-call path is unchanged: `jacobian!!` and `jvp!!` still allocate nothing per call on a
  `Float64` `Array` (0 bytes before and after, for n = 7 and 28 and for the default and a chunk
  size of 3), and a call on a `JLArray` allocates the same host bookkeeping as before.
  - **Who is affected:** a caller with a `BigFloat` or `Complex{BigFloat}` iterate and the
    default Jacobian, such as GeometricIntegratorsBase's GeometricSolvers extension with a
    `BigFloat` initial condition (its K16). `Float32`, `Float64` and their complex types solve as
    before.

### New Features

- **A bracketing scalar root finder: `IntervalNonlinearProblem`, `ITP` and the return code
  `NOBRACKET`, in `src/nonlinear/interval.jl`.** `solve(IntervalNonlinearProblem(f), (a, b),
  ITP(), p; options)` finds a root of `f(x, p)` in the bracket `(a, b)` by the ITP method of
  Oliveira and Takahashi (ACM Trans. Math. Softw. 47(1), 2021, doi:10.1145/3423597), and returns
  `(x, status)` with a `SolverStatus` in the floating-point type of the bracket. It takes at most
  `n½ + n0` interior evaluations, where bisection takes `n½`, and fewer on a smooth function: on a
  model of the root find of a PGLRK step, 8 to 11 evaluations of `f` in all, ends included. The
  returned `x` is always a point where `f` was evaluated, and a warm solve with an isbits `f`
  allocates nothing.
  - **The tolerances are those of an interval:** `f_reltol` is relative to the larger `|f|` at the
    two ends, and `x_reltol` to the larger end in magnitude; the solve reads `f_abstol`,
    `f_reltol`, `x_abstol`, `x_reltol` and `max_iterations` only. There is no `init` or `solve!`.
  - **`NOBRACKET` is a new `ReturnCode`**, the last one: an interval solve returns it where both
    end values are finite, neither end passes the residual test, and the ends have the same sign
    bit or `a == b`; `sciml_retcode` maps it to `SciMLBase.ReturnCode.InitialFailure`. The
    counts of `solve_batch!` keep their six fields, since no nonlinear solve returns it.

### Changed

- **The docstrings of `ReturnCode` and `converged` name every test that returns `SUCCESS`:** the
  `ReturnCode` docstring names the residual test, the ITP width stop, the rate test
  (`status.contracted == true`) and the stationarity test (`status.stationary == true`). The
  docstring of `converged` names the residual, rate and, on least-squares steps, stationarity
  tests of `solve!!`, and says a step test that holds while all three fail returns `STALLED`.
  Documentation only, no behaviour change.

## [0.1.4] — 2026-12-04

### Bug Fixes

- **A solver state built with parameters of one type solves with parameters of another type for
  the DifferentiationInterface back ends `AutoFiniteDiff`, `AutoForwardDiff` and `AutoEnzyme`.**
  This covers an `AutoSparse` of them with a `jacobian_prototype` or a
  `KnownJacobianSparsityDetector`, and the `StationarityProblem` path through DI's gradient and
  Hessian. Before,
  `init(prob, x₀, Newton(jacobian = AutoFiniteDiff()), nothing)` followed by
  `solve!!(solver.state, solver.prob, x, solver.method, p, solver.options)` with a real `p`
  threw DI's `PreparationMismatchError` at the first Jacobian, because `prepare_ad`,
  `prepare_jvp` and the `DIStationarity` preparation prepared in DI's strict mode, which binds the
  preparation to the type of the `Constant(p)` context. They now prepare with
  `strict = Val(false)`. The chunked ForwardDiff path (`AutoForwardDiff()`, the default) and an
  analytic Jacobian were not affected.
  - **Why it matters:** a caller whose parameters hold the solver, such as a time integrator,
    builds the state with `p = nothing` and passes the real parameters to each `solve!!`, which
    makes the step free of runtime dispatch and allocation.
  - **The exceptions:** every other back end, whose prepared state may hold the parameter type
    (Mooncake's does, and refuses another type), and an `AutoSparse` back end that detects its
    sparsity pattern during preparation (a detector other than `KnownJacobianSparsityDetector`,
    `KnownHessianSparsityDetector` or `NoSparsityDetector`), whose pattern is that of the
    preparation's parameters. Each stays bound to the type of the parameters it was prepared
    with: `jacobian!!`, `jvp!!` and the stationarity gradient raise an `ArgumentError` on another
    type, which names the reason. A matrix-free solve, through `prepare_jvp`, differentiates an
    `AutoSparse` back end through its dense back end, whose limit applies there. A detected
    pattern is not checked against later parameter
    values. The internal `prep_context_type` gives that type, and `DIJacobian` and
    `DIStationarity` gain a last type parameter `C` for it.

### Changed

- **The docstrings of `init_state`, `solve!!` and `init` state what a caller may change between
  `init` or `init_state` and `solve!!`:** the values of `x₀`, the values of `p`, and the type of
  `p` for the back ends above; `solve!!` still refuses a residual that contains a
  `ForwardDiff.Dual`. `prob` and
  `method` stay. The fields `prob`, `method`, `options` and `state` of `NonlinearSolver`
  are documented as public and read-only; this is additive.


## [0.1.3] — 2026-12-03

### Measurement scripts

- **The commit in the header of a table names the checkout of the script, also inside a git
  hook.** `script_commit` in `scripts/hardware/common.jl` runs `git -C <dir>` with `GIT_DIR`,
  `GIT_WORK_TREE` and `GIT_INDEX_FILE` unset. A hook in a linked worktree sets an absolute
  `GIT_DIR`, and `git` then read that repository in place of the script's: the `pre-push` suite of
  the 0.1.2 release, pushed from a linked worktree, failed the test "script_commit outside a git
  checkout is unknown and writes no stderr" with `v0.1.1-37-g1eb57f5-dirty` in place of
  `unknown`. A set `GIT_WORK_TREE` alone made a clean checkout read as `-dirty`, and so did a set
  `GIT_INDEX_FILE`, which `git commit` sets for its hooks. A new testset of
  `test/integration/hardware_scripts.jl` sets each variable, and `GIT_DIR` with `GIT_WORK_TREE`,
  on a repository of its own, which it builds with the three unset and without commit signing.

### Changed

- **A matrix-free `Newton` step on `GMRES`, `DQGMRES` or `MINRESQLP` with `regularization = 0`
  hands its line search `InexactStep(resnorm / fnorm)` for every ratio below `1 − 2eps`, met the
  forcing term `η` or not.** Before, a step passed it only for `resnorm / fnorm ≤ η`, and
  `MeasuredSlope()` for a ratio above `η`, which costs one Jacobian–vector product more under
  every line search but `Static`. The bound `‖F + J d‖ ≤ r ‖F‖` alone gives
  `φ′(0) ≤ −2(1 − r) φ(0)`, so the inexact step kind holds for every `r < 1` where `resnorm` is
  at least `‖F + J d‖`. A ratio within `2eps` of 1, where the decrease `1 − r` that the bound
  asserts is of the size of the round-off of `r`, a ratio of 1 or more, which bounds no decrease,
  and a step with `regularization > 0` keep `MeasuredSlope()`; `eps` is that of the real type of
  the solve. **A `BiCGStab` step keeps the rule:** `InexactStep` for a ratio at most `η`, else
  `MeasuredSlope()`. Its `resnorm` is the residual of its recurrence, not `‖F + J d‖`, and near a
  breakdown the two differ by O(1), so a ratio below 1 does not bound the slope (K188 in
  `KNOWN_ISSUES.md`).
  - **The case of PR #165 (K144):** with `F(x) = A x − b`, `A = [1e-3 1; −1 1e-3]`,
    `b = [1, 0]`, `x₀ = 0`, `Backtracking()`, `maxiter = 1` and `FixedForcing(0.5)`, `GMRES` and
    `DQGMRES` take 200 Jacobian–vector products and 201 residual evaluations on 86ed672, and 100
    and 101 on 0b63591; both end MAXITERS after 100 iterations at the same `fnorm` on both
    commits, 0.99995 to five digits in `Float64` and `Float32`. `MINRESQLP` on the
    `StationarityProblem` `½ xᵀAx − bᵀx` with `A = [1e-3 1; 1 1e-3]` changes the same way.
    `BiCGStab` keeps its 300 products, 801 residual evaluations and its `fnorm`, 0.9998.
  - **Reference table:** `test/verification/standard_reference.csv` does not change.


## [0.1.2] — 2026-12-02

### New Features

- **`scaling` of `LevenbergMarquardt` takes `Val(:none)` and `Val(:diagonal)`, `linear_inner` of
  `BlockEliminated` and `VariableProjection` takes `Val(false)` and `Val(true)`, and
  `jacobian_mode` of `VariableProjection` takes `Val(:kaufman)` and `Val(:golub_pereyra)`, also
  through `BlockEliminated` on a `LeastSquaresProblem`** (K180). Each choice is a type parameter
  of the result, and the `Val` form carries it in the argument type, so a caller whose choice is
  not a constant at compile time still gets a concrete result type. Each `Val` gives the type and
  the value of its `Symbol` or `Bool`, and an invalid `Val`, such as `scaling = Val(:foo)`, raises
  the `ArgumentError` of its `Symbol`. A `Symbol` or a `Bool` known only at run time still gives
  an abstract result type, as the docstrings say.
- **`best` of `Newton` takes `Val(false)` and `Val(true)`, also through `QuasiNewton`** (K186).
  Each `Val` gives the value and the type of its `Bool`, so a caller whose choice is not a
  constant at compile time passes the `Val` form for a concrete result type.

### Measurement scripts

- **`scripts/spikes/capabilities/run.jl` gains an `eigen` column, named in its README.**
  - **Cell:** `eigen(Hermitian(spd(A)))` runs on the backend's own array for each element type,
    where `spd(A) = A*A' + n I` is built in `T` on the host. The cell passes when the
    reconstruction `V * Diagonal(λ) * V'` matches the `T`-rounded input in `ComplexF64` within the
    script's `rtol`.
  - **Flags:** the cell appends ` [V not unitary]` when `V'V` differs from `I` by more than `rtol`,
    and ` [vectors eltype Float32]` for `BFloat16`, which LinearAlgebra solves in `Float32`
    (`Float16` gets `Float16` back).
  - **Measured:** on the CPU every element type passes. On Metal (Metal.jl 1.12.1) `Float16`,
    `BFloat16`, `Float32` and `ComplexF32` pass, and `Float64` and `ComplexF64` are unsupported
    and have no run. The Metal relerr values equal the CPU ones in every printed digit, so a Metal
    *pass* says that `eigen` returns a correct result on an `MtlArray`, not that a Metal kernel
    computed it.

### Bug Fixes

- **`LevenbergMarquardt(R; …)` infers a concrete type when one or more of its real keywords
  (`μ₀`, `μ_min`, `μ_max`, `μ_decrease`, `μ_increase`, `ρ_accept`) are runtime values and
  `scaling` is a constant, its default included** (K180). Before,
  `mk(μ) = LevenbergMarquardt(Float64; μ₀ = μ)` inferred
  `LevenbergMarquardt{Float64, Val{_A}} where _A`. Julia did not inline the keyword body of the
  constructor, and it propagated the constant `scaling` into that body only when every argument
  was a constant; the constructor is now marked `Base.@constprop :aggressive`. `BlockEliminated`
  had the same defect. On a `NonlinearProblem` with runtime `Vector{Int}` indices, the documented
  form `BlockEliminated(prob, [1]; outer = [2])` inferred
  `BlockEliminated{…, _A, Nothing} where _A` for the default `linear_inner = false`, with or
  without a runtime `inner_method`. With runtime index tuples the default was concrete, except
  under code coverage (`--code-coverage=user`, Julia 1.13.4), where it was abstract too, as was a
  constant `linear_inner = true` with runtime tuple or vector indices. All of these infer
  concretely now, with and without coverage. `VariableProjection`, and `BlockEliminated` on a
  `LeastSquaresProblem` (which forwards to it), already inferred their defaults concretely with
  runtime `Vector` indices; tests pin all three: the defaults with runtime index tuples and
  vectors, and the constant `linear_inner = true` with runtime indices.
- **`Newton(; …)` infers a concrete type when one or more of its keywords are runtime values and
  `best` is a constant, its default included** (K186). Before, `n(lm) = Newton(; globalization =
  lm)` inferred a `Union` of two `Newton` types whose parameter `B` of `best` was abstract, also
  for a concrete `LevenbergMarquardt` or `Backtracking` `lm`, and so did
  `Newton(; globalization = LevenbergMarquardt(; μ₀ = μ))` with a runtime `μ`, with
  `linsolve = QRFactorization()` beside it too, a runtime `regularization` or `reuse`, a runtime
  `forcing` or `preconditioner` beside a `GMRES` `linsolve`, and a runtime `reuse` beside
  `update = BroydenUpdate(m)`. The keyword body formed `Val(best)`, which Julia inferred as
  abstract beside a runtime argument; it now branches on the value of `best` in place of
  `Val(best)`, which gives one of two concrete types, and the constructor is marked
  `Base.@constprop :aggressive`, so that Julia propagates a constant `best` into the keyword body
  also where a call passes `forcing` or `preconditioner`, or `update` beside a runtime `reuse`.
  Under code coverage (`--code-coverage=user`, Julia 1.13.4) the runtime `μ` cases were concrete
  before and the others abstract; all of them infer concretely now, with and without coverage,
  and `QuasiNewton`, which passes its keywords on, with them. A `Bool` `best` or `refinement`
  known only at run time infers a `Union` of two concrete types; `refinement` takes no `Val` form,
  because `Refinement()` and `NoRefinement()` carry the choice in their type and infer concretely
  as runtime arguments.
- **A matrix-free `Newton` step with `regularization = μ > 0` under `Backtracking`, `Bisection` or
  `StrongWolfe` records for the `EisenstatWalkerChoice1` forcing term of the next step the linear
  residual `‖F + J d‖` of `J`, where it recorded that of the inner solve on `J + μ I`.** This holds
  for `GMRES`, `BiCGStab`, `DQGMRES` and `MINRESQLP`. The step measures the slope
  `φ′(0) = 2 Re⟨F, J d⟩` itself, with the one product `J d` that the line search took for
  `MeasuredSlope()`, and passes the number to the search as its step kind; the same product gives
  `‖F + J d‖` of the direction for `BiCGStab` and `DQGMRES`, and `‖F + α J d‖` of the accepted
  step `α d` for `GMRES` and `MINRESQLP`, after a restart too. A step takes no product more than
  before: its inner products and one. Under `EisenstatWalkerChoice2`, the default, and
  `FixedForcing`, which read no linear residual, a regularized solve takes the iterations, the
  products and the residual evaluations of c9cb35b and ends at the same `fnorm`. Under
  `EisenstatWalkerChoice1` the forcing terms change, and with them the inner iterations: on the
  residual of `regularized_case` in `test/nonlinear/fixedkrylov.jl` (Float64) from
  `x₀ = (1, −1, 2, 0.5, −0.5, 1.5)` with `GMRES(; forcing = EisenstatWalkerChoice1(; η₀ = 0.1))`
  and `Backtracking()`, c9cb35b ends `SUCCESS` after 19 iterations at `fnorm = 1.48e-7` with 43
  products for `μ = 2`, and this release after 17 iterations at `fnorm = 6.70e-8` with 96
  products; for `μ = 0.5`, after 9 iterations both, at `fnorm = 1.40e-7` with 28 products and at
  `5.15e-8` with 49. A step under `Static`, `DogLeg` or `Steihaug` still records the residual of
  `J + μ I` (K184, K185 in `KNOWN_ISSUES.md`).

### Changed

- **The inner Newton iteration of `BlockEliminated` with `linear_inner = false` differentiates in
  the inner unknowns `Y` alone, for a `NonlinearProblem` without `J` on an `SVector` iterate (R1)
  or a host array with an `AutoForwardDiff` Jacobian (R3).** Its steps, the rank check of a first
  call that starts below the inner tolerance, and its residual correction formed the Jacobian in
  all unknowns and read the block `J[E_y, Y]`; they now take one forward-mode pass of `|Y|`
  partials on R1, and `⌈|Y|/N⌉` passes of the Jacobian's chunk size `N` on R3, in the tag and the
  dual buffers of the Jacobian. No keyword is added. The Schur complement, the outer Jacobian, the
  R1 predictor, a problem with its own `J`, a `StationarityProblem`, a device array, another AD
  back end and `linear_inner = true` form the whole Jacobian as before. The inner block agrees
  with that of the whole Jacobian within `8 eps`, and the zero-allocation, inference and JET pins
  of `test/nonlinear/eliminate.jl` hold. On the `MultisymplecticIntegrators` K95 case k52-tsr
  (`MultisymplecticIntegrators` e932e9d, `Wave`, `:tsr`, two steps, cap 20, from
  `Continuation()`, Julia 1.13.4, Apple M4 Max under load), a problem with `J` makes 2176 slab
  Jacobians in 36–50 s on 091cc36 and on this release alike. The same case built without `J`
  makes, on this release, 1000 slab Jacobians, 40 whole forward-mode Jacobians and 1136
  single-pass inner Jacobians in 11–17 s, with the same step records, solution error and energy
  error.
- **CI runs one job per test group again: `test/ci-groups.toml` sets `split = true`.** With
  `split = false`, the one macOS job of a pull request or a push to a branch ran the six groups
  outside `once` and reached the 120-minute job limit before its tests finished, on the 0.1.1
  release commit and on the pull requests after it. `once` stays `["quality", "verification"]`.
  The required checks become one `Julia … - default - <group>` job for each group that a matrix
  entry runs, the Doctests job and the two Metal jobs, 29 in place of 7.


## [0.1.1] — 2026-12-01

### New Features

- **The device Householder QR of `QRFactorization` on an `AbstractGPUArray` is blocked, and a
  factorisation of `n` columns launches `2⌈n/16⌉ − 1` kernels plus the status fill, where it
  launched `2n − 1`.** This is the KernelAbstractions path `ka_qr!`, which Metal runs for every
  element type because Metal has no vendor QR, and which `JLArray` and any device array without a
  vendor method run. A workgroup factorises a panel of `KA_QR_BLOCK = 16` columns and builds the
  triangular factor `T` of its compact WY form `I − V T Vᴴ`; a second kernel applies
  `I − V Tᴴ Vᴴ` to the columns right of the panel, one column per workgroup. Before, each column
  took one reflector kernel with a single work-item and one apply kernel. The reflector convention
  (`H_k = I − τ_k v_k v_kᴴ`, real `τ`, implicit `v_k[k] = 1`, `R[k,k] = −phase·σ`), the stored
  layout of `factors` and `τ` and the status `info` (the first zero diagonal entry of `R`) are
  unchanged, so `ka_qr_backsolve!` and the conversion of a vendor `geqrf!` factor stay as they
  are. The column reductions of the panel kernel and the workgroup reduction of
  `ka_qr_qadj_kernel!` (the `Qᴴ` apply of the solve) use KernelAbstractions' `@groupreduce` in
  place of a hand-written local-memory tree. `DeviceQR` has a new field `tfactor`, the `16 × 16`
  device buffer of `T`, which `init_linear` allocates for a square and a rectangular matrix; its
  type is the type parameter `A` of `factors`, so `DeviceQR{A, T, V, S}` keeps its four
  parameters. The positional constructor takes it after `τ`:
  `DeviceQR(factors, τ, tfactor, rhs, info, scale_exponent, status)`. `DeviceQR` is neither
  exported nor public, so only code that builds one positionally must pass the buffer, and
  `ka_qr!` raises a `DimensionMismatch` for a `tfactor` that is not `KA_QR_BLOCK × KA_QR_BLOCK`.
  `scripts/hardware/ka_lu_large.jl` splits the KA QR factorisation into the panel kernel and the
  trailing compact WY update in its `phase 1` and `phase 2` columns. The trailing kernel scales
  each column right of the panel by `2^-e` before the update and the result back by `2^e`, so
  that `w = Vᴴ c` and `y = Tᴴ w` stay below `floatmax` for a column of norm near it; a power of two
  is exact unless an entry leaves the floating-point range. For an `IEEEFloat` or `Complex` of
  one, a column whose largest real or imaginary part in rows `k₀:m` is below 1 is scaled up to a
  largest part in [1, 2), a column whose largest part is within a headroom of `h` bits of
  `floatmax` is scaled down to a largest part in `[2^t, 2^(t + 1))`, `t = exponent(floatmax) - h`,
  and a column between the two is not scaled, so that an entry far smaller than the largest does
  not leave the range and turn a nonzero pivot into a zero one. `h` is the smallest headroom with
  which every partial sum of `w`, `y` and `V y` stays below `2^exponent(floatmax)` for a column of
  `len` rows, `h = 4 + log2(KA_QR_BLOCK) + ⌈log2(len) / 2⌉` (11 for 17 to 64 rows): columns with
  entries `2^900` and `2^-900` in `Float64`, and `2^100` with `2^-100` in `Float32` on Metal, give
  `info = 0` and keep the small entry in `R`. Within the headroom the scale can still take an
  entry out of the range: `2^127` with `2^-140` in `Float32`, and `2^124` with `2^-124` in
  `Float32` on Metal (it flushes `2^-132`) report `info` as singular where the unblocked algorithm
  does not (K178 in `KNOWN_ISSUES.md`). For a `ForwardDiff.Dual` (also in a `Complex`, and nested)
  one `e` scales value and partials together: it comes from the largest magnitude of the value and
  of each partial, and the column is only scaled down, to a largest component of about
  `2^(exponent(floatmax) ÷ 2)`, and only so far that its largest value stays at least
  `floatmin · 2^precision`, so that values far below the partials keep their significand bits. A
  `Dual` matrix with partials of column norm near `floatmax` and values of order one gives a finite
  factor in values and partials. A `Dual` matrix of values near `floatmin` and partials of order one
  can give non-finite partials in some entries, and a `Dual` column of subnormal values, or with a
  value at `floatmax` and partials near `floatmax`, can give less accurate values or non-finite
  values where the unblocked kernel gave neither (K174 in `KNOWN_ISSUES.md`). Any other element
  type, such as `BigFloat`, is not scaled. The panel kernel builds `T` in `tfactor` and holds
  `144·sizeof(F) + 128·sizeof(real(F))` bytes of workgroup memory for the element type `F`, where
  the unblocked kernels held at most `65·sizeof(F)`; for a large element type this exceeds the
  device's limit, and `ka_qr!` fails at the launch: on Metal, by this count,
  `Complex{ForwardDiff.Dual{Float32, N}}` with `N ≥ 19` (K175 in `KNOWN_ISSUES.md`).
- **The device LU of `LUFactorization` on an `AbstractGPUArray` is blocked, and a factorisation
  of `n` columns launches `2⌈n/16⌉ − 1` kernels plus the status fill, where it launched
  `2n − 1`.** This is the KernelAbstractions path `ka_lu!`, which `factorize!!` runs on `JLArray`,
  on Metal for every element type but a real `Float32` (which MPS factorises), and on any device
  array without a vendor method for its element type. The factorisation is right-looking: a
  workgroup of 256 work-items factorises a panel of `KA_LU_BLOCK = 16` columns with partial
  pivoting, exchanging each pivot row in the columns of the panel, and a second kernel, one
  workgroup per column outside the panel, applies the panel's row exchanges to its column and,
  for a column right of the panel, solves the unit lower triangular system of the panel for the
  rows of `U` and updates the rows below them; the last panel, after which no second kernel runs,
  exchanges its rows in the columns left of it itself. Before, each column took one pivot kernel
  and one rank-1 update kernel. The pivot is the row of largest `|re| + |im|`, the first row on a
  tie, as before, and the pivot search uses KernelAbstractions' `@groupreduce` in place of a
  hand-written local-memory tree. A column whose pivot is zero is neither divided nor used in an
  update, and `info` is the first zero pivot, as before; the layout of `factors` and `ipiv` is
  unchanged, so `ka_lu_backsolve!` is unchanged. A column with a `NaN` takes the pivot of the
  first maximum, as the LU of a `StaticMatrix` does: a `NaN` on the diagonal is the pivot, and a
  `NaN` below it ranks below every candidate that is no `NaN`. Before, the pivot of such a column
  depended on the work-item that read the `NaN`; the pivot row is in the column's range either way.
  `scripts/hardware/ka_lu_large.jl` splits the KA LU factorisation into the panel kernel, in its
  `phase 1` column, and the trailing kernel, in its `phase 2` column. The row exchanges outside the
  panel are in phase 2, except those of the last panel, which the panel kernel makes, so they are in
  phase 1. `scripts/hardware/sync_cost.jl` counts `2⌈n/16⌉` launches for the KA factorisation.
  `ka_lu!` raises a `DimensionMismatch` for a `factors` matrix
  that is not square, an `ipiv` whose length is not its size, or an empty `status`; before, it
  launched its kernels on such buffers, and a `5 × 3` matrix returned `info = 0` after reads and
  writes out of range, and a too-short `ipiv` ended the process with a bus error. `ka_lu!` is not
  exported, and `factorize!!` always passes buffers of the right shape, so no public call changes.
  The row exchanges outside the panel run on the workgroups of the second kernel, not on the one
  workgroup of the panel kernel, which took about a fifth of the factorisation time at `n = 4096`
  on Metal `Float32` when it exchanged each pivot row in every column of the matrix (K179, closed).
- **`solve!(solver::NonlinearSolver, x, p = solver.p; b, refactorize, options = solver.options)`
  and `solve!(solver::NonlinearSolver; b, refactorize, options = solver.options)` take the
  `Options` of one solve, so a caller can run a single call with another `max_iterations` or
  tolerance without rebuilding the solver.** The keyword replaces the `Options` that `init`
  stored for that call only; a call without it uses the solver's own `options`, as before. An
  `options` of type `Options{R}` with `R` other than `real(eltype(x))` raises an `ArgumentError`
  before the call writes to `solver` or `x`. The keyword reaches every `NonlinearSolver` route: a
  `NonlinearProblem`, a `LeastSquaresProblem`, a `StationarityProblem`, and `BlockEliminated` and
  `Deflated` of a `StationarityProblem`. The keyword adds no allocation to a warm call: a warm call
  with it allocates what the same call without it allocates, which is nothing for a `Fallback`
  of two `Anderson` methods on an `R^3` `Vector{Float64}` (0 bytes measured), while the
  stationarity routes allocate with or without it. The
  `solve!` of `ReparametrizedSolver` does not take it. Before, a caller that wanted per-call
  options had to call `solve!!(solver.state, solver.prob, x, solver.method, p, options)` on
  undocumented fields. No call without the keyword changes.
- **`GeometricSolvers.needs_jacobian(method) -> Bool` says whether a solve with `method` may
  evaluate the problem's Jacobian or a Jacobian–vector product, from `J` or by automatic
  differentiation, so a caller can give a `NonlinearProblem` a stub `J` that is never called.**
  It is `false` for `Picard` with `Static` globalization, and for `Anderson`, `Broyden`,
  `Repeat`, `Switch`, `Additive`, `Multiplicative` and `Fallback` when it is `false` for every
  member; it is `true` for every other method. The function is declared `public` and not
  exported. The docstring of `Fallback` now documents its field `members`, the tuple of members
  in run order, which a caller may read.
- **`NonlinearMethod` is a new exported abstract type, the supertype of every nonlinear method.**
  `Newton` (and so `GaussNewton()` and `QuasiNewton(m)`), `Picard`, `Additive`, `Anderson`,
  `Broyden`, `Continuation`, `Fallback`, `Multiplicative`, `LeftPreconditioned`, `RAS`, `Repeat`
  and `Switch` subtype it, so another package can write one method that dispatches on any method
  of this package instead of a `Union` that goes stale when a method is added. The problem
  transforms `Deflated`, `BlockEliminated`, `VariableProjection` and `Reparametrized`, and
  `PerSystem`, are not methods and do not subtype it. The type has no field and no method of its
  own, and no signature names it: `init` and `solve` take the method untyped, so no call changes.

### Measurement scripts

- **`scripts/r2_throughput.jl` reports three more R2 `Newton()` rows.**
  - **SoA iterate and status:** the iterates are in a `SoAColumns`, now an `AbstractVector` of
    `SVector`s that the kernel writes, and the statuses are in a `SoAStatus`, one array per field
    of `SolverStatus`. The script stops with an error where these roots differ from the AoS roots
    by more than `ROOT_RTOL`, or where these statuses differ from the AoS ones in their code or
    iteration count.
  - **Counts-only:** the counts-only form of `solve_batch!`, which writes no status vector.
  - **Spread:** a problem with ten times the nonlinearity (`A x + sin.(x) - b`), solved from starts
    whose distance to the root grows geometrically from 10⁻³ to 10 over the batch. After the table,
    the script prints the histogram of this row's iteration counts and the count of each return
    code. At 1000 systems the counts run from 1 to 20.
  - The previous rows are unchanged. These rows measure the layouts, the launch forms and the
    spread of iteration counts on which a later decision about the R2 data layout rests.
- **`scripts/hardware/sync_cost.jl` takes the cost of a wait that must finish queued work.**
  - **Drained wait:** the new `t_drained` is the extra time of 32 broadcast launches with a wait
    after each, over the same launches with one wait after the last, per extra wait. The
    synchronisation row is now `waits × t_drained`. The idle-wait time `t_wait` stays in the note,
    as the floor of a wait.
  - **Order and warm-up:** the step and its phases are timed alternately, in the opposite order in
    alternate repetitions. A new fourth argument `warmup` sets the untimed repetitions, 3 by
    default.
  - **Why:** an idle wait cannot show whether the waits take most of a step. On an Apple M4 Max
    (Metal.jl 1.12.1, one run), `t_drained` is 0.12–0.17 ms against an idle wait of
    0.0004–0.0007 ms at `n = 64, 256, 1024`.
  - **Counted reads on `JLArray`:** on `jlarray` the script counts every copy from the device to
    the host in each phase. Its waits are these reads plus the two bare `synchronize` calls of the
    source: 9 per step.
  - **One more wait in each factorisation:** the source reading gave 8 waits per step on the KA
    path, and one wait in the factorisation of Metal and of CUDA. It missed the host `maximum` of
    `matrix_exponent`, which `factorize!!` reads before it factorises, on every path. The counts
    are now 3 waits in the KA factorisation and 2 on Metal and CUDA. With the drained wait as the
    cost of a wait, the missed wait was about 0.15 ms per step on an Apple M4 Max.
  - **Not fixed:** the launches, the bare `synchronize` calls and the waits on Metal and CUDA
    come from a reading of the source (K92).

### Changed

- **The ten combinator method types are named once, in the private `_CombinatorMethod` alias.**
  `Additive`, `Multiplicative`, `Repeat`, `Switch`, `Anderson`, `Broyden`, `Fallback`,
  `LeftPreconditioned`, `RAS` and `Continuation` were a `Union` written out by hand in both
  `solve_implicit` and `init_state` for a `LeastSquaresProblem`; both now use the alias, so a new
  combinator is added in one place. The alias is neither exported nor public, and no signature or
  dispatch changes: the method table is the same as before (raised in the review of #163).

### Bug Fixes

- **The inner iteration of `BlockEliminated` and of `VariableProjection` with
  `linear_inner = false` ends at a step that its eight halvings cannot use, and does not take that
  step.** For `BlockEliminated`, whose inner test is on the residual, that is a step that does not
  bring the inner residual below the one it starts from. For `VariableProjection`, whose inner test
  is on the gradient, it is a step that leaves the residual above the one it starts from: near a
  minimum with a nonzero residual, a step that keeps `‖r‖` to rounding still lowers the gradient,
  and is taken. Before, the iteration took the step and went on to its `max_iterations` (50 by
  default), evaluating the Jacobian of the whole problem at every step. That happened whenever the
  inner residual sat at a floor above the inner tolerance: an inner block with no root, or a
  residual whose evaluation does not reach `10 eps max(1, ‖F_y⁰‖)`. A step whose inner Jacobian
  (`J_yy` for `BlockEliminated`, `Φ` for `VariableProjection`) is rank-deficient first projects
  `y ← J⁺J y`, as before, and now evaluates the inner residual again at the projected iterate. The
  step is computed from that residual, and the halvings and the stop compare with it. Before, the
  step and the comparison used the residual of the iterate before the projection. So the stop
  applies also to a step after a projection. In the projected Levenberg–Marquardt solve of
  MultisymplecticIntegrators, whose inner block is rank-deficient at almost every step, the stop
  without this change never applied; with it, the run `Wave`, `:tsr`, two steps, cap 20, from
  `Continuation()` makes 2176 Jacobians of the whole slab, against 4715 on 0.1.0, with the same
  solution errors to four digits. After a stop, the inner iteration keeps the iterate it started
  that step from, and the solve is still counted as a failure in `status.step_failures`. `BlockEliminated` applies no
  Newton correction then: it returns that iterate, and evaluates the reduced residual `F_{E_z}`
  there. The testset "An inner step that does not lower the inner residual ends the inner
  iteration" of `test/nonlinear/eliminate.jl` checks each of the four loops on `y² + 1 = 0`, and
  that `BlockEliminated` returns the kept iterate with the reduced residual evaluated there; the
  testset "An inner step after a rank-deficient projection is taken" checks that
  `BlockEliminated` with `Newton`, `VariableProjection` with `linear_inner = false` and
  `GaussNewton`, and the `VariableProjection` inner iteration alone reach the root of
  `(y₁ + y₂² − z, y₁ + y₂² − z, z − 1)` with inner variables `(y₁, y₂)`, for an `SVector` and a
  `Vector`; the testset "An inner step after a projection that does not lower the inner residual
  ends the inner iteration" checks that each of the four loops, on the rank-1 block
  `(y₁² + 1, 2(y₁² + 1))` from `y₁ = 0.3`, ends at its fourth step, not at the cap of 50; the
  testset "A full inner step that keeps the inner residual is halved" checks that the
  two `BlockEliminated` loops halve a full step that only keeps the residual, as on `y² − 5 = 0`
  from `y = 1`, and do not end the iteration at it; the testset "A Gauss–Newton inner step that
  keeps the residual is taken" checks that `VariableProjection` still converges to `y = log 2` on
  `(eʸ − 1, eʸ − 3)`.
- **The in-place UMFPACK solve works on Julia 1.13.0–1.13.2.** `ldiv!!` for a `UMFPACKLU` passed an
  aliased right-hand side to `ldiv!`, which the SparseArrays of those releases refuses with
  `ArgumentError: output array must not be aliased with input array`; it now passes a copy then.
  SparseArrays copies itself from Julia 1.13.3, so the result there is the same.
- **Two tests pass on Julia 1.13.0 and in an installed package, where they failed.** The singular
  values of check 1 in `test/linear/static/svd.jl` are compared within 8 ulp of the subnormal
  range, not exactly, because `ldexp` before Julia 1.13.2 rounds a result near the smallest
  subnormal differently. The subprocess of `test/linear/sparspak.jl` that checks that the Sparspak
  extension stays unloaded runs in the load path of the test process, not with `--project` at the
  package root, which for an installed package has no manifest and so failed with "Package ADTypes
  … is required but does not seem to be installed" on every Julia version.
- **`scripts/hardware/sync_cost.jl` adapts its `Newton()` to `Float32` with `ToReal`, as `solve`
  adapts a method, before it calls `init_state` and `step!!`.** It stepped the unadapted method,
  whose `Static` step length `α` stayed a `Float64`, so on Metal the update `x .+ α .* d` of the
  step failed to compile with `InvalidIRError` (`unsupported use of double value`) and the script
  exited at its first size; on the CPU and on `JLArray` it ran. With the fix it runs on Metal
  (an Apple M4 Max with Metal.jl 1.12.1, at `n = 64, 256, 1024`). The rows that `measure_size` returns
  carry the stepped method in the new field `method`, and the testset "sync_cost.jl runs on $dev
  at n = 64" of `test/integration/hardware_scripts.jl` asserts that its `α` is a `Float32`.
- **A matrix-free `Newton` step on `GMRES`, `MINRESQLP`, `BiCGStab` or `DQGMRES` hands its line
  search the measured slope when the inner solve stops short of the forcing term or the step is
  regularized (K144, K147).** The step passes `MeasuredSlope()` when its inner solve ends with
  `resnorm / fnorm > η`, or when `regularization = μ > 0`; a step that meets `η` with `μ = 0`
  passes `InexactStep(resnorm / fnorm)`, as before. The internal helper `krylov_stepkind` in
  `src/nonlinear/newton.jl` holds the rule. Before, each of the four steps passed
  `InexactStep(min(resnorm / fnorm, η))`. For a short direction that bound asks `Backtracking`
  for more decrease than the direction gives (K144), and for `μ > 0` the ratio is that of the
  regularized system `J + μ I`, which bounds no linear residual of `J` (K147). The dense `Newton`
  already passed `MeasuredSlope()` for `μ > 0`; the four matrix-free methods now agree with it.
  - **K144:** with `F(x) = A x − b`, `A = [1e-3 1; −1 1e-3]`, `b = [1, 0]`, `x₀ = 0`,
    `Backtracking()`, `maxiter = 1` and `FixedForcing(0.5)`, in `Float64`, `GMRES` and `DQGMRES`
    ended STALLED after 2 iterations at fnorm 1.0 and now end MAXITERS after 100 at 0.99995;
    `BiCGStab` ended MAXITERS after 100 at 0.99985 and now at 0.99980; `MINRESQLP` on the
    `StationarityProblem` `½ xᵀAx − bᵀx` with `A = [1e-3 1; 1 1e-3]` ended STALLED after 2 at 1.0
    and now ends MAXITERS after 100 at 0.99995.
  - **K147:** with `F(x) = x − 1` on three entries, `x₀ = 0`, `regularization = 10.0`,
    `Backtracking(; c₁ = 0.5)` and `FixedForcing(1e-12)`, `GMRES`, `BiCGStab`, `DQGMRES` and
    `MINRESQLP` (on the `StationarityProblem` of `½‖x − 1‖²`) each ended STALLED after 2 at
    fnorm √3. Each now returns the code, iteration count and fnorm of the dense `Newton`: MAXITERS
    after 100 at 1.2569e-4 in `Float64`, SUCCESS after 84 at 5.78e-4 in `Float32`.
  - **Remaining case of K147:** the trust-region steps with `μ > 0` model `J + μ I` and are not
    changed: the dense `DogLeg` and the `DogLeg` on `GMRES` (`dogleg_step_mf`) and on `MINRESQLP`
    each end MAXITERS after 100 at fnorm 1.5220 in `Float32` and `Float64`, and so does the
    `Steihaug` step on `MINRESQLP` in `Float64`, before and after this change (base `27640ce`).
    K144 leaves `KNOWN_ISSUES.md`; K147 stays, rewritten to this case.
  - **Cost:** one Jacobian–vector product of `J` per short or regularized step, under a line
    search that reads the step kind (every line search but `Static`). `Bisection` and
    `StrongWolfe` already evaluated that slope, so their results do not change. A solve whose
    steps all meet `η` takes exactly the products of `Static`, and the zero-allocation testsets
    of the whole solve, which gain a regularized `Backtracking` row, stay at 0 bytes.
  - **Reference table:** 16 cells of `test/verification/standard_reference.csv` change, all in
    the matrix-free columns and all flagged `unstable` in the old and the new table. Five change
    the code or the iteration count: 1/10u0/`Float32` `Newton Backtracking BiCGStab`
    (LINESEARCH_FAILED in 6 → 4), 1/100u0/`Float32` `Newton Backtracking BiCGStab`
    (LINESEARCH_FAILED in 6 → 5), 1/100u0/`Float64` `Newton Backtracking Float32-basis GMRES`
    (LINESEARCH_FAILED in 2 → STALLED in 5), 3/u0/`Float64` the same method (LINESEARCH_FAILED in
    108 → 103) and 3/10u0/`Float64` the same method (SUCCESS in 96 → LINESEARCH_FAILED in 26).
    The other 11 change only the evaluation counts or fnorm. The 536 matrix-free cells were rerun
    with their 16 perturbed runs each, and the old rule reproduces the old table in all 536; no
    other column runs a matrix-free step.
  - **Test title:** the testset in `test/nonlinear/krylov.jl` "A reduced basis on a Krylov space
    invariant to its round-off converges in one cycle, …" claimed one cycle; it now reads
    "… converges within the cap of 20 iterations, …", which the test asserts.


## [0.1.0] — 2026-11-28

The first registered release. GeometricSolvers solves nonlinear systems `F(x, p) = 0` and
stationarity problems in three regimes: value semantics on a `Number` or an `SVector` (R1), batches
with `solve_batch!` on the CPU or a GPU (R2), and in place on a host or device array (R3), with a
matrix-free variant through `GMRES`, `MINRESQLP`, `BiCGStab` or `DQGMRES`. It solves nonlinear
least-squares problems in R1 and R3; `solve_batch!` takes no `LeastSquaresProblem`. A solve can
end on a contraction-rate test, a `Newton` factor can serve a sequence of solves, and
`BroydenUpdate` corrects a reused factor with secant pairs. `Continuation` solves along a homotopy
from the start point, and `PseudoTransient` globalizes `Newton` for a `StationarityProblem`. The
entries below record the development before this release; there is no earlier release to compare
with, and a "breaking" entry names a change against an earlier state of `main`. The entries on the
test layout and the Metal workflow state the test groups and the required checks of this release,
which closes `K94` in `KNOWN_ISSUES.md`.

### Changed

- **`Reparametrized(prob, g, ∂g)` refuses a `prob` that is itself a `Reparametrized`, which
  `main` accepted before this change.** Every
  constructor form raises an `ArgumentError`, because the check sits in the inner constructor
  `Reparametrized{P, G, DG, C, K}`, which `adapt` also calls. The message says to compose the
  charts into one `Reparametrized`, with the chart `g₁∘g₂` and the chart Jacobian `∂g₁(g₂)·∂g₂`.
  A nested chart adds no capability, since composed charts are one chart and composed covariant
  pull-backs are one pull-back, and the seams of the solve, such as the least-squares rate-test
  guard, read only one layer. New test: the testset "a Reparametrized refuses a Reparametrized
  inner problem" in `test/nonlinear/reparametrized.jl`.

- **A solve can return `SUCCESS` through a contraction-rate test, and a `Newton` factor can
  survive a sequence of solves.** `record` measures the rate `θₖ = ‖Δₖ‖ / ‖Δₖ₋₁‖` of each step
  into the new field `SolverStatus.rate` (`NaN` at the first step and after a step of zero norm).
  The rate test joins the step test of `Options` (Hairer and Wanner 1996, *Solving Ordinary
  Differential Equations II*, (8.9)–(8.10)): after a step that is neither `STALLED`, nor limited,
  nor shortened by a line search, where the residual test fails, a step with
  `θ̂ₖ = max(θₖ, θₖ₋₁) < 1` and
  `θ̂ₖ / (1 - θ̂ₖ) ‖Δₖ‖ ≤ κ max(x_abstol, x_reltol ‖x‖)` returns `SUCCESS` with the new flag
  `status.contracted`, unless the stationarity test holds there, and `stopping_test` returns
  `:contraction`. The rate test reads only full-length steps. `StepInfo` has a new seventh field,
  `shortened`, set where a line search (`Backtracking`, `Bisection`, `StrongWolfe`) accepted a
  step length `α < 1`, the full step being `α = 1`, and where a `Multiplicative` or `Repeat` outer
  step of two or more sub-steps is shorter than its longest sub-step; the constructor form with
  the first six fields sets it to `false`, `Static` does not set it, and the compositions
  (`Repeat`, `Multiplicative`, `Additive`, `Anderson`, `LeftPreconditioned`) and the eliminated
  problems carry it from their members, as they carry `limited`. A line search that shortens several steps
  in a row gives each a small rate, though the iterate is not near a root: on
  `F(x) = x³ − 2x + 2` with `Newton(; globalization = Backtracking())` from 0.6, 0.8 and 1.0, a
  rate test that read such steps returned `SUCCESS` at `x = 0.8165`, a local minimum of `|F|` with
  `F = 0.911`, in five of six solves (`x_abstol = 1e-4` and `1e-3`); with the field those solves
  return `STALLED`, as without the rate test. Sub-steps that cancel give the same small rates: on
  the same `F` with `Multiplicative(Newton, Newton)` or `Repeat(Newton, 2)` from 0.001, 0.01 and
  0.1, the sub-steps follow the Newton cycle `0 → 1 → 0`, the outer steps shrink, and a rate test
  that read them returned `SUCCESS` at `‖F‖ = 2`; the shortened outer step makes those solves
  return `STALLED`, as without the rate test. `Additive`, `Anderson`, `Broyden`, `Switch`,
  `Fallback` and `LeftPreconditioned` mark no step of their own. The step test and the round-off
  stop still read a shortened step. The larger of the last two rates still keeps the one small rate of an irregular
  full-length step, such as a secant step or an inexact Krylov step, from ending a solve far from
  a root: the Powell badly scaled problem under matrix-free `Newton` with `GMRES` and
  `Backtracking` has at iteration 77 a full step of rate 8e-8 after a shortened step, and the
  larger of the two rates, 0.98, fails the bound. The test holds at the third step at the
  earliest. It reads no step whose last fresh factor is a rank-deficient SVD factor, also the
  outer factor of an eliminated problem and a factor kept from
  an earlier solve, so a least-squares point with no root still returns `STALLED`. On a
  `LeastSquaresProblem`, a `VariableProjection` and a `Reparametrized` problem around a
  `LeastSquaresProblem` it reads no step along a reused factor, which
  contracts onto the point where `J₀ᵀ F(x) = 0` for the factor's Jacobian `J₀` and not onto a
  stationary point of `‖F‖²`; such a solve ends on the stationarity, step or residual test, as
  without `reuse`, and square problems read every step. So `SUCCESS`
  no longer comes from the residual and stationarity tests alone. The new `Options` field `kappa`
  is `κ`, default `1/10`, and a value outside `(0, 1)` in `real(T)` raises an `ArgumentError`.
  The new flag `roundoff`, default `false`, returns `STALLED` at the
  first step of rate `θₖ ≥ 1` after a step of rate below `1` (Hairer, McLachlan and Razakarivony
  2008, *BIT Numer. Math.* 48, p. 235). The new field and keyword `rate_test`, default `true`, the
  last positional argument of `Options{R}(…, norm, kappa, roundoff, rate_test)`, turns the rate
  test off with `false`: no step reads it (`rate_converged` returns `false`), and the residual,
  stationarity and step tests and the round-off stop end a solve. The new `Newton` keyword `keep_factor`, which needs
  `reuse`, keeps the factor and its age from one solve of a `NonlinearSolver` to the next after a
  `SUCCESS` in one step or with a last rate `θ ≤ 10⁻³`, not after a promoted solve, and
  `solve!(solver, x, p; refactorize = true)` drops it, as after a change of the step size, also on
  a stationarity, a deflated stationarity and an eliminated problem (there the outer factor); the
  `solve!` of a `ReparametrizedSolver` takes no such keyword (K150). The inner options of a
  `BlockEliminated` keep `kappa`, `roundoff` and `rate_test`. The inner solves of a
  `BatchEliminated` keep `kappa` and `roundoff` and run with `rate_test = false`, whatever
  `inner_options` says: the inner tolerance of a batch follows a residual schedule, and the rate
  test ended an inner solve with `SUCCESS` at a residual above that tolerance and above the
  coarse ceiling `32 eps √N`, which the batch then deposited as converged. Under
  `reuse`, a step along a reused factor or preconditioner of rate `θ ≥ 1` refreshes it at the next
  step (the outer factor of an eliminated problem), and the new flag `status.reused` reports a
  last step along a reused factor; the `SINGULAR` status of a failed tangent factorisation in
  implicit differentiation keeps `rate`, `contracted` and `reused`. A composition keeps `rate`,
  `contracted` and `reused` of the status of its member (an `Additive` reports `reused = false`
  whatever its members reused), and passes the factor rules to its members: the rate test of
  `Repeat`, of `Switch` (the member that took the step), of
  `Additive`, `Multiplicative`, `Anderson` and `Broyden` (every member) and of the outer method of
  a `LeftPreconditioned` reads the rank of those members' factors; the same members take the rate
  of each step, which refreshes a reused factor at `θ ≥ 1`; and `refactorize = true` drops the
  factors of the members, also of a `Fallback` and a `Continuation`.
  `SolverStatus` grows from 36 to 44 bytes in `Float32` and from 56 to 72 in `Float64`, and
  `Options` from 32 to 40 and from 56 to 72, where `rate_test` fits in the padding; both stay
  `isbits`. The step-test testset of
  `test/nonlinear/solver.jl` sets `kappa = 1e-6`, because under `κ = 1/10` and `x_reltol = 0.5`
  the rate test returns `SUCCESS` before its step test holds. New tests:
  `test/nonlinear/stopping.jl`.

- **A factor in the matrix's own element type divides a matrix whose largest entry lies below 1
  by the power of two of that entry, so a matrix of subnormal or near-`floatmin` entries is
  factorised in the normal range.** `load_factors!` (host `DenseLU`, `DenseQR`, `DenseLDLT`,
  `DenseCholesky` and the device LU, QR and LDLᵀ), the static `factor_matrix` and the load kernel
  of `DeviceCholesky` divide by `2^e`, `e = scale_exponent(J)`, for `e < 0`; for `e ≥ 0` they keep
  the copy, bit for bit, because with `e > 0` the solve would hold up to `2^e` times its solution,
  which overflows near `floatmax`. A Cholesky factor in the matrix's own element type rounds that
  `e < 0` down to an even exponent, so that its factor is that of `J` times a power of two and
  the solve of a normal-range matrix keeps its bits. For an IEEE element type, the load kernel of
  `DeviceCholesky` takes the largest entry and its exponent from the bits (`abs_bits`,
  `bits_exponent`), not from `abs`, `max` and `frexp`, because the Apple GPU flushes subnormals
  to zero in its arithmetic: there a `Float32` matrix of subnormal entries read as zero, kept
  `e = 0` and gave `SINGULAR`; it gives `SUCCESS`, the host's `e` and an error within
  `32 eps(Float32) · 16` in `Float32` and `ComplexF32` (testset "Metal KA Cholesky of a matrix of
  subnormal entries" of `test/devices/metal_ka.jl`). The scale of a matrix of `ForwardDiff.Dual`
  entries, real or complex, is taken from their values alone (`scale_value`), on the host and in
  the kernel, which reads the bits of each value as those of an IEEE entry, because ForwardDiff's
  `iszero`, `==`, `<` and `max` of a `Dual` also read its partials: a `Dual` matrix of zero values
  and nonzero partials keeps `e = 0`, and its factor takes it as it is. `ldexp2` divides a `Dual`
  in its value and in each partial, in their own type, not by ForwardDiff's `ldexp`, whose
  `exp2(e)` is a `Float64`: so the load kernel of a `Dual{Float32}` matrix holds no `Float64`
  operation, which the Apple GPU does not compile (testset "Metal KA Cholesky of a
  ForwardDiff.Dual matrix" of `test/devices/metal_ka.jl`). In the kernel, a real type
  whose value is no `Base.IEEEFloat`, such as `BigFloat`, gives `e = 0`. A factor of
  another element type divides for every `e`, as before,
  and a static factor still copies an own-type `BigFloat` matrix whose exponent lies outside the
  `Int32` range (K108). The static SVD divides by the exponent of a subnormal largest entry,
  which `matrix_exponent` clamps to `-exponent(floatmax)`, so its largest entry lies in `[1, 2)`
  also there (`svd_exponent`, `src/linear/static/svd.jl`). A
  matrix `2^-1070 A₀` (`2^-145 A₀` in `Float32`) then solves on `SMatrix`, `Array` and `JLArray`
  in the four element types within `32 eps κ₁`, `eps` of the factor's type (testset "a subnormal
  matrix" of `test/linear/linearproblem.jl`), where LU, QR and Cholesky gave `SUCCESS` with a
  large error, LDLᵀ `NONFINITE`, and the static `SVDFactorization(Float32)` `SINGULAR`. The
  same-type `ldiv!!` of a factor with `e < 0` lifts a small right-hand side with the matrix: it
  divides `r` by `2^k`, `k` the exponent of `r` clamped to `-exponent(floatmax)` and then to
  `[e, 0]`, unless the headroom of `rhs_exponent` below `floatmax` needs a larger `k`, so that a
  subnormal `r` keeps its bits
  (testsets "a subnormal b with a matrix near floatmin" and "a b near floatmax with a matrix of
  exponent below 0" of `test/linear/linearproblem.jl`). `r` is not lifted past the exponent 0, so
  the solve holds `2^(e - k) x`, never larger than the solution `x`, and the LU back substitution
  of `2^kA W`, `W` the Wilkinson growth matrix of size `n`, `kA < 0`, stays finite for a solution
  near `floatmax / 2^n`, as on `main` (testset "the LU solve of 2^kA W …"). A factor with
  `e ≥ 0` solves as before, bit for bit. The static QR and SVD solves of `m < n` and the dense
  QR one take the same `k` for `b` (testsets "m < n, …"): they took `b` as it is, which lost a
  subnormal `b` to 0 or to a power of two of the solution, and the dense QR solve of
  `[2 1 0; 1 2 1]` and `b = 2^(emax - 1) (1, -2)` gave `NONFINITE` (testset "m < n, the dense QR
  of a matrix of exponent above 0 and a b near floatmax"). The
  Cholesky solve of `[2t t; t t]`, `t = nextfloat(0)`, gives `(-1, 2)` within `8 eps κ₁`, where
  it gave `(-0.5, 1)`. The R1 Golub–Pereyra reduced Jacobian of
  `VariableProjection` (`_pinv_adj_mul_r1`) applies the static SVD's exponent to each coefficient
  by `ldexp2`, in the wider of the factor's and the matrix's element types, because `2^-e`
  overflows for `e` below `-exponent(floatmax)`; the static
  `SVDFactorization(Float32)` of a `Float64` matrix at `2^-130`, which gives `NaN` there on
  `bf08120`, gives a result within `8 eps(Float32) κ`. This closes K110, K111 and K114. Five limits
  stay: the dense and device SVD solves of an `m < n` system do not scale a subnormal
  right-hand side up (K124), nor is a subnormal `w` of
  `_pinv_adj_mul_r1` (K129), the device `SVDFactorization(Float32)` of a subnormal `Float64`
  matrix gives `SINGULAR` (K125), `_pinv_adj_mul_r1` of a subnormal `Φ` gives `NaN` where
  `bf08120` gave `±Inf` for a true result with entries above `floatmax` (K140), and a `Dual`
  matrix of subnormal values and partials 1 gives `NaN` partials, where the Cholesky factors of
  `ae2a0db` gave `±Inf`, for a true derivative above `floatmax` (K141). A static
  LU, QR or LDLᵀ of a `0 × 0` matrix in another factor type, which threw an `ArgumentError` from
  the empty reduction, gives `SUCCESS` and `e = 0`. Two probes against `bf08120`, Julia 1.13.4:
  of 1 024 normal-range solves (every route, element type and factor, at scales `2^-60` to
  `2^40`), all 1 024 give the same bits; of 1 620 solves of well-conditioned, ill-conditioned
  and singular matrices at scales `2^-40` to `2^30` (LU, QR, LDLᵀ, Cholesky and SVD on the three
  routes, in `Float32`, `Float64` and `ComplexF64`), the 1 619 that both runs record give the
  same return code and the same error to four digits. `test/verification/standard_reference.csv`
  is unchanged.

- **With `regularization = μ > 0`, a matrix-free `Newton` (`GMRES`, `MINRESQLP`, `BiCGStab`,
  `DQGMRES`) passes the product of `J` alone to its globalization, so `Bisection` and
  `StrongWolfe` take the slope of `‖F‖²`.** It passed the regularized product `J v + μ v`, so
  they took the slope of `2 Re⟨F, (J + μI) d⟩`; the inner solve keeps `J + μ I`. On `main` at
  907d20b (`GMRES`) one regularized step differs from that of the dense `Newton` with
  `LUFactorization` by 4.8e13 eps relative to the step under `Bisection` and by 8.1e14 eps under
  `StrongWolfe(; c₁ = 0.4)`; now all four methods agree with the dense step to at most 11 eps,
  in `Float32` and `Float64`. `Backtracking` with `regularization` is not fixed: it still reads
  the residual ratio of the regularized system as `InexactStep` (K147).

- **Four defects found in the review of #148 are fixed: `BroydenUpdate(m)` with an `m` that does
  not fit an `Int`, a subnormal `sᴴ H y`, a reused factor whose Broyden direction is not finite,
  and the refusals of a `Reparametrized` least-squares problem (K161).** `BroydenUpdate(m)`
  checks `m` before it converts it to `Int`, so an `m < 1` outside the range of `Int`, such as
  `big(typemin(Int)) - 1`, raises the documented `ArgumentError` (`BroydenUpdate needs a memory m
  ≥ 1`) where it raised an `InexactError`, and an `m > typemax(Int)` raises the new
  `ArgumentError` `BroydenUpdate needs a memory m ≤ typemax(Int)`. The value form (a `Number` or
  `StaticVector` iterate) of the pair divides each entry of `s - H y` by a real `sᴴ H y`, in
  place of multiplying by its reciprocal: a subnormal `sᴴ H y` below `1 / floatmax`, whose
  reciprocal overflows, gave a `u` that is not finite, so a valid pair was refused and the next
  step factorised afresh; a complex `sᴴ H y` stores its pair too, as `pair_quotient` takes
  `r = abs(sᴴ H y)` and divides each entry of `v * conj(sᴴ H y / r)` by the real `r`, because a
  complex division of each entry makes the count kernel of `solve_batch!` on Metal too large to
  link, so one with a modulus below `1 / floatmax` no longer refuses the pair (on `main` it was
  refused, like the real one, because both multiplied by the reciprocal;
  `test/devices/metal_nonlinear.jl` passes 2700/2700 on the Apple GPU). A step along a
  reused factor whose direction the Broyden pairs leave not finite is retried in the same step
  from a fresh factor, as a line search along a reused factor that fails without a step already
  is; `Static()` returned `NONFINITE` there and the solve stopped. A residual that is not finite
  at the trial point along a finite direction is not retried, and still ends the step with
  `NONFINITE`. The refusals of an LU, LDLT or Cholesky factor (without `LevenbergMarquardt`) and
  of a refinement for a `LeastSquaresProblem` also act on a `Reparametrized` around a
  `LeastSquaresProblem`, since they test `least_squares_steps(prob)` (K161). Every place of the
  solve that tested `LeastSquaresProblem` now reads `least_squares_steps(prob)`, which the chart
  solve forwards to its inner problem, so a `Reparametrized` around a `LeastSquaresProblem` takes
  the steps of the inner problem: the residual and step-start buffers of the `Newton` state and
  its static residual-length check and regularization refusal, the rows of the factor and of the
  R3 chart's own residual and Jacobian buffers, the stationarity test, the return of a step's
  start point, the refresh of the diagnostics, the step kind that the line search reads, the rate
  test, and the linear residual of a mixed-precision step. On `main`, an R3 solve of such a chart
  with more residuals than unknowns raised a `DimensionMismatch`; an R1 solve whose residual does
  not vanish at its minimum returned `MAXITERS` after 100 iterations where the bare problem
  returns `SUCCESS` after 2; and `solve!` on a static `ReparametrizedSolver` of a
  `LeastSquaresProblem` raised a `MethodError` (K153). Now each solve through the identity chart
  returns the code, the iteration count, the stationarity flag, the promotion flag and the
  step-failure count of the bare solve, and its iterate within 8 eps, on R1 and R3
  (`test/nonlinear/reparametrized.jl`). Two limits stay: a `Number` chart iterate of a
  `LeastSquaresProblem` raises a `MethodError` in the chart Jacobian (K169), and a covariant
  chart (`covariant = true`) of a `LeastSquaresProblem` with more residuals than unknowns raises
  a `DimensionMismatch` (K170). `benchmark/verify.jl` checks the method label of each cell of
  `broyden_update.csv` against the expected label of its column, where a mislabelled row passed;
  `benchmark/selftest.jl` has a testset for it. `benchmark/results/broyden_update.csv` and the
  reference table of the standard test set do not change.

- **The README describes the package and gives five examples.** It states the three regimes and
  how the storage of the initial iterate selects one, the matrix-free regime, the families of
  methods, the problem types and the package extensions, with links to the documentation, and
  replaces the line that called the package early-stage with a pre-1.0 status line. The examples
  are a scalar and an `SVector` solve (R1), an in-place `Newton` with `Backtracking` through
  `init` and `solve!` (R3), a batch with `solve_batch!` on the CPU (R2), a least-squares fit with
  `GaussNewton` and with `LevenbergMarquardt`, and a matrix-free Newton–GMRES solve; the output
  under each is that of a run of the block. A sixth block, a batch on a GPU, is marked as not
  run. The Development section, at the end, now states what the git hooks do: the files in
  `.githooks`, when `pre-commit` runs (a staged `.jl` file, a staged `.jl` deletion, a change
  below `test/`), each of its stages and whether it blocks, the test-layout check and ast-grep
  among them, and that `pre-push` runs the suite only on a push to `main` or `master`. The NFC fix
  names the `nfc.jl` script of the shared hook set in place of a path on one machine.

- **`LUFactorization()` factorises a host matrix of `8 ≤ n ≤ 32` by an own recursive LU.** In
  `Float32`, `Float64` and `ComplexF64`, the `DenseLU` of an `n × n` Jacobian in that band, in the
  factor's element type, runs `recursive_lu!` (`src/linear/recursive_lu.jl`) in place of
  `LAPACK.getrf!`: a recursion over halves of the columns, an unblocked kernel on panels of at
  most 16 columns, and BLAS `trsm!` and `gemm!` for the rest. It pivots by LAPACK's rule, the
  first entry of largest `|Re| + |Im|`, writes `ipiv` and `info` in LAPACK's convention (`info`
  is the first pivot that is exactly zero in its own arithmetic), and allocates nothing,
  so `getrs!`, `reuse`, `ldiv!!` and the mixed-precision solve are unchanged. Every other `n`,
  `ComplexF32` and a non-BLAS element type keep `getrf!` or the generic `lu!`. The band is where
  `scripts/hardware/rl_host_lu.jl` (new) measured the recursion at `r = t(recursion)/t(getrf!) ≤
  0.90` with BLAS on one thread and on all threads, on an Apple M4 Max with OpenBLAS 0.3.30 and
  Julia 1.13.4, commit `35c0c75`; `Float64` gave `r` = 0.52, 0.37 and 0.60 at `n` = 8, 16 and 32
  on one thread. At a subnormal pivot the recursion divides each multiplier, as LAPACK's `getf2`;
  OpenBLAS's `getrf!` left the multiplier of such a `2 × 2` test matrix unscaled (K112). Because
  the recursion's factor differs from `getrf!`'s in round-off,
  `test/verification/standard_reference.csv` is regenerated, 169 rows: 144 change only `fnorm`,
  the residual norm where the solve ends, and 25 change the code, the counts or the `unstable`
  flag. Nineteen change the code or the iteration
  count, all of them cells that the old and the new table flag `unstable`: 8/u0/`Float32`
  `Newton Backtracking LU` (SUCCESS in 13 → LINESEARCH_FAILED in 11) and `Newton StrongWolfe LU`
  (SUCCESS → LINESEARCH_FAILED, 6), 8/u0/`Float32` and 8/100u0/`Float32` `Newton reuse 3
  Backtracking LU` (17 → 14, 175 → 150), 11/u0/`Float32` `Newton DogLeg LU` (21 → 26),
  11/10u0/`Float32` `Newton Static LU` (MAXITERS in 200 → SUCCESS in 178), `Newton Backtracking
  LU` (29 → 68), `Newton StrongWolfe LU` (LINESEARCH_FAILED in 43 → STALLED in 37) and `Fallback
  Newton DogLeg LevenbergMarquardt` (215 → 178), 11/100u0/`Float32` `Newton Static LU` (MAXITERS
  in 200 → SUCCESS in 107), `Newton Backtracking LU` (12 → 16), `Newton StrongWolfe LU`
  (LINESEARCH_FAILED in 23 → STALLED in 19), `Newton reuse 3 Backtracking LU` (37 → 43) and
  `Fallback Newton DogLeg LevenbergMarquardt` (215 → 107), 11/10u0/`Float64` and
  11/100u0/`Float64` `Newton reuse 3 Backtracking LU` (32 → 33, 25 → 26), 11/100u0/`Float64`
  `Newton StrongWolfe LU` (LINESEARCH_FAILED → STALLED, 45), 12/10u0/`Float32` `LeftPreconditioned
  Picard Backtracking Newton` (2 → 1) and 14/10u0/`Float64` `Newton Bisection LU` (147 → 150).
  11/10u0/`Float32` `Newton reuse 3 Backtracking LU` changes only its residual evaluations
  (100 → 90). The `unstable` flag changes from true to false in five cells, 12/100u0/`Float32` in
  the columns `Newton Static LU`, `Newton Backtracking LU`, `Newton Bisection LU`, `Newton
  StrongWolfe LU` and `Newton reuse 3 Backtracking LU`, which stay SINGULAR at the first iteration:
  no perturbed run of the marker moves from that outcome any more. The table's comparison of the
  old and the new table reports 0 cells that differ. The check that `Newton LevenbergMarquardt
  SVD` returns `SUCCESS` wherever `Newton Backtracking LU` does, except at the cells that its
  specification states (`test/globalization/levenbergmarquardt.jl`), lists ten cells in place of
  eleven: 8/u0/`Float32` leaves the list, because `Newton Backtracking LU` no longer returns
  `SUCCESS` there.

- **`init(prob, x₀)` and `solve(prob, x₀)` run on a `NonlinearProblem` and a `LeastSquaresProblem`
  with no method, and the new exported `default_method(prob, x₀)` names the method they take.**
  Both calls forward to `init(prob, x₀, default_method(prob, x₀), nothing; kwargs...)` and
  `solve(prob, x₀, default_method(prob, x₀), nothing; kwargs...)`; before, they raised
  `MethodError`. A `NonlinearProblem` with a `SparseMatrixCSC` `jacobian_prototype` on a
  `Vector{Float64}` or `Vector{ComplexF64}` iterate takes
  `Newton(; linsolve = UMFPACKFactorization())`, so it solves without Sparspak; a
  `LeastSquaresProblem` takes `GaussNewton()`; every other `NonlinearProblem` and a
  `StationarityProblem` take `Newton()`, whose `LUFactorization()` selects its factor from the
  storage. No default is matrix-free or a combinator. Every call that names a method, and the
  no-method calls of a `StationarityProblem`, a `Deflated{<:StationarityProblem}`, a
  `Reparametrized`, a `BlockEliminated` and a `VariableProjection`, which take `Newton()`, return
  what they returned. On each of the 67 problem starts of the standard test set the default is
  `Newton()`, the method of the column `Newton Static LU`, so the standard table has no column for
  it. `docs/src/guide.md` states the rules in one table. The tests are `test/nonlinear/default.jl`,
  in `nonlinear`; `test/nonlinear/commonsolve.jl` counts `NonlinearProblem` and
  `LeastSquaresProblem` among the first arguments of the package's `init` and `solve` methods.

- **A least-squares solve returns the start point of a step that leaves a stationary point
  without lowering `‖F‖`.** On a `LeastSquaresProblem`, where the stationarity test passes on the
  factorisation that a step takes at its start point `x_k`, `k ≥ 1`, and fails when `solve!!`
  re-measures it at the end of the step, and the step does not lower `‖F‖`
  (`‖F(x_{k+1})‖ ≥ ‖F(x_k)‖`, an equal norm included), the solve returns `x_k` with `SUCCESS` and
  `status.stationary == true`, and does not go on from the end of the step. The status is that
  of `x_k`: its `fnorm` and `stepnorm`, the iterations that reached it and the diagnostics of its
  factorisation, while `step_failures` and `promoted` still count the discarded step;
  `min_iterations` is read for `x_k`. A step that lowers `‖F‖` shows that `x_k` is no minimum, so
  the solve goes on from its end. On a mirror-symmetric test problem, whose saddle of
  `‖F‖²` on the symmetry set the Gauss–Newton model reads as a minimum, the step from an iterate
  near the saddle lowers `‖F‖`, so the rule does not fire there. On that problem, with six
  perturbations of its data by a few ULPs, `Float32` and `Float64`, and `SVector`, `Array` and
  `JLArray` iterates, the default `GaussNewton()`, `StrongWolfe()`, `LevenbergMarquardt`,
  `DogLeg`, and `StrongWolfe` and `Bisection` capped at one iteration end at the point, with the
  code, `stationary`, iteration count and `fnorm`, that the same solve reaches without the rule,
  in each of the 216 solves; with `DogLeg` and the capped line searches the perturbation decides
  whether the solve ends at a minimum. A step along a reused factor (`reuse > 1`) carries the
  diagnostics of an earlier point, so the rule does not fire at its start point and the solve goes
  on past a stationary `x_k`. The step from `x₀` is kept, and every other problem type is
  unchanged. An array iterate keeps `x_k` and its residual in two buffers that `init_state`
  allocates, so `solve!!` allocates nothing; `NewtonState` gains the field `kept` for them.

- **`SVDFactorization(; rtol)` and `SVDFactorization(TF; rtol)` set the rank cutoff.** A singular
  value at or below `rtol · σ̂₁`, with `σ̂₁` the largest singular value of the prescaled `J / 2^e`,
  counts as zero: the factor's `rank`, `SolverStatus.rank` and the truncation of the solve follow
  it, on the R1 square and rectangular SVDs, the host `DenseSVD`, the KernelAbstractions
  `DeviceSVD` and the CUDA `gesvdj!` path with its Jacobi fallback. On CUDA a cutoff below the
  sweep tolerance `√m · eps(R)`, such as `rtol = 0`, runs on the own Jacobi kernel in place of
  `gesvdj!`, which returns a singular value far below `eps(R) · σ̂₁` as 0 in single precision, so
  `rtol = 0` keeps every nonzero singular value on every route. The default `rtol = nothing` keeps
  the cutoff `√m · eps(R) · σ̂₁` bit for bit, and `SVDFactorization()` stays an `isbits`
  value of size 0, `=== SVDFactorization{Nothing}()`. The Jacobi sweep keeps `√m · eps(R)` as its
  tolerance whatever `rtol` is. `rtol` is stored in `real(TF)` for a float `TF` and in `Float64`
  for `TF = Nothing` and a precision marker, and the constructor refuses a stored value outside
  `[0, 1)` or not finite with an `ArgumentError`; the factor converts `rtol` to its own real type.
  `promote_linsolve` carries `rtol`, and `ToReal{R}` converts it to `R` and keeps `TF`, so that a
  `Newton` with a `Float64` `rtol` enters a `Float32` kernel. `SVDFactorization` gains a second
  type parameter, the type of `rtol`; `SVDFactorization{TF}` is now a `UnionAll`. The internal
  `svd_rank` and `ka_svd!` take `rtol`, the CUDA extension's `_cusolver_svd_finish!` takes the
  method, and `ka_factorize_svd!(fac, J, method)` takes the method as an optional third argument.

- **`GMRES` orthogonalises the Arnoldi basis by classical Gram–Schmidt with a second pass
  (CGS2) by default.** Each inner iteration takes two reductions over the basis, `h₁ = V_jᴴ w` and
  `[V_j w₁]ᴴ w₁` for `h₂` and `s₁ = ‖w₁‖²`, in place of the `j + 1` of modified Gram–Schmidt; on a
  device each reduction is a synchronisation. The norm of `w₂` is `√(s₁ − ‖h₂‖²)` where `s₁` is
  finite, at least `n·floatmin` and `‖h₂‖² ≤ s₁/2`, and `rnorm(w₂)`, a third reduction, elsewhere.
  Breakdown stays `iszero(H[j+1, j])`. `GMRES(; mgs = true)` selects modified Gram–Schmidt, the
  previous behaviour: the projections, the update `u += V_j y` one column at a time and the
  rebuilt direction are unchanged. `GMRES` has a new field `mgs::Bool`, which the positional
  constructor that `adapt` uses takes as a sixth argument and `Newton(; forcing, preconditioner)`
  keeps when it rebuilds the method; `gmres_solve!` takes the keyword `mgs = false`. The inner
  GMRES of `GMRESRefinement` keeps modified Gram–Schmidt whatever `GMRES` selects. On the CGS2
  path the solution update `u += V_j y` of a cycle and `reduced_direction!`, the direction the
  matrix-free `DogLeg` rebuilds, are one matrix–vector product each, through a new device vector
  `hd` and host vector `hh` in `GMRESWorkspace` (new type parameter `HD`); `reduced_direction!`
  follows the path of the last solve on the workspace, which its new field `mgs` records. The
  tests count reductions at the array level on `JLArray` and measure `‖I − VᴴV‖₂ ≤ 32·eps(R)` for
  CGS2 on a normal matrix with spectrum log-spaced in [1, 10⁸] (n = 200, m = 30, five seeds,
  `Float32`, `Float64`, `ComplexF32`, `ComplexF64`), against a one-pass control above
  `1000·eps(R)`; modified Gram–Schmidt misses that bound for all five seeds in every element type.
  Because the CGS2 basis and the one-product update differ from those of modified Gram–Schmidt in
  round-off, the `Newton Backtracking GMRES` column of `test/verification/standard_reference.csv`
  is regenerated, 98 rows: 82 change only `fnorm`, the residual norm where the solve ends, and 16
  change the code, the counts or the `unstable` flag. Fourteen change the code or the counts:
  1/100u0/`Float32` (STALLED → LINESEARCH_FAILED), 1/100u0/`Float64`, 1/10u0/`Float32`,
  3/u0/`Float32`, 6/u0 in both types, 11/u0 in both types, 11/10u0/`Float64`, 11/100u0/`Float32`
  (SUCCESS in 24 iterations, not 25), 21/u0/`Float32`, 21/10u0/`Float32` (LINESEARCH_FAILED →
  STALLED), 21/10u0/`Float64` (133 → 132 residual evaluations) and 22/100u0/`Float32`. The
  `unstable` flag changes in five: 1/100u0 in both types, 1/10u0/`Float32` and
  3/100u0/`Float64` from true to false, and 18/u0/`Float32` from false to true; 3/100u0/`Float64`
  and 18/u0/`Float32` change nothing else.
  `scripts/standard/update_reference.jl` reports 0 cells that differ under the table's comparison.

- **`UMFPACKFactorization()` adds the sparse LU of UMFPACK, and the package extension
  `GeometricSolversCUDSSExt` the sparse LU of cuDSS.** `UMFPACKFactorization` is a new exported
  linear-solver method. On a host `Vector{Float64}` or `Vector{ComplexF64}` iterate with a
  `SparseMatrixCSC{<:Any, Int}` pattern, from a `jacobian_prototype` or a detected `AutoSparse`
  pattern, `init_linear` builds the new factor `UMFPACKLU` from `SparseArrays`, with no package to
  load. Its first `factorize!!` runs UMFPACK's symbolic analysis, and every later one reuses it
  (`fac.lu.symbolic` stays the same object). A singular Jacobian gives `info = 1` and `SINGULAR`
  without throwing, and so does a non-finite entry, which is refused before UMFPACK. `init` raises
  `ArgumentError` for a `Float32` or `ComplexF32` iterate, which the standard library would promote
  to `Float64` in silence, and for a problem with no sparse pattern, such as one on a static or
  scalar iterate. `has_sparse_factor` is `true` for it on `Float64` and `ComplexF64`.
  `LUFactorization()` on a `SparseMatrixCSC` prototype keeps the Sparspak factor. UMFPACK is
  distributed under the GPL with `SparseArrays`.
  With `CUDA` and `CUDSS` loaded, `LUFactorization()` on a `CuSparseMatrixCSR{T}` prototype and a
  `CuVector{T}` iterate, `T <: LinearAlgebra.BlasFloat`, gets a cuDSS factor: the analysis runs at
  the first `factorize!!` and later steps refactorise, a non-finite entry or a nonzero cuDSS `info`
  gives `SINGULAR`, and mixed precision raises `ArgumentError`. Its Jacobian comes from an analytic
  `J`. `Project.toml` adds `CUDSS` under `[weakdeps]`, `[extensions]` and `[compat]` (`1`).
  The tests are `test/linear/sparse.jl`, in `core`, whose solves agree with Sparspak (real) or the
  dense `lu` (complex) within `8n·eps(T)·κ∞`, and the cuDSS rows of
  `test/gpu/cuda/runtests.jl`: the dispatch and JET rows run without a device, and the solve rows,
  which compare with UMFPACK on the host copy and count one analysis per solver, run by hand on a
  CUDA device. `sparse_bracket_problem` in `test/helpers/sparse_problems.jl` takes a complex
  element type.

- **The `KernelAbstractions` LDLᵀ path has no serial kernels.** `ka_ldlt_factor_serial_kernel!`
  and `ka_ldlt_backsolve_serial_kernel!` are removed: `ka_ldlt!` and `ka_ldlt_backsolve!` take an
  `AbstractGPUArray`, whose backend is never `CPU`, so the workgroup kernel ran at every `n` and the
  serial branch was unreachable. The factorisation and the solve are unchanged. The comment of the
  zero-diagonal sweep in `test/linear/ldlt.jl` now says that the workgroup kernel runs at every `n`.

- **The package extension `GeometricSolversAMDGPUExt` factorises dense LU and QR with rocSOLVER on
  ROCm.** When `AMDGPU` is loaded, `factorize!!` and `backsolve!` for `DeviceLU` and `DeviceQR` on
  `ROCMatrix{T}`, `T <: LinearAlgebra.BlasFloat`, call `AMDGPU.rocSOLVER.getrf!` (`info` the first
  zero pivot) and `getrs!`, and `geqrf!` (`info` the first zero or non-finite diagonal entry of
  `R`), `ormqr!` and `AMDGPU.rocBLAS.trsv!`, as the CUDA extension does with cuSOLVER and cuBLAS.
  A `Float32` factor of a `Float64` Jacobian reaches the `Float32` methods. The `m × n` QR factor
  of a least-squares problem, `m > n`, solves with the same vendor calls as the square factor:
  `ormqr!` on the whole factor and the length-`m` right-hand side, then `trsv!` on the leading
  `n × n` block, so no rectangular QR solve runs on the own kernel. The same-type `ldiv!!` of that
  factor reaches the extension's `backsolve_shifted!`. `Float16`, the SVD and `LDLᵀ` stay on the
  own `KernelAbstractions` kernels.
  `Project.toml` adds `AMDGPU` under `[weakdeps]`, `[extensions]` and `[compat]` (`2.12`, whose
  `rocBLAS.trsv!` takes a view). The tests are in `test/gpu/rocm/runtests.jl`: the dispatch and
  JET rows run without a device, and the factorising rows run by hand on a ROCm device.
  rocSOLVER's complex `geqrf!` above n = 128 gives `NaN` for a matrix with a column that has nothing
  below its diagonal (K96), so the complex QR assertions of the agreement rows at n = 10⁴ are
  marked broken.

- **The by-hand CUDA and ROCm suites compute `κ∞` of their large agreement matrix in closed
  form.** Above n = 256, `cuda_well_conditioned` returns a block-diagonal matrix, two `16 × 16`
  corner blocks around a diagonal. The new `cuda_well_conditioned_cond` in
  `test/helpers/own_kernel.jl` takes `κ∞` from the blocks, after a check of that structure, in
  place of `cond(A, Inf)`, which inverts the dense `n × n` matrix on one BLAS thread for each
  element type at n = 10³ and 10⁴. Up to n = 256 it calls `cond(A, Inf)`. The asserted bounds do not
  change: `scripts/well_conditioned_cond.jl` checks the closed form against `cond(A, Inf)` within
  `8 eps` for the four BLAS element types at n = 300 and 1000.

- **The test suite runs its files in parallel, with ParallelTestRunner.** `test/runtests.jl`
  takes the parallel form of the test convention: one table `TESTS` of group, label and path, and
  ParallelTestRunner 2.10 runs each file in a worker process, with no retry. `SafeTestsets` leaves
  the test environment. The files of the group `metal` run one at a time, after the others. Three
  groups are new: `quality` (Aqua, JET and the element-type matrix, from `core`), `verification`
  (the standard test set, from `composition`) and `linear`, which replaces `denselarge` and takes
  the static LU and QR files from `core`. No test file changes or moves. `test/ci-groups.toml` sets
  `split = false`, so CI runs one job per matrix entry with all its groups in place of one job per
  group, and `once = ["quality", "verification"]`, so a pull request and a push to a branch run
  those two groups on Ubuntu with Julia 1 only. The required checks become the four
  `Julia … - default` jobs, the Doctests job and the two Metal jobs, 7 in place of 27.

- **The user guide's method table (`docs/src/guide.md`) corrects two conditions.** A complex
  Jacobian for `LDLTFactorization` is read in full, and `Refinement` and `GMRESRefinement` do not
  take a `LeastSquaresProblem`. The factorisation table of `docs/src/algorithms/linear.md` states
  the same triangle rule for `LDLTFactorization`.

- **Measurement scripts for the device and CPU back ends, in `scripts/hardware/`.**
  `ka_lu_large.jl` times `factorize!!` and `ldiv!!` of the KernelAbstractions LU and QR in
  `Float32`, and of the vendor path where an extension defines one, with the KA factorisation split
  into its two kernels (pivot-swap-scale against the trailing update for LU, reflector against its
  application for QR). The KA solve runs the steps of `ldiv!!` with the KA backsolve kernels, the
  host read of the right-hand side's scale included, also on a device whose `backsolve!` is a
  vendor library's. `sync_cost.jl` splits one R3 `Newton()` step into its phases and lists the
  host waits and the device launches of each, counted from the source of the step and not
  measured, so that the time of the step divides into synchronisations and arithmetic.
  `cusolver_getrf.jl` times cuSOLVER `getrf` in `Float64` under cuSOLVER's default math mode and
  under its `Float64` fixed-point emulation mode, which it sets on cuSOLVER's dense handle with
  `cusolverDnSetMathMode` (`CUDA.math_mode!` sets the cuBLAS handle alone), with the mode read
  back and the relative residual of each; the emulated row is not yet measured on a device.
  `r3_lu_blas.jl` times the R3 LU on the CPU with OpenBLAS and with AppleAccelerate. Each table
  names its commit, the Julia, KernelAbstractions and device package versions, the device and the
  load. A script asked for a device that is not present prints one line and no rows; it never runs
  on another device instead. Where a split's phases do not sum to within 10 % of the measured
  total, the row says so. The new test file `test/integration/hardware_scripts.jl` (group `slow`)
  runs `ka_lu_large.jl` on `JLArray` and `sync_cost.jl` on the CPU and on `JLArray` at `n = 64`,
  `r3_lu_blas.jl` with OpenBLAS at `n = 64`, and `r2_throughput.jl` on the CPU at 1000 systems
  and `n = 2`, with scalar indexing disallowed; it adds `Printf` to the test environment.

- **`scripts/r2_throughput.jl` gains a structure-of-arrays variant of its right-hand sides and a
  second CPU baseline.** The SoA row passes one array per component through `PerSystem`, and the
  script stops with an error where its roots differ from those of the array-of-structures row by
  more than `8 * eps(Float32)`, relatively, since the two layouts give roots that agree to a few
  ulps. The second baseline runs the R1 `solve!!` loop on one thread beside the `Threads.@threads`
  loop. The default grid is `10³ … 10⁷` systems at `n = 2, 4, 8, 12, 16`, and each argument takes
  a comma-separated list. The `Backtracking` row called the batched `solve!`, which the rename to
  `solve_batch!` had removed, so the script stopped with a `MethodError`; it calls `solve_batch!`.

- **A `RAS` local solve with a positive tolerance at its residual floor is converged.** Where
  `atol + rtol * ‖f_i⁰‖` lies below the floor of the block residual, only the test of the last
  Newton step against `eps ‖x_i‖` could pass the local solve, and a step at the floor has norm
  `≈ eps κ(J_i) ‖x_i‖`, which lies above that bound in a share of the cases. The step then
  returned `MAXITERS` by the last bits of the arithmetic, and the `RAS` and RASPEN doctests of
  `docs/src/algorithms/composition.md` failed on some CI runners and passed on others with the
  same source. A block residual norm of at most `n_i eps ‖J_i‖_F ‖x_i‖`, the rounding bound of a
  matrix-vector product of length `n_i` at the block Jacobian of the last Newton step, now ends
  the local solve as converged, inside the loop and after its last step; the test of the last
  step against `eps ‖x_i‖` is gone. On an affine problem with `κ(J_i) ≈ 14`, started `√eps` from
  the root, 18 of 50 steps returned `MAXITERS` before with ten inner iterations, and all 50 with
  one; none do now, and each block takes one Newton step. The residual of the doctest's local
  solves ends at 0.02 to 0.2 times that floor. A local solve whose residual stays above the floor,
  whether it falls or grows, is `MAXITERS` as before.

- **The headers of `.github/workflows/Metal.yml` and `Enzyme.yml` name the command that installs
  `CI.yml`.** They pointed to an installer script that does not exist, and to the directories of a
  local checkout. The workflows themselves are unchanged.

- **`BlockEliminated` and `VariableProjection` for single-system block elimination and separable
  least-squares variable projection.** Both problem wrappers are exported and subtype
  `AbstractNonlinearProblem`. `BlockEliminated(prob::Union{NonlinearProblem, StationarityProblem},
  inner; outer = nothing, inner_eqs = inner, outer_eqs = outer,
  inner_method = Newton(; linsolve = SVDFactorization()), linear_inner = false,
  inner_options = nothing)` partitions the unknown vector `x` into inner unknowns `y = x[Y]` and
  outer unknowns `z = x[Z]` (defaulting `Z = setdiff(1:n, Y)`) and the equations into `E_y` and
  `E_z` (`|E_y| == |Y|`, `|E_z| == |Z|`). For each outer iterate `z`, it solves
  `F_{E_y}(y, z) = 0` for `y*(z)` — in one linear solve `y*(z) = -J_yy(0, z)⁺ F_{E_y}(0, z)` when
  `linear_inner = true`, or from the warm start `y_warm` (initialised to `NaN` in `init_state` and
  set to `x₀[Y]` in `start!!`, taking 0 inner steps on a repeat evaluation at the same `z`) with
  the adaptive inner tolerance `τ_inner = max(10 eps max(1, ‖F_y0‖), min(c, 0.5 ‖F_{E_z}(prev)‖₂²))`
  (`c` the `inner_options` cap, which stands alone before the first outer residual) and
  pseudoinverse null-space projection on rank-deficient inner steps when `linear_inner = false` —
  and steps on the outer residual `F_{E_z}(ỹ(z), z)`, where for `linear_inner = false` and an inner
  residual above the floor `ỹ = y - J_yy(y, z)⁺ F_{E_y}(y, z)` is the inner iterate `y` refined by
  one Newton correction (to first order in `F_{E_y}` this is `F_{E_z} - J_zy J_yy⁺ F_{E_y}`), and
  otherwise `ỹ = y`; the outer Jacobian is the Schur complement
  `S(z) = J_zz(y*(z), z) - J_zy(y*(z), z) J_yy(y*(z), z)⁺ J_yz(y*(z), z)`. `inner_method` supplies
  only the linear solver of the inner iteration and of the Schur complement.
  `VariableProjection(prob::LeastSquaresProblem, inner; outer = nothing,
  linsolve = SVDFactorization(), jacobian_mode = :kaufman, linear_inner = true,
  inner_method = GaussNewton(; linsolve = SVDFactorization()), inner_options = nothing)`
  (`BlockEliminated(prob::LeastSquaresProblem, ...)` forwards to `VariableProjection`) solves the
  inner least-squares subproblem across all `m` residual rows for `y*(z)` and forms the `m × |Z|`
  reduced Jacobian by Kaufman's projection `J_red(z) = (I - Φ(z) Φ(z)⁺) D(z)` (`jacobian_mode =
  :kaufman`) or the full Golub–Pereyra formula subtracting `(Φ(z)⁺)ᴴ (∂_z Φ(z))ᴴ r_red(z)`
  (`jacobian_mode = :golub_pereyra`); on the 5-parameter 2-exponential separable fit over the 100
  seeded starts of `Xoshiro(42)`, both modes converge from 100 of the 100 starts against 70 for
  joint Levenberg–Marquardt, and the test requires strictly more than joint and at least 85 of 100.
  `solve`, `init`, `solve!` and `solve!!` accept a full initial guess `x₀` of length `n` in R1
  (`StaticVector`) and R3 (`Array` and `AbstractGPUArray`), support `StationarityProblem` datum `b`
  (implicit differentiation works through `solve` alone, for a `BlockEliminated` of a
  `NonlinearProblem`; a `ForwardDiff.Dual` input raises an `ArgumentError` for `VariableProjection`
  and for a `BlockEliminated` of a `StationarityProblem`), and return `(x*, status)` with
  `x*[Y] = y*(z*)` and `x*[Z] = z*`;
  any inner solver failure or rank-deficient inner factor (`rank < |Y|`) increments
  `status.step_failures`; with `linear_inner = true` the one linear solve solves (or minimises
  over) the inner block only when the residual is affine in `y`, so an inner residual
  ‖F_{E_y}(y*(z), z)‖₂ above √ε · max(1, ‖F_{E_y}(0, z)‖₂) for `BlockEliminated`, or an inner
  gradient ‖Φ(y*)ᴴ r(y*, z)‖₂ above √ε · max(1, ‖r(0, z)‖₂) · max(1, ‖Φ(y*)‖_F) for
  `VariableProjection`, also counts as an inner failure and the solve goes on.
- **`KernelAbstractions` 0.10.5 replaces 0.9, the `Metal` bound becomes `1.12`, and the `CUDA`
  range starts at `6.5.1`.** The `Adapt` floor rises from 4.6.1 to 4.7.3 and the `GPUArraysCore`
  floor from 0.2 to 0.2.1, because Metal 1.12 needs `GPUArrays` 12.1, which needs both; with the
  old floors the lowest versions the package admitted could not be installed together with the
  Metal bound, so a resolve at those floors failed. The three test environments that use
  `JLArrays` take the registered 0.5, which needs `KernelAbstractions` 0.10.5 and `GPUArrays`
  12.1. Metal 1.12, and CUDA 6.5.1 through its `CUDACore`, are the first releases that take
  `KernelAbstractions` 0.10. The `CPU()` backend is now `POCLBackend`, which compiles kernels to
  SPIR-V, so a kernel argument must be `isbits` and a kernel body may not format an error
  message. `isgpu` left the KernelAbstractions API, so the package states it as
  `!(backend isa CPU)`: the CPU backend answers `false`, and every device backend answers `true`,
  as before — CUDA, ROCm, Metal and the `JLBackend` of JLArrays. For a caller: every
  constructor of `Newton`, `Static`, `Picard`, `Repeat`, `DogLeg`, `Backtracking`, `Bisection`,
  `StrongWolfe`, `Refinement`, `OptimalWeights`, `FixedWeights`, `Switch`, `Anderson`, `Additive`
  and `Reparametrized`, positional or keyword, validates its arguments, as before, but the
  messages of these checks are constant strings and no longer carry the rejected value — "Newton
  regularization must be finite and ≥ 0" instead of "..., got 1.0e300", "the step of Static must
  be positive and finite" without ", got α", the reuse messages without ", got reuse = k", "Picard
  damping must be positive and finite" without ", got damping", "Repeat requires count >= 1"
  without ", got count", "the radius of DogLeg must be positive and finite" without ", got
  radius", "Backtracking needs 0 < c₁ < 1" without ", got c₁ = …" (and likewise for its `p` and
  `maxiter` checks), "StrongWolfe needs αmax > 0", "Refinement η must be finite and in (0, 1)",
  "Reparametrized type parameter C must be a Bool", the parameter and history-depth messages of
  `Anderson`, in its inner constructor and in the keyword constructor that its `adapt` calls, and
  "FixedWeights length does not match the number of members" for `Additive`, which named both
  counts — because `adapt` rebuilds a method through these constructors, also inside a device
  kernel (a `Reparametrized` batch adapts its method there), and a formatted message does not
  compile to SPIR-V (`InvalidIRError`) while a constant one does. A `Reparametrized`
  `solve_batch!` with `Newton(; globalization = Backtracking())`, `Bisection()`, `StrongWolfe()`,
  `Newton(; refinement = true)` or `Picard(; globalization = Backtracking())` failed with
  `InvalidIRError` on `CPU()`, at `Float32` and at `Float64`, and now succeeds (`Repeat`,
  `OptimalWeights`, `FixedWeights`, `Switch`, `Anderson`, `Additive` and `Reparametrized` are not
  reached from a kernel today — the composites have no `init_state` for a `Reparametrized`
  problem, and a `Reparametrized` is adapted only on the host — so their messages change for
  consistency only); since `adapt` rebuilds through the checked constructors, every path that
  adapts a method — `solve`, `init`, every `solve_batch!`, and composite methods such as `Picard`,
  `Repeat` and `Anderson`, whose `adapt` rebuilds their members — refuses a method whose `Static`
  step `ToReal` narrows to `Inf` or to zero, or whose regularization it makes non-finite, with an
  `ArgumentError`; a batch
  `order` that is not `isbits` goes to the kernel as an array of the batch's backend — the order
  itself when it already is one and a copy otherwise, because a kernel reads only its own backend's
  memory — while an `isbits` order, a range for instance, still goes by value; a callable
  `StationarityProblem` datum `b(p)` is evaluated for every system of a batch on the host before
  the launch, so a datum whose length differs between systems is an `ArgumentError` there instead
  of inside the kernel; and `solve_batch!` refuses a `jacobian_prototype` that is not `isbits` — a
  `SparseMatrixCSC`, for instance — because the kernel takes the problem by value, the check
  reading through a `Reparametrized` to its inner problem. Three issues are recorded as known: K82,
  the Enzyme test environment cannot resolve against the `LLVM` bound of `KernelAbstractions`
  0.10.5; K84, an explicitly tagged `AutoForwardDiff` over a residual that calls
  `ForwardDiff.derivative` throws in a kernel on the CPU backend; and K85, with
  `--check-bounds=yes` a `solve_batch!` with `Newton` on `CPU()`, over a `Reparametrized` or a
  plain `NonlinearProblem`, throws `KernelException` at run time, and no CI job runs the flag,
  because CI runs with `check_bounds: auto`.
- **The Metal test of the MPS LU status mapping (`test/devices/metal_vendor.jl`) passes on Metal
  1.12.** From 1.12, Metal.jl's `lu!` turns the singular MPS status `-2` into LAPACK's `info`, a
  positive pivot index, so a singular `Float32` factorisation reaches `GeometricSolversMetalExt`
  with the pivot index and never with `-2`; the check that `lu!` returns `-2` for a matrix with a
  negative diagonal entry beside a zero row failed (`3 == -2`). The test now checks that `lu!`
  names the pivot 3, as LAPACK does, and checks the `-2` branch of `_mps_lu_finish!` on the factors
  of the same matrix, whose smallest `|aᵢᵢ|` and smallest `aᵢᵢ` are at different indices, so a
  `-2` mapping without the absolute value fails it.
- **The GMRES count tests (`test/nonlinear/krylov.jl`) pass on GPUArrays 12.3.0.** From 12.3.0,
  GPUArrays sends the six-argument storage-level matrix–vector `mul!` to its new
  `GPUArrays.blas_gemv!` hook and no longer reaches the seven-argument `mul!`, where the tests
  counted the matrix–vector products of the Arnoldi process; in a freshly resolved test
  environment the counters read 0, and the count tests of CGS2 and MGS, of the GMRES refinement,
  and of the update and the reduced direction failed (27 failures, 2 errors in six testsets). The
  tests now count at the five-argument `LinearAlgebra.mul!`, through two methods: one for a
  `JLArray` vector destination and one for a `JLArray` matrix destination, each with a plain,
  adjoint or transposed `JLArray` operand. The counters therefore see every product of `JLArray`
  storage, as the seven-argument counter did on GPUArrays 12.2.0; no method of GPUArrays takes
  these operands at five arguments. A new testset, "The product counters see the products of
  JLArray storage", checks that each counter sees its products, so that a later dispatch change
  fails there. `test/nonlinear/krylov.jl` passes with GPUArrays 12.2.0 and 12.3.0. The change is in
  the tests only: the package's results are unchanged, and it needs no `[compat]` bound.
- **`rnorm` works on a device array whose norm is finite but whose sum of squares is not.** Its
  scaled path summed through a closure that carried the accumulation type as a field, and a device
  kernel argument must be `isbits`, so `rnorm` threw `KernelError: passing non-bitstype argument`
  on an `MtlArray` of such entries — an entry near `floatmax` or near `floatmin` — while the host
  path returned the right value. The summand is now `ScaledSquares{S}`, whose type parameter holds
  the accumulation type and whose only field is the exponent `Int`.

- **`LeastSquaresProblem`, `GaussNewton`, rectangular static, host and device QR and SVD, and the
  stationarity stopping test** (decisions 44 and 57 of the design). `AbstractNonlinearProblem` is
  the common supertype of `NonlinearProblem`, `StationarityProblem` and
  `LeastSquaresProblem{F, J, M}` (exported), which constructs an overdetermined or square
  least-squares problem `min_x ½ ‖F(x, p)‖₂²` with `m ≥ n` residuals (2-argument `F(x, p)` in R1,
  and 3-argument `F!(r, x, p)` with `m::Int` in R3).
  `GaussNewton(; linsolve = QRFactorization(), globalization = Static(), jacobian = nothing,
  refinement = NoRefinement(), regularization = 0, reuse = nothing)` (exported) constructs a
  `Newton` method configured for least-squares problems, using `MeasuredSlope()` for line-search
  globalizations (`φ′(0) = 2 Re⟨F, J d⟩ = -2 ‖J d‖₂²`). `StaticRectQR{M, N, TF, L}` and
  `StaticRectSVD{M, N, TF, L, LN, R}` factorise rectangular static matrices `SMatrix{M, N, T}` with
  `M > N ≥ 1` and `M ≤ 32` without allocation (delegating `M == N` to `StaticQR` and `StaticSVD`,
  and throwing `DimensionMismatch` for `M < N` or `N == 0` and `ArgumentError` for `M > 32`), and
  solve the minimum-norm least-squares problem in `ldiv!!`; `DenseQR`, `DeviceQR`, `DenseSVD` and
  `DeviceSVD` support rectangular `m × n` dimensions (`m ≥ n`) on `Array` and `AbstractGPUArray`
  alike, and `LevenbergMarquardt` supports rectangular `m × n` Jacobians across R1 and R3 in both
  its SVD and stacked-QR paths, except that a device array iterate takes the SVD path only
  (`SVDFactorization()` with `scaling = :none`), and its stacked-QR path raises an `ArgumentError`.
  A `LeastSquaresProblem` holds no Jacobian prototype and takes no pattern that an `AutoSparse`
  detector finds (the one sparse factor, `SparspakLU`, is square), so its factors are dense, and
  it has no
  implicit differentiation: `solve` with a `ForwardDiff.Dual` in `x₀` or `p` raises an
  `ArgumentError` (known issue K65). `Options{R}` gains `g_tol::R = sqrt(eps(R))` (`≥ 0`), and
  `SolverStatus{R}` gains `stationary::Bool` (`sizeof(SolverStatus{Float32}) == 36`,
  `sizeof(SolverStatus{Float64}) == 56`) together with `stopping_test(status)` (exported), which
  returns `:stationarity`, `:residual` or `:none`. On a `LeastSquaresProblem`, `solve!!` tests the
  residual criterion first (`stationary = false`) and then the relative normal-equation gradient
  `‖J(x)ᴴ F(x)‖ / (‖J(x)‖_F ‖F(x)‖) ≤ options.g_tol` when `‖J(x)‖_F > 0` and `‖F(x)‖ > 0`
  (`stationary = true`). With more residuals than unknowns (`m > n`), a `LeastSquaresProblem`
  refuses a factor in a lower precision than the iterate's (`eps(real(TF)) > eps(real(T))`, for
  example `QRFactorization(Float32)` on a `Float64` iterate) with an `ArgumentError` where the
  state is built, because the Gauss–Newton fixed point with a lower-precision factor is not the
  least-squares point. A factor in a higher precision, such as `QRFactorization(Float64)` on a
  `Float32` iterate, is taken. A square problem (`m == n`) and the stacked `LevenbergMarquardt`
  step (`QRFactorization()`, `LUFactorization()`, `LDLTFactorization()`, or `scaling = :diagonal`,
  which reads no factor) are exempt; `LevenbergMarquardt` with `SVDFactorization()` and
  `scaling = :none` is refused. A factor in a higher precision on more residuals than unknowns is
  not promoted to the working precision after a stall (`StepInfo.promoted` and
  `SolverStatus.promoted` stay `false`, and no step-rule failure is counted), because at a
  nonzero-residual least-squares point the relative linear residual `‖F + J d‖/‖F‖ ≈ 1`, which
  the mixed-precision stall test of a square solve reads as a stall. A square
  `LeastSquaresProblem` (`m == n`) keeps the stall promotion, and a failed factorisation still
  promotes. A `LeastSquaresProblem` with more residuals than unknowns takes no `regularization`
  under any globalization, the stacked `LevenbergMarquardt` step included: `regularization > 0`
  raises an `ArgumentError` where the state is built, on static and array iterates. An
  `LDLTFactorization` is refused outside `LevenbergMarquardt`, as `LUFactorization` is, and a
  combinator (`Additive`, `Multiplicative`, `Repeat`, `Switch`, `Anderson`) refuses a `LeastSquaresProblem` with
  an `ArgumentError`. A `LeastSquaresProblem` refuses a `Refinement` in `Newton` on static and
  array iterates and for every `m`, with an `ArgumentError`, because a `Refinement` drives the
  linear residual `J d + F` to zero, which a least-squares step with more residuals than unknowns
  does not reach (known issue K80). An analytic `J` on the problem is the Jacobian used, not
  automatic differentiation.

- **Automatic Jacobian sparsity detection and colouring for R3 nonlinear solves via the
  `GeometricSolversSparseADExt` package extension (`SparseMatrixColorings`)** (decision 53 of the
  design). `Project.toml` lists `SparseMatrixColorings` (`"0.4.23"`) as the weak dependency that
  triggers the extension, through its `[extensions]` entry `GeometricSolversSparseADExt =
  "SparseMatrixColorings"`. `SparseConnectivityTracer` is a test dependency, not a dependency of the
  package. The extension uses nothing from it, so any sparsity detector works once
  `SparseMatrixColorings` is loaded: `TracerSparsityDetector()` (which needs `SparseConnectivityTracer`
  loaded), `DenseSparsityDetector`, or `KnownJacobianSparsityDetector(P)`. When `SparseMatrixColorings`
  is loaded and a `NonlinearProblem` has `jacobian_prototype === nothing`,
  `GeometricSolvers.jacobian_pattern(::NonlinearProblem{<:Any, <:Any, Nothing},
  prep::DIJacobian{<:AutoSparse})` returns `SparseMatrixCSC(SparseMatrixColorings.sparsity_pattern(
  prep.jacprep))` whenever the `AutoSparse` back end carries a sparsity detector, and `nothing`
  otherwise. The matrix holds the entries the detector supplies, `Bool` from `TracerSparsityDetector`
  and the prototype's element type from `KnownJacobianSparsityDetector(P)`, and `init_linear` needs
  only its integer indices. A back end left at ADTypes' `NoSparsityDetector` default finds only a
  pattern that is true everywhere, which has no sparsity to exploit, so the solve keeps the dense
  factor and Jacobian. `Newton(; jacobian = AutoSparse(AutoForwardDiff(); sparsity_detector =
  TracerSparsityDetector(), coloring_algorithm = GreedyColoringAlgorithm()))` detects the sparsity
  pattern once in `prepare_ad` and colours the columns, so `jacobian!!` evaluates the Jacobian in
  compressed form without a user-supplied `jacobian_prototype`. The detected pattern builds the sparse
  factor only where `GeometricSolvers.has_sparse_factor` holds: an `LUFactorization` on a `Vector`
  iterate of a real `AbstractFloat` type, with the factor in that same precision, and with `Sparspak`
  loaded, which defines `SparspakLU`. Where it does not hold, the solve takes the dense factor and a
  dense Jacobian buffer, as it does with no pattern. That covers `QRFactorization`,
  `SVDFactorization`, mixed precision such as `LUFactorization(Float64)` on a `Float32` iterate, a
  complex iterate, `Sparspak` not loaded, and `Newton(; globalization = LevenbergMarquardt(...))`
  without an explicit `jacobian_prototype`, where the damped step reads a dense `J` and no sparse
  factor. Under `Newton(; regularization = μ)` with `μ ≠ 0`, a
  detected pattern that does not hold the whole structural diagonal also gives the dense factor,
  because `regularize!!` writes `μ` onto the diagonal. When a `NonlinearProblem` carries an explicit
  `jacobian_prototype = P` alongside `AutoSparse`, `prepare_ad` wraps `P` in
  `KnownJacobianSparsityDetector(P)` and the extension method (restricted to
  `NonlinearProblem{<:Any, <:Any, Nothing}`) does not match, so
  `jacobian_pattern(prob::NonlinearProblem, jacprep) = prob.jacobian_prototype` returns `P` directly.
  An explicit prototype is subject to neither rule above: it keeps its errors, namely `init_linear`'s
  `MethodError` and `ArgumentError` for unsupported configurations, and the pattern-mismatch
  `ArgumentError` under regularization when `P` has no structural diagonal (K41).

- **Package extensions `GeometricSolversMetalExt` and `GeometricSolversCUDAExt` dispatch dense
  device factorisations and solves to vendor libraries on supported GPU element types** (decision 48
  of the design). `Project.toml` adds `CUDA` (`6.5.1 - 6`) and `Metal` (`1.12`) under
  `[weakdeps]` and `[compat]` with `GeometricSolversCUDAExt` and `GeometricSolversMetalExt` under
  `[extensions]`. When `Metal` is loaded, `factorize!!` and `backsolve!` on
  `DeviceLU{<:MtlMatrix{Float32}}` and `MtlVector{Float32}` dispatch to Metal Performance Shaders
  (`LinearAlgebra.lu!(fac.factors; check = false)` and `LinearAlgebra.ldiv!(LU(fac.factors,
  fac.ipiv, BlasInt(fac.info)), d)`), mapping every MPS failure status to `info > 0`
  (`SINGULAR`) with no fallback, and no copy of `J` where the caller passes the factor buffer
  as `J`. MPS status `> 0` gives `info` = that status, `-2` gives the first index of the
  smallest `|aᵢᵢ|` of the factors, and any other negative status gives `info = 1`, while
  `QRFactorization`, `SVDFactorization`, and `ComplexF32`, `Float16` and `BFloat16`
  `LUFactorization` remain on `KernelAbstractions`. When `CUDA` is loaded, `factorize!!` and
  `backsolve!` on `DeviceLU{<:CuMatrix{T}}`, `DeviceQR{<:CuMatrix{T}}` and
  `DeviceSVD{<:CuMatrix{T}}` for `T <: LinearAlgebra.BlasFloat` dispatch to cuSOLVER and cuBLAS
  (`CUDA.CUSOLVER.getrf!` with `info` the first zero pivot, `CUDA.CUSOLVER.getrs!`,
  `CUDA.CUSOLVER.geqrf!` with diagonal zero and non-finite checks, `CUDA.CUSOLVER.ormqr!` and
  `CUDA.CUBLAS.trsv!`, and `CUDA.CUSOLVER.gesvdj!` with power-of-two input prescaling by `2^-e`,
  rank truncation at `jacobi_tolerance(m, real(T)) * σ̂₁` for an `m × n` matrix, zeroing of
  `U[:, (r + 1):n]`, and
  `ka_svd_backsolve!`, falling back to `ka_factorize_svd!` when `gesvdj!` does not converge),
  while `Float16` and `BFloat16` remain on `KernelAbstractions`.

- **`LevenbergMarquardt{R, S}` damped trust-region globalization for `Newton`** (decision 57 of the
  design). `LevenbergMarquardt{R <: AbstractFloat, S}` (`R = Float64` by default, adapted to
  `real(eltype(x₀))` by `ToReal{R}()`) carries the damping parameters `(μ₀, μ_min, μ_max,
  μ_decrease, μ_increase, ρ_accept, scaling)` with `scaling = Val(s)` for `s ∈ (:none, :diagonal)`
  and validates `0 < μ_min <= μ₀ <= μ_max < Inf`, `0 < μ_decrease < 1 < μ_increase` and `0 <=
  ρ_accept < 1`. `Newton` with `globalization = LevenbergMarquardt(...)` requires `reuse ===
  nothing` and tracks its damping parameter in `state.rule::DampingParameter{R}` (`NaN` from
  `init_state` and `finish!!`, and `R(lm.μ₀)` from `start!!`). Such a `Newton` takes no
  `Refinement`: `Newton(; globalization = LevenbergMarquardt(), refinement = Refinement())` and
  `refinement = true` raise an `ArgumentError` at construction, because a `Refinement` corrects the
  solve of `J d = -F` from the factor and the damped step does not take that solve (K57). `μ` is
  absolute, in the units of
  `J(x)ᴴ J(x)`: the damped model `(Jᴴ J + μ D²) δ = -Jᴴ F(x)` measures it there, so a residual
  scaled by `k` sees the damping of the unscaled one divided by `k²`, and the `μ → 0` limit is the
  truncated Newton step at every scale. With `scaling = :diagonal`, `D` is the diagonal of
  the column norms of `J(x)` floored at `√eps` of the largest of them. A `μ` below `4 eps(R)` —
  which only the initial `μ₀` can be, since the schedule floors at `max(μ_min, 4 eps(R))` — is
  taken as no damping, the truncated Newton step. On `SVDFactorization()` with
  `scaling = :none`, each step factorises `J(x)` once and each trial `μ` computes
  `δ = -V diag(2^-e σ̂_j / (σ̂_j² + 2^{-2e} μ)) Uᴴ F(x)` from the stored `σ̂_j` of the scaled matrix
  `J(x)/2^e` via the scale-safe coordinate weight `lm_svd_coord` across static (`StaticSVD`), host
  (`DenseSVD`) and device (`DeviceSVD`) factors; where `2^{-e} √μ` overflows, at the bottom of the
  factor's scale range, the weight is taken as zero and never as a `NaN`. On `QRFactorization()`,
  `LUFactorization()` or `LDLTFactorization()`, or when `scaling = :diagonal`, the step reduces
  `[J | -F]` once per outer step to an upper-triangular `(R₀, c₀)` and each trial `μ` copies that
  pair and eliminates only its own damping rows `√μ D` by Givens rotations, without forming `Jᴴ J`,
  so a rejected trial costs no factorisation of `J(x)`; that path indexes scalars, and an `init` on
  a device array iterate raises an `ArgumentError` that names `SVDFactorization()` with
  `scaling = :none` as the device step. An `init` on a non-static array iterate whose
  `jacobian_prototype` is sparse raises an `ArgumentError` for every linear method and both
  scalings. The message names the dense alternatives, a dense Jacobian with `LUFactorization()` or
  `QRFactorization()` (the stacked step) or `SVDFactorization()` (the SVD step), or another
  globalization for the sparse LU solve. A `StaticArray` iterate ignores the prototype and solves.
  This closes K55, whose dense stacked solve ran beside a sparse factor that it never read. A
  `StationarityProblem` solves with `Newton(; globalization = LevenbergMarquardt())` on R1 and R3
  iterates for every linear method, with the merit `‖F(x)‖²` that the problem prescribes; the
  stacked reduction reads no symmetry. Steps are accepted when the gain ratio
  `ρ = (‖F(x)‖² - ‖F(x + δ)‖²) / (‖F(x)‖² - ‖F(x) + J δ‖²)` satisfies `ρ > ρ_accept`, decreasing
  `μ` to `max(μ · μ_decrease, max(μ_min, 4 eps(R)))`, and rejected steps set `μ` to
  `max(μ · μ_increase, max(μ_min, 4 eps(R)))` inside the step until a trial step is accepted or
  `μ > μ_max` returns `STALLED` with a finite `μ` in the rule state, so that a solve confined
  to a stationary point ends `STALLED` and not `NONFINITE`. With a linear method whose factor type
  `TF` differs from the working type `T`, such as `LUFactorization(Float32)` on a `Float64` iterate,
  the stacked step reduces `J(x)` in `T` and reads no factor, and the SVD step takes its damped
  direction from the `TF` factor. No LM step promotes, so `StepInfo.promoted` stays `false`, and
  `init` reserves no working-precision factor (`NewtonState.fac_T === nothing`).
  `STANDARD_COLUMNS` in `test/helpers/standard_cells.jl` gains the 10th column
  `"Newton LevenbergMarquardt SVD" => Newton(; linsolve = SVDFactorization(), globalization = LevenbergMarquardt())`.

- **Sparse R3 nonlinear solves through `NonlinearProblem(...; jacobian_prototype)`, compressed
  `AutoSparse` Jacobian evaluation with `KnownJacobianSparsityDetector`, and the `Sparspak` package
  extension `GeometricSolversSparspakExt`** (decision 53 of the design). `NonlinearProblem{F, J, P
  <: Union{Nothing, AbstractMatrix}}` gains a third field `jacobian_prototype::P` defaulting to
  `nothing` by keyword (`NonlinearProblem(F, J = nothing; jacobian_prototype = nothing)`), so
  `NonlinearProblem(F)` and `NonlinearProblem(F, J)` remain `isbits` when `F` and `J` are `isbits`.
  `GeometricSolvers.init_linear(method, pattern, x)` dispatches on `(method, pattern, x)` (with
  `dense_factor` forwarding `jacobian_prototype(prob)` and `Newton`'s `init_factor` forwarding
  `factor_pattern(ls, prob, x, jacprep)`), building dense host and device factors when `pattern ===
  nothing`. When `Sparspak` (`0.3.15`) is loaded, `GeometricSolversSparspakExt` defines `SparspakLU`
  and extends `init_linear(m::LUFactorization, P::SparseMatrixCSC{<:Any, Int}, x::Vector{T}) where
  {T <: AbstractFloat}`, `factorize!!` and `ldiv!!`: `init_linear` allocates a `similar(P, T)`
  buffer (never mutating `P`), records `colptr` and `rowval`, and builds the unfactorised
  `Sparspak.SparseSolver` via `sparspaklu(factors; factorize = false)`; `factorize!!` checks that
  the sparsity pattern matches `jacobian_prototype` and that `nonzeros(factors)` is finite before
  calling `sparspaklu!(lu, factors; allow_pattern_change = false)` (which runs symbolic ordering
  and factorisation on the first call and reuses them thereafter), catches an `ErrorException`
  only when `lu.slvr.errflag` is set (a zero pivot) and rethrows any other error, and checks
  `lu.slvr.errflag == 0` together with finiteness of `lu.slvr.lnz` and `lu.slvr.unz` so
  singular and non-finite sparse Jacobians return `info = 1` and `SINGULAR`
  without throwing. `init_newton_J` allocates `similar(fac.factors, eltype(x))` when `fac.factors`
  is a `SparseMatrixCSC` and cannot be aliased directly (such as under `DogLeg`). `prepare_ad` on a
  DifferentiationInterface back end validates `size(P) == (length(r), length(x))` whenever
  `jacobian_prototype` is set, and an `AutoSparse` backend then takes `P` as its
  `ADTypes.KnownJacobianSparsityDetector(P)` for column-coloured sparse AD, replacing any detector
  it carries, while `ChunkedForwardDiff`'s `jacobian!!` is restricted to `J::DenseMatrix`.
  `SparseArrays` joins `[deps]` and `Sparspak` joins `[weakdeps]` with the `[extensions]` entry
  `GeometricSolversSparspakExt`. The chunked ForwardDiff Jacobian writes only a dense matrix, so
  `init` of a `Newton` with `jacobian = nothing` or an explicit `jacobian = AutoForwardDiff()`
  raises an `ArgumentError` for a `NonlinearProblem` with a `SparseMatrixCSC` prototype and no
  analytic `J` (with an explicit `AutoForwardDiff()` also beside an analytic `J`). The message
  names the `jacobian` keyword and the working sources: an analytic `J`, or `jacobian =
  AutoSparse(...)` with `SparseMatrixColorings` loaded. An analytic `J` with `jacobian = nothing`,
  an `AutoSparse` back end, the other DifferentiationInterface back ends and `GMRES` are not
  refused.

- **Numerical stability documentation (`docs/src/stability.md`) and backward-error test suite
  (`test/linear/stability.jl`, `test/helpers/randsvd.jl`).** `docs/src/stability.md` states the
  normwise backward-error and spectral-accuracy bounds (`c = 16`) for `StaticLU`, `StaticQR`,
  `StaticSVD`, `jacobi_eigen`, `DenseLU`, `DenseQR`, `DenseSVD`, `DeviceLU`, `DeviceQR`,
  `DeviceSVD`, rank-deficient SVD minimum-norm `ldiv!!`, and scaled mixed-precision `ldiv!!`
  (`TF ≠ T`), citing Higham (2002), Demmel and Veselić (1992), and Kelley (2023), whose eqs.
  2.17–2.18 the scaled mixed-precision solve follows (*Newton's Method in Three Precisions*,
  Pacific Journal of Optimization, 10.61208/pjo-2023-030, arXiv:2307.16051); the references of the
  page carry their DOIs.
  `test/helpers/randsvd.jl` provides Haar-distributed `randsvd`, `randhermitian`, and
  `minnorm_solution` constructors, and `test/linear/stability.jl` verifies every documented bound
  group by group: the full-rank LU, QR and SVD solves and their singular values over `ELTYPES`,
  at condition numbers `κ₂ ∈ {10, 10⁴}` (`Float32`) and `{10, 10⁴, 10⁸}` (`Float64`), with
  `n ∈ {4, 16, 64}` (dense and device) and `n ∈ {4, 16}` (static); `jacobi_eigen` over the same
  condition numbers with `n ∈ {4, 16}`; the rank-deficient SVD minimum-norm solve at `κ₂ = 100`
  with rank `n - 2` and `n ∈ {4, 16}`; and the mixed-precision solve (`TF = Float32`) on the 64-bit
  element types at `κ₂ ∈ {10, 10⁴}` with the dimensions of the full-rank solves.

- **`solve(prob, x₀, method, p)` on a `NonlinearProblem` with a `Newton` or `Picard` method
  differentiates implicitly through a converged solve when `x₀` or `p` contains
  `ForwardDiff.Dual` values** (decision 50 of the design); on a `StationarityProblem` it raises
  an `ArgumentError` (K31).
  `GeometricSolvers.StripDual` (`src/base/adapt.jl`) strips one `ForwardDiff.Dual` layer from
  `ForwardDiff.Dual`, `Complex{<:ForwardDiff.Dual}`, and arrays of either through
  `Adapt.adapt(StripDual(), p)` while leaving tuples, named tuples, numbers and other arrays
  unchanged. When `x₀` or `p` carries
  `ForwardDiff.Dual{Tg, V, N}` values, where `V` is the promoted value type of the dual leaves of
  `x₀` and `p`, `solve` strips the dual layer from `x₀` and `p`, runs the primal solve via `solve!!`
  at the precision of the stripped `x₀` (`status::SolverStatus{R}` with `R = real(eltype(x₀))`),
  and on `status.code === SUCCESS` computes the tangent `ẋ` of the solution `x*` from the implicit
  function theorem `J(x*, p_val) ẋ_k = -∂_k F(x*, p)` across R1 (`Number`, `StaticVector`) and R3
  (`Array`, `JLArray`) iterates: it evaluates one unregularised Jacobian `J(x*, p_val)` and one
  factorisation at `(x*, p_val)` (via `method.linsolve` for `Newton` and `LUFactorization()` with
  `prob.J` or `AutoForwardDiff()` for `Picard`), evaluates `F(x̂, p)` once with `x̂` seeded at `x*`
  with zero partials, and solves the `N` right-hand sides `-∂_k F(x*, p)` against that single
  factor. The tangent depends only on `(x*, p)`, never on the partials of `x₀`. On the `SUCCESS`
  path and on the `NaN`-partials paths alike, the returned `x*` carries `ForwardDiff.Dual{Tg, W, N}`
  with `W = promote_type(real(eltype(x*)), V)`. For `x₀::Float64` and `p` carrying
  `ForwardDiff.Dual{Tg, Float32, 1}`, `W` is `Float64`. When `status.code !== SUCCESS`, `solve`
  skips the tangent solve and returns `(x*, status)` with `NaN` partials. If the tangent
  factorisation at `(x*, p_val)` fails (`returncode(fac) === SINGULAR`), `solve` performs no
  back-substitution and returns `(x*, status)` with `status.code === SINGULAR` and `NaN` partials on
  `x*`; a rank-deficient `SVDFactorization` factor with `info == 0` produces the minimum-norm
  pseudoinverse tangent `-J(x*)⁺ ∂_k F(x*, p)` with `status.code === SUCCESS`. Nested duals
  (`V <: ForwardDiff.Dual`), distinct tags or partial counts across `x₀` and `p`, and a user
  parameter type holding duals without an `Adapt.adapt_structure` method throw an `ArgumentError`.
  `solve`, `init`, `solve!` and `solve_batch!` do not check the type of `prob`, so a `prob` whose
  closure captures an object whose type holds a `ForwardDiff.Dual`, such as a
  `ForwardDiff.GradientConfig` or a dual work buffer, solves on primal inputs. A residual that
  contains a `ForwardDiff.Dual` on primal `x` and `p` throws an `ArgumentError` from the run-time
  check in `solve!!`, which runs at `x₀` and at every residual a `Newton` or `Picard` step
  evaluates, through one helper, and covers `solve` on both its primal and dual paths and `solve!`.
  So a residual that is primal at `x₀` but contains a `ForwardDiff.Dual` only at a later iterate
  throws the same `ArgumentError`. An in-place residual that writes a captured dual into its primal
  buffer throws the `MethodError` of that conversion instead. `init` and `solve!` throw an
  `ArgumentError` for a `ForwardDiff.Dual` in `x₀` (or `x`) or in `p`, and `solve_batch!` for one in
  `X` or `p` only, so a `ForwardDiff.Dual` captured in `prob` is not detected in a batch.

- **Device linear factors `DeviceLU`, `DeviceQR` and `DeviceSVD` separate device workspaces from
  host `DenseLU`, `DenseQR` and `DenseSVD`, and the `KernelAbstractions` LU, QR and SVD kernels use
  workgroup reductions and column-parallel triangular solves** (decision 48 of the design).
  `dense_factor` dispatches on `x::AbstractGPUArray` to construct `DeviceLU` (`(factors, ipiv, rhs,
  info, scale_exponent, status)`), `DeviceQR` (`(factors, τ, rhs, info, scale_exponent, status)`)
  and `DeviceSVD` (`(factors, U, S, VT, V, σ̂, flag, tmp, rhs, info, rank, scale_exponent)`), and on
  `x::AbstractVector` to construct host `DenseLU` (which drops `status`), `DenseQR` and `DenseSVD`,
  removing the `x isa AbstractGPUArray` branches, the duplicate `BlasFloat` `backsolve!` and
  `backsolve_shifted!` methods, and the `unsafe_wrap` `JLArray` adapter in `src/linear/ka/svd.jl`.
  `ka_divisor_exponent` uses `zero(σ)` in place of `zero(R)` inside its `mapreduce` closure so the
  closure is `isbits` on Metal and CUDA. `ka_lu!` replaces its single-thread pivot/swap/scale kernel
  with a single workgroup kernel per column step (`@localmem` pivot reduction with lowest-row-index
  tie-breaking, parallel row swap across `1:n`, and parallel column scaling across `(k + 1):n`),
  `ka_lu_backsolve!` and `ka_qr_backsolve!` replace single-thread triangular solves with
  column-parallel kernels (a workgroup `P` and `L⁻¹` kernel for LU and a workgroup `Qᴴ` kernel for
  QR, followed by `ndrange = k - 1` column updates plus a final diagonal divide for `U⁻¹` and `R⁻¹`),
  and `ka_jacobi_svd_round_kernel!` assigns one workgroup of `G` threads per column pair `(p, q)`
  (`ndrange = (n ÷ 2) * G`), reducing `(α, β, γ)` in `@localmem` and rotating columns `p` and `q` of
  `U` and `V` in parallel across the workgroup.

- **`SolverStatus{R}` carries the range and spectrum diagnostics `rank::Int32`, `nullnorm::R` and
  `gradratio::R`, and `Newton` with `SVDFactorization` supports factor reuse on a static or scalar
  iterate** (decisions 54 and 57 of the design). `SolverStatus{R}` gains the fields `rank::Int32`,
  `nullnorm::R` and `gradratio::R` (`sizeof(SolverStatus{Float32}) == 36`,
  `sizeof(SolverStatus{Float64}) == 56`), with a 6-argument constructor that fills their sentinels
  `(Int32(-1), R(NaN), R(NaN))`, and `GeometricSolvers.record` preserves them across steps. At each
  fresh `Newton` factorisation, `gradratio` is `‖J(x)ᴴ F(x)‖ / (‖J(x)‖_F ‖F(x)‖)` at the
  unregularised Jacobian `J(x)` (`zero(R)` when `‖J(x)‖_F == 0` or `‖F(x)‖ == 0`). Where `J(x)ᴴ F(x)`
  overflows although both norms are finite, the ratio is formed from a copy of `F(x)` scaled by a power
  of two, so it stays finite; on an array iterate that copy allocates, and only then. When `linsolve`
  is `SVDFactorization{P}()` and the factor has `info == 0`, `rank` is `Int32(fac.rank)` and
  `nullnorm` is `‖(I - U_r U_rᴴ) F(x)‖` (`fnorm` when `fac.rank == 0`), computed in the factor
  precision after scaling a nonzero `F(x)` by `maximum(abs, F(x))` when `TF ≠ T`; for
  `LUFactorization`, `QRFactorization`, or a failed SVD factor (`info ≠ 0`), `rank == Int32(-1)`
  and `nullnorm` is `NaN`. Under `regularization = μ ≠ 0`, `rank` and `nullnorm` describe the factored
  matrix `J(x) + μI`, and `gradratio` describes `J(x)`, so the outcome classification in the
  `SolverStatus` documentation holds for `μ = 0` only. Every fresh `Newton` factorisation computes
  these, for LU and QR as well as SVD: `‖J(x)‖_F` and the product `J(x)ᴴ F(x)` with its norm. It takes
  `‖F(x)‖` from the line-search merit or from the norm that the solve already holds, and reads `F(x)`
  again where a merit is non-finite or below its normal range, and on a state that no `start!!` saw,
  or that a solve returned. That is a few matrix-vector passes, of order `n²` against the order `n³`
  of a dense factorisation. Reused steps keep the diagnostics of the last factorisation unless a
  line-search failure triggers a fresh retry, `start!!` resets them to their sentinels at the start
  of each solve, and `finish!!` writes them into the returned `SolverStatus{R}` (while `Picard` and
  any solve that returns before a factorisation keep the sentinels). `NewtonState` pre-allocates an
  empty `StaticSVD` factor slot for `Newton(; linsolve = SVDFactorization(), reuse = k)` on a
  `StaticVector` or `Number` iterate, as it does for `LUFactorization` and `QRFactorization`.
  Measured against `main` at 27ccb1d on Julia 1.13.3 (Apple silicon, `Float64`), with
  `F(x) = A x + x.^3 - b`, a diagonally dominant `A` (`A_ii = 4`, `A_ij = 1/(i+j)`), an analytic
  Jacobian, `x₀ = 0.5` in every entry, and `Newton` with `Static` and no reuse: 5 iterations, so 5
  factorisations per solve. Each run is a fresh process with `--check-bounds=auto`; each timing sample
  folds calls until it lasts at least 20 µs, with 300 samples per run. Each tree gives the minimum per
  run, then the median over 6 cold runs. The load average was 18 to 25, and the run-to-run spread of
  one tree was up to 25 %. A solve costs +27 % (LU) and +5 % (QR) at `SVector{3}`, from 287 to 366 ns
  and from 582 to 612 ns, and +34 % (LU) and +16 % (QR) at `SVector{8}`, from 1110 to 1487 ns and from
  2156 to 2495 ns. A factor step, one `newton_factor` call with its Jacobian evaluation, diagnostics
  and factorisation, costs +5.9 ns (LU) and +17.6 ns (QR) at `SVector{3}`, from 9.1 to 15.0 ns and from
  42.9 to 60.5 ns, and +64 ns (LU) and +67 ns (QR) at `SVector{8}`, from 97.2 to 161.1 ns and from
  280.6 to 347.4 ns. `grad_ratio` by itself measured 6.5 ns at n = 3 and 59 ns at n = 8, in one run.
  An earlier measurement on another problem gave a solve cost of +19 % and +25 % for LU and +9 % and
  +15 % for QR, at `SVector{3}` and `SVector{8}`; the cost depends on the problem.

- **`Newton` takes the truncated minimum-norm step of a rank-deficient SVD** (decision 44 of the
  design). The numerical rank of `StaticSVD` and `DenseSVD` is the new field `rank`, the number of
  singular values above `√n · eps(TF) · σ₁`; `info` is nonzero only where the factorisation
  failed — a sweep that did not converge, or a singular value that is not finite — and `rank` is
  then 0, with the zero step. A rank-deficient matrix gives `info == 0` and `SUCCESS` on a static
  matrix, a host array and a device array alike, where the static factor gave `info = r + 1` and
  `SINGULAR`, so `Newton(; linsolve = SVDFactorization())` no longer stops after one iteration with
  `SINGULAR` on an `SVector`. A host `DenseSVD` refuses a matrix with an `Inf` or `NaN` entry
  before `gesvd` and reports `info = 1` and `SINGULAR`, where an `Inf` gave `SUCCESS` with `NaN`
  singular values. A host `DenseSVD` divides every matrix by a power of two before `gesvd`, as a
  static or device SVD does, and takes its status and rank from the singular values of the scaled
  matrix. A finite matrix near `floatmax`, such as a 4×4 matrix of `floatmax(T) / 2`, gives
  `info == 0`, `SUCCESS`, rank 1 and a finite step, as an `SMatrix` and a `JLArray` do, where it
  gave `info = 1` and `SINGULAR`. The field `S` holds the singular values of the matrix itself,
  which overflow to `Inf` above `floatmax` without failing the factor. A matrix rounded to the
  subnormal range gets the same rank on the host as on the static and device routes.
  `GeometricSolvers.exact_solve(fac)` is `false` for an SVD factor of rank below `n`, and `Newton`
  then measures the slope of its step (`MeasuredSlope()`) in place of `−2φ(0)`. With `DogLeg`, a
  Newton step of zero norm is no Newton step: a zero Jacobian returns `STALLED` with the iterate
  kept. The regenerated `test/verification/standard_reference.csv` changes the code of two cells
  of the column `Newton Backtracking SVD` in `Float32`, `(3, u0)` from `STALLED` after 7 iterations
  to `LINESEARCH_FAILED` after 6 and `(8, u0)`, flagged `unstable`, from `STALLED` after 12 to
  `LINESEARCH_FAILED` after 11, and the evaluation counts of 17 more cells of that column, where
  the measured slope costs a Jacobian-vector product at the start of a line search; one of them,
  `(8, 10u0)`, flagged `unstable`, also ends at another residual norm.

- **The same-type `ldiv!!` no longer overflows on a finite right-hand side near `floatmax` in the
  `Qᴴ r` and `Uᴴ r` products (K21), or in the SVD solve (K22).** The solve formed `Qᴴ r` or
  `Uᴴ r` before it divided, so a finite `r` near `floatmax` whose solution is representable gave
  a non-finite step: `J = I + Hilbert(4)` with `b = fill(0.75 * floatmax(T), 4)` did, on the
  static, host and device routes, in `Float32` and `Float64`. `ldiv!!` now divides a finite `r`
  whose largest `|re|` or `|im|` is within `2 + ⌈log2 N⌉` bits of `floatmax` by the smallest
  power of two `2^k` that leaves that headroom, and multiplies the step by `2^(k - e)`, with `e`
  the scale exponent of the factorisation; any other `r` is solved as before. The host SVD of a
  `Float32` `J = fill(floatmax(Float32) / 2, 4, 4)` now agrees with the static and device routes.
  The scaling also applies to LU and prevents the LU overflow of this system: with
  `J = [1 0 0 0; 1 4 0 0; 0 0 1 0; 0 0 0 1]` and
  `b = (0.75 * floatmax(T), -0.75 * floatmax(T), 1, 1)`, the solve gave an all-`NaN` step without
  the scaling, because the forward substitution forms `b₂ − b₁`; with it, the step is exact, on
  the static, host and device routes. The SVD factors are those of `J / 2^e`, so the SVD solve
  formed the step times `2^(e - k)` and overflowed where `e > k`:
  with `J = diag(2^20, 2^10, 2^20, 2^20)` and `b = (0, 0.75 * floatmax(T), 0, 0)`, the solve gave
  `[NaN, Inf, NaN, NaN]` although the solution is representable. The same-type SVD solve now
  divides the coordinates `Uᴴ r` by the singular values times the smallest power of two `2^t` that
  keeps the coordinates within the same headroom below `floatmax`, and multiplies the step by
  `2^(k + t - e)`; `t` is 0 wherever the coordinates already are below that bound, and then the
  step is bit for bit the one without `t`. That was checked on 20 000 random systems per type and
  on 20 000 systems aimed at the overflow end, where every case that overflowed before also gives
  a finite step. The step of the SVD no longer overflows where it is representable, on the
  static, host and device routes. An `r` within `k` bits of the subnormal range can lose
  those bits, for LU too: with `J = I` and
  `b = (0.75 * floatmax(T), 3 * nextfloat(zero(T)), 1, 1)` the step's second entry is `0`, and
  the tests now bound that error by `2^k · nextfloat(0)`; a coordinate within `t` bits of it can
  lose those bits in the SVD's division. A solution above `floatmax` still overflows. K21 and K22
  are fixed and leave `KNOWN_ISSUES.md`; K23 is recorded there: the LU and QR solves can still
  overflow in the triangular solve for such an `r`. With `J = H diag(2^20, 2^14, 2^20, 2^20) H`,
  `H = H₄ / 2`, `H₄` the 4 × 4 Hadamard matrix, and `b = 0.75 * floatmax(T) · H[:, 2]`, they give
  `[Inf, -Inf, Inf, …]`, while the SVD solves it.

- **`StaticSVD` stores `σ̂` alone, and `GeometricSolvers.singular_values(fac)` gives the singular
  values** of the matrix as it was passed, `σ̂ · 2^e`; the fields `σ` and `converged` are gone, and
  K17 leaves `KNOWN_ISSUES.md`: the singular value above `floatmax` that overflows is now the value
  of a function, documented there.

- **The R1 LU, QR and SVD factorise a `BigFloat` static matrix** (K6 leaves `KNOWN_ISSUES.md`): their
  local arrays are `SizedMatrix` and `SizedVector` for an element type that is not `isbits`, and
  `MMatrix` and `MVector`, with no allocation, otherwise.

- **No `Float16` code** (decision 46): `jacobi_acc_type`, its uses in the device SVD and the
  precompile block of `src/linear/ka/svd.jl` are removed, and the device SVD accumulates in its own
  element type. The `Float16` SVD tests go with them; the `Float16` tests of generic code stay.

- **The dense LU calls `LAPACK.getrf!`**, and the package's own `getrf!` wrapper is removed.
  `GeometricSolvers.dense_factor` sizes the host QR and SVD workspaces by a workspace query of
  `geqrf` and `gesvd` in place of the fixed `64n` and `128n`.

- **`init`, `solve!` and `solve` are CommonSolve.jl's functions, and `solve!(init(…))` returns what
  `solve(…)` returns** (decision 49 of the design). CommonSolve is a
  new dependency (`[compat] CommonSolve = "0.2"`). The package imports and extends
  `CommonSolve.init`, `CommonSolve.solve` and `CommonSolve.solve!` and exports them as before, so a
  caller reaches this package through the same three names as another CommonSolve package. This
  holds for every iterate `solve` takes: an array, including a GPU array, an `SVector`, an
  `MVector` or a `Number`. `init(prob, x₀, method, p = nothing; options, kwargs...)` takes the
  arguments of `solve`. It holds a copy of an array `x₀`, so neither `init` nor `solve!(solver)`
  mutates `x₀`, and it holds a `StaticArray` or a `Number` `x₀` and `p` themselves.
  `solve!(solver)` and `solve!(solver, x, p = solver.p)` return `(solver.x, status)`, as `solve`
  returns `(x, status)`. `solve!(solver, x, p)` stores `x` and `p` in the fields `solver.x` and
  `solver.p` and solves from `x`: an array `x` receives the solution in place and stays in
  `solver.x`, and a value iterate is replaced in `solver.x` by the solution. It raises an
  `ArgumentError` for an `x` whose element type or length differs from the iterate given to `init`,
  and for an `x` of another type or a `p` of another type than those given to `init`, because the
  fields `x::X` and `p::Q` have the concrete types of the first ones; a refused call changes
  nothing. `NonlinearSolver` gains the type parameters `X <: Union{AbstractVector{T}, T}` and `Q`,
  and its constructor takes `p` as a sixth argument. `solve!(solver)` allocates nothing on an
  `Array` after one warm-up call.
  The batched R2 in-place solve is `solve_batch!` (exported), in two forms:
  `solve_batch!(X, S, prob, method, p = nothing; ...)` and
  `solve_batch!(X, prob, method, p = nothing; ...)`. The dense factor builders for
  `LUFactorization`, `QRFactorization` and `SVDFactorization` are `GeometricSolvers.dense_factor`,
  not exported. With these names apart from CommonSolve's, the package extends `CommonSolve.init`
  only on `NonlinearProblem` and `CommonSolve.solve!` only on `NonlinearSolver`. The R3 call form
  `solve!(x, solver, p)` is removed, with no deprecation, because the package is not registered.

- **Each nonlinear method has one state type, and the loop has two hooks** (decision 47 of the
  design). The state builder of a method is now `GeometricSolvers.init_state(method, prob, x, p)`,
  with four positional arguments, in place of `init(method, prob, x, p = nothing)`; `init` builds
  the solver (`init(prob, x, method, p; ...)`), and the linear factor is built by
  `GeometricSolvers.dense_factor`. `init_state` returns a
  `NewtonState` or a `PicardState`, not a `NamedTuple`, and for an `SVector` or a `Number` it is
  `isbits` and allocates nothing. `Newton`'s reuse age and stalled flag, and `DogLeg`'s radius
  and its initial radius, are its field `rule`: `state.rule.age`, `state.rule.radius`.
  `solve!!` calls `start!!(state, method, prob, x, Fx, p, fnorm₀)` once before its stopping test
  at 0 iterations, and `finish!!(state, method, prob, x, Fx, status)` at every return, and
  returns what `finish!!` returns; a method's own `residual_buffer(state)` names the slot of
  `F(x₀)`. `Newton`'s `start!!` resets its rule state, which `solve!!` did by field name before.
  These four names are internal and documented beside `step!!`. Every `Newton` step factorises
  through one function, and the iterates of the `Newton` tests are unchanged.

- **The static Jacobi sweep updates its column norms from each rotation** (audit F12). The squared
  norms of all columns are read once at the start of a sweep, and a rotation of a pair sets the
  pair's two norms from its Gram matrix and the rotation, `α - t|γ|` and `β + t|γ|`, where every
  pair read both columns again; a norm below `√eps(R)` times its old value is read from its column
  again. On the 112 matrices of the new testset of `test/linear/static/svd.jl`, no factorisation
  takes more sweeps than the recompute form, and the singular values agree with it within
  `4n · eps(R) · σ₁`.

- **A line-search step of `Newton` and `Picard` reduces the residual no more to get its merit at
  `α = 0`** (audit F14). `NewtonState` and `PicardState` have a ninth and a fifth field, `merit`:
  `norm2(Fx)` of the current residual for a line search, which `start!!` sets once per solve and
  each step sets from the merit that its search computed for the residual it returns; `nothing`
  for `Static`, `DogLeg` and any other globalization. `init_state` and `finish!!` set it to `NaN`,
  so a line-search `step!!` on a state that no `start!!` saw, or that `solve!!` returned, returns
  `NONFINITE` and keeps its iterate. A solve on an `Array` with `Backtracking`, `Bisection` or
  `StrongWolfe` calls `norm2` on its residual buffer at most twice, where it called it once per step
  and once more. The public `globalize!!(g, ls, prob, x, Fx, d, p, jvpprep, stepkind)` keeps its
  form and its results; the solvers call the internal `globalize_merit!!`.

- **`Backtracking`, `Bisection` and `StrongWolfe` loop while they have no result**, for at most
  `maxiter` trips, in place of `maxiter` trips with a done flag (audit F13). They evaluate the same
  trials and return the same results, and no cell of `test/verification/standard_reference.csv`
  changes. `scripts/r2_throughput.jl` reports a row of `Newton(; globalization = Backtracking())`,
  which runs a line search in the kernel.

- **A step test that holds while the residual test fails returns `STALLED`, not `SUCCESS`**
  (decision 54). `SUCCESS` now always means that the residual test holds. A `SUCCESS` step of
  zero norm, which leaves the iterate where the next step starts, also returns `STALLED` at that
  iteration: `solve(NonlinearProblem((x, p) -> x * x - 4, (x, p) -> Inf), 3.0, Newton())`
  returns `STALLED` after 1 iteration at `x = 3`, where it returned `SUCCESS` (K13 leaves
  `KNOWN_ISSUES.md`). `min_iterations` bounds both rules, and `converged` holds through the step
  test only after a step of nonzero norm. No cell of the standard test set changes: the
  regenerated `test/verification/standard_reference.csv` equals the old one.

- **A solve takes only an `Options{R}` for `R = real(eltype(x₀))`, and raises an `ArgumentError`
  for any other.** `solve`, `init`, both batched `solve_batch!` methods and `solve!!` check it; there is
  no `convert` between `Options` of different `R`. The `Float64` defaults `f_reltol = √eps(Float64)`
  and `x_reltol = 2 eps(Float64)` lie below `eps(Float32)`, so a `Float32` solve could not reach
  them: with `Options(Float64)` converted, `x² − 2` from 1000 starts in `[1, 3]` returned `STALLED`
  from 366, and with `Options(Float32)` it returned `SUCCESS` from all 1000. A `Float32` problem
  takes `Options(Float32; …)` or keyword tolerances. `solve`, `init` and both batched `solve_batch!`
  methods resolve `options` and keywords in one function, with one message when both are passed:
  "pass either `options` or keyword arguments, not both".

- The batched `solve_batch!` runs one kernel for both forms, waits for it with
  `isgpu(backend) && synchronize(backend)` as the KA factorisations do, counts the return codes
  over `instances(ReturnCode)`, and calls `get_backend` on an `order` without catching its error:
  an `order` whose backend cannot be read raises, where it fell back to the CPU, and an `order` on a
  device with a batch on the host is copied to the host. The range method of `_adapt_order`,
  which the `isbits` branch already covered, is gone (K18 leaves `KNOWN_ISSUES.md`).

- `Picard` scales its direction by a damping in `real(T)`, so a complex problem gets a real
  damping (decision 24): one step with `damping = 0.5` equals `x .- 0.5 .* F` bit for bit, so a
  real part `-0.0` of `x` stays `-0.0` where the real part of `F` is `+0.0`.

- `Pkg.test()` no longer runs the doctests. `test/quality/doctests.jl` is now the group
  `doctests`, which an empty `ARGS` does not run; `Pkg.test(test_args = ["doctests"])` runs it.
  In CI the Doctests job stays their runner, so the test matrix no longer runs them a second
  time.

- CI uploads coverage from the `Julia 1 - ubuntu-latest` job instead of `Julia min`, and a test
  job saves the Julia cache only when it succeeds.

- CI runs the tests as the groups listed in `test/ci-groups.toml`, with the jobs that the file
  sets. The `metal` group runs only in the Metal workflow, whose jobs are now required checks.
  `test/nonlinear/leastsquares.jl` moves from `core` to `leastsquares`, where the 60 s budget of a
  `core` file does not apply. This closes `K68` in `KNOWN_ISSUES.md`. `.github/workflows/CI.yml`,
  `codecov.yml` and the git hooks in `.githooks/` follow the Harness template, which plans the CI
  jobs from `test/ci-groups.toml` and checks the group files.

- Raised lower bounds, so that the CI Downgrade job, which resolves `Project.toml` and
  `test/Project.toml` together at their lower bounds on Julia 1.13 and runs the tests there,
  reaches every floor and passes. `KernelAbstractions` goes from 0.9.15 to 0.9.38: the test
  dependency Metal.jl 1.10.3 requires KernelAbstractions 0.9.38 or later. In `test/Project.toml`,
  `JET` goes from `0.9, 0.10, 0.11, 0.12` to `0.12`: JET 0.9 requires Julia 1.10, and JET 0.10
  and 0.11 require Julia 1.12. `Aqua` goes from 0.8 to 0.8.14: 0.8.14 is the first release whose
  piracy check reads `Core.methodtable`, the method table of Julia 1.13; Aqua 0.8.0 fails there on
  the missing field `TypeName.mt`. `Documenter`, with no entry before, gets `1`: without one the
  merged resolve takes its oldest release.

- `test/backends.jl` is now `test/integration/backends.jl`. The test convention keeps a test file
  at the top level of `test/` only where it mirrors `src/<name>.jl`, and this file tests no source
  file: it checks the array backends and element-type sets of `test/helpers/matrix.jl`. It stays
  in the `core` group under the label "Backends", and asserts the same as before.

- The `lu!` cell of `scripts/spikes/capabilities/run.jl` reads the raw factors and pivots back
  and extracts L, U and p on the host. On a `ROCArray`, `F.L` and `F.p` scalar-indexed, so the
  cell reported the read-back and not the factorisation, in every element type that `lu!`
  supports there. On an `Array` the extracted L, U and p are `==` to those of the factorisation.

- `test/gpu/README.md` step 5 no longer says to instantiate both environments again when the
  spike's and the vendor's manifests differ: `Pkg.instantiate()` does not change a manifest. It
  says to run `Pkg.update()` in both, and, where the vendor package holds a shared package at an
  older version (AMDGPU.jl 2.8.0 holds GPUArrays at 11), to resolve the spike's packages and the
  vendor package together in one environment outside the clone.

- **Julia 1.13 is the floor** (`[compat] julia = "1.13"`, from 1.11). A breaking change under
  this package's pre-1.0 convention: a caller on Julia 1.11 can no longer install this version.
  The eight other environments of the repository (`test/gpu/cuda`, `test/gpu/metal`,
  `test/gpu/rocm`, `test/enzyme`, `scripts/spikes/nextla`, `scripts/spikes/capabilities`,
  `scripts/spikes/kernel_newton` and `scripts/spikes/metal_qr`) state the same floor. The reason
  is Metal: with Metal.jl 1.11.1, static `QRFactorization` in `Float32` misses its accuracy bound
  on Julia 1.12.7 for every fill of the scaled subcolumn measured that keeps the factorisation
  free of heap allocation on the host (the previous fill at `n = 7, 8`; this release's fill at
  `n = 3:9`). This release's fill passes at every `n` in `1:12` on Julia 1.13.2.
  `scripts/spikes/metal_qr/README.md` compares five fills. The allocation tests of
  `test/base/bang.jl`, `test/base/reductions.jl`, `test/ad/jacobian.jl`,
  `test/ad/forwarddiff_static.jl`, `test/linear/static/lu.jl` and
  `test/linear/static/qr.jl` no longer go through a function barrier and a warm-up call: on Julia
  1.12.7 a bare `@allocated` at testset scope reads the same figure as the barrier in every case
  measured (zero for each call asserted to allocate nothing, a positive figure for each `collect`
  control), and it does not count the compilation of a first call. The tolerances on the product
  of static matrices in `test/base/bang.jl` stay: on Julia 1.12.7 on aarch64 the seam kernel's
  product and the closure's still differ by up to 2 ulp in `ComplexF32`, and an x86_64 run, which
  CI includes, is not measured. Both sets of figures are from Julia 1.12.7, now below the floor,
  and no run on 1.13 measured either the allocation reading or the 2 ulp difference, so the
  tolerances stay.

- Static `QRFactorization` (`factorize!!` in `src/linear/static/qr.jl`) fills the scaled subcolumn
  buffer `x` in one loop over `1:N`: `x[i]` is `A[i, k] / amax` for `i >= k` when `amax` is
  nonzero, and zero otherwise. The previous code zeros `x` and fills only `k:N`, under
  `if !iszero(amax)`. On Metal (Metal.jl 1.11.1) this repairs `Float32` QR on Julia 1.13. In a
  sweep over `n = 1:12` of `conditioned_systems(1000n + 1, Float32, Nothing, n)`, a system counts
  as failed if it misses the bound of check 1 or returns `info ≠ 0`: the previous fill fails at
  `n = 3:9`, and this fill fails at no `n`. In `test/devices/metal_linear.jl` on Julia 1.13.2, the
  previous fill gives 139 passed and 5 failed, all in `QRFactorization on Metal, Float32, n = 4`,
  and this fill gives 144 passed. With this fill the sweep has no failing `n` for QR or LU, in
  `Float32` or `ComplexF32`. This closes `K9` in `KNOWN_ISSUES.md`. The cause is not located: no
  experiment separates Metal.jl's lowering from Apple's Metal compiler, and no upstream report
  exists. This change leaves `K10` and `K11`, which entries below close. `K10`: the Metal CI
  job runs with `--check-bounds=yes`, which hides this failure; with that flag the previous fill
  passes every `n` on Julia 1.13.2. `K11`: the Metal test sizes 1, 4, 16 and 24 reach only
  `n = 4` of the failing sizes.
  `scripts/spikes/metal_qr/` holds the 4 × 4 reproducer (`probe.jl`), the sweep (`sweep.jl`) and
  `README.md`, which compares five fills.
  On the host, the factors, `τ` and `info` are bitwise identical to the previous fill on 64 random
  matrices per element type (`Float64`, `Float32`, `ComplexF64`) and size (`N` in 2, 4, 8 and 16),
  and both fills allocate nothing. The median time per factorisation, this fill relative to the
  previous one on Julia 1.13.2 (two cold runs, load average 9 to 12), is 1.81 to 1.86 for `Float64`
  at `N = 2`, 1.95 for `Float32` at `N = 2`, 1.19 to 1.22 for `Float32` at `N = 4`, and 0.99 to
  1.05 for every other pair measured. So a caller of static QR at `N = 2` in `Float64` or
  `Float32`, or at `N = 4` in `Float32`, should expect the factorisation to take 1.2 to 2 times as
  long. Only `N` in 2, 4, 8 and 16 was measured.

- The Metal device tests in `test/devices/` (`metal.jl`, `metal_linear.jl`, `metal_svd.jl`,
  `metal_nonlinear.jl` and `metal_ka.jl`) skip on a virtualized GPU and run on a real Apple GPU.
  `test/helpers/metal_device.jl` detects a virtual device with `Metal.MTL.is_virtual`, and each
  skip is recorded as `@test_skip` against issue #34. The paravirtual GPU of the GitHub macOS
  runners throws a device exception at random in a kernel late in the Metal group; which kernel
  throws depends on the test order, and each one passes when it runs early and on a real GPU, and
  its algorithm passes on the CPU. Until issue #34 closes, the Metal workflow and the macOS-latest
  CI jobs run no device test, so a green macOS-latest check does not exercise Metal.
  `.github/workflows/Metal.yml` and `test/gpu/README.md` say so.

- `test/quality/jet.jl` fails on a JET report in this package's own code. It runs
  `JET.report_package` with `target_modules = (GeometricSolvers,)`, with no `try` around it, and
  compares the reports with `KNOWN_FALSE_POSITIVES`: five reports, each named by the function of
  its innermost frame and a fragment of JET's message, with its reason. Four are the launch of a
  kernel and `synchronize` on a KernelAbstractions `GPU` backend, which the backend package
  defines; one is a `nothing` status that the one caller of `ka_factorize_lu!` never passes. A
  report outside the list, or an entry that names more than one report, fails the file; so does
  an entry that names none, unless it is a launch or a `synchronize`, whose method a backend
  package loaded earlier in the same process (JLArrays, Metal) can define. A call of an
  undefined function added to `rnorm` or to `isconverged` now fails it. A JET that fails to load
  fails the file, on a pre-release Julia too. This closes `K1` in
  `KNOWN_ISSUES.md`.

- A sandboxed run of the `metal` group precompiles Metal and records the device skip. Metal.jl
  1.11.1 ran its precompile workload where `Metal.devices()` is empty, as in a sandbox, and failed
  with `Failed to precompile Metal`. Metal.jl 1.12, which the `Metal = "1.12"` bound requires, runs
  the workload only where a device exists (JuliaGPU/Metal.jl#1000), so the test environment sets no
  Metal `precompile` preference. This closes `K2` in `KNOWN_ISSUES.md`.

- `test/devices/metal_linear.jl` runs `QRFactorization` in `Float32` and `ComplexF32` at every
  `n` in `1:12` beside `STATIC_SIZES`, because other fills of `x` in the static QR fail on Metal
  at sizes in `3:10`. This closes `K11` in `KNOWN_ISSUES.md`. The file skips on a virtual GPU and
  in a sandbox; it runs by hand on a real Apple GPU.

- `K10` and `K12` leave `KNOWN_ISSUES.md`. `K10`: since the Metal device tests skip on a
  virtualized GPU, the Metal CI job runs no device test, so its `--check-bounds=yes` hides no
  device result; run 41114546419 on `main` records one `Broken` and no other test in each of the
  five files of the `metal` group, in both jobs. `K12`: a cold `run-tests.jl . core` passes
  213741 assertions in 265 s on Julia 1.13.3, and its slowest file,
  `globalization/linesearch.jl`, takes 44.5 s, under the 60 s budget of a `core` file.

- `rnorm` scales the entries by the power of two of the largest `|a_i|` (of the largest real or
  imaginary part for a complex entry) before it squares them, as proposed in #29. It no longer
  overflows to `Inf` above `sqrt(floatmax(R))` (`rnorm(SVector(1f20, 0f0))` is `1f20`, not `Inf`)
  nor underflows to `0` below `sqrt(floatmin(R))`. On the tested vectors, whose largest entry is
  `floatmax(R) / 4`, `1`, `floatmin(R)` or subnormal, it agrees with `LinearAlgebra.norm` to
  `2 eps(R)`. Where `norm2(a)` is finite and at least `length(a) * floatmin(R)`, `rnorm` is
  `sqrt(norm2(a))`, one reduction: at that size the subnormal squares lose at most `eps(R)` of
  the sum. Only otherwise does it take the scaled path, with two more reductions, and that path
  sums in at least `Float32`, so a `Float16` sum of scaled squares does not overflow from about
  8200 complex or 16400 real entries on: `rnorm(fill(Float16(1.99), 20000))` was `Inf16` and is
  `281.5`. `norm2`, the merit `‖F‖²` of the line searches, stays unscaled, so a line search above
  `‖F‖ = sqrt(floatmax(R))` still returns `NONFINITE`, and its `NONFINITE` result reports
  `rnorm(Fx)`, finite, where it reported `sqrt(φ₀) = Inf`. Its `STALLED` result, and a
  `LINESEARCH_FAILED` that keeps no step, report `rnorm(Fx)` too. At a finite `φ₀` this is
  `sqrt(φ₀)` exactly, unless `φ₀ < length(Fx) * floatmin(R)`; there `rnorm(Fx)` takes the scaled
  path, and the two can differ by more than the last bits, as `φ₀` sums subnormal squares. Where
  `real(eltype(a))` is no `AbstractFloat`, such as an integer or a `ForwardDiff.Dual`, `rnorm`
  stays the unscaled `sqrt(norm2(a))`.

- `K14` and `K16` leave `KNOWN_ISSUES.md`: with the scaled norm, `DogLeg` in `Float32` solves the
  Rosenbrock system scaled by `1e18` to `3e18` to its root, and stops on `s · (2x₁ − 1, −1)` at
  `s = 1e19` at the minimum of `‖F‖`, `(0.5, 0)`, after 3 iterations as at `s = 1e17`.
  `test/globalization/dogleg.jl` runs both. A `Newton` solve with `Static()` or `DogLeg()` no
  longer returns `NONFINITE` only because `‖F‖` lies between `sqrt(floatmax(R))` and
  `floatmax(R)`: `1f20 · (y² − q)` from `(3, 5)` now converges. The tests that asserted the
  overflow and the underflow of the unscaled norm assert the scaled values.

- `test/verification/standard_reference.csv` is regenerated. 14 cells change, each `NONFINITE`
  before, where an unscaled norm left the range: in `Float32`, problem 1 with `Static` LU
  from `u0` and `10u0` ends `SINGULAR`, and from `100u0` with `Backtracking`, `Bisection`,
  `StrongWolfe` and reuse-3 `Backtracking` LU and problem 12 from `100u0` with `Backtracking` QR
  end `LINESEARCH_FAILED`; problems 8 (`u0`, `100u0`) and 18 (`10u0`, `100u0`) with `Static` LU
  end `SUCCESS`. In `Float64`, problem 1 with `Static` LU stays `NONFINITE` after more
  iterations. 138 cells are flagged `unstable`, 133 before.

### New Features

- **`Newton(; reuse = k, update = BroydenUpdate(m))` steps along a reused factor `B₀` with the
  good Broyden update of its inverse; `BroydenUpdate` is a new export.** Each step on a factor
  that the next step reuses stores the pair `u = (s - Hⱼ y) / (sᴴ Hⱼ y)`, `s`, from its accepted
  step `s` and its residual change `y`, and the next step takes the direction
  `-(I + uⱼ sⱼᴴ) ⋯ (I + u₁ s₁ᴴ) B₀⁻¹ F`, so that each stored pair meets the secant condition
  `Hⱼ₊₁ y = s`; a complex element type conjugates `s`. A fresh factorisation steps along `B₀⁻¹`
  alone and clears the pairs, and so does `start!!`, also under `keep_factor = true`. A step
  whose `sᴴ Hⱼ y` is zero or not finite, or whose `u` is not finite, stores no pair, and the next
  step factorises afresh. The memory `m` is a type parameter: a value iterate holds all `m` pairs
  as `NTuple`s whatever `reuse` is, so its state and the compiled step grow with `m`, and its
  state stays `isbits` and runs in the `solve_batch!` kernel on Metal; an array iterate holds
  them in two `n × min(m, reuse - 1)` arrays, the most pairs that one factor stores, on `Array`
  and on `JLArray`, and a solve on an `Array` allocates nothing. An `m` above `reuse - 1` adds no
  pair: the iterates are those of `m = reuse - 1`. The constructor raises an `ArgumentError` for
  `reuse` outside `2 ≤ reuse ≤ m + 1`, for `Refinement`, for `GMRESRefinement` and for a
  matrix-free linear method or `KroneckerFactorization`, and `init_state` for a factorisation
  precision other than the element type of the iterate and for a `LeastSquaresProblem`, also
  inside a `Reparametrized` problem. `update` is the last type parameter of `Newton`, so the six-
  to eight-argument positional constructors and the methods on `Newton{L, G, J, RF, Reg, Int32}`
  keep working. A run of up to `reuse - 1` full-length secant steps along the stored pairs can
  pass the rate test of `Options` away from a root, because the larger of the last two rates
  guards one irregular step only; with `Options(T; rate_test = false)` each solve of
  `scripts/broyden_rate_test.jl` that stops early returns `SUCCESS` after 4 iterations at the root
  (K160). The standard test set has the new column `Newton reuse 3 Broyden Backtracking LU`
  (`reuse = 3`, `BroydenUpdate(2)`): 56/67 `SUCCESS` cells in `Float32` and 57/67 in `Float64`,
  against 57/67 and 59/67 for `reuse = 3` alone, and 2546 cells in all; no other cell of the
  reference table changes. `benchmark/REPORT.md` has a table of the column beside `Broyden`, from
  `benchmark/broyden_update.jl` (GeometricSolvers alone at `b86fc6c`, 79 rows in each precision,
  checked by `verify.jl`): 66/79 and 68/79 successes and Jacobian counts
  `Σ dual_evals / chunks` of 1779 and 1829, an upper bound that holds the line search's
  directional derivatives too; the 13-column tables stay the run at `301f366`.

- **`BiCGStab(; maxiter = 30, forcing, preconditioner)` and `DQGMRES(; maxiter = 30, memory =
  20, forcing, preconditioner)` are new exported matrix-free linear methods of `Newton`, whose
  storage does not grow with the iteration count.** `BiCGStab` is the right-preconditioned
  BiCGStab of van der Vorst (1992, doi:10.1137/0913035): nine vectors, two Jacobian–vector
  products per iteration and one where the half step meets the tolerance, and no residual
  minimisation. Where `σ = r̂ᴴv`, `‖t‖`, `ω` or `ρ = r̂ᴴr` is exactly zero it stops with the last
  finite iterate, `breakdown = true` and no convergence, and the Newton step goes on with that
  direction; no `ReturnCode` is added. Its recurrence runs on the right-hand side scaled to unit
  norm, divides each preconditioned vector and each product by the power of two of its norm,
  forms `ω` from `‖t‖`, and forms `β` and the next direction so that no intermediate overflows
  where `β` or the direction does not (the shift by the power of two comes before the division
  where that shrinks it), so a system scaled to `4√floatmax`, `floatmax/8` or into the subnormal
  range, and a right preconditioner of large scale, keep their solution. `DQGMRES` is the
  right-preconditioned DQGMRES of Saad and Wu (1996,
  doi:10.1002/(SICI)1099-1506(199607/08)3:4<329::AID-NLA86>3.0.CO;2-8): one product per
  iteration, a quasi-minimal residual over a window of `min(memory, n)` vectors, `min(memory, n)
  + 1` basis vectors and `min(memory, n)` directions, each stored as `q_j = p_j 2^-f_j`, whose
  norm lies in (1/2, 2); each coefficient takes its power of two back (`r_ij 2^f_i` in the band,
  `g_j 2^f_j` in the solution) and so lies within a factor 2 of the norm of the product it
  scales, so neither the scale of the system nor a right preconditioner of small scale at a
  large right-hand side makes a coefficient overflow where the solution is representable; with
  `memory` at least the iteration count its iterate is that of unrestarted `GMRES` with modified
  Gram–Schmidt. The divisions of both are exact, so in the normal range the iterates are those
  of the unscaled recurrences. Both take the forcing
  terms and the right preconditioner of `GMRES`, the `forcing` and `preconditioner` keywords of
  `Newton`, `Static` and the line searches, on `Array`, `JLArray` and a device array, and count
  `f_calls` and `jvp_calls` exactly. `DogLeg`, whose trial loop reads the Arnoldi relation of
  `GMRES`, `reuse`, `Refinement`, `LevenbergMarquardt`, `PseudoTransient`, a `ForwardDiff.Dual`
  input to `solve`, a `BatchEliminated` problem and `memory < 1` raise an `ArgumentError`.

- **`GeometricSolvers.matrix_free(method)` is a new public trait: `true` for `GMRES`, `BiCGStab`,
  `DQGMRES` and `MINRESQLP`, `false` for every other linear method.** `Newton` reads it in place of
  a test for `GMRES` in its refusals of reuse, refinement, `LevenbergMarquardt` and
  `PseudoTransient`, in its `forcing` and `preconditioner` keywords and where its state is built,
  a `BatchEliminated` problem reads it before it refuses every method but `GMRES`, and `solve`
  reads it for the refusal of a `ForwardDiff.Dual` input. `Continuation` reads it for the
  refusal of its `Newton` method, and `KroneckerFactorization` for the refusal of its block
  method, so both refuse every matrix-free linear method; `KroneckerFactorization(; block =
  MINRESQLP())`, which was accepted, now raises an `ArgumentError`. A `Newton` with `GMRES` or
  `MINRESQLP` keeps every other behaviour. The messages of the refusals of reuse, refinement and
  `LevenbergMarquardt` with `GMRES`, of a `Dual` input, of a `Continuation` method, of a
  `JVPFunction` with a factorising method and of a Jacobian function with a matrix-free method,
  and of `max_inner_iterations`, `f_calls` and `jvp_calls` on a solve that keeps no count, name a
  matrix-free linear method in place of `GMRES` or of `GMRES` and `MINRESQLP`. The message of
  the `forcing` and `preconditioner` keywords of `Newton` names `GMRES`, `BiCGStab` or `DQGMRES`
  as the methods they configure, and `MINRESQLP` for `forcing`, and says to pass them to the
  method.

- **The standard test set has two more columns, `Newton Backtracking BiCGStab` and `Newton
  Backtracking DQGMRES`,** after `Newton Backtracking GMRES`: 17 columns and 2278 cells. Their
  268 cells are new in `test/verification/standard_reference.csv`, and the benchmark pairs each
  with no package method (no Krylov linear solver). The benchmark's GeometricSolvers adapter
  hands the shared Jacobian to no `Newton` with a matrix-free linear method.

- **`GMRES` takes two new keywords, `flexible = false` and `basis_eltype = Nothing`, and a
  `Newton` with a preconditioned `GMRES` takes `reuse = k`.** `GMRES(; flexible = true)` is the
  flexible GMRES of Saad (1993, doi:10.1137/0914028): with a preconditioner it keeps each
  `z_j = M_j⁻¹ v_j` in a working-precision matrix `Z` of `min(restart, n)` columns and forms the
  direction and the restart residual from `Z y`, so a preconditioner that changes between inner
  iterations still gives the minimal-residual direction; without one it allocates no `Z` and
  solves as `flexible = false`. `GMRES(; basis_eltype = TB)` stores the Krylov basis in `TB`
  (`Complex{TB}` for a complex iterate), as the compressed basis of Aliaga et al. (2020,
  arXiv:2009.12101), with every product, coefficient, norm and update in the working type; the
  preconditioner reads a working-precision copy of each basis vector. Its Givens estimate is not
  the true residual, so each cycle ends on `‖b − J d‖`, one more Jacobian–vector product, and
  restarts where it misses the tolerance; its CGS2 step takes four reductions, and its MGS step
  with its second pass `2j + 2` reductions at inner iteration `j`, one of them the norm of
  `w = J M⁻¹ v_j` before the projections, because a stored column has unit norm only to the
  round-off of `TB`. Where the cycle would go on (the Givens estimate misses the tolerance,
  `j < min(restart, n)` and the iteration cap is not reached), a remainder
  `h_{j+1,j} < 2e-3 eps(TB) ‖w‖` is a breakdown. Unless `J` is singular on the Krylov space (see
  below), the cycle ends on its true residual and restarts from it. On the Krylov space
  of `J = c I` and a constant `b`, each stored column is parallel to its vector and has unit norm
  only to the round-off of `TB`, so the remainder lies along the stored basis; the test catches it,
  and the CGS2 cycle on a `Float16` basis on `Float64` with `maxiter = restart = 20` and
  `tol = 1e-10` converges in 3 iterations, one per cycle. This closes known issue K146. The
  constant 2e-3 lies between the largest ratio `hj / (eps(TB) ‖w‖)` of such an invariant step,
  2.44e-4, and the smallest of a non-invariant step, 0.0168, measured by
  `scripts/gmres_breakdown_ratio.jl` on the reduced-basis systems of the tests and the
  Float32-basis column of the standard test set; the separation holds on those systems only. A
  genuine remainder below the bound is taken as round-off and costs a restart. At every such
  breakdown, a rotated diagonal entry (the pivot) below the same bound counts as zero, so the
  weight of its column is zero, also where the cycle restarts. The solve stops without
  convergence, `J` singular on the Krylov space, only where the entry `g[j]` of the rotated
  right-hand side, the residual that the step cannot remove, exceeds `sqrt(eps(TB)) ‖r₀‖` with `r₀`
  the residual at the start of the cycle; below that, the cycle ends on its true residual and
  restarts. `|g[j]| / ‖r₀‖` is at least 0.895 on the singular systems of the tests and their
  rotated frames, and at most 1.72e-3 (`--check-bounds=auto`) or 0.0143 (`yes`) for a `Float16`
  basis and 2.3e-8 for a `Float32` basis at the
  steps that restart on the consistent `J = u₂ (u₁ + u₂)ᵀ + δ u₁ u₁ᵀ`, `b = u₁` in a rotated frame
  (`scripts/gmres_singular_ratio.jl`); with a `Float16` basis on `Float64`, the rows with δ = 0.1
  and 0.3 (CGS2 δ = 0.3; MGS δ = 0.1 and 0.3) now restart and converge. On the consistent
  grid of known issue K149 (`J = u₂ (u₁ + u₂)ᵀ + δ u₁ u₁ᵀ`, `b = u₁` in a rotated frame, a
  `Float32` basis on `Float64` and a `Float16` basis on `Float32`, restart 20, `maxiter` 200, δ in
  1e-7–0.3, both Gram–Schmidt forms), 18 of 44 solves converge on aarch64 macOS with
  `--check-bounds=auto` and 6 of 44 with `yes`, against 11 and 1 with the pivot kept, and the
  largest ‖d‖ falls from 1.1e17 to 1.5e15; the counts depend on the platform and the summation
  order (known issue K149). One row, a `Float16` basis on `Float32` with MGS and δ = 1e-5,
  converges only with the pivot kept (`auto`) and now reads `J` as singular (known issue K154); the
  rows with a `Float16` basis on `Float64` are unchanged. A consistent operator that is singular at
  the precision of a `Float16` basis still reads as singular and stops without convergence: that
  operator on `Float64` with δ ≤ 3e-5 gives ratios 0.986–1.00 (known issue K154). An
  invariant space whose stored columns also carry
  a direction error of order eps(TB) (ratios 0.27-0.63 measured) leaves a remainder the test does
  not see, and the cycle goes on with it as a new direction; those solves converge. With
  `basis_eltype = Nothing` nothing changes: the test and its reduction act only on a reduced basis.
  One cycle of `j` CGS2 iterations with a `Float32` basis is tested against the bound of Lindquist,
  Luszczek and Dongarra (2022, Theorem 1, doi:10.1109/TPDS.2021.3090757), and the restarted solve
  reaches `‖b − J d‖ ≤ 10⁻¹³ ‖b‖` on `R5Diagonal`. A `basis_eltype` that is neither `Nothing` nor a
  concrete `AbstractFloat` type raises an `ArgumentError`, and so does a `DogLeg` with any
  `basis_eltype` but `Nothing`, because its trial loop reads the basis as orthonormal in the
  working precision.
  Both keywords are type parameters, `GMRES{F, P, TJ, TB, FL}` with the fields `basis_eltype` and
  `flexible::Val{FL}`, and the `forcing` and `preconditioner` keywords of `Newton` keep them.
  `Newton(; reuse = k)` with a `GMRES` that has a preconditioner keeps it for up to `k` consecutive
  steps: it refreshes it at the first step, `k` steps after each refresh, and early at the step
  after a `STALLED` step or an inner solve that reached its cap, with no retry within a step;
  without a preconditioner, and with `BiCGStab`, `DQGMRES` or `MINRESQLP`, `reuse` still raises an
  `ArgumentError`. The message of the refusal for a matrix-free method other than `MINRESQLP` now
  names the exception.

- **The standard test set has one more column, `Newton Backtracking Float32-basis GMRES`,** after
  `Newton Backtracking DQGMRES`. Its 134 cells are new in
  `test/verification/standard_reference.csv`, 24 of them flagged `unstable`, and the benchmark
  pairs it with no package method (no Krylov linear solver). Its `Float32` cells equal those of
  `Newton Backtracking GMRES`, whose basis is then of the same type; 9 of its 67 `Float64` cells
  differ from that column in the code or the iteration count, on problems 3, 11, 15, 21 and 22.

- **`Continuation(homotopy; method = Newton(), h₀ = 0.1, h_min = 1e-6, h_max = Inf)` is a new
  exported whole-solve method: pseudo-arclength continuation of a homotopy from `(x₀, λ = 0)` to
  `λ = 1`, then a solve with `method` at `λ = 1`.** The homotopy is `NewtonHomotopy()`,
  `F(x) − (1 − λ) F(x₀)`, `FixedPointHomotopy()`, `λ F(x)/σ + (1 − λ)(x − x₀)` with `σ` the
  largest absolute entry of `J(x₀)`, or of `F(x₀)` where `J(x₀) = 0`, or 1 where both are 0, or
  `ParameterHomotopy(map)`, `F(x, map(p, λ))` in a parameter of the user's problem; the
  `NonlinearProblem` holds no `λ`. On a `StationarityProblem`, a callable datum `b(p)`, from
  `prob.b` or from the `b` keyword of `solve`, `init` or `solve!`, is evaluated at `map(p, λ)`
  along the path and at the last corrector too: the internal reduced problem holds `b` unevaluated,
  and the reduced residual evaluates it at the parameters it is called with. For
  `StationarityProblem((x, p) -> x^2 / 2; b = p -> p)` from `p = 0.0`, `x₀ = 0.0` and
  `ParameterHomotopy((p, λ) -> p + λ)` the solve ends at `−1.0`, the root that `Newton()` finds at
  `p = 1.0`, where it would otherwise return a `SUCCESS` at `0.0`, the root for `b` at the start
  parameters. A non-callable datum is unchanged. Since the callable runs at every residual
  evaluation in place of once per solve, an R3 (`Vector`) `solve!` with `Newton` and a callable
  that returns a new array allocates, 160 bytes on a quadratic of two equations where it
  allocated none; an R3 callable that writes into a buffer, and an R1 (`SVector`, `Number`)
  `solve`, allocate nothing, as before. A tangent predictor and a bordered Newton corrector follow the
  path through a fold of `λ`, where a step in `λ` alone stops. A failed corrector halves the step,
  a corrector of at most 3 iterations doubles it up to `h_max`, and a step below `h_min` returns
  `STALLED`. `GeometricSolvers.continuation_steps(state)` reads `λ` and the length of every
  accepted and rejected step of the last solve, and the status counts the rejected steps in
  `step_failures`. It solves the Powell badly scaled function (problem 3 of the standard test set)
  from `100u0` in `Float32` and `Float64`, where every other column fails in `Float64`, and the
  cubic `x³ − 3x − 5/2` from `−2.2` through both folds. It refuses a `ForwardDiff.Dual` input in
  `solve`, a `LeastSquaresProblem`, a complex or a device array iterate, and a member that forms no
  Jacobian matrix, each with an `ArgumentError`. The division by `σ` makes the path of the
  fixed-point homotopy independent of a scale of `F`: `F(x) = s (A x − b)` gives the same root at
  `s = 4 √floatmax` and `floatmax/8` with both homotopies, in `Float32` and `Float64`. Since `σ`
  has the units of the Jacobian, the path from a start a few ulps from the root of `A x − b`
  accepts every step and ends at that root; a non-finite `J(x₀)` returns `NONFINITE` with no
  step.

- **The standard test set has a sixteenth column, `Continuation FixedPointHomotopy`,** before the
  `Fallback` column: 43 of 67 starts give `SUCCESS` in `Float32` and 49 of 67 in `Float64`. The
  benchmark pairs it with SimpleNonlinearSolve's `ArcLengthContinuation`, with
  `SimpleNewtonRaphson` as its corrector, on the same homotopy; its arclength metric, its
  predictor and its landing on `λ = 1` differ from the column's.

- **`PseudoTransient(δ₀; δ_max = 1e12)` is a new exported globalization of `Newton` for a
  `StationarityProblem`: pseudo-transient continuation.** Each step solves `(J + I/δ) d = −F`,
  with the regularisation `μ` of the `Newton` added to `1/δ`, and is accepted; `δ` starts at `δ₀`
  in each solve and follows the switched evolution relaxation
  `δₖ₊₁ = min(δₖ ‖F(xₖ)‖₂ / ‖F(xₖ₊₁)‖₂, δ_max)`. On the double well
  `S(x, y) = (x² − 1)²/4 + y²/2` from `(0.1, 1)`, `Newton()` converges to the saddle `(0, 0)` and
  `PseudoTransient(0.1)` to the minimum `(1, 0)`. A non-finite `δ`, `1/δ` or residual returns
  `NONFINITE`; every problem other than a `StationarityProblem` (a `NonlinearProblem`, a
  `LeastSquaresProblem`, the problem that `LeftPreconditioned` builds), `reuse`, a refinement and
  a matrix-free linear method (`GMRES`, `BiCGStab`, `DQGMRES`, `MINRESQLP`) or a
  `KroneckerFactorization` raise an `ArgumentError`.

- **`scripts/recycling_spike.jl` (new) counts the Jacobian–vector products of Krylov recycling
  under a lagged preconditioner.** On `sparse_bracket_problem` at `N = 125` and `768`, ten Newton
  solves along `p = 1.00, 1.05, …, 1.45`, each from the root before, with `FixedForcing(η)` and
  the LU of the analytic Jacobian as a right preconditioner that `Newton(; reuse = k)` refreshes,
  it gives the products of the package's `GMRES(; restart = m)` and of a GCRO-DR(m, k) written in
  the script, without and with the recycled space kept between linear solves, the `k` products of
  `A·U` included, over `m ∈ {20, 30}`, `k ∈ {5, 10}` and `η ∈ {1e-2, 1e-6}`. A control with six
  eigenvalues in `[0.01, 0.05]` must give fewer products with recycling than without, and fewer
  without than with `GMRES(m)`, and each GCRO-DR count must equal a direct count of the
  operator's calls; the script stops with an error otherwise. A cell in which no linear solve of
  GCRO-DR with recycling starts from a recycled space ("solves from U" = 0) counts for neither
  rule, as a cell in which GMRES(m) does not converge does; `build_cell` and `stop_cell` both
  test it. It prints one verdict line for each rule. The rules were decided before the run,
  except this condition, which was added after the first run of the full grid showed that no
  solve had started from a recycled space. Measured with this script on commit `5a19709`, on an
  Apple M4 Max with Julia 1.13.4, OpenBLAS 0.3.30 and 2 BLAS threads, the control gave 779, 408
  and 271 products, and every cell of the grid gave the same count in all three columns (23 at
  `η = 1e-2`, 36 at `η = 1e-6`, over 21 Newton steps). No linear solve started from a recycled
  space in any of the 16 cells: the inner solves before the last ran fewer than `k` Arnoldi steps
  each, and such a cycle leaves none. Before that condition, the stop rule (`r ≥ 0.90`) held in
  16 of 16 cells, and so measured that recycling never ran, not what it does. The full grid,
  re-run on the script with it, prints the same counts and the verdict lines "build rule … not
  met", "stop rule (r ≥ 0.90 in every cell): not met (0 of 16 cells)" and "result: between",
  because no cell started a solve from a recycled space. The spike keeps its fresh-LU protocol,
  the preconditioner refreshed at the first Newton step of every solve; a protocol with a
  preconditioner kept across solves is left to later work (#147).
  `test/integration/hardware_scripts.jl` runs the script at `N = 125`, `m = 20`, `k = 5`,
  `η = 1e-2`, and checks its GCRO-DR, its Newton loop against the package's steps and refreshes,
  and its verdict on synthetic rows, among them a cell with no solve from a recycled space, which
  meets neither rule.

- **`scripts/recycling_spike.jl` keeps the preconditioner across the ten solves of a cell, and
  marks a cell in which no linear solve starts from a recycled space as `vacuous`.** Every column
  takes the LU preconditioner of `Newton(; reuse = 1000, keep_factor = true)`, and the script's
  Newton loop of GCRO-DR takes the same rule: a refresh at the first step of the sequence, 1000
  steps after a refresh, after an inner solve at its cap, after a step along a reused
  preconditioner with the rate `θ ≥ 1`, and at the first step of a solve after one that kept no
  preconditioner, and the rate and step tests of the default `Options` for the full step that
  both loops take. Each row adds the solves that start on a kept preconditioner and the
  mark; a vacuous cell counts for neither rule, and the verdict counts the vacuous cells and,
  where all 16 are, evaluates neither rule and says that the spike measures nothing.
  Its GCRO-DR divides each QR factorisation, least-squares solve and harmonic Ritz pencil by the
  largest entry of its matrix and holds the recycled space as unit columns, solves
  `(τ A) y = τ b` to the tolerance `τ tol` for a power of two `τ ≤ 1` that keeps `τ n max|Aᵢⱼ|`
  below `floatmax/32`, so that its Arnoldi process and its `A·U` products run on `τ A` and no
  iterate is larger than the solution `y`, and raises an error where the norm of a residual is not
  finite. On the control matrix scaled by `4√floatmax` and by `floatmax/8`, with right-hand sides
  of norm 1 times the scale, it raises no exception, where the earlier script raised
  `LAPACKException(30)` from the pencil `Gᴴ G`, or a `SingularException` for some right-hand sides
  at `floatmax/8`; it gives the solution of scale 1, and its recycled space spans the six
  eigenvectors of the smallest eigenvalues that it spans at scale 1. Where `τ < 1`, the right-hand
  side is scaled with the operator, so the raw right-hand side of the control at `floatmax/8`, of
  norm 2.5 `floatmax`, gives the solution of scale 1; a right-hand side whose norm overflows ends
  with the error where `τ = 1`, on an operator that needs no scaling. Its classical Gram–Schmidt
  with a second pass is one function, and a test fails where the second pass is lost. On the base
  `a935115` with this script, on an Apple M4 Max with Julia 1.13.4, OpenBLAS 0.3.30 and 2 BLAS
  threads, the control gave 779, 408 and 271 products, and every cell of the grid gave the same
  count in all three columns (59 over 30 Newton steps at `η = 1e-2`, 81 over 21 at `η = 1e-6`),
  with one refresh per column and nine of the ten solves starting on the kept preconditioner. No
  linear solve started from a recycled space: all 16 cells are vacuous.

- **`MINRESQLP(; maxiter = 30, forcing = EisenstatWalkerChoice2(), preconditioner = nothing)` is a
  new exported matrix-free linear method for `Newton` on a `StationarityProblem` with `E == U`.**
  It is MINRES-QLP (Choi, Paige and Saunders 2011, doi:10.1137/100787921) on the symmetric
  Hessian block that is the Jacobian, and it stores no Krylov basis. On a singular Hessian it
  returns the minimum-length least-squares solution in the Krylov space; on an incompatible system
  in `Float32`, rounding can end the solve before that space holds it. `E == U` compares the
  index sets as the problem stores them, so the same indices in another order raise an
  `ArgumentError`; so do any other problem, a value iterate, a `preconditioner` other than
  `nothing`, factor reuse, a `Refinement` and a `LevenbergMarquardt` globalization. The product is
  a `JVPFunction` on the unknowns or, by default, the problem's automatic-differentiation
  Hessian–vector product. `status.f_calls` and `status.jvp_calls` count the residual evaluations
  and products exactly. `DogLeg` takes it, with its Cauchy point from two Hessian–vector products.
  The `forcing` keyword of `Newton` configures it.

- **`Steihaug(; radius = nothing)` is a new exported globalization: truncated conjugate gradients
  (Steihaug 1983, doi:10.1137/0720042) for `Newton(; linsolve = MINRESQLP(), globalization =
  Steihaug())`.** It minimises the model `q(d) = Fᴴd + ½dᴴJd` of the action inside a trust radius;
  on negative curvature the step goes to the radius. A trial is accepted and the radius updated by
  the ratio rule of `DogLeg` on the unsquared `‖F‖`. A first conjugate-gradient direction of
  negative curvature predicts an increase of `‖F‖` and is never accepted, so a solve with
  `Steihaug` does not converge to a root where the Hessian of `S` is indefinite, also from a start
  close to it, and ends with `LINESEARCH_FAILED` (K131). `DogLeg` with `MINRESQLP` does not have
  this limit: on the indefinite problem of `test/nonlinear/symkrylov.jl` in `Float64`, 20 starts
  at each distance 1e-2, 1e-4 and 1e-6 from the root end `SUCCESS` 20/20 with `DogLeg` and
  `LINESEARCH_FAILED` 20/20 with `Steihaug`.

- **`GMRES` solves a matrix-free `StationarityProblem` with any index sets `E` and `U`.** Before,
  `Newton` refused that case with an `ArgumentError`. With the problem's automatic-differentiation
  product, a `jvp_eltype` other than `Nothing` is refused there with an `ArgumentError`, since that
  Hessian–vector product is formed in the element type of the state. `f_calls`, `jvp_calls` and
  `max_inner_iterations` now read the counts of a stationarity solver.

- **`Newton(; best = true)` returns the iterate of the smallest `‖F‖₂` of a solve that fails.**
  The solve keeps the iterate of the smallest `‖F(x)‖₂` among `x₀` and every iterate that a step
  returns, the earliest of equal norms, and `finish!!` returns it in place of the last iterate
  when the solve ends with a code other than `SUCCESS` and its norm is finite and below the last
  one, as `Anderson` restores its best iterate. `status.fnorm` then reports that norm, and every
  other field of the status, the `GMRES` call counts included, is that of `best = false`; for an
  array iterate the residual buffer holds the residual of the returned iterate. `best = false` is
  the default and returns what the solve returned before, bit for bit. `GaussNewton` and
  `QuasiNewton` take the keyword, and the positional `Newton` with six arguments gives
  `best = false`. Every `start!!` starts a new record, so a state reused across solves restores
  nothing of an earlier one. The R1 state of `best = true` stays `isbits` and its `solve!!`
  allocation-free; the R3 state holds a copy of `x` and of `F(x)`, allocated once by
  `init_state`. `Repeat` takes the best over its sub-steps, and `Switch` and the other step-level
  combinators get the restore of their member's `finish!!`. A `Deflated` problem and the outer
  method of a `BlockEliminated`, `VariableProjection` or `BatchEliminated` problem refuse
  `best = true` with an `ArgumentError`, and so does `LeftPreconditioned` for a `Newton` in its
  outer method, also as a member of a combinator there, whose record would rank the preconditioned
  residual; its inner method takes `best = true`, which has no effect there. `Newton` gains a
  last field and type parameter, `best::B` with `B` either `Val{false}` or `Val{true}`, and
  `NewtonState` a last field, the record, which is `nothing` under `best = false`, so that state
  keeps its size.

- **`Options(T; norm = MaxNorm())` makes the residual test read the max norm.** The test is then
  `‖F(x)‖∞ ≤ max(f_abstol, f_reltol · ‖F(x₀)‖∞)`, with the max norm of the inner residual,
  `‖M F‖∞ / M`, on a `Deflated` problem; the default `norm = L2Norm()` keeps the test of the 2-norm
  and takes no reduction of its own. The step test, the stationarity test, the `NONFINITE` test of
  the start, the merit `‖F‖²` of every line search, the ranking of `best`, `status.fnorm`,
  `StepInfo.fnorm` and `BatchSummary.fnorm` stay in the 2-norm, so a `SUCCESS` under `MaxNorm()`
  can report a `status.fnorm` above `f_abstol`. The new exported singletons `L2Norm` and `MaxNorm`
  are subtypes of the new, not exported `GeometricSolvers.StoppingNorm`. `Options` gains a last
  type parameter `N` and a last field `norm::N`; `Options{R}` still names the options of every
  norm in `R`, `Options` stays `isbits` at 56 bytes in `Float64` and 32 in `Float32`, and
  `typeof(Options(Float32))` prints `Options{Float32, L2Norm}`. The positional `Options{R}` takes
  the norm as an optional ninth argument, and the seven- and eight-argument forms give
  `L2Norm()`. The inner options of `BlockEliminated`, `VariableProjection` and `BatchEliminated`
  keep their norm through `ToReal` and the batch tolerance; only the inner solves of
  `BatchEliminated` read it, and the inner iteration of the other two tests the 2-norm. The max
  norm is the new internal reduction `GeometricSolvers.rmaxnorm`, one `maximum(abs, ·)` with no
  scalar indexing, so it runs on a device array and in a kernel.

- **`LinearProblem(A)`, `init(prob, method)` and `solve!(solver, b)` solve a dense linear system
  for many right-hand sides after one factorisation.** `LinearProblem`, `LinearSolver`,
  `LinearStatus` and `refactorize!!` are exported. `LinearProblem(A)` holds a dense matrix in the
  field `A`; a zero dimension, a sparse matrix, and an `A` or a `b` with an axis that does not
  start at 1 raise an `ArgumentError`. `init` factorises with
  `LUFactorization`, `QRFactorization`, `SVDFactorization`, `LDLTFactorization` or
  `CholeskyFactorization` and returns a `LinearSolver`; `GMRES`, `UMFPACKFactorization` and a
  precision marker such as `TF32` raise an `ArgumentError`. `solve!` returns `(x, status)` with an
  `isbits` `LinearStatus` of `code::ReturnCode` and `rank::Int32`. A static matrix (R1) gives a
  new `SVector` result and a solver that is `isbits` for an `isbits` element type, and `init`,
  `solve!` and `refactorize!!` are inferred and allocation-free for a `Float64` `SMatrix`. Any
  other dense `AbstractMatrix`, on the host or a device (R3), returns the buffer `solver.x`, which
  the next `solve!` overwrites; on a `Float64` host `Array`, `solve!` and `refactorize!!` allocate
  nothing after a warm-up. A `b` that shares memory with `solver.x` and is not `solver.x` itself,
  such as a view of it, is copied before the solve, which allocates one copy of `b`;
  `b === solver.x` is solved in place. The object adds no kernel. `m == n` takes every factor type,
  on the host and on a device. `m > n` is the least-squares
  solution through QR or SVD, the minimum-norm one where the SVD rank is below `n`; LU, LDLᵀ and
  Cholesky raise an `ArgumentError` for `m ≠ n`. `m < n` is the minimum-norm solution through the
  SVD of `Aᴴ` truncated at its rank, on every route, or through a QR of `Aᴴ`, `x = Q R⁻ᴴ b`, on a
  static matrix and a host array; QR with `m < n` on a device array raises an `ArgumentError`. The
  QR path is not rank-revealing: its `rank` is -1, and an exact zero on the diagonal of `R` gives
  `SINGULAR`. The default SVD cutoff is that of the factored matrix with `max(m, n)` rows,
  `√max(m, n) · eps(R) · σ₁`; `SVDFactorization(; rtol)` sets `rtol · σ₁`. The factors take
  `factor_eltype(method, eltype(A))` and `x` is in `eltype(A)`; a lower precision divides `b` by
  its largest absolute entry before the conversion, for `m < n` too, and there is no iterative
  refinement. `SINGULAR` (factor `info ≠ 0`) gives `x` all `NaN` and `rank` -1. A non-finite `A` is
  not factorised and gives `NONFINITE`, `rank` -1 and `x` all `NaN`; a non-finite `b` gives
  `NONFINITE` and `x` all `NaN`, and a non-finite `x` gives `NONFINITE`. `rank` is the SVD rank
  and -1 for every other factor. `refactorize!!(solver, A)` takes the same size (else
  `DimensionMismatch`), element type and backend (else `ArgumentError`); it returns a new value on
  R1, where the old solver still solves its matrix, and the same buffers, `x` included, on R3.
  `LinearProblem` clashes with `SciMLBase.LinearProblem` for a caller that uses both packages, as
  `NonlinearProblem` does; such a caller qualifies the name. Tests are in
  `test/linear/linearproblem.jl` (core group), `test/devices/metal_linearproblem.jl` (metal group)
  and a testset in `test/gpu/cuda/runtests.jl` that leaves out the `m > n` QR (K91 of
  `KNOWN_ISSUES.md`); the API page has a section "Linear-solve object".

- **`KroneckerFactorization(; block = LUFactorization())` solves the Newton steps of the stage
  system of an implicit Runge–Kutta method.** With the stage matrix `A = V Λ V⁻¹`, `Newton`
  factorises `s` blocks `γᵢ I − J` of size `n × n`, `γᵢ = 1/(h λᵢ)`, in place of one `s·n × s·n`
  Jacobian. For a real element type `T` a real eigenvalue takes one block in `T` and a
  complex-conjugate pair one block in `complex(T)`, so Gauss and Radau IIA with `s` stages have
  `⌊s/2⌋` complex and `s mod 2` real blocks; a complex `T` takes `s` blocks in `T`. `block` is the
  method of each block: any method that factorises a general square matrix in the working
  precision, such as `LUFactorization`, `QRFactorization` or `SVDFactorization`.
  The constructor raises an `ArgumentError` for a `CholeskyFactorization` or `LDLTFactorization`
  block, which reads one triangle of a block that is in general not Hermitian, and for an
  `UMFPACKFactorization` block, which needs a sparse pattern. `NonlinearProblem` takes the
  keywords `stage_matrix = A` and `stage_jacobian = jac!`, where `jac!(J, Z, p)` writes the `n × n`
  Jacobian of the vector field, and wraps the residual in the new exported `StageResidual`, read
  with the new exported accessors `stage_matrix(prob)` and `stage_jacobian(prob)`. The step `h` is
  read from `p.h`. The `reuse` rule of `Newton` governs when the blocks are refactorised, and
  `jac!` is called at each refactorisation. `h = 0` gives the identity Newton matrix; a non-finite
  `J` or `h` gives `NONFINITE`, and a singular block gives `SINGULAR`. `init` raises an
  `ArgumentError` for a stage matrix whose eigenvector matrix has
  `cond(V) > max(eps(real(T)), eps(Float64))^(-1/2)`, which refuses a non-diagonalisable `A` such
  as an SDIRK tableau (Gauss with 6 stages, `cond(V) ≈ 603`, is accepted); the eigendecomposition
  runs in `Float64`, so a wider `real(T)` such as `BigFloat` has that bound and each Newton
  direction is accurate to `Float64` only; for a singular, non-square or, with real
  `T`, complex `A`; for a value or device iterate; for `DogLeg`, `LevenbergMarquardt`, a
  refinement, `regularization > 0`, a `jacobian` keyword, and a factorisation precision
  `TF ≠ Nothing`. `solve` raises an `ArgumentError` for a `ForwardDiff.Dual` in `x₀` or `p` with
  this linear method, because the tangent solve of implicit differentiation needs the Jacobian of
  the stacked residual. The tests are in `test/nonlinear/kronecker.jl`.

- **`CholeskyFactorization()` and `CholeskyFactorization(TF)` factorise a Hermitian (real
  symmetric) positive definite Jacobian as `L Lᴴ`, without pivoting.** The R1 factor
  `StaticCholesky` is a scalar loop, `isbits` and allocation-free for an `isbits` element type such
  as the BLAS types; with `BigFloat` entries it is neither, because the factor holds `BigFloat`
  values and their arithmetic allocates. The host factor `DenseCholesky` calls LAPACK
  `potrf`/`potrs` for a `BlasFloat` element type and the same loop for another, such as `BigFloat`.
  Both read the lower triangle and the real part of the diagonal, take the power-of-two scale of a
  factor in another element type from these entries alone, and hold `L` with zeros above the
  diagonal. A matrix that is not positive definite in the factorisation precision gives
  `info = k`, the order of its first leading minor that is not positive, and `SINGULAR`, with
  no fallback to another factorisation; a non-finite entry anywhere gives `info = 1` before
  `potrf`, which itself returns 0 for a `NaN` below the diagonal of the first column (OpenBLAS
  0.3.30). A factor in `TF` below the working precision that fails takes the existing promotion of
  `Newton` to the working precision, unchanged: with `CholeskyFactorization(Float32)`, the Jacobian
  `[1 1; 1 1 + 1e-9]` has a zero pivot in `Float32`, and the step factorises it in `Float64`. A
  `LeastSquaresProblem` takes the method only in the stacked `LevenbergMarquardt` step, as it takes
  `LDLTFactorization`. The tests are in `test/linear/cholesky.jl`, and the LDLᵀ rows of
  `test/nonlinear/leastsquares.jl`, `gmres_ir.jl` and `refinement.jl` have Cholesky twins. The
  standard test set has no Cholesky column, as it has no LDLᵀ column.

- **`CholeskyFactorization` factorises on a device array, as the factor `DeviceCholesky`.** The
  own KernelAbstractions kernels run in one workgroup of 64 work-items, as the LDLᵀ kernel does, on
  every device array and element type that no vendor method below takes, `JLArray` and Metal's
  `Float32` and `ComplexF32` included: a load kernel refuses a matrix with a non-finite entry
  anywhere with `info = 1`, takes the power-of-two scale of a factor in another element type from
  the lower triangle and the real diagonal, and writes zeros above the diagonal; a factor kernel
  runs the column loop, each work-item taking the trailing columns `k + tid, k + tid + 64, …`; and
  the status is read back once. On a `CuMatrix` and a `ROCMatrix` of a `BlasFloat` element type,
  the CUDA and AMDGPU extensions call cuSOLVER and rocSOLVER `potrf`/`potrs` after the same load
  kernel. The status is the host factor's: `info = k` for the first leading minor that is not
  positive, `SINGULAR`, and `n = 0` launches nothing and gives `SUCCESS`. On both paths,
  `backsolve!` refuses a vector whose length is not the order of the factor, the empty vector
  included, with a `DimensionMismatch`. The JLArray rows of `test/linear/cholesky.jl` agree with
  `DenseCholesky` at `n = 1, 4, 64, 65, 128`; the Metal rows are in `test/devices/metal_ka.jl`, and
  the cuSOLVER and rocSOLVER rows, which compare the vendor factor with the own kernel, in
  `test/gpu/cuda/runtests.jl` and `test/gpu/rocm/runtests.jl`. A `LinearProblem` of a device
  array takes `CholeskyFactorization` too, in place of the `ArgumentError` it raised without a
  device factor; `test/linear/linearproblem.jl` runs it on `JLArray`, and the Metal and CUDA
  `LinearProblem` testsets each add a Cholesky row.

- **Verified root certificates, `GeometricSolvers.certify`, with the package extension
  `GeometricSolversIntervalArithmeticExt`.** When `IntervalArithmetic` is loaded,
  `certify(prob::NonlinearProblem, x, p = nothing)` runs Krawczyk's test in intervals of the element
  type of `x` and returns `(certified, enclosure, guaranteed)`, one concrete
  `NamedTuple` type for both outcomes: `enclosure` holds the one root in the tested box when
  `certified`, and `guaranteed` reports IntervalArithmetic's NG flag on `F(x)` and `J(X)`, which a
  certificate does not require. Every hypothesis of the test is read from `F`: ForwardDiff
  differentiates `F` for the inverse `Y` at `x` and for the interval Jacobian `J(X)` on each box,
  and the problem's `J` is not read. `F` must accept floats, intervals and ForwardDiff duals of
  both; an error of `F` (such as a `DomainError` of `log` at a negative float `x`) is not caught.
  It takes a real floating-point `Number`, a `StaticVector` and a host `Vector`. On each box the
  test evaluates `F(X)` as well as `J(X)`; a singular Jacobian at `x`, a non-finite `x`, ten failed
  boxes, and an interval of `F(X)` or `J(X)` that is unbounded or decorated below `dac` give
  `certified == false` without a throw, so a residual undefined, not continuous, or with a kink on
  the box is refused. `certify` is a `public` stub with no method without the extension, and is
  not exported. On the standard test set, problems 1, 4, 17 and 22 certify at
  their roots in `Float32` and `Float64`, each enclosure holding the root in `BigFloat`; their
  starts `u0`, and problem 20 at its double root `5`, do not. `Project.toml` adds
  `IntervalArithmetic` under `[weakdeps]`, `[extensions]` and `[compat]` (`1.0.14`); the tests are
  in `test/nonlinear/certify.jl`.

- **`Fallback(m₁, m₂, ...)` (exported) runs the whole solve of each member in turn and stops at
  the first `SUCCESS`.** Each member runs its own `solve!!` from `x₀`, with the full `Options` and
  its own state; an array `x₀` is kept in the state and copied back before each later member, so a
  member's result is that of its solve alone from `x₀`. Every code but `SUCCESS` moves on, and a
  member's exception is not caught. The status is the succeeding member's, else the last
  member's, with `iterations` and `step_failures` summed (saturated at `typemax(Int32)`),
  `promoted` or-ed and the call counts `0`; the unexported `GeometricSolvers.fallback_member`
  reads the index of that member from the returned state. `Fallback()` raises an `ArgumentError`.
  `Fallback` joins the combinators that refuse a `ForwardDiff.Dual` input in `solve` and a
  `LeastSquaresProblem` in `init_state`, and its `solve!!` takes only the problems that a
  combinator's `init_state` takes, so it is not ambiguous with the one-variable
  `LeastSquaresProblem` method. With
  `isbits` members it is `isbits`, and its R1 state too. The standard test set gains the column
  `"Fallback Newton DogLeg LevenbergMarquardt"`, the `Fallback` of the methods of the columns
  `"Newton Static LU"`, `"Newton DogLeg LU"` and `"Newton LevenbergMarquardt SVD"`: 134 cells, so
  `test/verification/standard_reference.csv` holds 1876. It returns `SUCCESS` on 66 of 67 starts
  in `Float32` and 61 of 67 in `Float64`, on every start where one of its members does, and
  throws on none; 15 of its cells are flagged `unstable`. No other cell changes. A `MAXITERS`
  cell of the column counts the iterations of every member, up to 600. In `benchmark/`, the
  pairing table gives the column no method of SimpleSolvers, SimpleNonlinearSolve or NLsolve
  ("no whole-solve fallback"), and `benchmark/REPORT.md` and `benchmark/results/` stay the record
  of their 13-column run.

- **A manual page on the methods of each regime (`docs/src/guide.md`, "Methods by regime").** For
  R1, R2, R3 and the matrix-free R5, it lists the exported methods that run there and the
  conditions under which each one applies, and names no method above another. Each regime has one
  `jldoctest` on the CPU; the device paths are named with their conditions and do not
  run.

- **A user guide in the documentation, beside the stability and API pages.** The manual
  (`docs/src/manual/`) covers the problem types, the call forms `F(x, p)` and `F!(y, x, p)`,
  `solve`, `init` and `solve!`, the options, the status and its return codes, parameters at solve
  time, the SciML extension, and the three regimes R1, R2 and R3 with how to choose one. The
  algorithm pages (`docs/src/algorithms/`) cover the nonlinear methods with factor reuse and
  implicit differentiation, the globalizations, the static, dense, device and sparse
  factorisations, `GMRES` with its forcing terms and preconditioner, automatic differentiation,
  the combinators with `Anderson` and `Broyden`, and the preconditioning methods `RAS` and
  `LeftPreconditioned`. The architecture
  pages (`docs/src/architecture/`) cover the storage and reduction seams, dispatch in place of
  checks, kernel-safe types, the vendor paths of CUDA and Metal, device precision, and mixed
  precision with refinement. The single API page becomes an API section of seven pages
  (`docs/src/api/`), grouped by topic. The CPU examples are `jldoctest`s, except the SciML,
  FiniteDiff and AutoSparse examples; these and the device examples are plain code blocks that do
  not run. The documentation environment gains `ADTypes`, `ForwardDiff`,
  `SparseArrays`, `Sparspak` and `StaticArrays`, which the examples load, and which the test
  environment of `test/quality/doctests.jl` already has.

- **`benchmark/` compares the correctness of GeometricSolvers, SimpleSolvers,
  SimpleNonlinearSolve and NLsolve on the standard test set and on twelve implicit-midpoint stage
  residuals.** It is an environment of its own, with exact `[compat]` versions of the three other
  solver packages, SciMLBase, LineSearches, GeometricProblems, GeometricIntegrators and
  ForwardDiff, and GeometricSolvers from `..`.
  `benchmark/correctness.jl` runs the 67 standard starts and the first-step residuals of twelve
  implicit-midpoint scenarios of SolverBenchmark, each in `Float32` and `Float64` with each of
  the 13 columns of the standard test set, by the method of each package that the pairing table
  names: 2054 rows and 8216 cells. Every package gets the tolerance `sqrt(eps(T))` on `‖F‖∞` and
  `max_iterations = 200`. Every call that takes a Jacobian gets the same ForwardDiff one: the nine
  `Newton` columns of GeometricSolvers with a factorisation and the Newton and trust-region calls
  of the other packages; the GMRES, `Picard`, `Broyden` and `LeftPreconditioned` columns keep
  their own Jacobian source. A cell succeeds when its package reports success and the harness
  measures `‖F(x)‖∞ ≤ sqrt(eps(T))`; a row's verdict compares its successes and solutions. The
  results, the iteration traces of the twelve explanations of the 434 rows whose packages disagree
  or reach different roots, and the report `benchmark/REPORT.md` are committed;
  `benchmark/verify.jl` checks them with code of its own, `benchmark/selftest.jl` tests the
  harness, and `benchmark/check_midpoint.jl` checks the midpoint residuals against one step of
  `ImplicitMidpoint`. The sweep takes about a minute. No source file changes.

- **`benchmark/` times the comparison and adds four blocks of further cells on the CPU.**
  `benchmark/timing.jl` times each of the 4661 cells of `correctness.csv` that ran, in one fresh
  process per package and precision with one Julia thread and `BLAS.set_num_threads(1)`: a
  warm-up solve, then five runs of a batch of solves that lasts at least 1 ms, with their median
  and spread. `benchmark/blocks.jl` runs and times four blocks: GeometricSolvers' `Newton` with an
  LU in `Float32`, with and without `Refinement`, against SIAMFANLEquations' `nsol` with a
  `Float32` Jacobian store and with MultiPrecisionArrays' `mplu` on the 79 `Float64` rows; the
  midpoint rows in `Float32` at the tolerance `eps(Float16)`; `Anderson` over `Newton` with factor
  reuse `k = 1, 2, 3, 5` against that `Newton` alone; and `sparse_bracket_problem` at `N = 125` and
  `768` with a sparse ForwardDiff Jacobian and Sparspak's LU, a dense Jacobian, and NLsolve with
  the analytic sparse Jacobian. Each line of `timings.csv` and of a block table records its batch
  of solves per run in `solves_per_run`. `benchmark/profiles.jl` prints the performance profiles of
  iterations, residual evaluations and median time per precision, a DogLeg against Backtracking
  table and the tables of the blocks, which `benchmark/REPORT.md` holds and `benchmark/verify.jl`
  recomputes. The environment adds MultiPrecisionArrays, SIAMFANLEquations, Sparspak,
  SparseMatrixColorings and ADTypes with exact `[compat]` versions, and SparseArrays. `run_cell`
  takes a keyword `tol`, by default `sqrt(eps(T))`, so the correctness sweep gives the same cells.
  No source file changes.

- **`benchmark/devices.jl` runs the R2 and R3 device rows of one machine.**
  `benchmark/devices.jl <backend> <machine> <dir>` takes the pairs `cpu cpu`, `metal mac`,
  `cuda spark`, `cuda rtx4090` and `rocm rx7900xtx`, loads the vendor package from the stacked
  `test/gpu/<backend>` environment, and writes `devices-<machine>.csv` and `.txt`: Y1's 79
  `Float32` rows in `solve_batch!` with four GeometricSolvers columns and in SimpleNonlinearSolve's
  `SimpleNewtonRaphson` in a KernelAbstractions kernel, 64 copies each, against the host R1 solve
  of the same method and start; an R2 throughput grid on the §10.E problem with up to 10⁷ systems;
  the §10.E problem in R3 form with the device LU, a `Float32` LU of a `Float64` solve with and
  without `Refinement`, and the host; and one LU factorisation and solve by the path of `solve` and
  by the internal KernelAbstractions LU. `benchmark/device_problems.jl` holds the inline `MVector`
  adapter, the `isbits` midpoint residuals, the §10.E problem, the band of each backend and the
  classifier of a kernel that does not compile or throws. On Metal a run continues in a new process
  when the device heap fills. The committed `devices-cpu.csv` and `.txt` are the run of the cpu
  mode on the host; `benchmark/verify.jl` checks every device file and the report's Y3 tables, and
  with `--all-cards` requires the files of the four cards. The environment adds
  KernelAbstractions, StaticArrays and JLArrays with exact `[compat]` versions. No source file
  changes.

- **The four Lotka–Volterra midpoint rows of the device run execute in a kernel on `CPU()`.**
  The `:iode` midpoint residual `MidpointResidual{:iode}` in `benchmark/device_problems.jl` passes
  the iterate `V` to GeometricProblems' `ϑ` and `f` as `SVector(V)`, not as the `MVector` `V`, and
  `benchmark/Project.toml` pins GeometricProblems `=0.10.2`, which differs from 0.10.0 in its
  source only by an `@inline` on LotkaVolterra4d's `ϑ(Θ, t, q)`. Together the two keep the residual
  of the rows of LotkaVolterra2d and LotkaVolterra4d at h = 0.01 and 0.1 off the heap, so the rows
  run in a KernelAbstractions kernel instead of ending as a kernel error, except one cell:
  `Picard Backtracking` at LotkaVolterra2d h = 0.1 still ends as a kernel error, from a heap
  allocation in its first Picard step; with either change alone LotkaVolterra4d still allocates. A
  self-test in `benchmark/selftest.jl` solves the four rows in a `CPU()` kernel with `solve_batch!`
  and `Newton()` and expects `SUCCESS`. Y1's and Y2's committed tables are not regenerated, and
  `benchmark/verify.jl benchmark/results` passes on them.

- **The device rows of the four cards are committed, and the report's Y3 section covers them.**
  `benchmark/results/` holds `devices-<machine>.csv` and `.txt` of the Apple M4 Max's GPU (Metal),
  the NVIDIA GB10 and the RTX 4090 (CUDA) and the AMD Radeon RX 7900 XTX (ROCm), and
  `benchmark/verify.jl benchmark/results --all-cards` passes on them. On ROCm every
  SimpleNonlinearSolve cell within the band has the status `not run: SimpleNonlinearSolve kernel
  faults on ROCm`, because SimpleNewtonRaphson's kernel faults with `hipErrorIllegalAddress` on
  that card. `benchmark/REPORT.md` gives each card's version line,
  correctness counts, throughput, R3 and LU rows, the cause of each status other than `ran`, and
  one explanation for each of the 27 card cells whose verdict is `different root`, `device fails`
  or `host fails`, from a host replay and the card's iterations and status. The report states that
  the dispatched LU on ROCm is rocSOLVER's, through `GeometricSolversAMDGPUExt`.

- **`scripts/defect_correction_r5.jl` compares three variants of the matrix-free Newton–GMRES
  regime (R5) on one nonlinear reaction–diffusion system.** The system is
  `F(u) = A u + 10 u³ - 1` with `A = tridiag(-1, 2, -1) / h²` on `n = 256` interior points. The
  variants are the Jacobian–vector product in `Float64`; the product in `Float32` with the
  residual in `Float64` (`GMRES(; jvp_eltype = Float32)`, the defect correction of Chen, Chacón
  and Barnes 2012); and a `Float64` outer solve with a right preconditioner that factorises the
  analytic tridiagonal Jacobian in `Float32` once per Newton step and applies it in `Float32`.
  Each variant is an unrestarted `GMRES(; maxiter = n)` with the default forcing term, solved
  from `u₀ = 0` to `f_reltol = 1e-10`. The script prints, per variant, the return code, the Newton
  and GMRES iteration counts (one Jacobian–vector product per GMRES iteration), the final `‖F‖`
  and the forward error against a `BigFloat` reference root at 256 bits, independent of the
  variants, which Newton's method with the analytic tridiagonal Jacobian solves from `u₀ = 0` to
  `‖F‖ ≤ 1e-60 ‖F(u₀)‖`. It throws where 100 Newton steps do not reach that, recomputes every cell
  of the table from the raw output of the solves, and exits with status 1 where a cell does not
  match. It runs on `Array` only, in a few seconds on the CPU, and times nothing.

- **Nonlinear preconditioning: `LeftPreconditioned(outer, inner)`, the block-residual interface
  (`BlockResidual`, `BlockPartition`) and the restricted additive Schwarz map `RAS(partition)`
  (decisions 26 and 31 of the design).** `LeftPreconditioned` runs its outer method on the
  residual `rˡ(y) = y - N(y)` of one step of its inner method `N`, so every trial point of the
  outer globalization costs one inner step and every merit value the outer reads is `‖rˡ‖²`;
  with the inner map a one-level `RAS`, `LeftPreconditioned(Newton(), RAS(partition))` is RASPEN,
  whose Jacobian-vector product is the exact form
  `Σᵢ R̃ᵢᵀ (Rᵢ J(u⁽ⁱ⁾) Pᵢ)⁻¹ Rᵢ J(u⁽ⁱ⁾) v` of eq. 3.17 of `Dolean:2016`, built from the
  block factors of the last sweep and the local solves it reached, and
  `Multiplicative(RAS(partition), Newton())` is NKS-RAS. The RASPEN product reads the subdomain
  rows `Rᵢ J(u⁽ⁱ⁾)` of the global Jacobian at each composite iterate `u⁽ⁱ⁾`, `x` with the local
  solve of block `i` over its subdomain, and applies that block's factor. The global Jacobian is
  the problem's own `J` where it has one, so a residual `F` that takes no `ForwardDiff.Dual`
  serves RASPEN, and `AutoForwardDiff()` on `F` where it has none. The Jacobian of `rˡ`
  evaluates one global Jacobian per block and solves all its columns with that block's one
  factor, not one product per block per column: on problem P8 of
  `test/composition/preconditioning.jl` (`n = 20`, 5 blocks, overlap 2,
  `LeftPreconditioned(Newton(), RAS(part; max_iterations = 50, rtol = 0))`,
  `x0 = sin(πj/(n+1))`; `rtol = 0` because the local solves of P8 do not all converge, so the
  benchmark makes no convergence claim for them) the global residual calls, `Dual` evaluations
  included, are 78 in `Float64` and 63 in `Float32`, against 528 and 423 at 863b278, the head of
  the pull request before the RASPEN change, with the same outer iteration counts on both trees,
  5 in `Float64` and 4 in `Float32`. With any other inner method the derivative of `rˡ` is a
  central difference of the composed residual, because a step of an inner method is not
  `ForwardDiff.Dual`-generic.
  `NonlinearProblem(F, J; block_residuals = …, block_jacobians = …)` wraps only `F`: `prob.J`
  stays the caller's Jacobian, and the block functions are read through `block_residuals`,
  `block_jacobians`, `block_residual` and `block_jacobian`. `BlockPartition(subdomains, owners)`
  requires non-empty duplicate-free subdomains and owner sets that are disjoint and cover `1:n`
  exactly, and `BlockPartition(n, nblocks; overlap)` builds one. A `RAS` sweep restricts each
  subdomain, solves each block with a dense factor from `init_linear`, `factorize!!` and `ldiv!!`
  — so a `JLArray`
  iterate runs on the device factor and the kernels stay non-scalar — prolongates through the
  owner sets only, so each index of `1:n` is written once, and calls the global residual no
  times. The block factors are dense and of block size and take no `jacobian_prototype`, which
  sizes the global Jacobian only: with an analytic `J`, `RAS` solves a problem with a sparse
  `jacobian_prototype` as it solves the problem without one. Without an analytic `J`, a plain `RAS`
  sweep and `LeftPreconditioned(Picard(), RAS(...))` under the `Static` globalization solve such a
  problem too, because they read no global Jacobian, so the state builds neither the global
  Jacobian buffer nor its ForwardDiff preparation. A reader of the RASPEN product,
  `LeftPreconditioned(Newton(), RAS(...))` or a `Picard` outer with a line search, raises an
  `ArgumentError` at `init` on such a problem, because the ForwardDiff Jacobian of the global
  residual writes a dense matrix only, and a RASPEN product called directly on such a state raises
  the same error. A sweep forms the block factor at the local iterate it returns only where a RASPEN
  preparation reads the block factors, so RASPEN's product reads the block matrix at the local
  solution and a `RAS` or NKS-RAS sweep pays for no extra factor. A block factor that no complete
  sweep has formed fails closed, and a product on such a state raises an `ArgumentError`; an inner
  step that does not return `SUCCESS` makes `rˡ` non-finite, so its merit is `NaN`, the line search
  rejects the trial, and a failed inner step is never read as a zero of `rˡ`; the step of
  `LeftPreconditioned` then returns `NONFINITE` and the solve ends, except for an unconverged local
  solve, which returns `MAXITERS` as below. A `RAS` with a positive tolerance
  (`atol > 0` or `rtol > 0`) whose local solve takes all `max_iterations` steps and ends above the
  tolerance makes its step return `MAXITERS` with the iterate unchanged, and
  `ras_counts(state).failed_block` names the block (`0` otherwise); with `atol = rtol = 0` a local
  solve takes `max_iterations` steps and makes no claim. A local solve whose last Newton step `δ`
  satisfies `‖δ‖ ≤ eps(T)·‖xᵢ‖` counts as converged, because its residual can fall no further;
  without that floor a local solve that starts at a root, where `rtol·f₀` is below rounding, would
  report a false non-convergence. A step that returns `MAXITERS` ends a solve, like `SINGULAR` and
  `NONFINITE`, and is a hard failure of a member of `Multiplicative`, `Additive`, `Repeat` and
  `Anderson`. A `LeftPreconditioned` step that meets an unconverged local solve, at its iterate or
  at the trial point where its outer step reports `NONFINITE`, returns `MAXITERS`; RASPEN needs
  converged local solves. `ras_counts` reports its
  sweeps, parallel block solves and inner iterations, and `RAS` takes `max_iterations`, `rtol`,
  `atol` and the balance threshold of Cai and Li, which `LeftPreconditioned` refuses: its
  `init_state` raises an `ArgumentError` for a `RAS` inner with a `balance_threshold`, because a
  skipped sweep returns its input and would read as a zero of `rˡ` at a point that is not a
  root. Its `init_state` likewise raises an `ArgumentError` for a `Newton` with `GMRES` as the
  outer method, because that Newton solves a `NonlinearProblem` and the outer method solves the
  preconditioned residual `rˡ`; a `Newton` with `GMRES` as the inner method is taken. The outer
  method may be a combinator — `Repeat`, `Multiplicative`, `Additive`, `Switch`, `Anderson` or
  `Broyden` — whose members step on `rˡ`, so `LeftPreconditioned(Repeat(Newton(), 2), inner)`
  takes two outer Newton steps per step. With a `RAS` inner method, each member of an `Additive`
  outer method after the first begins with one more sweep at the iterate, counted in `ras_counts`,
  because the RASPEN Jacobian reads the block factors of the latest sweep, which after the previous
  member's trial points belong to a different point. For the same reason, the safeguard of an
  `Additive` and the residual-growth restart of an `Anderson` or a `Broyden`, which return a
  candidate other than the point they evaluated last, sweep again at that candidate. An
  unconverged solve whose outer method is an `Anderson` or a `Broyden`, alone or as a member of a
  combinator, compares and restores the best `rˡ` and reports the global residual norm at the
  iterate it returns. A `Deflated` problem, around a
  `NonlinearProblem` or a `StationarityProblem`, raises an `ArgumentError` at `init_state`,
  because its stopping test reads the deflation factor from a `Newton` state. The standard test set
  gains the column `LeftPreconditioned Picard Backtracking Newton`, 134 cells, so
  `test/verification/standard_reference.csv` holds 1742 (67 problems × 13 columns × 2 element
  types).

- **Reduced-space nonlinear elimination: a whole R2 batch inside the residual of an R5 outer
  Newton (`BatchEliminated`, `BatchSummary`, `batch_summary`, `BatchParams`, `DepositedMoments`).**
  The outer solver steps on the `m`-vector alone, and every evaluation of that residual — the
  Jacobian–vector products of a matrix-free `Newton(; linsolve = GMRES())` included — solves the
  batch of independent inner systems and deposits its moments: the implicit PIC pattern of
  `Chen2011` (pp. 7025, 7033) and the reduced-space elimination of `LanzkronRoseWilkes:1996`, where
  the particle unknowns are never part of the outer iterate.
  `BatchEliminated(outer_F!, inner_prob, Y₀, deposit!, moments; per_system = nothing,
  inner_method = Newton(), inner_options = nothing, inner_atol_cap = 1e-2,
  eliminated_indices = nothing, workgroupsize = 64)` keeps the batch state `Y` in place across
  outer evaluations, so a second evaluation at the same iterate and tolerance reports `0` inner
  iterations for every system, and records at each evaluation the pair `(‖g₁‖, ‖g₂(prev)‖)` in
  `g₁_history` and `g₂_prev_history`, the index set it eliminated in `eliminated_index_log`, and its
  inner counts in `statuses`; `reset_batch!` returns the problem to `Y₀`. `eliminated_indices`
  holds one index for each unknown of the batch, the entries of every system stacked in turn, so
  its default is `1:sum(length, Y₀)` and a set of another length is a `DimensionMismatch`; on
  `make_pic_elimination_problem` it is `N_x .+ (1:2N_p)`. The inner tolerance is
  the adaptive quadratic
  ``\max(2\varepsilon(R_{\text{in}}), R_{\text{in}}(\tfrac{1}{2}\min(c, \|g_2(\text{prev})\|^2)/\sqrt{N_p}))``,
  which satisfies ``\|g_1\| < \|g_2(\text{prev})\|^2`` strictly wherever
  ``\|g_2(\text{prev})\|^2 > 4\varepsilon(R_{\text{in}})\sqrt{N_p}`` and stops at the floor of
  the batch's own precision below it, where no arithmetic in the batch's type
  reaches the quadratic. A batch whose systems did not all converge and whose residual is above the
  coarse ceiling ``32\varepsilon(R_{\text{in}})\sqrt{N_p}`` leaves no residual: the evaluation
  returns `NaN` and the outer solve reports `NONFINITE` rather than stepping on a deposit the
  elimination cannot vouch for. An outer iterate of any length but the field's is a
  `DimensionMismatch`, and a non-finite `Δt` or `inner_atol_cap` an `ArgumentError`. The outer
  `Newton` on a `BatchEliminated` takes `jacobian = nothing`, `AutoForwardDiff()` or a
  `JVPFunction`, and a `GMRES` without a `jvp_eltype`; any other AD back end, and a `jvp_eltype`,
  is an `ArgumentError`. The outer product is a one-sided difference at the step
  ``h = \varepsilon \max(1, \|x\|)/\|v\|`` with the relative step
  ``\varepsilon = \sqrt{\operatorname{eps}(R_{\text{eff}})}`` of the coarser of the two precisions
  (`ChenChaconBarnes:2012`, p. 5384), and a zero direction gives a zero product without a solve;
  the difference is solved at the batch's floor on both sides and restored to the anchor's state
  afterwards, so a `Float32` batch inside a `Float64` outer
  solve converges at the tolerance its accuracy supports and stalls — never a factorisation
  failure — below it: on the 16-node, 64-particle problem of
  `make_pic_elimination_problem(Float32, Float64)` the solve at `2e-4` returns `SUCCESS` with
  ``\|F\| = 3.8 \times 10^{-6}`` in 2 outer steps, and at `1e-10` returns `STALLED` with
  ``\|F\| = 3.6 \times 10^{-7}``. `BatchSummary` reduces a status vector to the global residual
  norm ``\sqrt{\sum_i \|g_i\|^2}``, `all_converged`, `failure_count` and the two iteration counts,
  on the vector's own backend and without scalar indexing; `batch_summary(prob)` reduces the inner
  batch that a `BatchEliminated`'s last outer evaluation solved, and a Jacobian–vector product
  writes its own outcomes to a slot of its own. `BatchParams(shared, per_system)` gives system `i`
  of a batch the pair `(shared, per_system[i])`, for a batch whose systems agree in one parameter
  and differ in another, and `solve_batch!` takes a `workgroupsize` keyword and the options as a
  sixth positional argument.
  `make_pic_elimination_problem(T_in, T_out; N_x = 16, N_p = 64, Δt = 1 // 10)` builds the
  one-dimensional implicit electrostatic PIC test problem after `Chen2011`: one implicit
  Vlasov–Ampère step on ``[0, 2\pi)``, Crank–Nicolson in the particle orbits and backward Euler in
  the field, whose Ampère residual reads the current deposited at the new time level rather than
  the time-centred current of `Chen2011`, with a periodic quadratic B-spline field gather, a
  canonical-order deposit of the current, density, momentum flux and temperature — bit for bit the
  same over 100 evaluations at one field — and the Ampère residual added in the batch's own
  precision, so the `Float32` floor of `F` is a property of `F` and the outer solve stalls on it
  rather than failing.
  `scripts/verify_nonlinear_elimination.jl` runs the six checks of the elimination and prints their
  numbers.

- **GMRES-IR: `GMRESRefinement` refines a `Float64` Newton solve whose factorisation is in
  `Float32` with a GMRES in `Float64` preconditioned by a promoted copy of the same factors, so a
  low-precision factorisation buys the iteration history of the working precision without a
  refactorisation** (the SDD variant of Amestoy et al. 2024, in the five precisions
  `(u_f, u, u_p, u_g, u_r) = (Float32, Float64, Float64, Float64, Float64)`).
  `GMRESRefinement(; η, maxiter, gmres_maxiter = 30, gmres_tol = 1e-6)` is exported, and only it
  builds the type; `Refinement` keeps its fields `(:η, :maxiter)` and its behaviour. The refinement
  of a step is now a chain of three stages, each a remedy of the one before it: the LU-IR passes
  of `Refinement`; where they fail, a left-preconditioned MGS-GMRES in the working precision `T` on
  ``\\hat{U}^{-1}\\hat{L}^{-1}P J \\,\\delta d = \\hat{U}^{-1}\\hat{L}^{-1}P \\, r``, with the
  `gmres_solve!` loop of the matrix-free R5 solver, the cap `min(gmres_maxiter, n)`, and a stop on
  the true residual ``\\|-F(x) - J d\\|_2`` recomputed in `T`: corrections accumulate while it
  misses `gmres_tol ‖F(x)‖` and the cap is not spent, a correction is accepted up to ten times
  that tolerance, and none passes on the Arnoldi estimate of the preconditioned system alone, so
  the same Jacobian takes the same branch whatever the scale of the problem; and where that fails
  too, the refactorisation of the Jacobian in `T`. `SolverStatus` counts each failed stage in
  `step_failures` and records the refactorisation in `promoted`. `promote_lu_factors!` copies the
  packed `L`, `U` and `ipiv` of the `Float32` factor into the working-precision slot and
  factorises nothing, which is what separates this remedy from the refactorisation: the stored
  factor stays in `TF`, and the copy, the preconditioned product and the residual are in `T`. The
  buffers of a solve are readable after it:
  `stored_factors(solver)`, `promoted_factors(solver)`, `preconditioned_buffer(solver)` and
  `linear_residual_buffer(solver)` are exported, and the working-precision slot is left zeroed
  by `init` so a read before the first promotion reads zeros. For a caller:
  `test/nonlinear/gmres_ir.jl` runs the five checks, each written to fail for a wrong
  implementation of the stage it covers, on `Array` in `Float64` and `ComplexF64` and on
  `JLArray`, over a linear fixture whose right-hand side lies along the smallest singular
  vector — the one direction in which a `Float32` solve's relative residual is of order
  `κ eps(Float32)`, so that the chain's three branches are reached at `κ = 1e4`, `5e7` and
  `1e11` — and asserts that a mixed solve allocates nothing after `init`;
  `scripts/gmres_ir_comparison.jl` prints the Newton iteration count and the linear residual of
  both methods at `κ ∈ {1e4, 5e7, 2e8, 5e10}` and recomputes both from the raw output of the
  solves. Gaps: no CUDA or ROCm device run has been made, and Metal has no `Float64` working
  precision, so this variant has no Metal row; a `Newton` whose linear method is `GMRES` takes no
  refinement and a value iterate (`Number` or `StaticArray`) has no Krylov basis, so both keep the
  LU-IR passes and the refactorisation without the middle stage; and the tensor-core markers
  `TF32`, `FP16` and `BF16` select no code path here.

- **A matrix-free Newton–GMRES regime (R5): `GMRES` is a linear-solver method with no factor, so a
  `Newton` with it holds no `n × n` Jacobian and solves a system whose Jacobian only a product can
  give.** `GMRES(; maxiter = 30, restart = nothing, forcing = EisenstatWalkerChoice2(),
  preconditioner = nothing, jvp_eltype = Nothing)` solves ``J M^{-1} u = -F(x)`` and returns
  ``d = M^{-1} u`` to the relative tolerance that the forcing term of the Newton step returns; its
  Krylov basis is preallocated, its Hessenberg matrix, Givens rotations and least-squares
  right-hand side stay on the host, and its loop allocates nothing and indexes no entry of a
  vector, so it runs under `allowscalar(false)` on a `JLArray` and on an `MtlArray`. The package
  exports `GMRES`, `AbstractForcingTerm`, `EisenstatWalkerChoice2`, `EisenstatWalkerChoice1`,
  `FixedForcing`, `JVPFunction`, `refresh!`, `apply_preconditioner!`, `f_calls` and `jvp_calls`.
  The forcing term is Eisenstat and Walker's Choice 2 by default and Choice 1 or a fixed tolerance
  on request, with their safeguard ``\\max(\\eta_k, \\gamma \\eta_{k-1}^\\alpha)`` where
  ``\\gamma \\eta_{k-1}^\\alpha > 0.1``, the cap ``\\eta_{\\max}`` and the floor
  ``2\\varepsilon(R)``; `compute_forcing` is the rule, and its constants are parameters. Choice 1
  reads ``\\|F_{k-1} + J_{k-1} s_{k-1}\\|``, the linear residual of the step taken: after a line
  search on an unrestarted inner solve the workspace records the linear residual of the accepted
  step ``\\alpha d``, from the Arnoldi relation and with no extra product, while a restarted inner
  solve and a `DogLeg` step keep the residual of the GMRES direction. A right
  preconditioner given as `GMRES(; preconditioner = P)` is refreshed by `refresh!(P, prob, x, Fx,
  p)` once per Newton step and applied by `apply_preconditioner!(z, P, v)` before every product,
  and a matrix-free problem supplies its own product as `JVPFunction(jvp!)` in the `jacobian` field
  of `Newton` or through the chunked forward mode that every device array takes; a `Newton` with
  `jacobian = JVPFunction(f)` and a factorising linear method raises an `ArgumentError` at
  construction, because a product gives no matrix to factorise. The step passes
  `InexactStep(η_ach)` to a line search, so each accepted step obeys
  ``\\|F(x + s)\\| \\le [1 - c_1 (1 - \\eta)] \\|F(x)\\|``, and reaching `maxiter` inner iterations
  without meeting the tolerance increments `status.step_failures`. At a breakdown where the
  Jacobian is singular on the Krylov space, `gmres_solve!` reports `converged = false` and the true
  residual, not a converged solve with residual 0.
  `SolverStatus{R}` carries `f_calls::Int16` and `jvp_calls::Int16` in its two alignment holes — its
  sizes stay 36 bytes for `Float32` and 56 for `Float64`, it stays `isbits`, and both counts
  saturate at `typemax(Int16)` — filled in `finish!!` for a `Newton` with `GMRES`, and
  `f_calls(solver)` / `jvp_calls(solver)` return the same numbers. A combinator reports 0 for both
  counts, as `Additive` does: `Anderson`, `Switch`, `Multiplicative` and `Additive` hold no count
  of their own, because their members count only their own steps and `Anderson`'s own evaluations
  are not counted, while `Repeat` reports its member's count, which is exact. The matrix-free
  `DogLeg` runs on
  the Arnoldi relation of an unrestarted `GMRES` (`Pawlowski et al. 2008`, Corollary 2.3), and a
  `Newton` with a restarted one or with a preconditioner under a `DogLeg` raises an
  `ArgumentError`. Under a `DogLeg`, the inner solve of a Newton step stops at `min(maxiter, n)`
  inner iterations, one Arnoldi cycle, and never restarts, so `maxiter > n` cannot make the model
  read a relation that spans more than one cycle. `Newton` takes `forcing` and `preconditioner`
  keywords that configure its `GMRES`. `solve` with a `ForwardDiff.Dual` in `x₀` or `p` and a
  `Newton` with `GMRES` raises an `ArgumentError` before the primal solve, because implicit
  differentiation factorises the Jacobian at the root, which a GMRES solve does not form. For a
  caller: `test/nonlinear/krylov.jl` runs the
  matrix-free solve with no Jacobian and exact `F` and product counts, the forcing terms, the
  inexact backtracking test, the inner cap, the right preconditioner and the matrix-free `DogLeg`,
  the refusal of a dual input, the call counts of the combinators, and Choice 1 reading the linear
  residual of the accepted step, together with the edges of a non-finite residual or product, a zero residual at the start, a zero
  previous residual norm in the forcing term, a happy breakdown, a breakdown on a singular
  operator, `maxiter` above `n`, `n = 1` with a value iterate refused, the element types of the
  product, and a device-compatible array under `allowscalar(false)`, on `Array` in `Float32` and
  `Float64`, and the matrix-free solve and the device-array edge on `JLArray` as well;
  `test/devices/metal_krylov.jl` runs the solve, the inner cap and a
  non-finite start on `MtlArray` in `Float32` under `allowscalar(false)`; and the standard test
  set gains the column `Newton Backtracking GMRES`, whose 134 cells are 115 `SUCCESS`, 13
  `LINESEARCH_FAILED`, 4 `MAXITERS` and 2 `STALLED`, with 18 flagged `unstable` (a `Newton` with
  `GMRES` takes none of the set's direction-perturbed runs, because its step passes no direction
  through `refine!!`, and its flags do not change); no existing cell changes. Gaps: an R5 state holds the mutable Krylov workspace, so it is not `isbits` and there
  is no kernel entry for R5 (R1 and R2 own that); the CUDA and ROCm device runs have not been
  made; and `GMRES(; jvp_eltype)`, which evaluates the product in a lower precision than the
  residual (a defect-correction solve), is provided as a seam, and no measurement of that
  precision trade is part of this change.

- **A `SciMLBase` package extension (`GeometricSolversSciMLBaseExt`) accepts a
  `SciMLBase.NonlinearProblem` in `solve` and `init`, and returns `(x, status)`** (decision 52 of
  the design). `SciMLBase` is a weak dependency (`[compat] SciMLBase = "3.55"`), so the package and
  its main test suite load without it. When `SciMLBase` is loaded,
  `solve(prob::SciMLBase.NonlinearProblem, method::Union{Newton, Picard}; kwargs...)` translates
  `prob` to a native `NonlinearProblem` and returns `(x, status)`, and `init` with the same
  arguments translates `prob` by the same rules and returns a `NonlinearSolver`, so
  `solve!(init(prob, method; kwargs...))` returns what `solve(prob, method; kwargs...)` returns and
  the native `solve!` serves the solver. An out-of-place `f(u, p)` with a `StaticArray` or a
  `Number` `u0` solves in R1; an in-place `f(du, u, p)` with an array `u0` that is not a
  `StaticArray` solves in R3 on a copy of `u0`; an out-of-place `f(u, p)` with such an array `u0`
  solves in R3 through `(y, x, p) -> (y .= f(x, p))` (and the same wrapper for `prob.f.jac`); and
  an in-place `f` with a `StaticArray` or a `Number` `u0`, or a problem with `jac_prototype`,
  `sparsity`, `lb` or `ub` set, raises an `ArgumentError`. `prob.p` reaches `f` and `jac`
  unchanged, `SciMLBase.NullParameters()` included. `prob.kwargs` and the call's keywords merge
  with the call's winning over the closed set `abstol` (`f_abstol`, with `f_reltol = 0` when
  `reltol` is absent), `reltol` (`f_reltol`), `maxiters` (`max_iterations`) and `options`; any
  other keyword raises an `ArgumentError`. `GeometricSolvers.sciml_retcode(code::ReturnCode)`
  (`public`, not exported, with its method in the extension) maps the six `ReturnCode` values to
  `SciMLBase.ReturnCode.Success`, `Stalled`, `MaxIters`, `InternalLinearSolveFailed`, `Unstable`
  and `InternalLineSearchFailed` (`sciml_retcode(status.code)`). `test/sciml/` and
  `.github/workflows/SciML.yml` test the extension in its own environment.

- The empty package skeleton: `Project.toml`, the module and its
  docstring, a test harness with Aqua and a diagnostic JET check, and `test/backends.jl` — the
  array backends a test loops over (`Array`, `JLArray`, and the KernelAbstractions `CPU()`
  backend). `scripts/float16_dot.jl` measures the accuracy of five `Float16` dot-product
  accumulation policies (naive, Neumaier compensated summation, Ogita–Rump–Oishi `Dot2`,
  `Base.TwicePrecision` and a `Float32` accumulator) against a `BigFloat` reference.

- `scripts/spikes/capabilities/run.jl` is a capability census: for each element type (Float16,
  BFloat16, Float32, Float64, ComplexF32, ComplexF64) and dense linear-algebra operation (GEMM,
  `lu!`, `qr!`, `svd!`, `A \ b`, `cholesky`, batched LU), it reports whether the backend array
  supports it — pass, wrong (tolerance: `8 * eps(real(T))` for Float16/BFloat16,
  `100 * eps(real(T))` for others), unsupported, n/a, or the first line of the thrown error
  (tagged with the step: `to device`, `compute`, or `read back`) — and checks
  a KernelAbstractions kernel doing `BFloat16` arithmetic and
  `DifferentiationInterface`'s `jacobian!` with `AutoForwardDiff()` on the backend's native array
  type and on a `JLArray`. Runs on `cpu` and `metal` backends.

- `scripts/spikes/kernel_newton/` measures the R1 design of part E on each backend: a Newton
  iteration on `SVector` systems with no line search, and a partially pivoted LU with `Int32`
  pivots and the analytic Jacobian, in two storage variants (a local `MMatrix` mutated in place,
  and functional updates on an `SMatrix`), against the SimpleNonlinearSolve baseline. One
  KernelAbstractions kernel runs one system per thread and takes the solver as an argument; the CPU
  rows are a threaded host loop over the same code. `run.jl <backend> [variant] [tmode] [n]` writes
  one `ROW` line per backend, variant, `tmode` and `n`, with the seven columns of the design's
  §10.E check 3 and the raw evidence; compile time is measured in a fresh child process for each
  row. `verify.jl <results dir> <card>` re-derives every cell from the raw output and applies the
  band and storage decision rules. The band counts the own R1 variants, `M` and `S`, not the SNS
  baseline; `verify.jl` notes the first n where the CPU loop beats SNS. `verify.jl --self-check`
  tests the band rule against a comparator mutant and against an SNS row that the band must not
  count. `lu_check.jl` checks the pivoting of both LU solves on random matrices that
  pivot. A time cap bounds the throughput cells: before a cell runs, the median time of the cell
  before it projects the cell's wall time, from a warm launch and five timed launches. A cell whose
  projection passes 30 minutes is not run, nor is any larger cell, and it reads
  `not run: time cap`; the 1e4 cell always runs. Each row records `time_cap_s`. A row without it
  comes from a run without the cap, and `verify.jl` keeps a timing past the cap in such a row and
  notes it; in a row with `time_cap_s`, a timing past the cap fails, and so does a timing after a
  time-cap mark. The CPU baseline runs one Julia thread per core (`--threads=auto`): `run.jl cpu`
  stops with an error in a single-threaded Julia, and `verify.jl` fails a CPU row that records one
  thread.

- The core types, all `isbits` so that a kernel can hold them, with every real field in
  `R = real(T)`: `ReturnCode` (one byte: `SUCCESS`, `STALLED`, `MAXITERS`, `SINGULAR`,
  `NONFINITE`, `LINESEARCH_FAILED`); `SolverStatus{R}`, with `step_failures` counting every
  step-rule failure and `promoted` recording a factorisation above its method's precision;
  `StepInfo{R}`, which `GeometricSolvers.record` folds into a status; and `Options{R}`, the
  stopping test only, built by `Options(T; kwargs...)`, which a solve of another element type
  rejects with an `ArgumentError`.
  The default residual test is relative (`f_reltol = √eps(R)`, `f_abstol = 0`), because the
  attainable residual depends on the scale of the problem, and `min_iterations` is `0`, so a
  start that already passes the test takes no step.
- The line searches `Static`, `Backtracking` (Armijo), `Bisection` and `StrongWolfe` are `isbits`
  types running in a KernelAbstractions kernel and on the host, allocating nothing and never
  throwing once built; constructors check parameters and raise `ArgumentError`. Each reports
  through a `ReturnCode` (`SUCCESS`, `STALLED`, `NONFINITE`, `LINESEARCH_FAILED`), not through a
  log. Every step is positive and within the caller's ceiling. `StrongWolfe` reports `SUCCESS`
  only for steps meeting both strong Wolfe conditions. The four method types are exported;
  the function that runs a search is internal; `Quadratic`
  and `BierlaireQuadratic` of SimpleSolvers are not ported.
- `LUFactorization`, `QRFactorization` and `SVDFactorization` carry their factorisation precision
  as a type parameter: `LUFactorization()` for the working type, `LUFactorization(Float32)` for a
  `Float32` factorisation, and the markers `TF32()`, `FP16()`, `BF16()` for vendor tensor cores.
- `LUFactorization` and `QRFactorization` solve a static system. The internal
  `GeometricSolvers.factorize!!(nothing, method, J)` and `GeometricSolvers.ldiv!!(nothing, fac, r)`
  take an `SMatrix` or `MMatrix` and return `isbits` factors and an `SVector` step, so both run
  in a KernelAbstractions kernel, one system per thread, and allocate nothing unless bounds checks
  are forced (`--check-bounds=yes`). LU uses partial pivoting; QR is Householder QR without column
  pivoting, and it is not rank-revealing. A singular matrix does not throw:
  `GeometricSolvers.returncode(fac)` gives `SINGULAR` when `info` holds the first zero pivot (LU)
  or the first zero diagonal entry of `R` (QR). A singular matrix whose `R` has no exact zero gives
  `SUCCESS`, and two equal rows, as a rule, give no exact zero. Two equal rows give `SINGULAR` in
  LU in every element type, also at n = 2 with entries near `floatmax`. The factorisation checks no
  entry for finiteness: a `NaN` gives a non-finite step or `SINGULAR`, and an `Inf` gives what the
  elimination gives, which for a real `Inf` pivot is the finite limit, as in LAPACK. With a
  factorisation precision below the working type, as `LUFactorization(Float32)` for a `Float64`
  system, the matrix is first divided by a power of two that brings its largest entry near 1, which
  is exact, and the factors are in `Float32` (`ComplexF32` for a complex system). A matrix of scale
  `1e-50` or `1e50` therefore factorises and solves to the `Float32` bound, though entries far below
  the largest can still underflow. The right-hand side is scaled by its largest absolute entry
  before the conversion, so a right-hand side of size `1e-40` or `1e40` solves to the `Float32`
  bound too. QR takes its column norm as LAPACK's `nrm2` does, so an entry below `sqrt(floatmin)`
  or above `sqrt(floatmax)` does not give a wrong step. A precision marker such as `TF32()` has no
  method for a static matrix. `StaticArrays` is a new dependency, at 1.9.8 or later.

- `SVDFactorization` on a static matrix: `GeometricSolvers.factorize!!(nothing, SVDFactorization(), J)`
  and `GeometricSolvers.ldiv!!(nothing, fac, r)` return an `isbits` `StaticSVD` and an `SVector`
  step, from a one-sided Jacobi iteration run by one thread per system in a KernelAbstractions
  kernel, and allocate nothing unless bounds checks are forced (`--check-bounds=yes`).
  `GeometricSolvers.singular_values(fac)` gives the singular values of `J`, in non-increasing
  order. A singular value at or below `√n · eps(TF) · σ₁` counts as zero: `rank` counts the
  others, and the solve leaves those directions out, so a rank-deficient matrix gives a finite
  truncated step and never a `NaN`. The matrix is first divided by a power of two, recorded as
  `scale_exponent`, so a subnormal matrix gives finite factors. A sweep that reaches the cap of 30
  sweeps, or a singular value that is not finite, gives `info = 1`, and
  `GeometricSolvers.returncode(fac)` gives `SINGULAR`.

- `jacobi_eigen(A)`, exported, is a cyclic two-sided Jacobi eigensolver for a Hermitian or real
  symmetric static matrix, on the rotations and round-robin ordering of the SVD, with a
  Frobenius-norm pair floor `eps(R) * ‖H‖_F`. The matrix is first divided by a power of two that
  brings its largest `|re|` or `|im|` into `[1, 2)`, and the eigenvalues are multiplied back, so
  a matrix with entries near `floatmax` or in the subnormal range converges, with unitary vectors
  and eigenvalues to working precision wherever they are representable. It returns
  `(values, vectors, status)`: the real eigenvalues, the unitary `vectors` with
  `A = V * Diagonal(values) * V'`, and `status`, which is `SUCCESS`, or `MAXITERS` at the cap of
  30 sweeps. It is `isbits` and allocates nothing unless bounds checks are forced, so it runs in
  a kernel. For a real skew `M`, `jacobi_eigen(im * M)` gives `exp(M)` as
  `real(V * Diagonal(exp.(-im .* values)) * V')`, to working precision. It is a function on a
  matrix and adds no method to `LinearAlgebra.eigen`.

- Internal: the one reduction seam (`norm2`, `rnorm`, `rdot`, each returning `real(T)` on an
  `Array`, a GPU array and an `SVector` in a kernel), and the `ToReal{R}` adaptor, which converts
  every float of a method tree to `R` through `Adapt`.
- `Adapt` is the first runtime dependency. `LAPACK.getrf!(A, ipiv)` with preallocated pivots
  needs Julia 1.11 or later.
- Device runs by hand, as no runner has a CUDA or ROCm GPU: `test/gpu/cuda`, `test/gpu/rocm` and
  `test/gpu/metal` are one environment per vendor, and `test/gpu/runtests.jl <backend>` runs a
  KernelAbstractions kernel on the device in `Float32` and `Float16` (and `Float64` on CUDA and
  ROCm) against a host reference. `test/gpu/README.md` gives the procedure for a run on a machine
  and for pushing its output to a `results/<machine>` branch. The spike environments have no
  vendor package: a GPU run of `scripts/spikes/capabilities/run.jl` stacks `test/gpu/<backend>`
  behind the spike's environment through `JULIA_LOAD_PATH`.

- The test suite follows the shared layout. The test dependencies move from `[extras]` and
  `[targets]` to `test/Project.toml`, with their bounds; `Adapt`, which the tests use directly,
  takes its bound from `Project.toml` alone, and `Documenter` is new. `test/runtests.jl` selects
  its test groups from `ARGS`, and the next entry gives the groups of a run with empty `ARGS`.
  `test/aqua_tests.jl` and `test/jet_tests.jl` are renamed to `test/quality/aqua.jl` and
  `test/quality/jet.jl`, the line-function fixture moves to `test/helpers/linefunctions.jl`, and
  the new `test/quality/doctests.jl`, the one file of the group `doctests`, runs the docstring
  doctests. No file of `test/gpu/` moves.
- A default test run on an Apple-silicon Mac runs the Metal device tests. When `ARGS` is empty,
  `test/runtests.jl` runs the groups that `test/ci-groups.toml` lists, and on an Apple-silicon Mac
  the group `metal` after them. The new `test/devices/metal.jl`, in the `metal` group, includes
  `test/gpu/runtests.jl` and runs its Metal case, the `axpy` kernel in `Float32` and `Float16`;
  `test/gpu/` stays the separate suite for a run by hand, and `test/gpu/README.md` and the header
  of `test/gpu/runtests.jl` say that the Metal case alone has device CI. Where
  `Metal.functional()` is `false`, as inside a sandbox, the file runs no test and records one skip
  (`@test_skip Metal.functional()`), also under `test_args = ["metal"]`. Metal (1.10 or later) is
  a test dependency on every platform; it installs on Linux and Windows, and no default run there
  loads it. A new `Metal` workflow runs the group on GitHub's `macos-15` runner, for the `min` and
  `1` Julia versions, and a step before the tests fails that job where Metal is not functional. Its
  two jobs are required checks.
- The `Adapt` floor is 4.7.3. Metal 1.12, which the test environments take, needs `GPUArrays`
  12.1, and that needs Adapt 4.7.3, so a test environment with `Metal = "1.12"` does not resolve
  with Adapt held below it.
- The element types and array backends a test loops over are named once, in the new
  `test/helpers/matrix.jl`: `REAL_ELTYPES`, `ELTYPES`, `ARRAY_BACKENDS` and `KA_BACKEND`. Every
  test file under `test/base/`, `test/linear/` and `test/globalization/`, and `test/backends.jl`,
  loops over those names instead of writing its own tuple, and the new `test/quality/matrix.jl`
  in the `quality` group fails with `file:line` for a literal tuple or vector of two or more
  element types anywhere under `test/`, outside `test/helpers/` and the separate suite
  `test/gpu/`. No package code changes, and no test file changes what it asserts:
  `test/backends.jl` gains testsets of its own for the named sets, beside the ones it had.
- The R3 Jacobian seam, internal: `GeometricSolvers.prepare_ad(backend, prob, r, x, p)` chooses the
  AD path once, and `jacobian!!(J, prep, prob, x, p)` and `jvp!!(Jv, prep, prob, x, v, p)` dispatch
  on what it returned, so the solver takes no `ad` keyword and makes no runtime choice.
  `AutoForwardDiff()` goes through an own chunked forward mode on every array type, `Array`
  included (`ChunkedForwardDiff`: four `Dual` buffers allocated once, seeded and read back by
  broadcasts, `N` Jacobian columns per residual evaluation), because `DifferentiationInterface`'s
  `jacobian!` raises a scalar-indexing error on an `MtlArray`, a `CuArray` and a `JLArray`. A
  complex iterate with a holomorphic residual is differentiated in its complex argument on that
  path. Any other back end goes through `DifferentiationInterface` on a CPU iterate (`DIJacobian`: a
  prepared `jacobian!` and `pushforward!`, with the parameters wrapped in a `Constant` context on
  every call), and on a device array iterate it raises `ArgumentError` at preparation. For these
  back ends the choice depends on the iterate alone, not on the residual buffer. A non-vector
  iterate raises `ArgumentError` on both paths. A replacement parameter object may be of any type on
  the chunked path; on the `DifferentiationInterface` path a parameter of another type raises
  `DifferentiationInterface.PreparationMismatchError`, which names both types. The chunked mode tags
  its duals with the caller's tag where the caller named one, and with this solver's own otherwise,
  never `Nothing`, so a residual that differentiates inside its own body is not confused. `jvp!!` is
  one pushforward on either path, with exactly one residual evaluation per call. On an `Array` the
  chunked mode agrees exactly with `ForwardDiff.jacobian`, and its `jacobian!!` and `jvp!!` allocate
  nothing, at a chunk size that covers the iterate and at one that does not; the
  `DifferentiationInterface` path is checked against that within a tolerance, and its allocations
  are not measured. An empty iterate writes nothing on either path. `ADTypes`,
  `DifferentiationInterface`, `ForwardDiff` and `GPUArraysCore` are new dependencies.
- `test/gpu/runtests.jl` runs the R3 AD checks on the device as well (`test/gpu/ad.jl`), in
  `Float32`, plus `Float64` on CUDA and ROCm.
- `AutoEnzyme(; mode = Enzyme.set_runtime_activity(Enzyme.Forward))` through
  `DifferentiationInterface` is tested in an environment of its own, `test/enzyme/`, by the new
  `Enzyme` workflow, which is not a required status check: an Enzyme break then fails that job
  alone and blocks no merge. Runtime activity is what a `Constant` parameter context needs from
  Enzyme's forward mode; a plain `AutoEnzyme()` raises `EnzymeRuntimeActivityError`.

- `NonlinearProblem(F)` and `NonlinearProblem(F, J)`, exported, hold the residual `F` of a nonlinear
  system and, optionally, its derivative `J`. A problem holds functions only, with no parameters
  and no iterate, so it is `isbits` when `F` and `J` are, and one problem serves every call that
  passes other parameters. The value method of `residual!!` calls `F(x, p)` for every iterate it is
  handed — an `SVector`, an `MVector`, a `Number`, and an `Array` with the value slot `nothing` —
  because the iterate's type is read nowhere: the dispatch is on the storage slot and on nothing
  else.

- Internal: the storage seam, the functions an algorithm calls on its iterate, its residual, its
  update and its factorisation: `residual!!`, `update_iterate!!`, `map!!`, `mul!!`, `buffer`,
  `factorize!!` and `ldiv!!`. Each has a value method for a `StaticArray` or a `Number` iterate, so
  an algorithm written against them is written once for both storages. A `Number` Jacobian is
  factorised as a `1 × 1` matrix.

- Internal: `jacobian!!` and `jvp!!` for a `StaticVector` or a `Number` iterate. With the
  source `nothing`, `jacobian!!` returns the problem's `J` and `jvp!!` returns `J(x, p) * v`; with
  `AutoForwardDiff()`, `jacobian!!` differentiates the residual with ForwardDiff, and `jvp!!` takes
  one dual evaluation of it. The R1 direction has the element type and the length of the iterate,
  as the line-search slope does: a direction of another element type is a host `MethodError`. The
  ForwardDiff path allocates nothing. A method's own operator is a `JacobianFunction`, which
  `jacobian!!` calls in place of `J`, and `jvp!!` never reads it.

- `Newton`, `Picard`, `NoRefinement` and `solve` (exported), and `solve!!` (`public`), together with
  the internal `init`, `step!!`, `refine!!`, `LineFunction` and `globalize!!`, run the nonlinear
  solver loop in R1 (`StaticVector`, `MVector` or `Number` iterate) on the host and inside a
  KernelAbstractions kernel, one system per thread. `solve(prob, x₀, method, p = nothing; options,
  kwargs...)` adapts `method` to `R = real(eltype(x₀))` through `ToReal{R}()`, builds `state` with
  `init(method_R, prob, x₀, p)`, runs `solve!!(state, prob, x₀, method_R, p, opt)`, and returns
  `(x, status)`. Passing both `options` and keyword tolerances raises `ArgumentError`;
  `solve!!` returns `(x, status, state)`. In R1 `init` returns an `isbits` named tuple
  `(; jacprep, jvpprep)` when `reuse === nothing`, or `(; jacprep, jvpprep, fac, age = Int32(0),
  stalled = false)` when `reuse` is an `Int32`. `LineFunction(prob, x, Fx, d, p, jvpprep)` takes the residual `Fx` at `x` as a positional argument
  and evaluates the merit `φ(lf, α) = norm2(F(x + α*d, p))`, which is always `norm2`, and its
  derivative `φ′(lf, α) = 2 * rdot(F(x + α*d, p), jvp)` by one pushforward (`jvp!!`).
  `globalize!!` dispatches on the line search: `Static(α)` evaluates `F(x + α*d, p)` directly
  without building a `LineFunction`, while `Backtracking`, `Bisection` and `StrongWolfe` build a
  `LineFunction` and call `linesearch`. A step that the search takes returns the residual the
  search evaluated there, so an accepted step costs no second evaluation of `F`. In `linesearch`, `StepKind{R}` accepts
  an `InexactStep{R}` or raw slope `R` only when its element type matches the line search's `R`;
  another real type is a `MethodError`.
  `Newton(; linsolve, globalization, jacobian, refinement, regularization, reuse)` evaluates `J`
  (or reuses `state.fac` while `0 < state.age < reuse` and `!state.stalled`), adds
  `regularization * I` to the diagonal when `regularization > 0`, factorises with `factorize!!`,
  solves `J * s = Fx` with `ldiv!!`, and sets `d₀ = -s` and `d = refine!!(nothing, refinement, ...)`.
  The step kind passed to `globalize!!` is `ExactStep()` on a fresh factorisation when `jacobian` is
  `nothing` or an `AbstractADType`, `regularization` is zero, `factor_eltype(linsolve, T) === T`,
  and `refinement isa NoRefinement`, and `MeasuredSlope()` otherwise. A regularised step
  `d = -(J + μI)⁻¹F` does not satisfy the `-2φ₀` slope of `ExactStep`, so it takes the measured
  one. When a line search returns `LINESEARCH_FAILED`
  with a finite trial merit strictly below `φ₀ = norm2(Fx)`, `globalize!!` accepts the trial point
  and records `LINESEARCH_FAILED` in `step_failures`; otherwise the solver stops with
  `LINESEARCH_FAILED`. A line search along a reused factor that fails without a step is retried
  once, in the same step, from a fresh factor: the iteration count does not grow, the step costs
  one more Jacobian and factorisation, and a solve that stopped with `LINESEARCH_FAILED` after a
  stale step now continues. `Picard(; damping = 1, globalization = Static())` takes `d = -damping * Fx`
  with `MeasuredSlope()`. On `SVector` and `Number` iterates, `solve` allocates zero bytes after
  warmup.

- `DogLeg(; radius = nothing)` (exported), the trust-region globalization of `Newton`:
  `Newton(; globalization = DogLeg())`, with the defaults of Procedure 4.1 of Pawlowski, Simonis,
  Walker and Shadid (2008). Each step evaluates and factorises `J` once and solves for the Newton
  step once; the step is the Newton step inside the radius, else the Cauchy step along `-J' F`
  scaled to the radius when the Cauchy point lies outside it, else the point of the radius on the
  segment between them. `J` is the factorised, regularised matrix, and its adjoint serves a
  complex `T`. A trial is accepted at `pred > 0` and `ared ≥ 10⁻⁴ pred`, with
  `pred = ‖F‖ − ‖F + J s‖` and `ared = ‖F‖ − ‖F(x + s)‖` in unsquared norms; a rejected trial
  shrinks the radius by 0.25 and chooses again on the same curve with no new Jacobian, and a
  rejection at the floor `10⁻⁶` returns `LINESEARCH_FAILED` with the iterate kept. After an
  accepted step other than the whole Newton step, only the residual test can end the solve with
  `SUCCESS`, as after a stall, and the step is not counted as a stall. The radius, in
  `[10⁻⁶, 10¹⁰]`, starts at the first Newton step's norm (the Cauchy length without one), or
  at `2·10⁻⁶` when that norm is below `10⁻⁶`, as Procedure 4.1 has it, unless `radius` gives
  it, and lives in the `Newton` state, `(; jacprep, jvpprep, radius)`. `DogLeg` refuses a `radius`
  that is not positive and finite as given, and stores it clamped to `[10⁻⁶, 10¹⁰]` after each
  conversion. A singular factor or a Newton step whose norm is not finite takes the Cauchy point,
  cut to the radius when it lies outside it. The Cauchy direction is formed from the unit
  residual, `J' (F / ‖F‖)`, so no norm of `J' F` occurs: in `Float32`, a scale of `F` and `J` by
  `10^k`, `k ∈ {−16, −12, −8, 8, 12, 16}`, gives the code and the iteration count of the unscaled
  Rosenbrock, Dennis–Schnabel and cubic problems. Where the Cauchy point is needed and that
  direction is zero or its norm is not finite, or `J` maps it to zero or to a vector whose norm is
  not finite, the step returns `STALLED`; at `F(x) = 0` it returns `SUCCESS` with the iterate kept.
  `Newton` refuses `DogLeg` with `reuse` with an `ArgumentError`, because a reused factor makes the
  model stale. `DogLeg` solves `atan(x)` from 10 and the Dennis–Schnabel system from `(2, 0.5)`,
  where a fixed step diverges or ends `NONFINITE`, and the Rosenbrock system from `(−1.2, 1)`, in
  `Float32` and `Float64`; on the Rosenbrock system a KernelAbstractions kernel gives the host's
  result bit for bit, and a solve allocates nothing. On `x³ − 2x + 2` from 0 it stops with
  `LINESEARCH_FAILED` at `√(2/3)`, the local minimum of `|F|`: the root lies beyond a local maximum
  of `|F|` above `|F(0)|`, so no path along which `|F|` decreases reaches it.

- Internal: R3 dense CPU linear solvers and mixed-precision solve. `GeometricSolvers.dense_factor(m, prob, x, p)`
  pre-allocates `DenseLU`, `DenseQR` or `DenseSVD` for an `AbstractVector` state `x` of element type
  `T = eltype(x)`, with factor precision `TF = factor_eltype(m, T)` and a right-hand-side conversion
  buffer `rhs` when `TF !== T`. On `BlasFloat` (`Float32`, `Float64`, `ComplexF32`,
  `ComplexF64`), `factorize!!` and `ldiv!!` call LAPACK's `getrf!`/`getrs!`, `geqrf!` with
  `ormqr_adj!` and a `BLAS.trsv!` backsolve, and QR-iteration `gesvd!` with rank cutoff
  `√n · eps(real(TF)) · σ₁`, reusing the pre-allocated workspaces without allocation. On other
  `AbstractMatrix` element types (`BigFloat`), `DenseLU` and `DenseQR` use `LinearAlgebra.lu!` (with
  `RowMaximum()` and `check = false`) and `LinearAlgebra.qr!`; `DenseSVD` has no `BigFloat` method.
  In mixed precision (`TF !== T`), `ldiv!!` also scales the right-hand side by its infinity norm
  before converting to the factor precision, and returns zero directly on a zero right-hand side;
  that scaling is the one of Kelley (2023, eqs. 2.17–2.18, *Newton's Method in Three Precisions*).
  The scale `s` of the right-hand side is split as `s = frac · 2^ex` with `frac` in `[0.5, 1)`. The
  step is multiplied by `frac` and then by `2^(ex - e)` in one `ldexp`, so a right-hand side near
  `floatmax(T)` makes the step overflow only where the solution itself does.
  Where the element type of `J` differs from the factor type, `factorize!!` divides `J` by the power
  of two `2^e` that brings its largest `|re|` or `|im|` into `[1, 2)`, as the static factorisation
  does, and `ldiv!!` multiplies the step by `2^-e` in both paths. So a `Float64` or `ComplexF64` `J`
  at a scale where its entries overflow or become subnormal in `TF`, such as `1e39` or `1e-40` for
  `Float32`, solves to the factor precision's bound. Entries far below the largest of `J` can still
  underflow, and an `Inf` in `J` gives a step that is not specified. `LinearAlgebra` is now a
  direct dependency of the package.

- Internal: R3 dense `KernelAbstractions` linear solvers on `AbstractGPUArray`
  (`src/linear/ka/lu.jl` and `src/linear/ka/qr.jl`). For a device vector iterate `x isa
  AbstractGPUArray`, `GeometricSolvers.dense_factor(m, prob, x, p)` builds `DeviceLU` or `DeviceQR` with `Int32` pivot and
  status buffers on the same device (`similar(x, Int32, n)` and `similar(x, Int32, 1)`), and
  `factorize!!` and `ldiv!!` run column-stepped `KernelAbstractions` kernels in place of the host
  `LAPACK` / `LinearAlgebra` methods, with zero host scalar indexing
  (`GPUArraysCore.allowscalar(false)`) and one `Array(status)` readback per `factorize!!` call
  (`0` on `ldiv!!`). Partial-pivoting LU selects its pivot by `abs1(z) = abs(real(z)) +
  abs(imag(z))` (as LAPACK's `ixamax` does) and divides subdiagonal entries through the
  overflow-safe `multiplier(num, den)`. Unpivoted Householder QR scales each subcolumn by its
  largest entry magnitude `amax = maximum(abs, A[k:n, k])` before forming the reflector norm and
  records the first zero diagonal entry of `R` in `info`. The row permutation and `L⁻¹` of LU and
  the application of `Qᴴ` to the right-hand side run in one workgroup kernel, and `U⁻¹` and `R⁻¹`
  in one `ndrange = k - 1` column update per column plus a final diagonal divide; the
  factorisations' column updates are parallel over the trailing matrix. In mixed
  precision (`TF !== T`), `ldiv!!` converts and scales the right-hand side and the step by
  broadcasts without host scalar indexing. The public `solve` reaches these kernels: `init` for
  `Newton` builds its factor from the iterate with `init_linear`, which `dense_factor` also calls,
  so a device vector iterate gives a `DeviceLU` or `DeviceQR`.
  `norm2(a)` and `rdot(a, b)` call `sum` without an `init` keyword (`isempty(a) ? zero(R) :
  R(sum(...))`), so `Array` and `Broadcasted` reductions use Base's pairwise `_mapreduce` rather
  than sequential `mapfoldl_impl`. `scripts/spikes/metal_reductions/run.jl` measures `norm2` and
  `rdot` on `MtlVector{Float32}` at `n = 10⁶, 10⁷, 10⁸` against a `Float64` host reference on
  positive-mean (`rand`) and zero-mean (`randn`) inputs: every relative error stays within the
  `⌈log₂(n)⌉ · eps(Float32)` pairwise tree-reduction bound (`20`, `24` and `27 · eps(Float32)`),
  so no custom `KernelAbstractions` reduction kernel is needed.

- `PerSystem` and `solve_batch!` (exported), together with the internal `GeometricSolvers.parameters`,
  run the R1 nonlinear solver loop across a batch of independent small systems in place on
  `get_backend(X)` through KernelAbstractions, one work-item per system. `PerSystem(data)` wraps an
  indexable collection of per-system parameters so system `i` receives `data[i]`; any parameter
  value not wrapped in `PerSystem` (including a plain `AbstractVector`, `Tuple` or `SVector`) is
  shared unchanged across every system, and `Adapt.@adapt_structure PerSystem` adapts `PerSystem`
  to device arrays.
  `solve_batch!(X, S, prob, method, p = nothing; order = nothing, options = nothing, kwargs...) -> S`
  writes each system's `SolverStatus{R}` into `S[idx]` and returns `S`, raising `ArgumentError`
  when `R !== real(eltype(eltype(X)))`, or when `get_backend(S) != get_backend(X)`: a host `S` with
  a device `X`, or a device `S` with a host `X`, is refused, so no kernel writes a status into a
  host `S`.
  `solve_batch!(X, prob, method, p = nothing; order = nothing, options = nothing, kwargs...)` allocates a
  1-byte-per-system `ReturnCode` buffer on `get_backend(X)`, copies the codes once to the host
  after `synchronize(backend)`, and returns the six outcome counts as a `NamedTuple`
  `(; SUCCESS, STALLED, MAXITERS, SINGULAR, NONFINITE, LINESEARCH_FAILED)`, for which
  `GeometricSolvers.isconverged(counts)` returns `counts.SUCCESS == sum(counts)`. On the host,
  `solve_batch!` adapts `method` with `Adapt.adapt(ToReal{R}(), method)`, converts or constructs
  `Options{R}`, and builds `state₀ = init_state(m, prob, zero(eltype(X)), nothing)` once by value so
  `Newton(; reuse = k)` carries its chord factor across steps inside each work-item. When `order`
  is a permutation of `1:length(X)`, work-item `i` solves system `idx = order[i]`; an `isbits` range
  is passed by value, and a non-`isbits` host `order` vector passed with a device `X` is copied to
  `get_backend(X)` before kernel launch. A length mismatch in `S`, `PerSystem`, or `order` raises
  `DimensionMismatch`. An `order` of the right length that repeats an index or holds one outside
  `1:length(X)` raises `ArgumentError`; the check reads a device `order` on the host, one copy per
  call. Passing both `options` and keyword tolerances also raises `ArgumentError`.
  `scripts/r2_throughput.jl` benchmarks R2 `solve_batch!` (`Newton()` and `Newton(; reuse = 4)`) against
  a threaded CPU R1 loop and reports the R4 crossover dimension `n`.
  `KernelAbstractions` (0.9.15 or later, the first release whose compat admits Adapt 4) is now a
  direct dependency of the package.

- `NonlinearSolver`, `init` and `solve!` (exported), together with `solve`, run `Newton` and
  `Picard` in R3 on an `AbstractVector` iterate (`Array` and device arrays), sharing `solve!!` and
  `step!!` with R1 through the storage seam. `init(prob, x, method, p = nothing; options, kwargs...)`
  adapts `method` to `R = real(eltype(x))` and builds a `NonlinearSolver` holding `prob`, the
  adapted `method`, `Options{R}`, the iterate `x` and the parameters `p` (a copy of `x` when `x` is an
  array, `x` itself when it is a `StaticArray` or a `Number`), and the pre-allocated workspace state,
  without mutating `x`. In R3,
  `Newton` holds its factorisation buffer in `state.fac`
  (`GeometricSolvers.dense_factor(m.linsolve, prob, x, p)`), aliases
  `state.J` to `state.fac.factors` when `!(m.globalization isa DogLeg)` and
  `factor_eltype(m.linsolve, eltype(x)) === eltype(x)`, and allocates a separate `n × n` Jacobian
  buffer `state.J` when `m.globalization isa DogLeg` or the factor and working element types differ.
  `solve!(solver, x, p = solver.p)` resets per-solve scalar state (`age = Int32(0)` and
  `stalled = false` for `Newton` with `reuse`, and `radius = radius₀` for `Newton` with `DogLeg`),
  stores `x` and `p` in `solver.x` and `solver.p`, solves from `x`, and returns `(solver.x, status)`,
  with zero steady-state heap allocations on `Array` once `solver` is built. An `x` whose element
  type or length differs from the template given to `init` raises `ArgumentError` before any
  evaluation. `solve!(solver)` solves with the `x` and `p` held by `solver`, and the solver keeps the
  `p` of `init` in `solver.p`.
  `solve(prob, x₀, method, p = nothing; options, kwargs...)` copies `x₀` when `x₀` is not a
  `StaticArray` or a `Number`, so `x₀` is never mutated.
  The internal storage seam (`src/base/bang.jl`) adds the array methods of `buffer`, `residual!!`,
  `update_iterate!!`, `map!!` and `mul!!`, and the value and array methods of `copy!!`, `scale!!`,
  `axpby!!` and `regularize!!` (which shifts the diagonal in a loop on a `Matrix` so
  bounds-checked runs allocate nothing, and updates `view(J, diagind(J))` by broadcast on any other
  `AbstractMatrix` so device arrays perform no scalar indexing). In `src/ad/`, `jacobian!!` adds its
  `AbstractMatrix` methods for
  `::Nothing` (`prob.J(J, x, p)`) and `JacobianFunction` (`s.f(J, x, p)`), `JacobianMatrixJVP`
  evaluates `prob.J(prep.J, x, p)` and `mul!!(Jv, prep.J, v)` in place for `jvp!!`, and
  `Newton`'s `init` shares one AD preparation between `jacprep` and `jvpprep` when
  `prob.J === nothing` and `m.jacobian` is `nothing` or an `AbstractADType`. With `nothing` it is
  `prepare_ad(AutoForwardDiff(), …)`; with an `AbstractADType` it is `prepare_ad(m.jacobian, …)`,
  which on an array iterate is a `ChunkedForwardDiff` for `AutoForwardDiff()` and a `DIJacobian`
  for another back end (an `ArgumentError` on a device iterate). With an analytic `prob.J`,
  `Newton` and `Picard` `init` build the `JacobianMatrixJVP` (an `n × n` buffer) only when the
  globalization is a searching line search (`Backtracking`, `Bisection` or `StrongWolfe`); under
  `Static`, `DogLeg` or any other globalization the `jvpprep` is `nothing`, because only a
  searching line search calls `jvp!!`. In `StrongWolfe`,
  when `search` returns an earlier trial `αres != αlast` after a later trial overwrote the shared
  residual buffer `Ft`, `merit_and_residual(lf, αres)` refreshes `Ft` before returning so
  `globalize!!` copies the residual at `x + αres * d`; this evaluation of `F` is not counted in
  `evaluations`.

- Internal: R3 device `KernelAbstractions` `SVDFactorization` on `AbstractGPUArray`
  (`src/linear/ka/svd.jl`). For a device vector iterate `x isa AbstractGPUArray`,
  `GeometricSolvers.dense_factor(m::SVDFactorization, prob, x, p)` allocates `fac.work = similar(x, Int32, 1)` (the
  per-sweep rotation-flag buffer) and `fac.rwork = similar(x, real(F), n)` (column norms squared
  during the sweep, and the sorted scaled singular values `σ̂` of `J / 2^e` after it).
  `factorize!!` prescales `J` unconditionally by `2^-e` (`e = matrix_exponent(J)`) into `fac.U`
  through `ldexp2` before initializing `fac.factors` (`V`) to the identity so that
  `J === fac.factors` is safe, and runs up to `JACOBI_MAX_SWEEPS` (`30`) sweeps of the round-robin
  schedule `jacobi_pair` with `m ÷ 2` disjoint parallel column pairs per round (`m = n + isodd(n)`),
  skipping negligible columns (`α <= maximum(fac.rwork) * jacobi_tolerance(n, R)^2` or
  `β <= maximum(fac.rwork) * jacobi_tolerance(n, R)^2`) and nearly orthogonal pairs
  (`abs(γ) <= jacobi_tolerance(n, R) * √(α * β)`) and, once per sweep, reading the scalar
  `maximum(fac.rwork)` (a non-finite value ends the sweep with `info == 1`) and `Array(fac.work)[1]`.
  After convergence, `fac.rwork` (`σ̂`), `fac.U` and `fac.factors` (`V`) are sorted in
  non-increasing order, `fac.S` stores `ldexp2.(σ̂, e)`, columns of `fac.U` with
  `σ̂ⱼ <= jacobi_tolerance(n, R) * σ̂₁` are zeroed, `fac.VT` stores `V'`, and `info` is `0` when the
  sweep converges with finite singular values (including rank-deficient and zero matrices) and `1`
  when the sweep cap is reached or a non-finite entry is present. `ldexp2` and `matrix_exponent`
  operate on the unsigned bit pattern of `Base.IEEEFloat` so that devices with hardware
  flush-to-zero (such as Metal) preserve subnormal entries and singular values. `backsolve!`
  divides by the scaled singular values `fac.rwork` above `jacobi_tolerance(n, R) * fac.rwork[1]` in
  two parallel `KernelAbstractions` kernels with zero host-device scalar indexing
  (`GPUArraysCore.allowscalar(false)`), so a matrix with finite entries and `σ₁ > floatmax(R)` still
  solves to a finite step.

- The standard test set runs in the `verification` group, labelled "Standard test set". It is the
  23 problems of NonlinearProblemLibrary.jl 0.1.8 (Burkardt's `test_nonlin`, after Moré, Garbow
  and Hillstrom), copied into `test/helpers/standard_problems.jl` with every non-integer constant
  in the element type of the iterate, from the starts `u0`, `10 u0` and `100 u0` (67 starts). It
  solves each start with nine columns — `Newton` with `Static`, `Backtracking`, `Bisection`,
  `StrongWolfe` and `DogLeg` on LU, `Newton` with `Backtracking` on QR and on SVD, `Newton` with
  `reuse = 3` and `Backtracking` on LU, and `Picard` with `Backtracking` — in `Float32` and
  `Float64`, with `max_iterations = 200`: 1206 cells. `test/verification/standard.jl` fails when
  a cell's return code differs from the committed table
  `test/verification/standard_reference.csv`, when its iteration count differs by more than 1, or
  when a cell is in only one of the run and the table; it prints the `SUCCESS` cells per column
  and element type. A cell whose outcome round-off decides is flagged `unstable` and checked only
  for its presence and a code other than `ERROR`: the update script runs each cell 20 more times
  (16 for `Picard`), with the start, the residual or the Newton direction moved by 1 to 4 ulps,
  and flags the cell where a run returns another code, an iteration count that differs by more
  than 1, or a final iterate farther than `√eps(T) · max(1, ‖x‖)`. It flags 133 of the 1206
  cells, among them the 42 cells in which the Linux and Windows runners of CI differed from a
  table written on Apple silicon; a cell that a runner moves and the marker leaves is flagged
  `platform` by hand, with the same check. `scripts/standard/README.md` reports the diagnosis:
  round-off amplification, seeded by CPU-dependent OpenBLAS and LAPACK kernels. A change that
  moves a cell regenerates the table with `scripts/standard/update_reference.jl`, so each later
  fix shows its effect as a list of changed cells. The library is no dependency:
  `scripts/standard/check_transcription.jl`, in an environment of its own, checks the copy
  against it.

- Mixed-precision iterative refinement (`Refinement(T = Float64; η = √eps(real(T)), maxiter = 5)`,
  `Refinement(η, maxiter = 5)`, and `GeometricSolvers.refine!!`), factorisation promotion to
  working precision `T` (`GeometricSolvers.promote_linsolve`), and the `QuasiNewton(k; kwargs...)`
  convenience constructor for `Newton(; reuse = k, kwargs...)`.
  `Refinement{R <: Real}` (`η::R`, `maxiter::Int32 ≥ 1`, `0 < η < 1`, `isbits`, adapted by
  `ToReal{R}`) performs up to `maxiter` defect-correction passes in working precision `T` using
  the existing factor `fac`: a step that factorised at `x` multiplies by the regularised Jacobian
  it holds, and a step along a reused factor takes the Jacobian-vector product `jvp!!` at `x`. Each
  pass forms `r = -F(x) - J(x) d` in `T`, solves
  `fac \ r` in `TF` for `δd`, updates `d ← d + δd`, and stops once
  `‖F(x) + J(x) d‖ ≤ max(η, √eps(R)) ‖F(x)‖`. With `regularization = μ > 0`, `J(x)` throughout
  this paragraph stands for `J(x) + μI`, the matrix that the factor solves: `Refinement` refines the
  direction of `(J(x) + μI) d = -F(x)`, and the linear-model residual that a promotion reads uses the
  same matrix. Combining `Refinement` (or `refinement = true`)
  with `AutoFiniteDiff`, bare or inside `AutoSparse`, raises an `ArgumentError` in `init` because
  finite-difference directional derivatives corrupt the defect correction near the
  finite-difference step floor. If a pass does not strictly decrease `‖F(x) + J(x) d‖`
  (`!(r_curr < r_prev)`) or `maxiter` passes finish above the threshold, `refine!!` returns the best
  direction reached with `failed = true`. In `Newton`, a failed refinement on a reused factor
  (`reuse = k`, `age > 0`) first triggers an early refactorisation at the current iterate in the
  factor precision (`age` reset) within the same step, which counts one in `StepInfo.failures`.
  With `TF ≠ T`, the refactored step is refined again, and if that refinement fails, or the
  factorisation fails in `TF`, `Newton` (not with `LevenbergMarquardt`, K57) promotes the
  factorisation to working precision `T` via `promote_linsolve(m.linsolve, T)`
  (`LUFactorization(real(T))` / `QRFactorization(real(T))` / `SVDFactorization(real(T))` /
  `LDLTFactorization(real(T))`), recomputes `d = -J \ F(x)` in `T`, increments `StepInfo.failures`,
  and sets `StepInfo.promoted = true` (sticky in `SolverStatus.promoted`). In R1 (`Fx === nothing`),
  `NewtonState.fac_T` is `nothing` even when `reuse` is set. With `NoRefinement` and any
  globalization but `DogLeg` and `LevenbergMarquardt`, `NewtonState.J` aliases the factor's matrix
  (`fac.factors` when `TF = T`, and `fac_T.factors` with `LUFactorization` when `TF ≠ T`), so
  promotion allocates no extra `n × n` `T` buffer. When `Newton` with `TF ≠ T`
  (not with `LevenbergMarquardt`, K57) makes slow progress (`‖F(x₊)‖ > 0.5 ‖F(x)‖`) on two
  consecutive steps that measured their relative linear-model residual
  `‖F(x) + J(x) d‖ / ‖F(x)‖` and found it above `max(√eps(R), 1e-4)`, it promotes the
  factorisation to `T` with `promoted = true`; every other step returns unchanged, as a step in
  `T` does, so a mixed step keeps going wherever its all-`T` control does, and the precision floor
  of `F` itself is never read.
  `scripts/mixed_refinement_eta.jl` compares pure-`Float64` Newton, `η_J = √eps(Float64)`,
  Kelley's `1e-6`, and Eisenstat–Walker Choice 2 with a `√eps(Float64)` floor on
  `F(x) = A * x .+ 0.5 .* (x .^ 2)` at `N = 16`, `f_abstol = 1e-12`, and
  `κ(J) ∈ (1e2, 1e4, 1e5, 1e6)`.

- `StationarityProblem(S; E = :, U = :, b = nothing)` (and positional `StationarityProblem(S, E, U, b = nothing)`)
  and `LDLTFactorization()`, with `LDLTFactorization(TF)` for a factorisation precision `TF`: solve
  the stationarity condition
  $(\nabla S(x, p))_E + b = 0$ over $u = x_U$ of a scalar action $S$, alongside Bunch–Kaufman
  $\mathrm{LDL}^\top$ / $\mathrm{LDL}^\dagger$ factorisation (`StaticLDLT` in R1, zero-allocation
  LAPACK `sytrf!`/`sytrs!` and `hetrf!`/`hetrs!` with generic fallback `DenseLDLT` in R3 host, and
  `KernelAbstractions` `DeviceLDLT` in R3 device). For an array iterate `StationarityProblem`
  accepts `E` and `U` as `Colon()`, an `SVector{N, <:Integer}`, an `NTuple{N, <:Integer}`, an
  `AbstractUnitRange{<:Integer}`, or a `Vector{Int}`, and for an R1 iterate as `:`, a `Tuple` or an
  `SVector`; it keeps inactive components $x_{\notin U}$ fixed, and solves through `solve`, `init`,
  `solve!` (with keyword `b = nothing`) and `solve_batch!`, which refuse a `ForwardDiff.Dual` in
  the iterate or in `p` with an `ArgumentError`: a `StationarityProblem` has no implicit
  differentiation in this release (K31). `StationarityProblem` and
  `NonlinearProblem` share the supertype `AbstractNonlinearProblem`: `solve!`, `solve!!` and
  `NonlinearSolver` take either, and `init` and `solve` have a method for each problem type. In R1,
  `gradient_hessian!!` evaluates both $(\nabla S)_E + b$ and $(\nabla^2 S)_{E, U}$ in one nested
  `ForwardDiff.Dual` call, and `jvp!!` evaluates $(\nabla^2 S)_{E, U} v$ with one outer directional
  partial. In R3, `ChunkedHessianForwardDiff` provides the automatic differentiation on `Array` and
  on an `AbstractGPUArray` without scalar indexing, and `DIStationarity` the other back ends on CPU
  `Array`.

- `OptimalWeights`, `FixedWeights`, `Additive`, `Multiplicative`, `Repeat` and `Switch` (exported),
  together with the internal `GeometricSolvers.sync_merit`, compose nonlinear step rules (`Newton`,
  `Picard` and any combinator) across R1 (`StaticVector`, `MVector` and `Number`), R2
  (`solve_batch!` on host and device arrays) and R3 (`Array` and `AbstractGPUArray`), with
  `Adapt.@adapt_structure` on every combinator and weight rule. `solve`, `init` and `solve_batch!`
  on a `StationarityProblem` take a combinator method, as they take `Newton` and `Picard`.
  `OptimalWeights(ρ = 1.0)` (`OptimalWeights(; ρ = 1.0)`, requiring finite `ρ > 0`, else
  `ArgumentError`) solves the real-weight (`R = real(T)`) secant least-squares problem
  $\min_{w \in \mathbb{R}^m} \|F(x) + \sum_{i=1}^m w_i (F(x_i) - F(x))\|_2$ from the Gram matrix
  $G_{ij} = \operatorname{Re}\langle \delta F_i, \delta F_j \rangle$ and right-hand side
  $b_i = -\operatorname{Re}\langle \delta F_i, F(x) \rangle$ ($\delta F_i = F(x_i) - F(x)$), up to
  $m = 4$ members (`m > 4` raises `ArgumentError` in `init_state`). In R1, $G$ (`SMatrix{m, m, R}`)
  and $b$ (`SVector{m, R}`) are formed by `rdot` with zero allocations; in R3, $\delta F_i$ are
  stored in `work.ΔF` ($n \times m$), $G = \operatorname{Re}(\Delta F^{\mathrm{H}} \Delta F)$ and
  $b = -\operatorname{Re}(\Delta F^{\mathrm{H}} F(x))$ are formed by `mul!!`, and on a device array
  the small $m \times m$ and $m$ buffers are copied to the host once per step. Under the
  $\sin^2\theta$ rank rule ($\tau_{\sin^2} = 10^{-3}$), for $m = 2$,
  $\sin^2\theta = 1 - (G_{12} / G_{11})(G_{12} / G_{22})$ (and for $m \ge 3$, incremental Cholesky
  ordered by non-decreasing $\|F(x_i)\|$, with ties keeping the lowest member index) drops
  collinear or zero directions ($\sin^2\theta < 10^{-3}$ for $p \ge 1$, or $r_{jj}^2 \le 0$),
  sets `rank_fallback = true` (incrementing `step_failures` by 1), and either solves the 1-weight
  secant step $w_k = b_k / (G_{kk}(1 + \operatorname{eps}(R)))$ along the kept smallest-residual
  candidate ($w_k = 1$ if $G_{kk} = 0$) or solves the kept $p \times p$ system ($p \ge 2$) with
  Tikhonov regularisation $\lambda = \operatorname{eps}(R) \cdot (\operatorname{tr}(G_{\text{kept}})
  / p)$. `FixedWeights(w₁, w₂, ...)` (`FixedWeights((w₁, w₂, ...))`, requiring at least one weight
  and all finite real values, else `ArgumentError`) combines member corrections with fixed real
  weights without a Gram solve or safeguard check.
  `Additive(m₁, m₂, ...; weights = OptimalWeights())` (`fieldcount(M) >= 1` and matching
  `FixedWeights` length, else `ArgumentError`) runs one step of each member from the same
  $(x, F(x))$ (stepping in preallocated per-member copies `(xs[i], Fxs[i])` in R3 so `x` is not
  mutated while members run), and leaves out a member that hard-fails (`SINGULAR`, `NONFINITE`, or
  `LINESEARCH_FAILED` with zero `stepnorm`); its candidate is $(x, F(x))$ at residual norm $\infty$
  and takes weight zero. `OptimalWeights` solves for the weights of the members kept.
  `FixedWeights` rescales the kept weights by $\sum_{i=1}^m w_i / \sum_{i \text{ kept}} w_i$, so
  that they sum to the total of all the weights, and leaves them unchanged when no member fails.
  The step fails, with `stepnorm = 0` and the code of the first member that failed, when every
  member fails or when that rescale factor is not finite or zero (the kept fixed weights sum to
  zero, or the weights sum to zero in total); otherwise it forms $d = \sum_{i=1}^m w_i (x_i - x)$,
  $x_+ = \texttt{update\_iterate!!}(\cdot, x, 1, d)$ and $F_+ = F(x_+, p)$. Under
  `OptimalWeights`, the PETSc safeguard checks whether `!isfinite(‖F(x₊)‖)`,
  $\sum_i |w_i| < 0.1$, or $\|F(x_+)\| > \rho \min_i \|F(x_i)\|$; when triggered, it replaces
  $(x_+, F_+)$ with the candidate $(x_{\text{best}}, F(x_{\text{best}}))$ of smallest residual norm
  (ties to lowest index) and increments `step_failures` by 1, superseding a `rank_fallback` that
  fired on the same step so that one composite fallback is counted once. Under `FixedWeights`, which
  has no safeguard, a non-finite $\|F(x_+)\|$ reports `NONFINITE` instead of `SUCCESS`; the
  `OptimalWeights` safeguard replaces such a trial before it is reported, so only `FixedWeights`
  reaches this.
  `Multiplicative(m₁, m₂, ...)` (`fieldcount(M) >= 1`, else `ArgumentError`) threads $(x, F(x))$
  sequentially through its members in one outer step, calling `sync_merit` before each member step
  so a started line-search member updates its stored baseline merit $\phi(x) = \|F(x)\|_2^2$ to the
  incoming residual without resetting `Newton`'s `FactorAge` (`reuse`) or `DogLeg`'s `TrustRadius`
  (while preserving `NaN` on an un-started state so calling `step!!` without `start!!` fails closed
  with `NONFINITE`), and a hard failure of a member (`SINGULAR`, `NONFINITE`, or
  `LINESEARCH_FAILED` with zero `stepnorm`) ends the outer step with that member's code, keeps the
  iterate that the members before it reached, and reports the outer step norm
  $\|x^{(m)} - x^{(0)}\|$, so a `LINESEARCH_FAILED` after an earlier member moved the iterate is not
  a zero step. `Repeat(method, count)` (`count >= 1`, else `ArgumentError`) runs `count` sub-steps
  of `method` per outer iteration with `sync_merit` between sub-steps, and a hard failure of a
  sub-step ends the outer step with its code, keeps the iterate that the earlier sub-steps reached,
  and reports the outer step norm.
  `Switch(first, second; threshold = 1e-2)` (finite `threshold > 0`, else `ArgumentError`) stores
  `fnorm₀ = NaN` in `init_state` and after `finish!!` (so an un-started `step!!` returns `NONFINITE`
  with `stepnorm = 0`), records `fnorm₀` and `switched = false` in `start!!`, steps `first` while
  $\|F(x)\| > \text{threshold} \cdot \|F(x_0)\|$, and latches `switched = true` permanently to
  `second` once $\|F(x)\| \le \text{threshold} \cdot \|F(x_0)\|$. In `finish!!`, `Additive` resets
  the spectrum diagnostics (`rank = -1`, `nullnorm = NaN`, `gradratio = NaN`), `Multiplicative`
  forwards the diagnostics of the last member in sequence that populated them, `Repeat` forwards
  its inner member's diagnostics, and `Switch` forwards those of the active branch.
  `Additive`, `Multiplicative` and `Repeat` report `STALLED` when every member step (every
  sub-step, for `Repeat`) is `STALLED`, and `SUCCESS` otherwise; a hard failure keeps its own
  code. So `Repeat(m, 1)` and `Multiplicative(m)` stall where `m` does and count toward
  `max_stalls`, and `Switch` passes the code of its active member through unchanged. `solve` with
  a combinator method (`Additive`, `Multiplicative`, `Repeat`, `Switch`) and a `ForwardDiff.Dual` in
  `x₀` or `p` raises an `ArgumentError` before the primal solve, since implicit differentiation
  through a combinator is not implemented (K60); `init`, `solve!` and `solve_batch!` refuse a `Dual`
  input for every method.
- `Anderson` (exported): `Anderson(member, Val(m); c_s = 0.2, κ_bar = nothing,
  restart_factor = 10.0, M_alpha = 25.0, safeguard_cos = nothing, grow_depth = false)`, with the
  convenience forms `Anderson(member, m::Integer = 4; kwargs...)`, which forwards to `Val(Int(m))`,
  and `Anderson(Val(m); damping = 1, kwargs...)` and `Anderson(m::Integer = 4; damping = 1,
  kwargs...)`, which take `Picard(; damping)` as the member, so that `Anderson()` is
  `Anderson(Picard(), Val(4))`, accelerates an inner fixed-point or nonlinear step map
  $g(x) = x_{\mathrm{member}}$ with fixed-point residual $w(x) = x_{\mathrm{member}} - x$ in R1
  ($m \le 4$, `isbits` state on `SVector` and `Number`; the residual may have another type than the
  iterate, so an `MVector` iterate with an `SVector` residual works (K70)), R2 (`solve_batch!`
  kernel), and R3 (no upper bound on `m`, zero heap allocations in `step!!` and `solve!` after
  warm-up on `Array`, and a `JLArray` step with no scalar indexing under `allowscalar(false)`).
  Implements the length filter and Gram–Schmidt angle filter of Pollock and Rebholz (2023,
  10.1137/22M1536741) (`c_s`, `κ_bar`,
  defaulting to `1 / sqrt(eps(R))` per iterate element type via `effective_kappa_bar`), trace-scaled
  Tikhonov regularisation on the Gram normal equations $\Delta W^H \Delta W \gamma = \Delta W^H w_k$,
  extrapolation weight and model-decrease safeguards ($\sum_j |\alpha_j| \le M_\alpha$ over the
  affine weights of the member candidates, exact also after the angle filter drops an interior
  history column (K71), optional `safeguard_cos` and `grow_depth`), automatic history clears on
  residual growth ($\|F\| > \text{restart\_factor} \cdot \text{fnorm\_best}$) or stagnation,
  `StepInfo.failures` counting filter column drops, rejected weights and history restarts,
  `state.current_depth` in `1:m` after every step except one that ends in a hard member failure
  (`SINGULAR`, `NONFINITE`, or `LINESEARCH_FAILED` with no step taken), which leaves it unchanged,
  and best-iterate restoration in `finish!!` when `solve!!` exits with `status.code != SUCCESS` and
  a strictly smaller historical residual norm was recorded. The members of an `Additive`, a
  `Multiplicative` and a `Switch` finish in order, each on the iterate and the residual norm that
  the member before it returned, so such a combinator returns the best iterate that its `Anderson`
  and `Broyden` members recorded, also on an `SVector` iterate, and its status reports the residual
  norm there. It solves a `NonlinearProblem` or a
  `StationarityProblem`, with R1 tested on `SVector` and R3 on `Vector`. An accelerated step reports
  `STALLED` when its member step does and `SUCCESS` otherwise; a fallback or restart step and a hard
  failure keep the member's code. `solve` with `Anderson` and a `ForwardDiff.Dual` in `x₀` or `p`
  raises the same `ArgumentError` as the other combinators, before the primal solve, since implicit
  differentiation through a combinator is not implemented (K60). The method-first
  `solve(prob, method::Anderson, x₀, p, options)` is not provided (K73).
- **`Broyden` multisecant combinator, and the `AndersonHistory` it shares with `Anderson`.**
  `Broyden(member, Val(m); c_s = 0.2, κ_bar = nothing, restart_factor = 10.0, M_alpha = 25.0,
  safeguard_cos = nothing, grow_depth = false)`, with the convenience forms
  `Broyden(member, m::Integer = 4; kwargs...)`, `Broyden(Val(m); damping = 0.5, kwargs...)` and
  `Broyden(m::Integer = 4; damping = 0.5, kwargs...)`. The two forms without a member wrap
  `Picard(; damping)` with damping 0.5 by default, so `Broyden()` wraps a damped `Picard`, whereas
  the default of `Anderson` stays undamped. `Broyden` accelerates an inner iterator with the
  Type-II ("bad") Broyden multisecant update of group size one (Fang & Saad, 2009) by forward
  substitution on the lower-triangular Gram system, `solve_broyden_weights(G, b, kept, p)` in R1
  and `solve_broyden_weights!(γ, G, b, kept, p)` in R3, over the difference history that `Anderson`
  stores (`push_history!!`, `step_multisecant!!`). That history is an `AndersonHistory`, reached as
  `state.history`; the type is documented but not exported, so outside the package it is
  `GeometricSolvers.AndersonHistory`. `Broyden` shares the length and angle filters, the
  safeguards, the restarts and the `Union{..., Broyden}` implicit-differentiation and
  `LeastSquaresProblem` refusals with `Anderson`.
  `STANDARD_COLUMNS` in `test/helpers/standard_cells.jl` gains the 12th column
  `"Broyden" => Broyden()`, and `test/verification/standard_reference.csv` grows by 134 cells to
  1608 (67 problems × 12 columns × 2 element types). The `Broyden()` column ends 27 `SUCCESS`, 12
  `MAXITERS` and 95 `NONFINITE` of its 134 cells; with an undamped `Picard` member the same column
  ended 26, 10 and 98, and the undamped `Picard()` member alone ends 106 `NONFINITE`, so the
  `NONFINITE` cells come from the member and not from the Broyden update.

- `Reparametrized(prob, g, ∂g = nothing; covariant = prob isa StationarityProblem,
  curvature = true)` and `ReparametrizedSolver` (exported) solve a `NonlinearProblem` or
  `StationarityProblem` in chart coordinates `x = g(y, p)` and return `(x* = g(y*, p), status)`
  in the original coordinates from `solve` and `init` / `solve!` (`solve!!` returns
  `(x*, status, state)`), with `solve_batch!` writing each system's `x*` into the batch, and
  leave `update_iterate!!` untouched. In R1 (`StaticVector` or `Number`), `g(y, p)` returns
  `x` and `∂g(y, p)` returns `G = ∂g/∂y`; in R3 (`AbstractVector`), `g!(x, y, p)` writes into
  `x` and `∂g!(G, y, p)` writes into `G`, and when `∂g === nothing`, `G(y, p) = ∂g/∂y` is
  computed by tagged ForwardDiff in R1 and chunked forward-mode AD in R3. With
  `covariant = false` (default for `NonlinearProblem`), the transformed residual and Jacobian
  are `F̃(y, p) = F(g(y, p), p)` and `J̃(y, p) = J(g(y, p), p) G(y, p)`. With `covariant = true`
  (default for `StationarityProblem`), the residual is pulled back as
  `F̃(y, p) = transpose(G(y, p)) F(g(y, p), p)`, and the Jacobian is
  `J̃(y, p) = transpose(G) J G + (∂Gᵀ/∂y) F(g(y, p), p)` when `curvature = true` or
  `transpose(G) J G` when `curvature = false`. A `StationarityProblem` needs `U = :` or `U = 1:n`
  in order, where `n` is the chart dimension, and `E = :` or a permutation of `1:n`; `init`,
  `solve`, `solve_batch!` and `prepare_ad` raise an `ArgumentError` for any other index set. For
  an R1 iterate the index sets are `:`, a tuple or an `SVector`, as for a `StationarityProblem`
  without a chart, so a range such as `E = U = 1:2` raises an `ArgumentError` there.

- `Deflated(prob, roots; power = 2, shift = 1)` (exported) wraps a `NonlinearProblem` or a
  `StationarityProblem` in a shifted norm deflation of the given roots (Farrell, Birkisson and
  Funke 2015), so that, for `power > 1/2`, the known simple roots repel the full steps of `Newton`
  started from the same `x₀`, in R1, R2 and R3 alike. A known root that is not simple, or a simple
  one under a line search, can still attract the solve, and deflation guarantees neither that
  another root exists nor that the solve reaches one, so the caller reads the returned status and
  compares the solution with the known roots. The residual is `M(x) F(x)` with `M(x) = prod_i
  (norm(x - r_i)^(-power) + shift)`, the deflated Jacobian is the product-rule exact `M(x) J(x) +
  F(x) transpose(grad M(x))`, and `jvp!!` reads the same two terms, so no new linear method and no
  factorisation type is needed; the `Number`, `SVector`, `Array` and `JLArray` storages all run,
  with an `isbits` R1 wrapper and `0` allocations per solve in R1 and after `init` in R3. `power`
  and `shift` are stored in `float(real(eltype(first(roots))))`, so `Float32` roots give an
  all-`Float32` product; a solve needs an iterate of that element type, real, as long as every root,
  with number roots for a number iterate and, for an array iterate, roots that are arrays of the
  iterate's own type, and a root with a non-finite entry, a root set of mixed element type, a root
  set of numbers and vectors mixed, a `power` that is not finite and greater than `1/2` (at or below
  `1/2` a deflated solve can return `SUCCESS` at a known simple root under full steps), a `shift`
  that is not finite and positive, an empty root set, or an inner problem that is neither a
  `NonlinearProblem` nor a `StationarityProblem` raises an `ArgumentError` at construction, while a
  `solve_batch!` whose kernel would take a non-`isbits`
  wrapper by value — the `AbstractVector` root storage of an R3 iterate, for one — raises one at
  the call. A solve on an array iterate raises an `ArgumentError` too when a root is on another
  back end than the iterate — a host `Array` root with a `JLArray` or `MtlArray` iterate, a device
  root with a host iterate — or when a root is a static array, because the deflation broadcasts
  `x .- r` on the iterate's back end; a wrapped `StationarityProblem` is checked the same way, its
  full-state roots against the start. `solve`, `init` and both forms of `solve_batch!` on a
  `Deflated` also raise an `ArgumentError` for a `Newton` whose `jacobian` is a callable, because
  that callable is the Jacobian of the inner residual `F` and `Newton` would step with it as the
  deflated Jacobian; an analytic Jacobian of `F` goes into the wrapped `NonlinearProblem` as its
  `J`, and `Newton(jacobian = <AD backend>)` is accepted.
  The Newton steps and the line search of a `Deflated` solve take the deflated residual
  `M(x) F(x)`, but the residual test of `Options` reads the inner residual: `status.fnorm` is
  `norm(F(x))`, `f_abstol` bounds it, and `f_reltol` is relative to `norm(F(x₀))`, so a deflated
  root meets the same tolerance as a solve of the inner problem. The cubic `x^3 - x` with the root
  `0` deflated, solved from `x₀ = 0.1` with default options, ends at `abs(F) = 0.0`. The base loop
  `solve!!` reaches this through an internal hook, `converged_status(state, prob, x, status)`,
  which returns `status` by default and is not exported.
  At a deflated root the factor `M` is `Inf`, so a solve from `x₀ = rᵢ` returns `NONFINITE` at `0`
  iterations with `x == x₀` instead of `SUCCESS` at a known root, a factor that overflows does the
  same, and the gradient is evaluated unit-scaled so that a point at `norm(x - rᵢ) = 1e-100` keeps
  finite entries with no `NaN`. A wrapped `StationarityProblem` iterates on its unknowns and takes
  full states as its roots, so the distance is that of `x_U`.
  `solve` on a `Deflated(NonlinearProblem)` with a `ForwardDiff.Dual` in `x₀` or `p`
  differentiates the undeflated inner problem implicitly at the root it found, and a
  `Deflated(StationarityProblem)` refuses a dual with an `ArgumentError`, as the problem itself
  does. `solve_batch!` solves every system of a batch under one `Deflated`, in both forms for a
  `NonlinearProblem` and in both forms for a wrapped `StationarityProblem`, whose per-system datum
  comes from `b`, shared or `PerSystem`, or from the problem's own; `init` and `solve!` serve R1
  and R3, and the keyword datum `b` of an `init`, a `solve` or a `solve!` reaches a wrapped
  `StationarityProblem`.
