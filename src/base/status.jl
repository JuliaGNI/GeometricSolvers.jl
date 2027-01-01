"""
    SolverStatus{R <: Real}

The result of a solve. It is `isbits`, so a kernel can write one per system, and every real field
is in `R = real(T)` for the element type `T` of the iterate.

# Fields

- `code::ReturnCode`: why the solve ended.
- `f_calls::Int16`: the evaluations of the residual `F` of the solve, saturated at
  `typemax(Int16)`; `0` for a method that keeps no count. A `Newton` with a matrix-free linear
  method ([`matrix_free`](@ref)) keeps the count, and so does a [`Repeat`](@ref) of it. The other
  combinators keep none and report `0`: the members of a step-level combinator count only their
  own steps, and [`Fallback`](@ref) does not add the counts of the solves of its members.
- `iterations::Int32`: the number of steps taken; for a solve that returns the start point of a
  step it discards, the steps that reached that point.
- `fnorm::R`: ``\\|F(x)\\|`` at return.
- `stepnorm::R`: ``\\|Δx\\|`` of the last step; for a solve that returns the start point of a
  step it discards, that of the step that reached that point.
- `step_failures::Int32`: every step-rule failure of the solve, such as a failed line search, in
  one count.
- `promoted::Bool`: a factorisation ran in a higher precision than the factorisation precision
  of its method, after a stall or as a vendor fallback.
- `stationary::Bool`: the solve converged by the stationarity test rather than the residual test.
- `jvp_calls::Int16`: the Jacobian–vector products of the solve, saturated at
  `typemax(Int16)`; `0` for a method that keeps no count, the same methods as for `f_calls`.
- `rank::Int32`: the numerical rank of the last fresh factorisation where it is an SVD factor
  with `info == 0`, else `Int32(-1)`: no factorisation, an LU or QR factor, or a failed SVD
  factor.
- `nullnorm::R`: ``\\|(I - U_r U_r^H) F(x_k)\\|`` at the iterate ``x_k`` of the last fresh
  factorisation, with ``U_r`` the first `rank` columns of ``U``, where `rank` is not
  `Int32(-1)`, else `R(NaN)`.
- `gradratio::R`: ``\\|J(x_k)^H F(x_k)\\| / (\\|J(x_k)\\|_F \\|F(x_k)\\|)`` at the iterate
  ``x_k`` of the last fresh factorisation, `zero(R)` when ``\\|J(x_k)\\|_F = 0`` or
  ``\\|F(x_k)\\| = 0``, or `R(NaN)` when no Jacobian was factorised.
- `rate::R`: the rate ``θ_k = \\|Δ_k\\| / \\|Δ_{k-1}\\|`` of the last step ``Δ_k`` against the
  step before it, which the rate test of [`Options`](@ref) reads; `R(NaN)` after 0 or 1 steps and
  after a step that followed a step of zero norm.
- `contracted::Bool`: the solve converged by the rate test of [`Options`](@ref).
- `reused::Bool`: the last step of a [`Newton`](@ref) solve with `reuse = k` stepped along a
  factor that an earlier step factorised, of this solve or, with `keep_factor = true`, of an
  earlier one; for a `GMRES` with a preconditioner, along a preconditioner that an earlier step
  refreshed.

The three numbers are those of the last fresh factorisation (``x_k``), not of the iterate
``x`` at return, and a solve that steps only along a factor kept with `keep_factor = true`
reports the `rank` of that factor and `NaN` for the other two; a solve of a
[`LeastSquaresProblem`](@ref) that ends on the stationarity test has
factorised afresh at the iterate it returns, so its numbers are that iterate's. Where such a solve
returns the start point of a step it discards, the numbers are those of the factorisation at that
point, the iterate at return, and not those of the later re-measure at the end of the step.
With `regularization = μ ≠ 0`, `rank` and `nullnorm` are those of the
factored matrix ``J(x_k) + μ I`` and `gradratio` is that of ``J(x_k)``, so the classification
below holds for `μ = 0` only. Under [`PseudoTransient`](@ref) the factored matrix is
``J(x_k) + (μ + 1/δ_k) M`` with its `mass` ``M``, and the classification does not hold. For a
[`Newton`](@ref) solve with any other globalization and `n ≥ 2` (for `n = 1`, any
nonzero scalar Jacobian has `gradratio == 1`, and `rank == 1` with an SVD factor), they
classify the outcome and a `STALLED` or
`MAXITERS` return: a consistent rank-deficient system that converged has a small residual
(`fnorm` small) and nothing outside the range (`rank < n`, `nullnorm ≈ 0`); a least-squares
point with no root has a ratio near zero (`gradratio ≈ 0`, `fnorm > 0`) and the residual
outside the range (``\\text{nullnorm} \\approx \\|F(x_k)\\| > 0``, and `rank < n` for a square
system; a [`LeastSquaresProblem`](@ref) with more residuals than unknowns can have full rank
there); a stall in
nearly singular directions has the residual inside the range (`nullnorm ≈ 0`) at a fine SVD
cutoff and outside it (`rank < n`, ``\\text{nullnorm} \\approx \\|F(x_k)\\|``) at a coarse
cutoff; and an in-range stall from conditioning or step acceptance has `gradratio` bounded
away from zero and `nullnorm ≈ 0`.

The predicates `GeometricSolvers.isconverged` and `GeometricSolvers.isstalled` read the code. They
are not exported, because they are generic names that a package doing `using GeometricSolvers`
may want for itself.
"""
struct SolverStatus{R <: Real}
    code::ReturnCode
    f_calls::Int16
    iterations::Int32
    fnorm::R
    stepnorm::R
    step_failures::Int32
    promoted::Bool
    stationary::Bool
    jvp_calls::Int16
    rank::Int32
    nullnorm::R
    gradratio::R
    rate::R
    contracted::Bool
    reused::Bool
end

# The fields up to `gradratio`, with no rate, not contracted and not reused.
@inline function SolverStatus{R}(
        code::ReturnCode, f_calls::Int16, iterations::Int32, fnorm::R, stepnorm::R,
        step_failures::Int32, promoted::Bool, stationary::Bool, jvp_calls::Int16,
        rank::Int32, nullnorm::R, gradratio::R) where {R <: Real}
    return SolverStatus{R}(
        code, f_calls, iterations, fnorm, stepnorm, step_failures, promoted, stationary,
        jvp_calls, rank, nullnorm, gradratio, R(NaN), false, false)
end

"""
    sat16(n)

The saturated count that a call count occupies in a [`SolverStatus`](@ref): `n` clipped to
`0:typemax(Int16)`, so that a long solve reports its count without overflowing the field.
"""
@inline sat16(n::Integer) = Int16(clamp(n, 0, typemax(Int16)))

@inline function SolverStatus{R}(
        code::ReturnCode, iterations::Int32, fnorm::R, stepnorm::R,
        step_failures::Int32, promoted::Bool,
        stationary::Bool, rank::Int32, nullnorm::R, gradratio::R) where {R <: Real}
    return SolverStatus{R}(
        code, Int16(0), iterations, fnorm, stepnorm, step_failures, promoted, stationary,
        Int16(0), rank, nullnorm, gradratio)
end

@inline function SolverStatus{R}(
        code::ReturnCode, iterations::Int32, fnorm::R, stepnorm::R,
        step_failures::Int32, promoted::Bool,
        rank::Int32, nullnorm::R, gradratio::R) where {R <: Real}
    return SolverStatus{R}(
        code, Int16(0), iterations, fnorm, stepnorm, step_failures, promoted, false,
        Int16(0), rank, nullnorm, gradratio)
end

@inline function SolverStatus{R}(
        code::ReturnCode, iterations::Int32, fnorm::R, stepnorm::R,
        step_failures::Int32, promoted::Bool, stationary::Bool) where {R <: Real}
    return SolverStatus{R}(
        code, Int16(0), iterations, fnorm, stepnorm, step_failures, promoted, stationary,
        Int16(0), Int32(-1), R(NaN), R(NaN))
end

@inline function SolverStatus{R}(
        code::ReturnCode, iterations::Int32, fnorm::R, stepnorm::R,
        step_failures::Int32, promoted::Bool) where {R <: Real}
    return SolverStatus{R}(
        code, Int16(0), iterations, fnorm, stepnorm, step_failures, promoted, false,
        Int16(0), Int32(-1), R(NaN), R(NaN))
end

"""
    with_calls(status::SolverStatus, f_calls, jvp_calls)

`status` with its residual and Jacobian–vector call counts replaced by `f_calls` and
`jvp_calls`, saturated to the `Int16` of their fields.
"""
@inline function with_calls(status::SolverStatus{R}, f_calls::Integer,
        jvp_calls::Integer) where {R}
    return SolverStatus{R}(
        status.code, sat16(f_calls), status.iterations, status.fnorm, status.stepnorm,
        status.step_failures, status.promoted, status.stationary, sat16(jvp_calls),
        status.rank, status.nullnorm, status.gradratio, status.rate, status.contracted,
        status.reused)
end

"""
    stopping_test(status::SolverStatus)

Name the stopping test that ended a converged solve: `:stationarity` when `status.stationary`
is set, `:contraction` when `status.contracted` is set, `:residual` when the solve converged by
the residual test or, in a solve of an [`IntervalNonlinearProblem`](@ref), by the width stop of
the bracket, and `:none` when the solve did not converge.
"""
@inline function stopping_test(status::SolverStatus)
    isconverged(status) || return :none
    status.stationary && return :stationarity
    return status.contracted ? :contraction : :residual
end

"""
    StepInfo{R <: Real}

The result of one step, which [`record`](@ref) folds into a [`SolverStatus`](@ref).

# Fields

- `code::ReturnCode`: the outcome of the step.
- `fnorm::R`: ``\\|F(x₊)\\|`` at the new iterate, so that the loop needs no second reduction and,
  on a device, no second synchronisation.
- `stepnorm::R`: ``\\|x₊ - x\\|``.
- `failures::Int32`: the step-rule failures inside this step, those of its members included.
- `promoted::Bool`: the step factorised in a higher precision than its method's.
- `limited::Bool`: the step was accepted, but a trust-region radius truncated it or a damping
  above its initial value shortened it, so its norm is set by the radius or the damping and does
  not measure the distance to a root.
- `shortened::Bool`: a line search, a [`NaturalMonotonicity`](@ref) damping or a
  [`BlockFilter`](@ref) accepted a step length below the full step `α = 1`, so the ratio of
  its norm to that of the step before it measures the line search or the damping,
  not a contraction. The rate test of [`Options`](@ref) skips such a step, and the step test reads
  it. The form with the first six fields sets it to `false`.
"""
struct StepInfo{R <: Real}
    code::ReturnCode
    fnorm::R
    stepnorm::R
    failures::Int32
    promoted::Bool
    limited::Bool
    shortened::Bool
end

# The fields up to `limited`, for a step that is not `shortened`.
@inline function StepInfo{R}(
        code, fnorm, stepnorm, failures, promoted, limited) where {R <: Real}
    return StepInfo{R}(code, fnorm, stepnorm, failures, promoted, limited, false)
end

"""
    record(status::SolverStatus{R}, info::StepInfo{R})

Fold the result of one step into the status: count the iteration, take the code and the norms of
the step, add its failures, keep `promoted` once it is set, measure the rate
`info.stepnorm / status.stepnorm` of the step against the step before it (`NaN` where that step
has zero norm, which the start of a solve has), and preserve `stationary`, `rank`, `nullnorm`,
`gradratio`, `contracted` and `reused`.
"""
function record(status::SolverStatus{R}, info::StepInfo{R}) where {R}
    rate = status.stepnorm > zero(R) ? info.stepnorm / status.stepnorm : R(NaN)
    SolverStatus{R}(info.code,
        status.f_calls,
        status.iterations + one(Int32),
        info.fnorm,
        info.stepnorm,
        status.step_failures + info.failures,
        status.promoted | info.promoted,
        status.stationary,
        status.jvp_calls,
        status.rank,
        status.nullnorm,
        status.gradratio,
        rate,
        status.contracted,
        status.reused)
end

# The counts of a batch of nonlinear solves, one per code that such a solve returns: every code
# but `NOBRACKET`, which only an interval solve returns.
const ReturnCodeCounts = NamedTuple{
    (:SUCCESS, :STALLED, :MAXITERS, :SINGULAR, :NONFINITE, :LINESEARCH_FAILED),
    NTuple{6, Int}
}

"""
    isconverged(status::SolverStatus)
    isconverged(counts::NamedTuple{(:SUCCESS, :STALLED, :MAXITERS, :SINGULAR, :NONFINITE, :LINESEARCH_FAILED)})

Whether the solve ended with `SUCCESS`, or whether every system in a batch return-code count
summary ended with `SUCCESS` (`counts.SUCCESS == sum(counts)`).
"""
isconverged(status::SolverStatus) = status.code == SUCCESS
isconverged(counts::ReturnCodeCounts) = counts.SUCCESS == sum(counts)

"""
    isstalled(status::SolverStatus)

Whether the solve ended with `STALLED`.
"""
isstalled(status::SolverStatus) = status.code == STALLED
