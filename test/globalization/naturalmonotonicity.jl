# `NaturalMonotonicity`, the damping of a `Newton` step in the norm of the simplified correction
# `d̄ = -J(x)⁻¹ F(x + α d)`: the method type and its adaptation, one step and the prediction of the
# next one against a `BigFloat` evaluation of the formulas, the invariance under a scaling of the
# equations, the codes at the edges of a step, convergence from distant starts, the refused
# combinations, and the regimes with their allocations and inference.

using Adapt: Adapt
using GPUArraysCore: GPUArraysCore
using JET: JET, @test_opt
using JLArrays: JLArray
using LinearAlgebra: Diagonal, diagind, mul!, norm
using SparseArrays: nonzeros, sparse
using Sparspak: Sparspak
using StaticArrays: SMatrix, SVector
using Test

using GeometricSolvers
using GeometricSolvers: LineSearch, ToReal, init_state, primal_residual!!, residual_buffer,
                        rnorm, solve!!, start!!, step!!

include("../helpers/matrix.jl")
include("../helpers/jet.jl")

GPUArraysCore.allowscalar(false)

# A `Newton` with a `NaturalMonotonicity` of the keywords `λ_min`, `θ_max` and `maxiter`.
function natural(; λ_min = 1e-4, θ_max = 0.5, maxiter = 20, kwargs...)
    Newton(; globalization = NaturalMonotonicity(; λ_min, θ_max, maxiter), kwargs...)
end

# The adapted method, the started state and the residual of a solve from `x₀`.
function started(prob, x₀, p, m)
    m = Adapt.adapt(ToReal{real(eltype(x₀))}(), m)
    state = init_state(m, prob, x₀, p)
    Fx = primal_residual!!(residual_buffer(state), prob, x₀, p)
    return m, start!!(state, m, prob, x₀, Fx, p, rnorm(Fx)), Fx
end

# The iterates, as vectors, and the `StepInfo`s of `n` steps from `x₀`.
function run_steps(prob, x₀, p, m, n)
    x = x₀ isa Union{Number, SVector} ? x₀ : copy(x₀)
    m, state, Fx = started(prob, x, p, m)
    return map(1:n) do _
        x, Fx, state, info = step!!(state, m, prob, x, Fx, p)
        (; x = x isa Number ? [x] : Vector(x), info)
    end
end

# One step from `x₀`: the iterate, its residual, the state and the `StepInfo`.
function one_step(prob, x₀, p, m)
    m, state, Fx = started(prob, x₀, p, m)
    return step!!(state, m, prob, x₀, Fx, p)
end

# A scalar problem that records each point at which `F` is evaluated.
function recorded(F, J, ::Type{R}) where {R}
    xs = R[]
    return NonlinearProblem((x, p) -> (push!(xs, x); F(x)), (x, p) -> J(x)), xs
end

# A scalar problem with `J = s`, whose residual takes the values `vals` in the order of its
# evaluations, and the count of them: each trial of a step then has a chosen correction.
function scripted(vals::Vector{R}, s = one(R)) where {R}
    n = Ref(0)
    return NonlinearProblem((x, p) -> (n[] += 1; vals[n[]]), (x, p) -> s), n
end

# One step of the method in `BigFloat`, from the definitions: the trial points, the accepted
# damping, its estimate `h` and the norm of the direction. `h₀ = 0` gives the first step of a solve.
function reference_step(F, J, x, h₀; λ_min, θ_max = big(0.5))
    d = -(J(x) \ F(x))
    nd = norm(d)
    α = iszero(h₀) ? one(BigFloat) : clamp(1 / h₀, λ_min, one(BigFloat))
    points = [x + α * d]
    while true
        d̄ = -(J(x) \ F(last(points)))
        h = 2 * norm(d̄ - (1 - α) * d) / (α^2 * nd)
        norm(d̄) / nd ≤ 1 - (1 - θ_max) * α && return (; points, α, h, nd)
        α = max(λ_min, clamp(1 / h, α / 10, α / 2))
        push!(points, x + α * d)
    end
end

atan_J(x) = 1 / (1 + x^2)

# The Rosenbrock system, the system `(x₁² + x₂² - 2, exp(x₁ - 1) + x₂³ - 2)` and the gradient of
# the Rosenbrock function, each with the root `(1, 1)`, as values and in place without scalar
# indexing. A matrix `p` scales the equations.
rosen_f(x) = SVector(10 * (x[2] - x[1]^2), 1 - x[1])
rosen_j(x) = SMatrix{2, 2}(-20 * x[1], -one(x[1]), 10 * one(x[1]), zero(x[1]))
exp_f(x) = SVector(x[1]^2 + x[2]^2 - 2, exp(x[1] - 1) + x[2]^3 - 2)
exp_j(x) = SMatrix{2, 2}(2 * x[1], exp(x[1] - 1), 2 * x[2], 3 * x[2]^2)
function valley_f(x)
    SVector(-400 * x[1] * (x[2] - x[1]^2) - 2 * (1 - x[1]), 200 * (x[2] - x[1]^2))
end

function rosen_f!(y, x, p)
    a, b = view(x, 1:1), view(x, 2:2)
    view(y, 1:1) .= 10 .* (b .- a .^ 2)
    view(y, 2:2) .= 1 .- a
    return y
end
function rosen_j!(J, x, p)
    fill!(J, 0)
    view(J, 1:1, 1:1) .= -20 .* view(x, 1:1)
    view(J, 2:2, 1:1) .= -1
    view(J, 1:1, 2:2) .= 10
    return J
end
function rosen_sparse_j!(J, x, p)
    nz = nonzeros(J)
    nz[1], nz[2], nz[3] = -20 * x[1], -1, 10
    return J
end
function exp_f!(y, x, p)
    a, b = view(x, 1:1), view(x, 2:2)
    view(y, 1:1) .= a .^ 2 .+ b .^ 2 .- 2
    view(y, 2:2) .= exp.(a .- 1) .+ b .^ 3 .- 2
    return y
end
function valley_f!(y, x, p)
    a, b = view(x, 1:1), view(x, 2:2)
    view(y, 1:1) .= -400 .* a .* (b .- a .^ 2) .- 2 .* (1 .- a)
    view(y, 2:2) .= 200 .* (b .- a .^ 2)
    return y
end

scaled(f, j) = NonlinearProblem((x, D) -> D * f(x), (x, D) -> D * j(x))
const ROSEN = NonlinearProblem((x, p) -> rosen_f(x), (x, p) -> rosen_j(x))
const ROSEN! = NonlinearProblem(rosen_f!, rosen_j!)

# A problem with the symmetric positive definite Jacobian `A + 3 Diagonal(x²)` and the root
# `(1, 1)`, and the problem `F = A atan.(x .- 1)`, whose full step fails from `(4, 3)`.
spd_f(x, p) = p.A * x + x .^ 3 - p.b
spd_j(x, p) = p.A + 3 * Diagonal(x .^ 2)
spd_f!(y, x, p) = (mul!(y, p.A, x); y .+= x .^ 3 .- p.b; y)
function spd_j!(J, x, p)
    J .= p.A
    view(J, diagind(J)) .+= 3 .* x .^ 2
    return J
end
atans_f(x, p) = p.A * atan.(x .- 1)
atans_j(x, p) = p.A * Diagonal(1 ./ (1 .+ (x .- 1) .^ 2))
atans_f!(y, x, p) = (mul!(y, p.A, atan.(x .- 1)); y)
atans_j!(J, x, p) = (J .= p.A ./ (1 .+ (transpose(x) .- 1) .^ 2); J)

spd_data(::Type{R}) where {R} = (; A = R[4 1; 1 3], b = R[6, 5])
static_data(p) = (; A = SMatrix{2, 2}(p.A), b = SVector{2}(p.b))

# The absolute residual tolerance of the solves from distant starts.
solve_tol(::Type{Float64}) = 1e-10
solve_tol(::Type{Float32}) = 1.0f-4

@testset "construction, validation and adaptation" begin
    m = @inferred NaturalMonotonicity()
    @test m isa NaturalMonotonicity{Float64}
    @test !(m isa LineSearch)
    @test isbits(m)
    @test (m.λ_min, m.θ_max, m.maxiter) === (1e-4, 0.5, Int32(20))

    m32 = @inferred NaturalMonotonicity(; λ_min = 1.0f-3, θ_max = 0.25f0, maxiter = 7)
    @test m32 isa NaturalMonotonicity{Float32}
    @test (m32.λ_min, m32.θ_max, m32.maxiter) === (1.0f-3, 0.25f0, Int32(7))
    @test NaturalMonotonicity(; λ_min = 1 // 8, θ_max = 1 // 4) ===
          NaturalMonotonicity(; λ_min = 0.125, θ_max = 0.25)
    @test NaturalMonotonicity(; λ_min = 1).λ_min === 1.0

    for λ_min in (0, -1, 2, NaN, Inf)
        @test_throws r"^ArgumentError: NaturalMonotonicity needs 0 < λ_min ≤ 1$" NaturalMonotonicity(;
            λ_min)
    end
    for θ_max in (0, 1, -1, NaN, Inf)
        @test_throws r"^ArgumentError: NaturalMonotonicity needs 0 < θ_max < 1$" NaturalMonotonicity(;
            θ_max)
    end
    for maxiter in (0, -1, Int64(typemax(Int32)) + 1)
        @test_throws r"^ArgumentError: NaturalMonotonicity needs 1 ≤ maxiter ≤ typemax\(Int32\)$" NaturalMonotonicity(;
            maxiter)
    end

    @test Adapt.adapt(ToReal{Float32}(), NaturalMonotonicity()) ===
          NaturalMonotonicity(; λ_min = 1.0f-4, θ_max = 0.5f0)
    @test_throws r"λ_min" Adapt.adapt(ToReal{Float32}(), NaturalMonotonicity(;
        λ_min = 1e-60))
    @test_throws r"θ_max" Adapt.adapt(
        ToReal{Float32}(), NaturalMonotonicity(; θ_max = prevfloat(1.0)))
end

@testset "one step in closed form, $R" for R in REAL_ELTYPES
    tol = 1000 * eps(R)
    # a start near the root and an affine problem take the full Newton step, with one evaluation
    prob, xs = recorded(atan, atan_J, R)
    x₊, F₊, _, info = one_step(prob, R(0.5), nothing, natural())
    full = R(0.5) - atan(R(0.5)) * R(1.25)
    @test x₊ isa R
    @test x₊ ≈ full rtol=8 * eps(R)
    @test F₊ == atan(x₊)
    @test info isa StepInfo{R}
    @test info.code == SUCCESS
    @test info.fnorm == abs(F₊)
    @test info.stepnorm ≈ abs(full - R(0.5)) rtol=8 * eps(R)
    @test !info.shortened && !info.limited && iszero(info.failures)
    @test length(xs) == 2 # `F(x₀)` and the one trial

    A = SMatrix{3, 3, R}(4, 1, 0, 1, 3, 1, 0, 1, 2)
    b = SVector{3, R}(1, 2, 3)
    count = Ref(0)
    affine = NonlinearProblem((x, p) -> (count[] += 1; A * x - b), (x, p) -> A)
    x₊, _, _, info = one_step(affine, zero(SVector{3, R}), nothing, natural())
    @test x₊ isa SVector{3, R}
    @test x₊ ≈ A \ b rtol=tol
    @test info.code == SUCCESS && !info.shortened
    @test count[] == 2

    # the damped step from 3 against the formulas in `BigFloat`, for two bounds `θ_max`
    for θ_max in (0.5, 0.25)
        prob, xs = recorded(atan, atan_J, R)
        x₊, F₊, _, info = one_step(prob, R(3), nothing, natural(; θ_max))
        ref = reference_step(atan, atan_J, big(3.0), big(0); λ_min = big(R(1e-4)),
            θ_max = big(θ_max))
        @test ref.α < 1
        @test length(xs) == 1 + length(ref.points)
        @test all(isapprox.(xs[2:end], ref.points; rtol = tol))
        @test x₊ == last(xs)
        @test F₊ == atan(x₊)
        @test info.code == SUCCESS
        @test info.stepnorm / ref.nd ≈ ref.α rtol=tol
        @test info.fnorm == abs(F₊)
        @test info.shortened && !info.limited && iszero(info.failures)
    end

    # the safeguards of the damping: from `F = 1` with `J = 1` and `d = -1`, a trial residual `c`
    # gives `h = 2 |(1 - α) - c| / α²`. `c = -20` gives `1/h = 1/40 < α/10`, `c = 3/5` gives
    # `1/h = 5/6 > α/2`, and `c = -4` gives `1/h = 1/8`.
    for (c, λ_min, α) in ((-20, 1e-4, 0.1), (-20, 0.3, 0.3), (0.6, 1e-4, 0.5), (
        -4, 1e-4, 0.125))
        prob, n = scripted(R[1, c, 0])
        x₊, F₊, _, info = one_step(prob, zero(R), nothing, natural(; λ_min))
        @test x₊ ≈ -R(α) rtol=8 * eps(R)
        @test F₊ == 0
        @test info.code == SUCCESS
        @test n[] == 3
    end
    # the bound of the test is inclusive: `θ = θ_max` at the full step
    prob, n = scripted(R[1, 0.5])
    @test one_step(prob, zero(R), nothing, natural())[1] == -1
    @test n[] == 2
end

@testset "the prediction of the next step, $R" for R in REAL_ELTYPES
    prob, xs = recorded(atan, atan_J, R)
    run = run_steps(prob, R(3), nothing, natural(), 2)
    x₁ = big(only(run[1].x))
    λ_min = big(R(1e-4))
    ref₁ = reference_step(atan, atan_J, big(3.0), big(0); λ_min)
    d₂ = atan(x₁) / atan_J(x₁)
    h₀ = ref₁.h * abs(d₂) / ref₁.nd
    first₂ = xs[2 + length(ref₁.points)]
    @test λ_min < 1 / h₀ < 1
    @test first₂ ≈ x₁ - clamp(1 / h₀, λ_min, 1) * d₂ rtol=1000 * eps(R)
    ref₂ = reference_step(atan, atan_J, x₁, h₀; λ_min)
    @test only(run[2].x) ≈ last(ref₂.points) rtol=1000 * eps(R)
    @test length(xs) == 1 + length(ref₁.points) + length(ref₂.points)

    # `F = 1` at 0 with `J = 1`, and `F = 1/2` with `J = j` at the full step -1: the estimate is
    # `h = 1`, and the next direction `-1/(2j)` gives `h₀ = 1/(2j)`. For `j = 1/16` the first trial
    # is the predicted `α = 1/8`, or `λ_min` where that is larger; for `j = 1` it is the full step,
    # because `1/h₀ = 2`.
    for (j, λ_min, x₂) in ((1 // 16, 1e-4, -2), (1 // 16, 0.5, -5), (1, 1e-4, -1.5))
        xs = R[]
        F(x, p) = (push!(xs, x); iszero(x) ? one(R) : x == -1 ? R(0.5) : zero(R))
        prob = NonlinearProblem(F, (x, p) -> iszero(x) ? one(R) : R(j))
        run = run_steps(prob, zero(R), nothing, natural(; λ_min), 2)
        @test xs == [0, -1, x₂]
        @test run[2].info.code == SUCCESS
        @test run[2].info.shortened == (j != 1)
    end
end

@testset "a step that accepts no trial keeps the estimate, $R" for R in REAL_ELTYPES
    # the second step repeats the first one of its iterate: its first trial is the predicted one
    xs = R[]
    F(x, p) = (push!(xs, x); iszero(x) ? one(R) : R(0.5))
    prob = NonlinearProblem(F, (x, p) -> iszero(x) ? one(R) : R(1 // 16))
    run = run_steps(prob, zero(R), nothing, natural(; maxiter = 2), 3)
    @test [s.info.code for s in run] == [SUCCESS, LINESEARCH_FAILED, LINESEARCH_FAILED]
    @test xs[1:3] == [0, -1, -2]
    @test xs[5:end] == xs[3:4]
end

@testset "a second solve on one solver, $R" for R in REAL_ELTYPES
    prob, xs = recorded(atan, atan_J, R)
    solver = init(prob, R(3), natural())
    x₁, status₁ = solve!(solver, R(3))
    first_run = copy(xs)
    empty!(xs)
    x₂, status₂ = solve!(solver, R(3))
    @test status₁.code == status₂.code == SUCCESS
    @test x₁ === x₂
    @test xs == first_run

    # `start!!` on a state between two steps drops the estimate of the last step too
    m, state, Fx = started(prob, R(3), nothing, natural())
    x, _, state, _ = step!!(state, m, prob, R(3), Fx, nothing)
    @test state.rule.h > 0
    state = start!!(state, m, prob, R(3), Fx, nothing, rnorm(Fx))
    @test step!!(state, m, prob, R(3), Fx, nothing)[1] === x
end

@testset "a scaling of the equations, $R" for R in REAL_ELTYPES
    identity₂ = SMatrix{2, 2, R}(1, 0, 0, 1)
    skew = SMatrix{2, 2, R}(ldexp(1.0, 10), 0, 0, ldexp(1.0, -10))
    dense = SMatrix{2, 2, R}(2, 1, -1, 3)
    m = natural()
    for (f, j, x₀) in ((rosen_f, rosen_j, SVector{2, R}(-1.2, 1)),
        (exp_f, exp_j, SVector{2, R}(2, 0.5)))
        prob = scaled(f, j)
        base = run_steps(prob, x₀, identity₂, m, 6)
        @test any(s -> s.info.shortened, base)
        for D in (ldexp(one(R), 12) * identity₂, ldexp(one(R), -12) * identity₂)
            run = run_steps(prob, x₀, D, m, 6)
            @test all(k -> run[k].x == base[k].x, 1:6)
            @test all(k -> run[k].info.stepnorm == base[k].info.stepnorm, 1:6)
        end
        for D in (skew, dense)
            run = run_steps(prob, x₀, D, m, 4)
            @test all(k -> isapprox(run[k].x, base[k].x; rtol = sqrt(eps(R))), 1:4)
        end
    end
    # the residual test of a line search is not invariant
    search = Newton(; globalization = Backtracking())
    prob, x₀ = scaled(exp_f, exp_j), SVector{2, R}(2, 0.5)
    s₁, s₂ = (run_steps(prob, x₀, D, search, 6) for D in (identity₂, skew))
    @test any(
        k -> abs(s₁[k].info.stepnorm - s₂[k].info.stepnorm) > R(0.01) * s₁[k].info.stepnorm,
        1:6)
end

@testset "the codes at the edges of a step, $R" for R in REAL_ELTYPES
    m = Adapt.adapt(ToReal{R}(), natural())
    kept(info, code, failures = 0) = info.code == code && iszero(info.stepnorm) &&
                                     info.failures == failures && !info.shortened

    # a state that no `start!!` saw, and one that `solve!!` returned
    prob = NonlinearProblem((x, p) -> atan(x), (x, p) -> atan_J(x))
    state = init_state(m, prob, R(3), nothing)
    x₊, F₊, _, info = step!!(state, m, prob, R(3), atan(R(3)), nothing)
    @test kept(info, NONFINITE) && x₊ == 3 && F₊ == atan(R(3))
    _, status, closed = solve!!(state, prob, R(3), m, nothing)
    @test status.code == SUCCESS
    @test kept(step!!(closed, m, prob, R(3), atan(R(3)), nothing)[4], NONFINITE)

    # a non-finite residual
    for bad in (R(NaN), R(Inf))
        vprob = NonlinearProblem((x, p) -> SVector(x[1], bad), (x, p) -> one(SMatrix{
            2, 2, R}))
        x₊, _, _, info = one_step(vprob, SVector{2, R}(1, 2), nothing, m)
        @test kept(info, NONFINITE) && x₊ == SVector{2, R}(1, 2)
        @test !isfinite(info.fnorm)
        # the residual is tested before the Jacobian, which is singular here
        sprob = NonlinearProblem((x, p) -> SVector(x[1], bad), (x, p) -> zero(SMatrix{
            2, 2, R}))
        @test kept(one_step(sprob, SVector{2, R}(1, 2), nothing, m)[4], NONFINITE)
    end

    # an exact root, before the Jacobian is read
    nanjac = NonlinearProblem((x, p) -> x - 1, (x, p) -> R(NaN))
    x₊, _, _, info = one_step(nanjac, one(R), nothing, m)
    @test kept(info, SUCCESS) && x₊ == 1 && info.fnorm == 0

    # a non-finite direction: `F / J` overflows
    steep = NonlinearProblem((x, p) -> floatmax(R), (x, p) -> R(0.01))
    x₊, _, _, info = one_step(steep, one(R), nothing, m)
    @test kept(info, NONFINITE) && x₊ == 1 && info.fnorm == floatmax(R)

    # a singular factor, and a truncated solve that gives a zero direction and so takes no trial
    singular = NonlinearProblem((x, p) -> SVector{2, R}(1, 1), (x, p) -> SMatrix{2, 2, R}(1, 2, 2, 4))
    x₊, _, _, info = one_step(singular, SVector{2, R}(3, 4), nothing, m)
    @test kept(info, SINGULAR) && x₊ == SVector{2, R}(3, 4)
    n = Ref(0)
    flat = NonlinearProblem(
        (x, p) -> (n[] += 1; SVector{2, R}(0, 1)), (x, p) -> SMatrix{2, 2, R}(1, 0, 0, 0))
    x₊, _, _, info = one_step(
        flat, SVector{2, R}(3, 4), nothing, natural(; linsolve = SVDFactorization()))
    @test kept(info, STALLED) && x₊ == SVector{2, R}(3, 4) && info.fnorm == 1
    @test n[] == 1 # `F(x₀)` only

    # a residual that is not finite beyond half of the full step, which goes from 1 to 0
    half = NonlinearProblem((x, p) -> x < R(0.5) ? R(NaN) : x, (x, p) -> one(x))
    x₊, _, _, info = one_step(half, one(R), nothing, m)
    @test info.code == SUCCESS && x₊ == R(0.5) && info.stepnorm == R(0.5) && info.shortened

    # a finite residual whose correction overflows halves the damping too
    tiny = 16 * floatmin(R)
    prob, n = scripted(R[tiny, sqrt(floatmax(R)), 0], tiny)
    x₊, _, _, info = one_step(prob, zero(R), nothing, m)
    @test info.code == SUCCESS && x₊ == R(-0.5) && n[] == 3

    # a trial residual of finite entries whose norm overflows is rejected, although its correction
    # passes the test
    big₂, k = floatmax(R), Ref(0)
    residuals = (
        SVector{2, R}(0, 0.6big₂), SVector{2, R}(0.99big₂, 0.25big₂), zero(SVector{2, R}))
    wide = NonlinearProblem((x, p) -> residuals[k[] += 1], (x, p) -> SMatrix{2, 2, R}(
        big₂, 0, 0, 0.03big₂))
    x₊, _, _, info = one_step(wide, zero(SVector{2, R}), nothing, m)
    @test info.code == SUCCESS && x₊ ≈ SVector{2, R}(0, -10) && k[] == 3

    # no damping down to `λ_min` is accepted from some iterate of this solve
    cubic = NonlinearProblem((x, p) -> x^3 - 2x + 2, (x, p) -> 3x^2 - 2)
    _, status = solve(cubic, R(0.5), m)
    @test status.code == LINESEARCH_FAILED && status.stepnorm == 0
    @test status.step_failures == 1

    # the last trial is the trial number `maxiter`, or the one at `λ_min`
    for bounds in ((; maxiter = 1), (; λ_min = 1))
        prob, xs = recorded(atan, atan_J, R)
        x₊, F₊, _, info = one_step(prob, R(3), nothing, natural(; bounds...))
        @test kept(info, LINESEARCH_FAILED, 1) && x₊ == 3 && F₊ == atan(R(3))
        @test info.fnorm == atan(R(3))
        @test length(xs) == 2
    end
    prob, n = scripted(R[1, 1, 1, 1, 1, 1])
    @test kept(one_step(prob, zero(R), nothing, natural(; maxiter = 3))[4], LINESEARCH_FAILED, 1)
    @test n[] == 4
    prob, n = scripted(fill(one(R), 30))
    @test kept(one_step(prob, zero(R), nothing, natural(; λ_min = 0.25))[4], LINESEARCH_FAILED, 1)
    @test n[] == 4 # `F(x₀)` and the trials at 1, 1/2 and 1/4

    # every trial point rounds to `x`
    for x₀ in (one(R), ones(SVector{2, R}))
        unmoved = NonlinearProblem((x, p) -> one.(x),
            (x, p) -> (x isa Number ? one(R) : one(SMatrix{2, 2, R})) * (4 / eps(R)))
        x₊, _, _, info = one_step(unmoved, x₀, nothing, m)
        @test kept(info, STALLED) && x₊ == x₀
    end
    # one entry that moves makes it a failed search
    moved = NonlinearProblem((x, p) -> one.(x), (x, p) -> SMatrix{2, 2, R}(4 / eps(R), 0, 0, 1))
    @test kept(one_step(moved, ones(SVector{2, R}), nothing, m)[4], LINESEARCH_FAILED, 1)

    # a trial whose threshold `1 - (1 - θ_max) * α` rounds to 1 must still reject `θ == 1`
    small_λ = R === Float32 ? 1e-8 : 1e-16
    x₀_round = R === Float32 ? R(1) : R(2)
    cutoff = R === Float32 ? R(1e-7) : R(1e-15)
    round_prob = NonlinearProblem(
        (x, p) -> x == x₀_round ? one(R) : (abs(x - x₀_round) > cutoff ? R(-100) : one(R)),
        (x, p) -> one(R))
    m_small = natural(; λ_min = small_λ)
    x₊, _, _, info = one_step(round_prob, x₀_round, nothing, m_small)
    @test kept(info, STALLED) && x₊ === x₀_round
    x_end, st_end = solve(round_prob, x₀_round, m_small;
        max_iterations = 10, x_abstol = zero(R), x_reltol = zero(R))
    @test st_end.code == STALLED && x_end === x₀_round

    # the in-place step keeps the iterate and the residual of a rejected step
    unmoved! = NonlinearProblem((y, x, p) -> (y .= 1; y), (J, x, p) -> (J .= p; J))
    for (J, code, failures) in ((R[4/eps(R) 0; 0 4/eps(R)], STALLED, 0),
        (R[1 0; 0 1], LINESEARCH_FAILED, 1))
        for AT in ARRAY_BACKENDS
            x₊, F₊, _, info = one_step(unmoved!, AT(ones(R, 2)), AT(J), m)
            @test kept(info, code, failures)
            @test Array(x₊) == [1, 1] && Array(F₊) == [1, 1]
        end
    end
end

@testset "the scale of the unknowns and of the equations, $R" for R in REAL_ELTYPES
    function scaled_atan(s, t)
        n = Ref(0)
        prob = NonlinearProblem((x, p) -> (n[] += 1; s * atan(x / t)),
            (x, p) -> s / t / (1 + (x / t)^2))
        x, status = solve(
            prob, 3 * t, natural(); f_abstol = s * solve_tol(R), f_reltol = 0)
        return x, status, n[]
    end
    _, ref, evaluations = scaled_atan(one(R), one(R))
    @test ref.code == SUCCESS
    for s in R.((3e-8, 1, 3e8)), t in R.((3e-8, 1, 3e8))

        x, status, n = scaled_atan(s, t)
        @test x isa R
        @test status.code == SUCCESS
        @test status.iterations == ref.iterations
        @test n == evaluations
        @test abs(x) ≤ R(1e-3) * t
    end
end

@testset "convergence from distant starts, $R" for R in REAL_ELTYPES
    tol = solve_tol(R)
    options = Options(R; f_abstol = tol, f_reltol = 0)
    atan_prob = NonlinearProblem((x, p) -> atan.(x))
    atan_prob! = NonlinearProblem((y, x, p) -> (y .= atan.(x); y))
    exp_prob, exp_prob! = NonlinearProblem((x, p) -> exp_f(x)), NonlinearProblem(exp_f!)
    valley, valley! = NonlinearProblem((x, p) -> valley_f(x)), NonlinearProblem(valley_f!)
    one₂ = SVector{2, R}(1, 1)
    for (prob, prob!, x₀, root) in (
        (atan_prob, atan_prob!, R(3), zero(R)), (atan_prob, atan_prob!, R(10), zero(R)),
        (exp_prob, exp_prob!, SVector{2, R}(2, 0.5), one₂),
        (ROSEN, ROSEN!, SVector{2, R}(-1.2, 1), one₂),
        (valley, valley!, SVector{2, R}(-1.2, 1), one₂))
        for (p, x) in ((prob, x₀), (prob!, x₀ isa Number ? [x₀] : Vector(x₀)))
            x, status = solve(p, x, natural(); options)
            @test eltype(x) === R
            @test status.code == SUCCESS
            @test status.iterations ≤ 40
            @test norm(x .- root) ≤ sqrt(tol)
        end
    end
    @test solve(atan_prob, R(10), Newton(); options)[2].code != SUCCESS
end

@testset "the refused combinations" begin
    refused(option) = Regex("^ArgumentError: .*NaturalMonotonicity.*" * option)
    @test_throws refused("reuse") natural(; reuse = 1)
    @test_throws refused("reuse") QuasiNewton(3; globalization = NaturalMonotonicity())
    @test_throws refused("reuse") natural(; reuse = 3, update = BroydenUpdate(2))
    @test_throws refused("refinement") natural(; refinement = Refinement())
    @test_throws refused("refinement") natural(; refinement = GMRESRefinement())
    @test_throws refused("regularization") natural(; regularization = 1e-8)
    for linsolve in (GMRES(), BiCGStab(), DQGMRES(), MINRESQLP())
        name = string(nameof(typeof(linsolve)))
        @test_throws refused(name) natural(; linsolve)
    end
    @test_throws refused("KroneckerFactorization") natural(;
        linsolve = KroneckerFactorization())

    least = LeastSquaresProblem((x, p) -> SVector(x[1] - 1, x[2] - 2, x[1]))
    least! = LeastSquaresProblem((y, x, p) -> (y .= (x[1] - 1, x[2] - 2, x[1]); y); output_length = 3)
    for (prob, lsq, x₀) in ((ROSEN, least, SVector(-1.2, 1.0)), (
        ROSEN!, least!, [-1.2, 1.0]))
        for linsolve in (LUFactorization(Float32), QRFactorization(Float32))
            @test_throws refused("precision") init_state(natural(; linsolve), prob, x₀, nothing)
        end
        for linsolve in (LUFactorization(), QRFactorization())
            @test_throws refused("LeastSquaresProblem") init_state(
                natural(; linsolve), lsq, x₀, nothing)
        end
    end

    # a factorisation precision above the element type of the iterate is taken
    for (prob, x₀) in ((ROSEN, SVector{2, Float32}(-1.2, 1)), (ROSEN!, Float32[-1.2, 1]))
        x, status = solve(prob, x₀, natural(; linsolve = LUFactorization(Float64)))
        @test eltype(x) === Float32
        @test status.code == SUCCESS
        @test norm(x .- 1) ≤ 1.0f-3
    end
end

@testset "the factorisations in R1 and R3, $R" for R in REAL_ELTYPES
    x₀ = SVector{2, R}(-1.2, 1)
    close(x) = eltype(x) === R && norm(Array(x) .- 1) ≤ 100 * sqrt(eps(R))
    for linsolve in (LUFactorization(), QRFactorization(), SVDFactorization())
        for (value, array) in ((ROSEN, ROSEN!),
            (NonlinearProblem((x, p) -> rosen_f(x)), NonlinearProblem(rosen_f!)))
            m = natural(; linsolve)
            x, status = solve(value, x₀, m)
            @test status.code == SUCCESS && close(x)
            for AT in ARRAY_BACKENDS
                x, status = solve(array, AT(Vector(x₀)), m)
                @test x isa AT
                @test status.code == SUCCESS && close(x)
            end
        end
    end
    data, start = spd_data(R), R[3, -2]
    for linsolve in (LUFactorization(), LDLTFactorization(), CholeskyFactorization())
        for (value, array) in (
            (NonlinearProblem(spd_f, spd_j), NonlinearProblem(spd_f!, spd_j!)),
            (NonlinearProblem(spd_f), NonlinearProblem(spd_f!)))
            m = natural(; linsolve)
            x, status = solve(value, SVector{2}(start), m, static_data(data))
            @test status.code == SUCCESS && close(x)
            for AT in ARRAY_BACKENDS
                x, status = solve(array, AT(start), m, map(AT, data))
                @test status.code == SUCCESS && close(x)
            end
        end
    end
    # a sparse Jacobian
    pattern = sparse([1, 2, 1], [1, 1, 2], ones(3), 2, 2)
    prob = NonlinearProblem(rosen_f!, rosen_sparse_j!; jacobian_prototype = pattern)
    for linsolve in (LUFactorization(), UMFPACKFactorization())
        R === Float32 && linsolve isa UMFPACKFactorization && continue
        x, status = solve(prob, Vector(x₀), natural(; linsolve))
        @test status.code == SUCCESS && close(x)
    end
end

@testset "the in-place step takes the iterates of the value step, $R" for R in REAL_ELTYPES
    p, x₀ = (; A = R[2 1; 1 3]), R[4, 3]
    value, array = NonlinearProblem(atans_f, atans_j), NonlinearProblem(atans_f!, atans_j!)
    p₁ = (; A = SMatrix{2, 2}(p.A))
    for linsolve in (LUFactorization(), QRFactorization())
        m = natural(; linsolve)
        ref = run_steps(value, SVector{2}(x₀), p₁, m, 4)
        # the first step rejects at least two trials, and the second one is at most `α = 1/2`
        @test ref[1].info.stepnorm < R(0.499) * norm(atans_j(x₀, p) \ atans_f(x₀, p))
        for AT in ARRAY_BACKENDS
            run = run_steps(array, AT(x₀), map(AT, p), m, 4)
            for k in 1:4
                @test isapprox(run[k].x, ref[k].x; rtol = 1000 * eps(R))
                @test isapprox(
                    run[k].info.stepnorm, ref[k].info.stepnorm; rtol = 1000 * eps(R))
            end
        end
    end
end

@testset "a batch, $R" for R in REAL_ELTYPES
    rosen₀ = [SVector{2, R}(-1.2, 1), SVector{2, R}(2, 2), SVector{2, R}(0.5, -1),
        SVector{2, R}(-3, 4)]
    spd₀ = [SVector{2, R}(3, -2), SVector{2, R}(4, 3), SVector{2, R}(-2, 5),
        SVector{2, R}(0.5, -1)]
    rosen = (ROSEN, NonlinearProblem((x, p) -> rosen_f(x)))
    spd = (NonlinearProblem(spd_f, spd_j), NonlinearProblem(spd_f))
    # the `LDLT` and Cholesky factorisations need the symmetric positive definite Jacobian
    for (linsolve, probs, x₀s, p) in (
            (LUFactorization(), rosen, rosen₀, nothing),
            (QRFactorization(), rosen, rosen₀, nothing),
            (SVDFactorization(), rosen, rosen₀, nothing),
            (LDLTFactorization(), spd, spd₀, static_data(spd_data(R))),
            (CholeskyFactorization(), spd, spd₀, static_data(spd_data(R)))),
        prob in probs # with an analytic and an AD Jacobian

        m = natural(; linsolve)
        xs, status = copy(x₀s), Vector{SolverStatus{R}}(undef, 4)
        solve_batch!(xs, status, prob, m, p)
        for k in 1:4
            x, st = solve(prob, x₀s[k], m, p)
            @test status[k].code == st.code == SUCCESS
            @test status[k].iterations == st.iterations
            @test isapprox(xs[k], x; rtol = 8 * eps(R))
            @test norm(xs[k] .- 1) ≤ 100 * sqrt(eps(R))
        end
    end
end

@testset "a complex iterate, $T" for T in filter(T -> !(T <: Real), ELTYPES)
    R = real(T)
    q = SVector{2, T}(3 + 4im, -5 + 12im) # the squares of 2 + i and 2 + 3i
    prob = NonlinearProblem((x, p) -> x .* x .- p, (x, p) -> SMatrix{2, 2}(Diagonal(2 * x)))
    x, status = solve(prob, SVector{2, T}(0.1 + 0.1im, 0.1 + im), natural(), q)
    @test x isa SVector{2, T}
    @test status.code == SUCCESS
    @test isapprox(x, SVector{2, T}(2 + im, 2 + 3im); rtol = 100 * sqrt(eps(R)))
end

@testset "in a combinator, an elimination and a stationarity problem, $R" for R in REAL_ELTYPES
    for globalization in (NaturalMonotonicity(), DogLeg())
        m = Newton(; globalization)
        x, status = solve(ROSEN, SVector{2, R}(-1.2, 1), Multiplicative(m, m))
        @test status.code == SUCCESS
        @test norm(x .- 1) ≤ 100 * sqrt(eps(R))

        # `(y² - z, z + y - 6)` with the root `(2, 4)`, where `y` is eliminated
        prob = NonlinearProblem((x, q) -> SVector(x[1]^2 - x[2], x[2] + x[1] - q))
        elim = BlockEliminated(prob, (1,); outer = (2,))
        x, status = solve(elim, SVector{2, R}(1.5, 3), m, R(6))
        @test status.code == SUCCESS
        @test isapprox(x, SVector{2, R}(2, 4); rtol = 100 * sqrt(eps(R)))
    end
    S = (x, p) -> 100 * (x[2] - x[1]^2)^2 + (1 - x[1])^2
    x, status = solve(StationarityProblem(S), SVector{2, R}(-1.2, 1), natural();
        f_abstol = solve_tol(R), f_reltol = 0)
    @test status.code == SUCCESS
    @test norm(x .- 1) ≤ sqrt(solve_tol(R))
end

# The step from `(x₀, F₀)`, which an in-place step has overwritten.
function step_from!(state, m, prob, x, Fx, p, x₀, F₀)
    x isa Array && (copyto!(x, x₀); copyto!(Fx, F₀))
    return step!!(state, m, prob, x, Fx, p)
end

@testset "isbits, allocations and inference, $R" for R in REAL_ELTYPES
    p = (; A = R[2 1; 1 3])
    scalar = NonlinearProblem((x, p) -> atan(x), (x, p) -> atan_J(x))
    for (prob, x₀, p) in (
        (NonlinearProblem(atans_f, atans_j),
        SVector{2, R}(4, 3), (; A = SMatrix{2, 2}(p.A))),
        (scalar, R(3), nothing),
        (
        NonlinearProblem((y, x, p) -> (y .= p .* atan.(x); y),
            (J, x, p) -> (fill!(J, 0); J[1, 1] = p / (1 + x[1]^2);
                J[2, 2] = p / (1 + x[2]^2); J)),
        R[3, 2], R(2)))
        m, state, Fx = started(prob, x₀, p, natural())
        @test isbits(m)
        @test isbits(state) == !(x₀ isa Array)
        start, F₀ = copy(x₀), copy(Fx)
        info = step_from!(state, m, prob, x₀, Fx, p, start, F₀)[4]
        @test info.code == SUCCESS && info.shortened
        # `--check-bounds=yes` lets the static factors escape to the heap, so a run that forces it
        # skips this assertion
        if Base.JLOptions().check_bounds != 1
            @test min_allocated(step_from!, state, m, prob, x₀, Fx, p, start, F₀) == 0
        end
        @inferred step_from!(state, m, prob, x₀, Fx, p, start, F₀)
        @jet @test_opt step!!(state, m, prob, x₀, Fx, p)
    end
    # the control: the barrier sees an allocation where there is one
    @test min_allocated(collect, SVector{2, R}(1, 2)) > 0
end

@testset "strict decrease under Float16 defaults" begin
    # Under all defaults (`λ_min = 1e-4`, `θ_max = 0.5`), `1 - Float16(0.5) * α` rounds to
    # `Float16(1)` at small `α`; an unmoved trial (`θ == 1`) must stall instead of accepting.
    x₀ = Float16(2)
    prob = NonlinearProblem(
        (x, p) -> x == x₀ ? one(Float16) :
                  (abs(x - x₀) > Float16(2e-3) ? Float16(-100) : one(Float16)),
        (x, p) -> one(Float16))
    m = natural()
    x₊, _, _, info = one_step(prob, x₀, nothing, m)
    @test info.code == STALLED && iszero(info.stepnorm) && info.failures == 0 &&
          !info.shortened && x₊ === x₀
    x_end, st_end = solve(prob, x₀, m;
        max_iterations = 10, x_abstol = zero(Float16), x_reltol = zero(Float16))
    @test st_end.code == STALLED && x_end === x₀
end
