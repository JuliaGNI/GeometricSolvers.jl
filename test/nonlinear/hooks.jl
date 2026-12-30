# The loop hooks `start!!` and `finish!!` of `solve!!`, through `Wrapped`, a test-only method that
# runs a member method and records what the hooks receive; and the loop's step test after a
# `STALLED` or `limited` step, through `Creep`, a test-only method whose step is fixed.

using Adapt: Adapt
using ForwardDiff: ForwardDiff
using GPUArraysCore: allowscalar
using LinearAlgebra: Diagonal
using StaticArrays: SMatrix, SVector
using Test

using GeometricSolvers
using GeometricSolvers: Anderson, Backtracking, BlockEliminated, Continuation, Deflated,
                        Fallback, GMRES, GaussNewton, LINESEARCH_FAILED, LevenbergMarquardt,
                        LeastSquaresProblem, MAXITERS, NONFINITE, Newton, NewtonHomotopy,
                        NonlinearProblem, NonlinearSolver, Options, Reparametrized,
                        SINGULAR, STALLED, SUCCESS, SVDFactorization, SolverStatus, Static,
                        StationarityProblem, StepInfo, ToReal, VariableProjection, init,
                        init_state, reset_batch!, rnorm, solve, solve!, solve!!

const GS = GeometricSolvers

include("../helpers/matrix.jl")

# The hook calls of the last solve, in order.
const HOOK_LOG = Symbol[]

# A method that runs its member `m`. With `restore = true`, its `finish!!` returns the member's
# first iterate in place of the last one, with the residual norm of the first step.
struct Wrapped{M}
    m::M
    restore::Bool
end

Wrapped(m) = Wrapped(m, false)

Adapt.adapt_structure(to, w::Wrapped) = Wrapped(Adapt.adapt(to, w.m), w.restore)

struct WrappedState{S, X, R}
    inner::S
    first::X
    firstfnorm::R
    steps::Int32
    fnorm₀::R
end

function GS.init_state(w::Wrapped, prob, x, p)
    R = real(eltype(x))
    return WrappedState(GS.init_state(w.m, prob, x, p), copy(x), R(NaN), Int32(0), R(NaN))
end

GS.residual_buffer(s::WrappedState) = GS.residual_buffer(s.inner)

function GS.start!!(s::WrappedState, w::Wrapped, prob, x, Fx, p, fnorm₀)
    push!(HOOK_LOG, :start)
    inner = GS.start!!(s.inner, w.m, prob, x, Fx, p, fnorm₀)
    return WrappedState(inner, s.first, s.firstfnorm, Int32(0), fnorm₀)
end

function GS.step!!(s::WrappedState, w::Wrapped, prob, x, Fx, p)
    x₊, F₊, inner, info = GS.step!!(s.inner, w.m, prob, x, Fx, p)
    first, firstfnorm = iszero(s.steps) ? (GS.copy!!(s.first, x₊), info.fnorm) :
                        (s.first, s.firstfnorm)
    return x₊, F₊, WrappedState(inner, first, firstfnorm, s.steps + Int32(1), s.fnorm₀),
    info
end

function GS.finish!!(
        s::WrappedState, w::Wrapped, prob, x, Fx, status::SolverStatus{R}) where {R}
    push!(HOOK_LOG, :finish)
    w.restore || return x, status, s
    x = GS.copy!!(x, s.first)
    st = SolverStatus{R}(status.code, status.iterations, s.firstfnorm, status.stepnorm,
        status.step_failures, status.promoted)
    return x, st, s
end

# `x² - p`, in the out-of-place form for a value iterate and in place for an array iterate; the
# array form's `J` counts its calls in `count`.
square_problem() = NonlinearProblem((x, p) -> x .* x .- p)
function counted_square_problem(count)
    F!(y, x, p) = (y .= x .* x .- p; y)
    J!(J, x, p) = (count[] += 1; J .= Diagonal(2 .* x); J)
    return NonlinearProblem(F!, J!)
end

@testset "fnorm₀ reaches start!!, which runs once, $T" for T in ELTYPES
    prob = square_problem()
    x₀ = SVector{2, T}(30, 50)
    p = SVector{2, T}(4, 9)
    m = Adapt.adapt(ToReal{real(T)}(), Wrapped(Newton()))
    empty!(HOOK_LOG)
    _, status, s = solve!!(GS.init_state(m, prob, x₀, p), prob, x₀, m, p, Options(T))
    @test status.code == SUCCESS
    @test s.fnorm₀ == rnorm(prob.F(x₀, p))
    @test count(==(:start), HOOK_LOG) == 1
    @test HOOK_LOG[1] === :start
    @test HOOK_LOG[end] === :finish
end

@testset "a member Newton starts fresh in each solve, $T" for T in ELTYPES
    count = Ref(0)
    prob = counted_square_problem(count)
    x = T[30, 50]
    p = T[4, 9]
    # one step per solve, so the first solve ends with a factor of age 1 out of 3
    solver = init(prob, x, Wrapped(Newton(; reuse = 3)), p; max_iterations = 1)
    @test solve!(solver, x, p)[2].code == MAXITERS
    @test count[] == 1
    @test solve!(solver, x, p)[2].code == MAXITERS
    @test count[] == 2
end

@testset "finish!! replaces the returned iterate, $T" for T in ELTYPES
    # a value iterate through `solve`
    prob = square_problem()
    x₀ = SVector{2, T}(30, 50)
    p = SVector{2, T}(4, 9)
    m = Wrapped(Newton(), true)
    x₁, _ = solve(prob, x₀, Newton(), p; max_iterations = 1)
    x₃, _ = solve(prob, x₀, Newton(), p; max_iterations = 3)
    @test x₁ != x₃
    empty!(HOOK_LOG)
    x, status = solve(prob, x₀, m, p; max_iterations = 3)
    @test HOOK_LOG == [:start, :finish]
    @test status.code == MAXITERS
    @test status.iterations == 3
    @test x == x₁
    @test status.fnorm == rnorm(prob.F(x, p))

    # an array iterate through `solve!`: the caller's `x` holds the first iterate
    count = Ref(0)
    prob! = counted_square_problem(count)
    xa = T[30, 50]
    pa = T[4, 9]
    solver = init(prob!, xa, m, pa; max_iterations = 3)
    xa!, status! = solve!(solver, xa, pa)
    @test xa! === xa
    @test status!.code == MAXITERS
    @test xa ≈ collect(x₁) rtol = 8 * eps(real(T))
    Fa = similar(xa)
    @test status!.fnorm == rnorm(prob!.F(Fa, xa, pa))
end

@testset "each early return calls start!! and then finish!! once, $T" for T in ELTYPES
    prob = square_problem()
    x₀ = SVector{2, T}(30, 50)
    p = SVector{2, T}(4, 9)
    m = Wrapped(Newton())
    fnorm₀ = rnorm(prob.F(x₀, p))
    for (pᵢ, kwargs, code) in (
        (SVector{2, T}(Inf, 9), (;), NONFINITE),
        (p, (; f_abstol = 2 * fnorm₀), SUCCESS),
        (p, (; max_iterations = 0), MAXITERS))
        empty!(HOOK_LOG)
        x, status = solve(prob, x₀, m, pᵢ; kwargs...)
        @test status.code == code
        @test status.iterations == 0
        @test x === x₀
        @test HOOK_LOG == [:start, :finish]
    end
end

# A method whose every step adds `h` to each component of `x` and returns `code`, `limited` and
# the step norm `h`, so that the loop's response to the step's code and flag is seen alone.
struct Creep
    code::GS.ReturnCode
    h::Float64
    limited::Bool
end

struct CreepState end

GS.init_state(::Creep, prob, x, p) = CreepState()
GS.residual_buffer(::CreepState) = nothing

function GS.step!!(s::CreepState, c::Creep, prob, x, Fx, p)
    R = real(eltype(x))
    x₊ = x .+ R(c.h)
    F₊ = prob.F(x₊, p)
    return x₊, F₊, s, StepInfo{R}(c.code, rnorm(F₊), R(c.h), Int32(0), false, c.limited)
end

@testset "a STALLED or limited step of nonzero norm skips the step test, $T" for T in ELTYPES
    # `F ≡ 1` never meets the residual test, and `0 < h ≤ x_abstol` meets the step test
    prob = NonlinearProblem((x, p) -> one.(x))
    x₀ = SVector{2, T}(1, 1)
    options = Options(T; x_abstol = 1, max_stalls = 3, max_iterations = 10)
    creep(c) = solve!!(GS.init_state(c, prob, x₀, nothing), prob, x₀, c, nothing, options)
    # a STALLED step only counts towards `max_stalls`
    x, st, _ = creep(Creep(STALLED, 1e-3, false))
    @test st.code == STALLED
    @test st.iterations == 3
    @test x != x₀
    # the same step with SUCCESS meets the step test at once
    _, st, _ = creep(Creep(SUCCESS, 1e-3, false))
    @test st.code == STALLED
    @test st.iterations == 1
    # a limited step never meets the step test, and is no stall
    _, st, _ = creep(Creep(SUCCESS, 1e-3, true))
    @test st.code == MAXITERS
    @test st.iterations == 10
end

# ─── Per-step callback on `solve!!`, `solve!` and `solve` ────────────────────

# Overdetermined nonlinear least-squares fixture `m = 3, n = 2` in out-of-place and in-place forms.
lsq_callback_r(x, p) = SVector(x[1]^2 - p[1], x[2]^2 - p[2], x[1] + x[2] - p[3])
function lsq_callback_r!(r, x, p)
    x1 = view(x, 1:1)
    x2 = view(x, 2:2)
    p1 = view(p, 1:1)
    p2 = view(p, 2:2)
    p3 = view(p, 3:3)
    view(r, 1:1) .= x1 .* x1 .- p1
    view(r, 2:2) .= x2 .* x2 .- p2
    view(r, 3:3) .= x1 .+ x2 .- p3
    return r
end

# Separable nonlinear least-squares fixture for `VariableProjection`: `rᵢ(y, z) = y exp(-z tᵢ) - dᵢ`
# with linear inner `y = x[1]` and nonlinear outer `z = x[2]`.
const VP_TS = (0.0, 0.5, 1.0, 1.5, 2.0)
const VP_YS = (2.5, 2.5 * exp(-0.4), 2.5 * exp(-0.8), 2.5 * exp(-1.2), 2.5 * exp(-1.6))

function vp_callback_r(x::SVector{2, T}, p) where {T}
    y, z = x[1], x[2]
    return SVector{5, T}(ntuple(i -> y * exp(-z * T(VP_TS[i])) - T(VP_YS[i]), Val(5)))
end

function vp_callback_r!(r, x, p)
    T = eltype(x)
    y, z = x[1], x[2]
    @inbounds for i in 1:5
        r[i] = y * exp(-z * T(VP_TS[i])) - T(VP_YS[i])
    end
    return r
end

# Device-compatible `VariableProjection` residual reading `(t, d)` from `p` without scalar indexing.
function vp_callback_dev!(r, x, p)
    t, d = p
    y = view(x, 1:1)
    z = view(x, 2:2)
    r .= y .* exp.(.-z .* t) .- d
    return r
end

# Nonlinear-in-`y` separable least-squares residual for testing `VariableProjection` with
# `linear_inner = false` across a diagnostic refresh.
function vp_nonlinear_r!(r, x, p)
    T = eltype(x)
    y, z = x[1], x[2]
    r[1] = y^2 - (T(2) + (T(1) / 10) * z)
    r[2] = y - T(3) / 2
    r[3] = z - one(T)
    return r
end

# Device-compatible coupled 2-variable system for `BlockEliminated` on `JLArray`.
function block_cb_dev!(y, x, p)
    x1 = view(x, 1:1)
    x2 = view(x, 2:2)
    view(y, 1:1) .= x1 .- x2 .^ 2
    view(y, 2:2) .= x2 .^ 2 .- p
    return y
end

# Test-only method returning `STALLED` with a zero residual on step 1, to exercise the
# `_accepted_step(info)` guard on the `residual_converged` exit.
struct StalledConverge end
struct StalledConvergeState end
GS.init_state(::StalledConverge, prob, x, p) = StalledConvergeState()
GS.residual_buffer(::StalledConvergeState) = nothing
function GS.step!!(s::StalledConvergeState, ::StalledConverge, prob, x, Fx, p)
    R = real(eltype(x))
    return zero(x), zero(Fx), s,
    StepInfo{R}(STALLED, zero(R), R(1e-3), Int32(0), false, false)
end

# Test-only method returning `LINESEARCH_FAILED` with zero `stepnorm` while stationarity holds,
# to exercise the `_accepted_step(info)` guard on the `stationary_converged` exit and the
# `!iszero(info.stepnorm)` condition.
struct LSFailZeroStat{M}
    m::M
end
struct LSFailZeroStatState{S}
    inner::S
end
function GS.init_state(w::LSFailZeroStat, prob, x, p)
    return LSFailZeroStatState(GS.init_state(w.m, prob, x, p))
end
GS.residual_buffer(s::LSFailZeroStatState) = GS.residual_buffer(s.inner)
function GS.start!!(s::LSFailZeroStatState, w::LSFailZeroStat, prob, x, Fx, p, fnorm₀)
    return LSFailZeroStatState(GS.start!!(s.inner, w.m, prob, x, Fx, p, fnorm₀))
end
GS.state_jnorm(::LSFailZeroStatState) = 1.0
GS.state_gradratio(::LSFailZeroStatState) = 0.0
function GS.step!!(s::LSFailZeroStatState, ::LSFailZeroStat, prob, x, Fx, p)
    R = real(eltype(x))
    return x, Fx, s,
    StepInfo{R}(LINESEARCH_FAILED, rnorm(Fx), zero(R), Int32(1), false, false)
end

# Test-only method taking a zero-step `SUCCESS` whose stationarity holds only after
# `refresh_diagnostics!!`, to exercise the post-refresh `stationary_converged` exit.
struct ZeroStepStat{M}
    m::M
end
struct ZeroStepStatState{S}
    inner::S
    refreshes::Base.RefValue{Int}
end
function GS.init_state(w::ZeroStepStat, prob, x, p)
    return ZeroStepStatState(GS.init_state(w.m, prob, x, p), Ref(0))
end
GS.residual_buffer(s::ZeroStepStatState) = GS.residual_buffer(s.inner)
GS.state_jnorm(::ZeroStepStatState) = 1.0
GS.state_gradratio(s::ZeroStepStatState) = s.refreshes[] == 0 ? 1.0 : 0.0
function GS.refresh_diagnostics!!(s::ZeroStepStatState, ::ZeroStepStat, prob, x, Fx, p)
    s.refreshes[] += 1
    return s
end
function GS.step!!(s::ZeroStepStatState, ::ZeroStepStat, prob, x, Fx, p)
    R = real(eltype(x))
    return x, Fx, s, StepInfo{R}(SUCCESS, rnorm(Fx), zero(R), Int32(0), false, false)
end

# Test-only method whose step norms `(1.0, 0.5, 0.6)` have rate `0.5 < 1` on step 2 and
# `1.2 ≥ 1` on step 3, triggering `roundoff_stop` cleanly on step 3.
struct RoundoffTurn end
mutable struct RoundoffTurnState
    step::Int
end
GS.init_state(::RoundoffTurn, prob, x, p) = RoundoffTurnState(0)
GS.residual_buffer(::RoundoffTurnState) = nothing
function GS.step!!(s::RoundoffTurnState, ::RoundoffTurn, prob, x, Fx, p)
    R = real(eltype(x))
    s.step += 1
    h = s.step == 1 ? one(R) : (s.step == 2 ? R(0.5) : R(0.6))
    x₊ = x .+ h
    F₊ = prob.F(x₊, p)
    return x₊, F₊, s, StepInfo{R}(SUCCESS, rnorm(F₊), h, Int32(0), false, false)
end

# Coupled 2-variable system `F₁ = x₁ - x₂²`, `F₂ = x₂² - p` for `BlockEliminated`.
block_cb_F(x, p) = SVector(x[1] - x[2]^2, x[2]^2 - p)
function block_cb_F!(y, x, p)
    y[1] = x[1] - x[2]^2
    y[2] = x[2]^2 - p
    return y
end

@testset "callback entry points on NonlinearProblem, $T" for T in ELTYPES
    @test :callback ∉ fieldnames(NonlinearSolver)
    @test :callback ∉ fieldnames(Options)
    R = real(T)
    p_s = SVector{2, T}(4, 9)
    x₀_s = SVector{2, T}(30, 50)
    prob_s = square_problem()
    prob_s_nop = NonlinearProblem((x, _) -> x .* x .- p_s)
    x_ref, st_ref = solve(prob_s, x₀_s, Newton(), p_s)
    @test st_ref.code === SUCCESS
    @test st_ref.iterations >= 3

    # (a) `SVector` across `solve`, `default_method`, `options + callback`, `solve!` and `solve!!`
    for mode in (:solve, :default, :options, :solve_bang_1, :solve_bang_2, :solve_bang_bang)
        iters = Int32[]
        norms_ok = Bool[]
        cb = (x, Fx, st) -> begin
            push!(iters, st.iterations)
            push!(norms_ok, isapprox(st.fnorm, rnorm(Fx); rtol = 8 * eps(R)))
            return false
        end
        if mode === :solve
            x, st = solve(prob_s, x₀_s, Newton(), p_s; callback = cb)
        elseif mode === :default
            x, st = solve(prob_s_nop, x₀_s; callback = cb)
        elseif mode === :options
            x, st = solve(prob_s, x₀_s, Newton(), p_s; options = Options(T), callback = cb)
        elseif mode === :solve_bang_1
            solver = init(prob_s, x₀_s, Newton(), p_s)
            x, st = solve!(solver; callback = cb)
        elseif mode === :solve_bang_2
            solver = init(prob_s, x₀_s, Newton(), p_s)
            x, st = solve!(solver, x₀_s, p_s; callback = cb)
        else
            m = Adapt.adapt(ToReal{R}(), Newton())
            state = init_state(m, prob_s, x₀_s, p_s)
            x, st, _ = solve!!(state, prob_s, x₀_s, m, p_s, Options(T); callback = cb)
        end
        @test x == x_ref
        @test st == st_ref
        @test iters == collect(Int32(1):st_ref.iterations)
        @test all(norms_ok)
    end

    # (b) `Array` and `JLArray` under `allowscalar(false)`
    allowscalar(false)
    for AT in ARRAY_BACKENDS
        x₀_a = AT(T[30, 50])
        p_a = AT(T[4, 9])
        prob_a = NonlinearProblem((y, x, p) -> (y .= x .* x .- p; y))
        prob_a_nop = NonlinearProblem((y, x, _) -> (y .= x .* x .- p_a; y))
        xa_ref, sta_ref = solve(prob_a, x₀_a, Newton(), p_a)
        @test sta_ref.code === SUCCESS
        @test sta_ref.iterations >= 3
        for mode in (:solve, :default, :options, :solve_bang_1, :solve_bang_2, :solve_bang_bang)
            iters = Int32[]
            norms_ok = Bool[]
            cb = (x, Fx, st) -> begin
                push!(iters, st.iterations)
                push!(norms_ok, isapprox(st.fnorm, rnorm(Fx); rtol = 8 * eps(R)))
                return false
            end
            if mode === :solve
                x, st = solve(prob_a, x₀_a, Newton(), p_a; callback = cb)
            elseif mode === :default
                x, st = solve(prob_a_nop, x₀_a; callback = cb)
            elseif mode === :options
                x, st = solve(
                    prob_a, x₀_a, Newton(), p_a; options = Options(T), callback = cb)
            elseif mode === :solve_bang_1
                solver = init(prob_a, x₀_a, Newton(), p_a)
                x, st = solve!(solver; callback = cb)
            elseif mode === :solve_bang_2
                solver = init(prob_a, x₀_a, Newton(), p_a)
                x, st = solve!(solver, copy(x₀_a), p_a; callback = cb)
            else
                m = Adapt.adapt(ToReal{R}(), Newton())
                xc = copy(x₀_a)
                state = init_state(m, prob_a, xc, p_a)
                x, st, _ = solve!!(state, prob_a, xc, m, p_a, Options(T); callback = cb)
            end
            @test Array(x) == Array(xa_ref)
            @test st == sta_ref
            @test iters == collect(Int32(1):sta_ref.iterations)
            @test all(norms_ok)
        end
    end
end

@testset "callback entry points on LeastSquaresProblem with LevenbergMarquardt, $T" for T in REAL_ELTYPES
    allowscalar(false)
    p_s = SVector{3, T}(4, 9, 5)
    x₀_s = SVector{2, T}(30, 50)
    prob_s = LeastSquaresProblem(lsq_callback_r, 3)
    prob_s_nop = LeastSquaresProblem((x, _) -> lsq_callback_r(x, p_s), 3)
    lm_host = GaussNewton(; globalization = LevenbergMarquardt())
    x_ref, st_ref = solve(prob_s, x₀_s, lm_host, p_s)
    @test st_ref.code === SUCCESS
    @test st_ref.iterations >= 3

    for mode in (:solve, :default, :options, :solve_bang_1, :solve_bang_2, :solve_bang_bang)
        iters = Int32[]
        norms_ok = Bool[]
        cb = (x, Fx, st) -> begin
            push!(iters, st.iterations)
            push!(norms_ok, isapprox(st.fnorm, rnorm(Fx); rtol = 8 * eps(T)))
            return false
        end
        if mode === :solve
            x, st = solve(prob_s, x₀_s, lm_host, p_s; callback = cb)
        elseif mode === :default
            x_d, st_d = solve(prob_s_nop, x₀_s)
            x, st = solve(prob_s_nop, x₀_s; callback = cb)
            @test x == x_d && st == st_d
            @test iters == collect(Int32(1):st_d.iterations)
            @test all(norms_ok)
            continue
        elseif mode === :options
            x, st = solve(prob_s, x₀_s, lm_host, p_s; options = Options(T), callback = cb)
        elseif mode === :solve_bang_1
            solver = init(prob_s, x₀_s, lm_host, p_s)
            x, st = solve!(solver; callback = cb)
        elseif mode === :solve_bang_2
            solver = init(prob_s, x₀_s, lm_host, p_s)
            x, st = solve!(solver, x₀_s, p_s; callback = cb)
        else
            m = Adapt.adapt(ToReal{T}(), lm_host)
            state = init_state(m, prob_s, x₀_s, p_s)
            x, st, _ = solve!!(state, prob_s, x₀_s, m, p_s, Options(T); callback = cb)
        end
        @test x == x_ref
        @test st == st_ref
        @test iters == collect(Int32(1):st_ref.iterations)
        @test all(norms_ok)
    end

    for AT in ARRAY_BACKENDS
        x₀_a = AT(T[30, 50])
        p_a = AT(T[4, 9, 5])
        prob_a = LeastSquaresProblem(lsq_callback_r!, 3)
        # `LevenbergMarquardt` on `JLArray` requires `SVDFactorization()` with `scaling = :none`
        lm_a = AT === Array ? lm_host :
               GaussNewton(; linsolve = SVDFactorization(),
            globalization = LevenbergMarquardt(; scaling = :none))
        xa_ref, sta_ref = solve(prob_a, x₀_a, lm_a, p_a)
        @test sta_ref.code === SUCCESS
        @test sta_ref.iterations >= 3
        for mode in (:solve, :options, :solve_bang_1, :solve_bang_2, :solve_bang_bang)
            iters = Int32[]
            norms_ok = Bool[]
            cb = (x, Fx, st) -> begin
                push!(iters, st.iterations)
                push!(norms_ok, isapprox(st.fnorm, rnorm(Fx); rtol = 8 * eps(T)))
                return false
            end
            if mode === :solve
                x, st = solve(prob_a, x₀_a, lm_a, p_a; callback = cb)
            elseif mode === :options
                x, st = solve(prob_a, x₀_a, lm_a, p_a; options = Options(T), callback = cb)
            elseif mode === :solve_bang_1
                solver = init(prob_a, x₀_a, lm_a, p_a)
                x, st = solve!(solver; callback = cb)
            elseif mode === :solve_bang_2
                solver = init(prob_a, x₀_a, lm_a, p_a)
                x, st = solve!(solver, copy(x₀_a), p_a; callback = cb)
            else
                m = Adapt.adapt(ToReal{T}(), lm_a)
                xc = copy(x₀_a)
                state = init_state(m, prob_a, xc, p_a)
                x, st, _ = solve!!(state, prob_a, xc, m, p_a, Options(T); callback = cb)
            end
            @test Array(x) == Array(xa_ref)
            @test st == sta_ref
            @test iters == collect(Int32(1):sta_ref.iterations)
            @test all(norms_ok)
        end
    end
end

@testset "scalar LeastSquaresProblem callback receives Number iterate, $T" for T in REAL_ELTYPES
    prob = LeastSquaresProblem((x, p) -> SVector(x^2 - T(4), x - T(2)), 2)
    x₀ = T(30)
    m = Adapt.adapt(ToReal{T}(), GaussNewton())

    for mode in (:solve, :solve_bang, :solve_bang_bang)
        seen_types = DataType[]
        seen_xs = T[]
        cb_stop = (x, Fx, st) -> begin
            push!(seen_types, typeof(x))
            push!(seen_xs, x isa Number ? x : first(x))
            return st.iterations == Int32(1)
        end
        if mode === :solve
            x, st = solve(prob, x₀, GaussNewton(); callback = cb_stop)
        elseif mode === :solve_bang
            solver = init(prob, x₀, GaussNewton())
            x, st = solve!(solver; callback = cb_stop)
        else
            state = init_state(m, prob, x₀, nothing)
            x, st, _ = solve!!(state, prob, x₀, m, nothing, Options(T); callback = cb_stop)
        end
        @test x isa T
        @test st.code === STALLED
        @test st.iterations == Int32(1)
        @test seen_types == [T]
        @test length(seen_xs) == 1
        @test x == seen_xs[1]
        @test x != x₀
    end
end

@testset "callback early stop returns STALLED through finish!! and preserves solver state, $T" for T in REAL_ELTYPES
    # (a) `NonlinearProblem` with `Newton()`, `Wrapped` hook verification, and final-step stop
    prob_nl = square_problem()
    x₀_nl = SVector{2, T}(30, 50)
    p_nl = SVector{2, T}(4, 9)
    seen_nl = SVector{2, T}[]
    x_nl, st_nl = solve(prob_nl, x₀_nl, Newton(), p_nl; max_iterations = 20,
        callback = (x, Fx, st) -> (push!(seen_nl, x); st.iterations == Int32(2)))
    @test st_nl.code === STALLED
    @test st_nl.iterations == Int32(2)
    @test length(seen_nl) == 2
    @test x_nl == seen_nl[2]
    @test x_nl != x₀_nl

    # `finish!!` runs once on callback early stop (verified via `Wrapped` with `restore = true`)
    empty!(HOOK_LOG)
    seen_w = SVector{2, T}[]
    x_w, st_w = solve(prob_nl, x₀_nl, Wrapped(Newton(), true), p_nl; max_iterations = 20,
        callback = (x, Fx, st) -> (push!(seen_w, x); st.iterations == Int32(2)))
    @test HOOK_LOG == [:start, :finish]
    @test st_w.code === STALLED
    @test st_w.iterations == Int32(2)
    @test length(seen_w) == 2
    @test x_w == seen_w[1]

    # Stop on the final step `k = max_iterations` returns `STALLED`, not `MAXITERS`
    calls_cap = Ref(0)
    _, st_cap = solve(prob_nl, x₀_nl, Newton(), p_nl; max_iterations = 2,
        callback = (x, Fx, st) -> (calls_cap[] += 1; st.iterations == Int32(2)))
    @test st_cap.code === STALLED
    @test st_cap.iterations == Int32(2)
    @test calls_cap[] == 2

    # (b) `LeastSquaresProblem` with `LevenbergMarquardt`: damping and iterates match unstopped run
    p_ls = SVector{3, T}(4, 9, 5)
    x₀_ls = SVector{2, T}(30, 50)
    prob_ls = LeastSquaresProblem(lsq_callback_r, 3)
    m_lm = Adapt.adapt(ToReal{T}(), GaussNewton(; globalization = LevenbergMarquardt()))
    # Unstopped run capped at 2 iterations vs early stop at step 2 with `max_iterations = 20`
    state_ref = init_state(m_lm, prob_ls, x₀_ls, p_ls)
    x_lm_ref, st_lm_ref, state_lm_ref = solve!!(
        state_ref, prob_ls, x₀_ls, m_lm, p_ls, Options(T; max_iterations = 2))
    @test st_lm_ref.code === MAXITERS
    @test st_lm_ref.iterations == Int32(2)
    seen_lm = SVector{2, T}[]
    state_cb = init_state(m_lm, prob_ls, x₀_ls, p_ls)
    x_lm_cb, st_lm_cb, state_lm_cb = solve!!(
        state_cb, prob_ls, x₀_ls, m_lm, p_ls, Options(T; max_iterations = 20);
        callback = (x, Fx, st) -> (push!(seen_lm, x); st.iterations == Int32(2)))
    @test st_lm_cb.code === STALLED
    @test st_lm_cb.iterations == Int32(2)
    @test length(seen_lm) == 2
    @test x_lm_cb == x_lm_ref
    @test isequal(state_lm_cb.rule, state_lm_ref.rule)
    # Restarting `solve` with `max_iterations = 1` resets LM damping between steps 1 and 2,
    # whereas the callback solve preserves it and matches the unstopped solve's first two steps.
    m_lm10 = Adapt.adapt(ToReal{T}(),
        GaussNewton(; globalization = LevenbergMarquardt(; μ₀ = T(10))))
    x_lm10_ref, _ = solve(prob_ls, x₀_ls, m_lm10, p_ls; max_iterations = 2)
    x_lm10_cb, st_lm10_cb = solve(prob_ls, x₀_ls, m_lm10, p_ls; max_iterations = 20,
        callback = (x, Fx, st) -> st.iterations == Int32(2))
    x_lm_r1, _ = solve(prob_ls, x₀_ls, m_lm10, p_ls; max_iterations = 1)
    x_lm_r2, _ = solve(prob_ls, x_lm_r1, m_lm10, p_ls; max_iterations = 1)
    @test st_lm10_cb.code === STALLED && st_lm10_cb.iterations == Int32(2)
    @test x_lm10_cb == x_lm10_ref
    @test x_lm10_cb != x_lm_r2
    full_lm = SVector{2, T}[]
    solve(prob_ls, x₀_ls, m_lm, p_ls; max_iterations = 20,
        callback = (x, Fx, st) -> (push!(full_lm, x); false))
    @test length(full_lm) > 2
    @test seen_lm == full_lm[1:2]

    # (c) `LeastSquaresProblem` with `GaussNewton(; globalization = Backtracking(), best = true)`
    # and with `Static(), best = true` where step 2 has a strictly larger residual than step 1
    m_bt_best = GaussNewton(; globalization = Backtracking(), best = true)
    empty!(HOOK_LOG)
    seen_bt = SVector{2, T}[]
    x_bt, st_bt = solve(prob_ls, x₀_ls, Wrapped(m_bt_best), p_ls; max_iterations = 20,
        callback = (x, Fx, st) -> (push!(seen_bt, x); st.iterations == Int32(2)))
    @test st_bt.code === STALLED
    @test st_bt.iterations == Int32(2)
    @test length(seen_bt) == 2
    @test HOOK_LOG == [:start, :finish]
    @test x_bt == seen_bt[2]

    # Nonzero-residual least-squares problem where step 2 overshoots to a larger residual than step 1:
    # `r(x) = (x² + 1, 1/10)` from `x₀ = -0.75` steps to `x₁ ≈ 0.2917` (`‖r‖ ≈ 1.09`) then
    # `x₂ ≈ -1.568` (`‖r‖ ≈ 3.46 > ‖r(x₁)‖`). Stopping at step 2 restores `x₁` through `finish!!`.
    prob_osc = LeastSquaresProblem((x, _) -> SVector(x[1]^2 + one(T), T(1) / 10), 2)
    x₀_osc = SVector(T(-0.75))
    seen_osc = SVector{1, T}[]
    fnorms_osc = T[]
    x_osc, st_osc = solve(prob_osc, x₀_osc,
        GaussNewton(; globalization = Static(), best = true);
        max_iterations = 20,
        callback = (x, Fx, st) -> (push!(seen_osc, x); push!(fnorms_osc, st.fnorm);
            st.iterations == Int32(2)))
    @test st_osc.code === STALLED
    @test st_osc.iterations == Int32(2)
    @test length(seen_osc) == 2
    @test fnorms_osc[2] > fnorms_osc[1]
    @test x_osc == seen_osc[1]
    @test st_osc.fnorm == fnorms_osc[1]

    # Same `best = true` early-stop restoration on `Array` (R3)
    prob_osc_a = LeastSquaresProblem(
        (r, x, _) -> (r[1] = x[1]^2 + one(T); r[2] = T(1) / 10; r), 2)
    seen_osc_a = Vector{T}[]
    fnorms_osc_a = T[]
    x_osc_a, st_osc_a = solve(prob_osc_a, T[-0.75],
        GaussNewton(; globalization = Static(), best = true);
        max_iterations = 20,
        callback = (x, Fx, st) -> (
            push!(seen_osc_a, copy(x)); push!(fnorms_osc_a, st.fnorm);
            st.iterations == Int32(2)))
    @test st_osc_a.code === STALLED
    @test st_osc_a.iterations == Int32(2)
    @test fnorms_osc_a[2] > fnorms_osc_a[1]
    @test x_osc_a == seen_osc_a[1]
    @test st_osc_a.fnorm == fnorms_osc_a[1]

    # (d) `VariableProjection` with `GaussNewton(; globalization = LevenbergMarquardt())` (R1 & R3),
    # across `:kaufman`/`:golub_pereyra`, `linear_inner = true`/`false`, and `JLArray`
    for jm in (:kaufman, :golub_pereyra), li in (true, false)

        vp_s = VariableProjection(LeastSquaresProblem(vp_callback_r, 5), (1,);
            jacobian_mode = jm, linear_inner = li)
        x₀_vp_s = SVector{2, T}(T(1), T(5))
        seen_vp_s = SVector{2, T}[]
        lens_vp_s = Int[]
        fnorms_vp_s = Bool[]
        x_vp_s, st_vp_s = solve(vp_s, x₀_vp_s, m_lm; max_iterations = 20,
            callback = (x, Fx, st) -> (
                push!(seen_vp_s, x);
                push!(lens_vp_s, length(Fx));
                push!(fnorms_vp_s, isapprox(st.fnorm, rnorm(Fx); rtol = 8 * eps(T)));
                st.iterations == Int32(2)))
        @test st_vp_s.code === STALLED
        @test st_vp_s.iterations == Int32(2)
        @test length(seen_vp_s) == 2
        @test lens_vp_s == [5, 5]
        @test all(fnorms_vp_s)
        @test x_vp_s == seen_vp_s[2]
        @test x_vp_s[1] != x₀_vp_s[1] && x_vp_s[2] != x₀_vp_s[2]
        x_vp_s_ref, _ = solve(vp_s, x₀_vp_s, m_lm; max_iterations = 2)
        @test x_vp_s == x_vp_s_ref
    end

    vp_a = VariableProjection(LeastSquaresProblem(vp_callback_r!, 5), (1,))
    x₀_vp_a = T[1, 5]
    seen_vp_a = Vector{T}[]
    lens_vp_a = Int[]
    fnorms_vp_a = Bool[]
    x_vp_a, st_vp_a = solve(vp_a, x₀_vp_a, m_lm; max_iterations = 20,
        callback = (x, Fx, st) -> (
            push!(seen_vp_a, copy(x));
            push!(lens_vp_a, length(Fx));
            push!(fnorms_vp_a, isapprox(st.fnorm, rnorm(Fx); rtol = 8 * eps(T)));
            st.iterations == Int32(2)))
    @test st_vp_a.code === STALLED
    @test st_vp_a.iterations == Int32(2)
    @test length(seen_vp_a) == 2
    @test lens_vp_a == [5, 5]
    @test all(fnorms_vp_a)
    @test x_vp_a == seen_vp_a[2]
    x_vp_a_ref, _ = solve(vp_a, x₀_vp_a, m_lm; max_iterations = 2)
    @test x_vp_a == x_vp_a_ref
    # `solve!` on `VariableProjection` also forwards `callback`
    solver_vp = init(vp_a, copy(x₀_vp_a), m_lm; max_iterations = 20)
    calls_vp = Ref(0)
    x_vp_b, st_vp_b = solve!(solver_vp;
        callback = (x, Fx, st) -> (calls_vp[] += 1; st.iterations == Int32(2)))
    @test st_vp_b.code === STALLED && st_vp_b.iterations == Int32(2) && calls_vp[] == 2
    @test x_vp_b == x_vp_a

    # `VariableProjection` on `JLArray` under `allowscalar(false)`
    allowscalar(false)
    t_vp_d = JLArray(T.(collect(VP_TS)))
    d_vp_d = JLArray(T.(collect(VP_YS)))
    vp_d = VariableProjection(LeastSquaresProblem(vp_callback_dev!, 5), (1,))
    lm_dev = GaussNewton(; linsolve = SVDFactorization(),
        globalization = LevenbergMarquardt(; scaling = :none))
    x₀_vp_d = JLArray(T[1, 5])
    calls_vp_d = Ref(0)
    fnorms_vp_d = Bool[]
    x_vp_d, st_vp_d = solve(vp_d, x₀_vp_d, lm_dev, (t_vp_d, d_vp_d); max_iterations = 20,
        callback = (x, Fx, st) -> (
            calls_vp_d[] += 1;
            push!(fnorms_vp_d, isapprox(st.fnorm, rnorm(Fx); rtol = 8 * eps(T)));
            st.iterations == Int32(2)))
    x_vp_d_ref, _ = solve(vp_d, x₀_vp_d, lm_dev, (t_vp_d, d_vp_d); max_iterations = 2)
    @test st_vp_d.code === STALLED && st_vp_d.iterations == Int32(2) && calls_vp_d[] == 2
    @test Array(x_vp_d) == Array(x_vp_d_ref) && all(fnorms_vp_d)

    # Array-backed `VariableProjection` with `linear_inner = false`: diagnostic refresh re-runs
    # the inner solve into `ws.Fz_buf`, so `callback` must receive a pre-refresh `Fx` consistent
    # with `x` and `status.fnorm` across every exit that refreshes diagnostics (`step_converged`,
    # pre- and post-refresh `stationary_converged`, `contracted`) and on a continuing step after a
    # refuted `stationary_converged` check.
    vp_nl_a = VariableProjection(LeastSquaresProblem(vp_nonlinear_r!, 3), (1,);
        linear_inner = false, inner_options = Options(T; max_iterations = 1))
    opt_vp_step = Options(
        T; f_abstol = 0, f_reltol = 0, x_abstol = T(100), kappa = T(1e-6),
        max_iterations = 5)
    vp_step_ok = Bool[]
    _, st_vp_step = solve(vp_nl_a, T[10, 5], GaussNewton(); options = opt_vp_step,
        callback = (x, Fx, st) -> begin
            r_x = zeros(T, 3)
            vp_nonlinear_r!(r_x, x, nothing)
            push!(vp_step_ok,
                isapprox(st.fnorm, rnorm(Fx); rtol = 8 * eps(T)) &&
                    isapprox(Fx, r_x; rtol = 8 * eps(T)))
            return false
        end)
    @test st_vp_step.code === STALLED && st_vp_step.iterations == Int32(1)
    @test vp_step_ok == [true]

    opt_vp_stat = Options(
        T; f_abstol = 0, f_reltol = 0, g_tol = T(1), max_iterations = 5)
    vp_stat_ok = Bool[]
    _, st_vp_stat = solve(vp_nl_a, T[10, 5], GaussNewton(); options = opt_vp_stat,
        callback = (x, Fx, st) -> begin
            r_x = zeros(T, 3)
            vp_nonlinear_r!(r_x, x, nothing)
            push!(vp_stat_ok,
                isapprox(st.fnorm, rnorm(Fx); rtol = 8 * eps(T)) &&
                    isapprox(Fx, r_x; rtol = 8 * eps(T)))
            return false
        end)
    @test st_vp_stat.code === SUCCESS && st_vp_stat.stationary === true
    @test !isempty(vp_stat_ok) && all(vp_stat_ok)

    # Post-refresh `stationary_converged` exit: pre-refresh `gradratio` exceeds `g_tol`,
    # `step_converged` triggers the diagnostic refresh, and post-refresh `gradratio <= g_tol`.
    opt_vp_stat_post = Options(
        T; f_abstol = 0, f_reltol = 0, x_abstol = T(100), kappa = T(1e-6),
        g_tol = T(0.1), max_iterations = 5)
    vp_stat_post_ok = Bool[]
    _, st_vp_stat_post = solve(vp_nl_a, T[10, 5], GaussNewton();
        options = opt_vp_stat_post,
        callback = (x, Fx, st) -> begin
            r_x = zeros(T, 3)
            vp_nonlinear_r!(r_x, x, nothing)
            push!(vp_stat_post_ok,
                isapprox(st.fnorm, rnorm(Fx); rtol = 8 * eps(T)) &&
                    isapprox(Fx, r_x; rtol = 8 * eps(T)))
            return false
        end)
    @test st_vp_stat_post.code === SUCCESS && st_vp_stat_post.stationary === true &&
          st_vp_stat_post.iterations == Int32(1)
    @test vp_stat_post_ok == [true]

    # Non-closing callback after a refuted `stationary_converged` refresh: pre-refresh
    # `gradratio <= g_tol` runs `refresh_diagnostics!!`, post-refresh `gradratio > g_tol`
    # continues to the non-closing callback call on step 1.
    opt_vp_loop = Options(
        T; f_abstol = 0, f_reltol = 0, x_abstol = 0, x_reltol = 0,
        g_tol = T(0.01), max_iterations = 2)
    vp_loop_ok = Bool[]
    _, st_vp_loop = solve(vp_nl_a, T[10, 1], GaussNewton(); options = opt_vp_loop,
        callback = (x, Fx, st) -> begin
            r_x = zeros(T, 3)
            vp_nonlinear_r!(r_x, x, nothing)
            push!(vp_loop_ok,
                isapprox(st.fnorm, rnorm(Fx); rtol = 8 * eps(T)) &&
                    isapprox(Fx, r_x; rtol = 8 * eps(T)))
            return st.iterations == Int32(1)
        end)
    @test st_vp_loop.code === STALLED && st_vp_loop.stationary === false &&
          st_vp_loop.iterations == Int32(1)
    @test vp_loop_ok == [true]

    # `contracted` exit on array-backed `VariableProjection` after diagnostic refresh.
    opt_vp_con = Options(
        T; f_abstol = 0, f_reltol = 0, g_tol = 0, x_abstol = T(10), x_reltol = 0,
        kappa = T(0.99), min_iterations = 3, max_iterations = 10)
    vp_con_ok = Bool[]
    _, st_vp_con = solve(vp_nl_a, T[100, 5], GaussNewton(); options = opt_vp_con,
        callback = (x, Fx, st) -> begin
            r_x = zeros(T, 3)
            vp_nonlinear_r!(r_x, x, nothing)
            push!(vp_con_ok,
                isapprox(st.fnorm, rnorm(Fx); rtol = 8 * eps(T)) &&
                    isapprox(Fx, r_x; rtol = 8 * eps(T)))
            return false
        end)
    @test st_vp_con.code === SUCCESS && st_vp_con.contracted === true &&
          st_vp_con.iterations == Int32(3)
    @test vp_con_ok == [true, true, true]

    # (e) `JLArray` early stop under `allowscalar(false)` on `NonlinearProblem` and
    # `LeastSquaresProblem`
    prob_nl_d = NonlinearProblem((y, x, p) -> (y .= x .* x .- p; y))
    calls_nl_d = Ref(0)
    x_nl_d, st_nl_d = solve(prob_nl_d, JLArray(T[30, 50]), Newton(), JLArray(T[4, 9]);
        max_iterations = 20,
        callback = (x, Fx, st) -> (calls_nl_d[] += 1; st.iterations == Int32(2)))
    @test st_nl_d.code === STALLED && st_nl_d.iterations == Int32(2) &&
          calls_nl_d[] == 2 && x_nl_d isa JLArray

    prob_ls_d = LeastSquaresProblem(lsq_callback_r!, 3)
    calls_ls_d = Ref(0)
    x_ls_d, st_ls_d = solve(prob_ls_d, JLArray(T[30, 50]), lm_dev, JLArray(T[4, 9, 5]);
        max_iterations = 20,
        callback = (x, Fx, st) -> (calls_ls_d[] += 1; st.iterations == Int32(2)))
    @test st_ls_d.code === STALLED && st_ls_d.iterations == Int32(2) &&
          calls_ls_d[] == 2 && x_ls_d isa JLArray
end

@testset "callback early stop on complex NonlinearProblem, $T" for T in filter(
    t -> t <: Complex, ELTYPES)
    prob = square_problem()
    x₀ = SVector{2, T}(30 + 1im, 50 - 2im)
    p = SVector{2, T}(4, 9)
    seen = SVector{2, T}[]
    x, st = solve(prob, x₀, Newton(), p; max_iterations = 20,
        callback = (x, Fx, st) -> (push!(seen, x); st.iterations == Int32(2)))
    @test st.code === STALLED
    @test st.iterations == Int32(2)
    @test length(seen) == 2
    @test x == seen[2] && eltype(x) === T
end

@testset "non-accepted, zero-iteration and discarded steps never invoke callback, $T" for T in REAL_ELTYPES
    # (a) Zero-iteration exits: `NONFINITE` start, already converged, `max_iterations = 0`
    prob = square_problem()
    x₀ = SVector{2, T}(30, 50)
    p = SVector{2, T}(4, 9)
    fnorm₀ = rnorm(prob.F(x₀, p))
    for (pᵢ, kwargs, code) in (
        (SVector{2, T}(T(Inf), T(9)), (;), NONFINITE),
        (p, (; f_abstol = 2 * fnorm₀), SUCCESS),
        (p, (; max_iterations = 0), MAXITERS))
        calls = Ref(0)
        _, st = solve(prob, x₀, Newton(), pᵢ; kwargs...,
            callback = (x, Fx, st) -> (calls[] += 1; false))
        @test st.code === code
        @test st.iterations == Int32(0)
        @test calls[] == 0
    end

    # (b) Non-accepted steps via `Creep`: `STALLED`, `SINGULAR`, `NONFINITE`, `MAXITERS`,
    # and zero-step `LINESEARCH_FAILED`
    prob_one = NonlinearProblem((x, _) -> one.(x))
    x1 = SVector{2, T}(1, 1)
    opt_creep = Options(T; x_abstol = 0, x_reltol = 0, max_stalls = 3, max_iterations = 10)
    for (c, expected_code) in (
        (Creep(STALLED, 1e-3, false), STALLED),
        (Creep(SINGULAR, 1e-3, false), SINGULAR),
        (Creep(NONFINITE, 1e-3, false), NONFINITE),
        (Creep(MAXITERS, 1e-3, false), MAXITERS),
        (Creep(LINESEARCH_FAILED, 0.0, false), LINESEARCH_FAILED),
        (Creep(LINESEARCH_FAILED, NaN, false), MAXITERS),
        (Creep(LINESEARCH_FAILED, Inf, false), MAXITERS))
        calls = Ref(0)
        _, st, _ = solve!!(
            init_state(c, prob_one, x1, nothing), prob_one, x1, c, nothing, opt_creep;
            callback = (x, Fx, st) -> (calls[] += 1; false))
        @test st.code === expected_code
        @test calls[] == 0
    end
    @test !GS._accepted_step(
        StepInfo{T}(LINESEARCH_FAILED, one(T), T(NaN), Int32(0), false, false))
    @test !GS._accepted_step(
        StepInfo{T}(LINESEARCH_FAILED, one(T), T(Inf), Int32(0), false, false))

    # Accepted `LINESEARCH_FAILED` with nonzero `stepnorm` DOES invoke `callback`
    c_ls_acc = Creep(LINESEARCH_FAILED, 1e-3, false)
    calls_ls = Ref(0)
    _, st_ls, _ = solve!!(init_state(c_ls_acc, prob_one, x1, nothing), prob_one, x1,
        c_ls_acc, nothing, opt_creep;
        callback = (x, Fx, st) -> (calls_ls[] += 1; st.iterations == Int32(2)))
    @test st_ls.code === STALLED
    @test st_ls.iterations == Int32(2)
    @test calls_ls[] == 2

    # (c) `LevenbergMarquardt` exceeding `μ_max` returns `STALLED` step without calling `callback`
    prob_lm_stall = LeastSquaresProblem(
        (x, _) -> SVector(exp(x[1]) - one(T), x[1]^2 - one(T)), 2)
    lm_tiny = GaussNewton(;
        globalization = LevenbergMarquardt(; μ₀ = T(1e-2), μ_max = T(1e-2),
        ρ_accept = T(0.99)))
    calls_lm_stall = Ref(0)
    _, st_lm_stall = solve(prob_lm_stall, SVector(T(5)), lm_tiny;
        max_stalls = 1, max_iterations = 5,
        callback = (x, Fx, st) -> (calls_lm_stall[] += 1; false))
    @test st_lm_stall.code === STALLED
    @test st_lm_stall.iterations == Int32(1)
    @test calls_lm_stall[] == 0

    # (d) Inner rejected `LevenbergMarquardt` trials do NOT invoke `callback`
    # Rosenbrock from `(-1.2, 1)` with small initial damping rejects inner LM trials before
    # accepting outer steps; `callback` runs once per accepted outer step only.
    prob_lm_rej = LeastSquaresProblem(
        (x, _) -> SVector(one(T) - x[1], T(10) * (x[2] - x[1]^2)), 2)
    m_lm_rej = GaussNewton(; globalization = LevenbergMarquardt(; μ₀ = T(1e-6)))
    calls_rej = Ref(0)
    _, st_rej = solve(prob_lm_rej, SVector{2, T}(T(-1.2), one(T)), m_lm_rej;
        callback = (x, Fx, st) -> (calls_rej[] += 1; false))
    @test st_rej.code === SUCCESS
    @test st_rej.step_failures >= 1
    @test calls_rej[] == Int(st_rej.iterations)

    # (e) Discarded `keeps_step_start` step never invokes `callback`
    # From `t = 1`, step 1 reaches `t = 0` (accepted, 1 callback call); step 2 moves to `t = -1`
    # without lowering `‖r‖` and is discarded by `keeps_step_start`.
    g_tol = Options(T).g_tol
    A = T(6)
    c_kss = g_tol / 10
    L(t) = t + A * (3 * t^2 - 2 * t^3)
    dL(t) = 1 + 6 * A * t * (1 - t)
    r1(t) = c_kss * exp(L(t))
    prob_kss = LeastSquaresProblem(
        (x, _) -> SVector(r1(x[1]), one(T)),
        (x, _) -> SMatrix{2, 1, T, 2}(r1(x[1]) * dL(x[1]), zero(T)))
    seen_kss = SVector{1, T}[]
    x_kss, st_kss = solve(prob_kss, SVector{1, T}(one(T)), GaussNewton();
        callback = (x, Fx, st) -> (push!(seen_kss, x); false))
    @test st_kss.code === SUCCESS
    @test st_kss.stationary === true
    @test st_kss.iterations == Int32(1)
    @test abs(x_kss[1]) <= 8 * eps(T)
    @test length(seen_kss) == 1
    @test abs(seen_kss[1][1]) <= 8 * eps(T)

    # Same discarded `keeps_step_start` step on `Array` (R3)
    prob_kss_a = LeastSquaresProblem(
        (r, x, _) -> (r[1] = r1(x[1]); r[2] = one(T); r),
        (J, x, _) -> (J[1, 1] = r1(x[1]) * dL(x[1]); J[2, 1] = zero(T); J),
        2)
    seen_kss_a = Vector{T}[]
    x_kss_a, st_kss_a = solve(prob_kss_a, T[1], GaussNewton();
        callback = (x, Fx, st) -> (push!(seen_kss_a, copy(x)); false))
    @test st_kss_a.code === SUCCESS && st_kss_a.stationary === true &&
          st_kss_a.iterations == Int32(1)
    @test abs(x_kss_a[1]) <= 8 * eps(T) && length(seen_kss_a) == 1

    # (f) Non-accepted steps reaching `residual_converged` (`STALLED`) or `stationary_converged`
    # (zero-step `LINESEARCH_FAILED`) never invoke `callback`
    c_sc = StalledConverge()
    opt_sc = Options(T; f_abstol = T(0.5), x_abstol = 0, x_reltol = 0, max_iterations = 5)
    calls_sc = Ref(0)
    _, st_sc, _ = solve!!(
        init_state(c_sc, prob_one, x1, nothing), prob_one, x1, c_sc, nothing, opt_sc;
        callback = (x, Fx, st) -> (calls_sc[] += 1; false))
    @test st_sc.code === SUCCESS
    @test st_sc.iterations == Int32(1)
    @test calls_sc[] == 0

    prob_ls_stat = LeastSquaresProblem((x, _) -> SVector(x[1], one(T)), 2)
    w_lsf = LSFailZeroStat(GaussNewton())
    x0_ls_stat = SVector{1, T}(zero(T))
    opt_lsf = Options(T; f_abstol = 0, f_reltol = 0, min_iterations = 0)
    calls_lsf = Ref(0)
    _, st_lsf, _ = solve!!(
        init_state(w_lsf, prob_ls_stat, x0_ls_stat, nothing), prob_ls_stat, x0_ls_stat,
        w_lsf, nothing, opt_lsf;
        callback = (x, Fx, st) -> (calls_lsf[] += 1; false))
    @test st_lsf.code === SUCCESS
    @test st_lsf.stationary === true
    @test st_lsf.iterations == Int32(1)
    @test calls_lsf[] == 0
end

@testset "accepted steps ending by a solver test still invoke callback, $T" for T in REAL_ELTYPES
    # (a) `residual_converged`
    prob_nl = square_problem()
    x₀_nl = SVector{2, T}(30, 50)
    p_nl = SVector{2, T}(4, 9)
    log_res = Tuple{SVector{2, T}, GS.ReturnCode, Bool, Bool}[]
    x_res, st_res = solve(prob_nl, x₀_nl, Newton(), p_nl;
        callback = (x, Fx, st) -> (
            push!(log_res, (x, st.code, st.stationary, st.contracted)); false))
    @test st_res.code === SUCCESS
    @test length(log_res) == Int(st_res.iterations)
    @test log_res[end] == (x_res, SUCCESS, false, false)
    # Returning `true` on the already-converged step keeps `SUCCESS`
    calls_res_t = Ref(0)
    x_res_t, st_res_t = solve(prob_nl, x₀_nl, Newton(), p_nl;
        callback = (x, Fx, st) -> (calls_res_t[] += 1; st.iterations == st_res.iterations))
    @test st_res_t.code === SUCCESS
    @test x_res_t == x_res
    @test calls_res_t[] == Int(st_res.iterations)

    # (b) `stationary_converged` without `keeps_step_start`
    prob_stat = LeastSquaresProblem((x, _) -> SVector(x[1] - T(2), one(T)), 2)
    log_stat = Tuple{SVector{1, T}, GS.ReturnCode, Bool}[]
    x_stat, st_stat = solve(prob_stat, SVector{1, T}(T(10)), GaussNewton();
        callback = (x, Fx, st) -> (push!(log_stat, (x, st.code, st.stationary)); false))
    @test st_stat.code === SUCCESS && st_stat.stationary === true
    @test length(log_stat) == Int(st_stat.iterations)
    @test log_stat[end] == (x_stat, SUCCESS, true)
    # Returning `true` on the final stationary step keeps `SUCCESS`
    calls_stat_t = Ref(0)
    _, st_stat_t = solve(prob_stat, SVector{1, T}(T(10)), GaussNewton();
        callback = (x, Fx, st) -> (
            calls_stat_t[] += 1; st.iterations == st_stat.iterations))
    @test st_stat_t.code === SUCCESS && st_stat_t.stationary === true
    @test calls_stat_t[] == Int(st_stat.iterations)

    # (c) `contracted`
    prob_lin = NonlinearProblem((x, _) -> (T(99) / 100) * x)
    m_lin = Newton(; jacobian = (x, _) -> one(T))
    opt_con = Options(T; f_reltol = 0, x_abstol = T(1e-4))
    log_con = Tuple{T, GS.ReturnCode, Bool}[]
    x_con, st_con = solve(prob_lin, one(T), m_lin; options = opt_con,
        callback = (x, Fx, st) -> (push!(log_con, (x, st.code, st.contracted)); false))
    @test st_con.code === SUCCESS && st_con.contracted === true &&
          st_con.iterations == Int32(3)
    @test length(log_con) == 3
    @test log_con[end] == (x_con, SUCCESS, true)
    # Returning `true` on the contracted step keeps `SUCCESS`
    _, st_con_t = solve(prob_lin, one(T), m_lin; options = opt_con,
        callback = (x, Fx, st) -> st.iterations == Int32(3))
    @test st_con_t.code === SUCCESS && st_con_t.contracted === true

    # (d) `step_converged` (`STALLED`)
    opt_step = Options(T; f_reltol = 0, x_abstol = T(1e-4), kappa = T(1) / 1000)
    log_step = Tuple{T, GS.ReturnCode}[]
    x_step, st_step = solve(prob_lin, one(T), m_lin; options = opt_step,
        callback = (x, Fx, st) -> (push!(log_step, (x, st.code)); false))
    @test st_step.code === STALLED && st_step.iterations == Int32(3)
    @test length(log_step) == 3
    @test log_step[end] == (x_step, STALLED)

    # (e) Zero-step `SUCCESS` (`STALLED`)
    prob_one = NonlinearProblem((x, _) -> one.(x))
    c_zero = Creep(SUCCESS, 0.0, false)
    x1 = SVector{2, T}(1, 1)
    opt_zero = Options(
        T; x_abstol = 0, x_reltol = 0, min_iterations = 1, max_iterations = 5)
    log_zero = GS.ReturnCode[]
    _, st_zero, _ = solve!!(
        init_state(c_zero, prob_one, x1, nothing), prob_one, x1, c_zero, nothing, opt_zero;
        callback = (x, Fx, st) -> (push!(log_zero, st.code); false))
    @test st_zero.code === STALLED && st_zero.iterations == Int32(1)
    @test log_zero == [STALLED]

    # (f) Post-refresh `stationary_converged` exit (reached after `refresh_diagnostics!!` on
    # zero-step `SUCCESS`) invokes `callback` with `(SUCCESS, true)` and keeps `SUCCESS` on `true`
    prob_ls_zstat = LeastSquaresProblem((x, _) -> SVector(x[1], one(T)), 2)
    w_zstat = ZeroStepStat(GaussNewton())
    x0_zstat = SVector{1, T}(zero(T))
    opt_zstat = Options(
        T; f_abstol = 0, f_reltol = 0, x_abstol = 0, x_reltol = 0, min_iterations = 1)
    log_zstat = Tuple{GS.ReturnCode, Bool}[]
    _, st_zstat, _ = solve!!(
        init_state(w_zstat, prob_ls_zstat, x0_zstat, nothing), prob_ls_zstat, x0_zstat,
        w_zstat, nothing, opt_zstat;
        callback = (x, Fx, st) -> (push!(log_zstat, (st.code, st.stationary)); true))
    @test st_zstat.code === SUCCESS && st_zstat.stationary === true
    @test log_zstat == [(SUCCESS, true)]

    # (g) `roundoff_stop` (`STALLED`) invokes `callback` on the closing step
    m_ro = RoundoffTurn()
    opt_ro = Options(T; f_reltol = 0, f_abstol = 0, x_abstol = 0, x_reltol = 0,
        roundoff = true, min_iterations = 1, max_iterations = 10)
    x_ro_ref, st_ro_ref, _ = solve!!(
        init_state(m_ro, prob_one, x1, nothing), prob_one, x1, m_ro, nothing, opt_ro)
    log_ro = Tuple{GS.ReturnCode, Int32}[]
    x_ro, st_ro, _ = solve!!(
        init_state(m_ro, prob_one, x1, nothing), prob_one, x1, m_ro, nothing, opt_ro;
        callback = (x, Fx, st) -> (push!(log_ro, (st.code, st.iterations)); false))
    @test st_ro_ref.code === STALLED && st_ro_ref.iterations == Int32(3)
    @test x_ro == x_ro_ref && st_ro == st_ro_ref
    @test length(log_ro) == 3
    @test log_ro[end] == (STALLED, Int32(3))
    log_ro_t = Tuple{GS.ReturnCode, Int32}[]
    _, st_ro_t, _ = solve!!(
        init_state(m_ro, prob_one, x1, nothing), prob_one, x1, m_ro, nothing, opt_ro;
        callback = (x, Fx, st) -> (
            push!(log_ro_t, (st.code, st.iterations)); st.iterations == Int32(3)))
    @test st_ro_t == st_ro_ref && log_ro_t[end] == (STALLED, Int32(3))
end

@testset "non-Bool callback return raises ArgumentError, $T" for T in REAL_ELTYPES
    prob = square_problem()
    x₀ = SVector{2, T}(30, 50)
    p = SVector{2, T}(4, 9)
    m = Adapt.adapt(ToReal{T}(), Newton())
    err_re = r"^ArgumentError: `callback` must return a `Bool`, got "

    for bad_ret in (nothing, 1)
        cb = (x, Fx, st) -> bad_ret
        @test_throws err_re solve(prob, x₀, Newton(), p; callback = cb)
        solver = init(prob, x₀, Newton(), p)
        @test_throws err_re solve!(solver; callback = cb)
        state = init_state(m, prob, x₀, p)
        @test_throws err_re solve!!(state, prob, x₀, m, p, Options(T); callback = cb)
        # Also on a step that converges immediately on step 1
        prob_fast = NonlinearProblem((x, _) -> x .- T(2))
        @test_throws err_re solve(prob_fast, SVector{1, T}(T(5)), Newton(); callback = cb)
    end
end

@testset "Deflated and BlockEliminated support callback, $T" for T in REAL_ELTYPES
    # (a) `Deflated(::NonlinearProblem, roots)` in R1 and R3 across `solve`, `solve!`, `solve!!`
    prob_def_s = NonlinearProblem((x, _) -> x .* x .- T(4))
    def_s = Deflated(prob_def_s, (SVector{1, T}(T(-2)),))
    x₀_def_s = SVector{1, T}(T(10))
    m_n = Adapt.adapt(ToReal{T}(), Newton())

    for mode in (:solve, :options, :solve_bang, :solve_bang_bang)
        seen = SVector{1, T}[]
        inner_ok = Bool[]
        scaled_ok = Bool[]
        defl_diff = Bool[]
        cb = (x, Fx, st) -> begin
            push!(seen, x)
            fn_in = rnorm(prob_def_s.F(x, nothing))
            M = GS._deflate_scale(def_s, x)
            push!(inner_ok, isapprox(st.fnorm, fn_in; rtol = 8 * eps(T)))
            push!(scaled_ok, isapprox(st.fnorm, rnorm(Fx) / M; rtol = 8 * eps(T)))
            push!(defl_diff, !isapprox(fn_in, rnorm(Fx); rtol = 1e-3))
            return st.iterations == Int32(1)
        end
        if mode === :solve
            x, st = solve(def_s, x₀_def_s, Newton(); callback = cb)
        elseif mode === :options
            x, st = solve(def_s, x₀_def_s, Newton(); options = Options(T), callback = cb)
        elseif mode === :solve_bang
            solver = init(def_s, x₀_def_s, Newton())
            x, st = solve!(solver; callback = cb)
        else
            state = init_state(m_n, def_s, x₀_def_s, nothing)
            x, st, _ = solve!!(state, def_s, x₀_def_s, m_n, nothing, Options(T);
                callback = cb)
        end
        @test st.code === STALLED
        @test st.iterations == Int32(1)
        @test length(seen) == 1
        @test all(inner_ok) && all(scaled_ok) && all(defl_diff)
        @test x == seen[1] && x != x₀_def_s
    end

    prob_def_a = NonlinearProblem((y, x, _) -> (y .= x .* x .- T(4); y))
    def_a = Deflated(prob_def_a, (T[-2],))
    seen_da = Vector{T}[]
    x_da, st_da = solve(def_a, T[10], Newton();
        callback = (x, Fx, st) -> (push!(seen_da, copy(x)); st.iterations == Int32(1)))
    @test st_da.code === STALLED && st_da.iterations == Int32(1)
    @test length(seen_da) == 1 && x_da == seen_da[1]

    allowscalar(false)
    def_jl = Deflated(prob_def_a, (JLArray(T[-2]),))
    calls_djl = Ref(0)
    x_djl, st_djl = solve(def_jl, JLArray(T[10]), Newton();
        callback = (x, Fx, st) -> (calls_djl[] += 1; st.iterations == Int32(1)))
    @test st_djl.code === STALLED && st_djl.iterations == Int32(1) &&
          calls_djl[] == 1 && x_djl isa JLArray

    # (b) `BlockEliminated(::NonlinearProblem, inner)` in R1, R3 and `JLArray` across
    # `solve`, `solve!`, `solve!!`
    elim_s = BlockEliminated(NonlinearProblem(block_cb_F), (1,))
    x₀_el_s = SVector{2, T}(T(1), T(10))
    for mode in (:solve, :options, :solve_bang, :solve_bang_bang)
        seen = SVector{2, T}[]
        res_lens = Int[]
        cb = (x, Fx, st) -> (push!(seen, x); push!(res_lens, length(Fx));
            st.iterations == Int32(1))
        if mode === :solve
            x, st = solve(elim_s, x₀_el_s, Newton(), T(4); callback = cb)
        elseif mode === :options
            x, st = solve(elim_s, x₀_el_s, Newton(), T(4);
                options = Options(T), callback = cb)
        elseif mode === :solve_bang
            solver = init(elim_s, x₀_el_s, Newton(), T(4))
            x, st = solve!(solver; callback = cb)
        else
            state = init_state(m_n, elim_s, x₀_el_s, T(4))
            x, st, _ = solve!!(state, elim_s, x₀_el_s, m_n, T(4), Options(T);
                callback = cb)
        end
        @test st.code === STALLED
        @test st.iterations == Int32(1)
        @test length(seen) == 1 && res_lens == [1]
        @test x == seen[1] && x != x₀_el_s
    end

    elim_a = BlockEliminated(NonlinearProblem(block_cb_F!), (1,))
    seen_ea = Vector{T}[]
    x_ea, st_ea = solve(elim_a, T[1, 10], Newton(), T(4);
        callback = (x, Fx, st) -> (push!(seen_ea, copy(x)); st.iterations == Int32(1)))
    @test st_ea.code === STALLED && st_ea.iterations == Int32(1)
    @test length(seen_ea) == 1 && x_ea == seen_ea[1]

    elim_jl = BlockEliminated(NonlinearProblem(block_cb_dev!), (1,))
    calls_ejl = Ref(0)
    x_ejl, st_ejl = solve(elim_jl, JLArray(T[1, 10]), Newton(), JLArray(T[4]);
        callback = (x, Fx, st) -> (calls_ejl[] += 1; st.iterations == Int32(1)))
    @test st_ejl.code === STALLED && st_ejl.iterations == Int32(1) &&
          calls_ejl[] == 1 && x_ejl isa JLArray

    # (c) `BlockEliminated(::StationarityProblem, inner)` via `solve!` (`_solve_elim_stationarity_solver!`)
    S_be(x, _) = T(1) / 2 * (x[1] - x[2]^2)^2 + T(1) / 4 * (x[2]^2 - T(4))^2
    elim_st = BlockEliminated(StationarityProblem(S_be), (1,))
    solver_es = init(elim_st, T[1, 10], Newton())
    calls_es = Ref(0)
    x_es, st_es = solve!(solver_es;
        callback = (x, Fx, st) -> (calls_es[] += 1; st.iterations == Int32(1)))
    @test st_es.code === STALLED && st_es.iterations == Int32(1) && calls_es[] == 1
    @test x_es != T[1, 10]

    # (d) `BatchEliminated` via `solve` and `solve!`
    prob_pic, x0_pic = GS.make_pic_elimination_problem(T, T; N_x = 8, N_p = 16)
    m_pic = Newton(; linsolve = GMRES())
    seen_pic = Vector{T}[]
    res_lens_pic = Int[]
    x_pic, st_pic = solve(prob_pic, copy(x0_pic), m_pic;
        callback = (x, Fx, st) -> (
            push!(seen_pic, copy(x)); push!(res_lens_pic, length(Fx)); false))
    @test st_pic.code === SUCCESS
    @test length(seen_pic) == Int(st_pic.iterations)
    @test all(==(length(x0_pic)), res_lens_pic)
    @test x_pic == seen_pic[end] && x_pic != x0_pic

    reset_batch!(prob_pic)
    seen_pic_stop = Vector{T}[]
    x_pic_s, st_pic_s = solve(prob_pic, copy(x0_pic), m_pic;
        callback = (x, Fx, st) -> (
            push!(seen_pic_stop, copy(x)); st.iterations == Int32(1)))
    @test st_pic_s.code === STALLED && st_pic_s.iterations == Int32(1)
    @test length(seen_pic_stop) == 1 && x_pic_s == seen_pic_stop[1] && x_pic_s != x0_pic

    reset_batch!(prob_pic)
    solver_pic = init(prob_pic, copy(x0_pic), m_pic)
    calls_pic_bang = Ref(0)
    x_pic_b, st_pic_b = solve!(solver_pic;
        callback = (x, Fx, st) -> (calls_pic_bang[] += 1; st.iterations == Int32(1)))
    @test st_pic_b.code === STALLED && st_pic_b.iterations == Int32(1) &&
          calls_pic_bang[] == 1
    @test x_pic_b == seen_pic_stop[1]
end

@testset "unsupported paths refuse non-nothing callback and preserve state, $T" for T in REAL_ELTYPES
    cb = (x, Fx, st) -> false
    refusal_dual = r"^ArgumentError: keyword `callback` is not supported for ForwardDiff\.Dual inputs$"
    refusal_sp = r"^ArgumentError: keyword `callback` is not supported for StationarityProblem$"
    refusal_dsp = r"^ArgumentError: keyword `callback` is not supported for Deflated\{<:StationarityProblem\}$"
    refusal_rep = r"^ArgumentError: keyword `callback` is not supported for Reparametrized$"
    refusal_fb = r"^ArgumentError: keyword `callback` is not supported for Fallback$"
    refusal_cont = r"^ArgumentError: keyword `callback` is not supported for Continuation$"

    # (a) `ForwardDiff.Dual` in `x₀` or `p` across `solve`, `solve!` and `solve!!`
    d_x0 = SVector(ForwardDiff.Dual(T(3), one(T)))
    d_p = SVector(ForwardDiff.Dual(T(4), one(T)))
    prob_d = NonlinearProblem((x, p) -> x .* x .- p)
    @test_throws refusal_dual solve(prob_d, d_x0, Newton(), SVector(T(4)); callback = cb)
    @test_throws refusal_dual solve(prob_d, SVector(T(3)), Newton(), d_p; callback = cb)
    # `callback = nothing` with duals still succeeds
    _, st_d_ok = solve(prob_d, SVector(T(3)), Newton(), d_p; callback = nothing)
    @test st_d_ok.code === SUCCESS

    # Direct `solve!!` refuses dual `p` before evaluating the residual (even when `F` ignores `p`
    # so the residual stays primal) and refuses dual `x₀` before `check_options`.
    prob_ignore_p = NonlinearProblem((x, p) -> x * x - T(4))
    m_n = Adapt.adapt(ToReal{T}(), Newton())
    st_ip = init_state(m_n, prob_ignore_p, T(3), T(1))
    calls_ip = Ref(0)
    cb_cnt = (x, Fx, st) -> (calls_ip[] += 1; false)
    @test_throws refusal_dual solve!!(
        st_ip, prob_ignore_p, T(3), m_n, ForwardDiff.Dual(T(1), one(T)), Options(T);
        callback = cb_cnt)
    @test_throws refusal_dual solve!!(
        st_ip, prob_ignore_p, ForwardDiff.Dual(T(3), one(T)), m_n, T(1), Options(T);
        callback = cb_cnt)
    @test calls_ip[] == 0
    # `callback = nothing` preserves the existing `solve!!` path when the residual is primal
    _, st_ip_ok, _ = solve!!(
        st_ip, prob_ignore_p, T(3), m_n, ForwardDiff.Dual(T(1), one(T)), Options(T);
        callback = nothing)
    @test st_ip_ok.code === SUCCESS

    # `solve!` with dual `x` or `p` and `callback !== nothing` refuses with `callback` message
    # and leaves solver unchanged
    solver_d = init(prob_d, SVector(T(3)), Newton(), SVector(T(4)))
    @test_throws refusal_dual solve!(solver_d, d_x0, SVector(T(4)); callback = cb)
    @test_throws refusal_dual solve!(solver_d, SVector(T(3)), d_p; callback = cb)
    @test solver_d.x == SVector(T(3)) && solver_d.p == SVector(T(4))

    prob_ls_d = LeastSquaresProblem((x, p) -> SVector(x[1]^2 - p[1], x[1] - T(2)), 2)
    @test_throws refusal_dual solve(prob_ls_d, d_x0, GaussNewton(), SVector(T(4));
        callback = cb)
    @test_throws refusal_dual solve(prob_ls_d, SVector(T(3)), GaussNewton(), d_p;
        callback = cb)
    # Scalar `LeastSquaresProblem` `solve!!` refuses dual `x₀` or `p` before `lift_scalar_iterate`
    prob_ls_sc = LeastSquaresProblem((x, p) -> SVector(x^2 - T(4), x - T(2)), 2)
    m_gn = Adapt.adapt(ToReal{T}(), GaussNewton())
    st_ls_sc = init_state(m_gn, prob_ls_sc, T(3), T(1))
    @test_throws refusal_dual solve!!(
        st_ls_sc, prob_ls_sc, T(3), m_gn, ForwardDiff.Dual(T(1), one(T)), Options(T);
        callback = cb)
    @test_throws refusal_dual solve!!(
        st_ls_sc, prob_ls_sc, ForwardDiff.Dual(T(3), one(T)), m_gn, T(1), Options(T);
        callback = cb)
    w_gn = Wrapped(m_gn)
    st_ls_w = init_state(w_gn, prob_ls_sc, T(3), T(1))
    @test_throws refusal_dual solve!!(
        st_ls_w, prob_ls_sc, T(3), w_gn, ForwardDiff.Dual(T(1), one(T)), Options(T);
        callback = cb)
    @test_throws refusal_dual solve!!(
        st_ls_w, prob_ls_sc, ForwardDiff.Dual(T(3), one(T)), w_gn, T(1), Options(T);
        callback = cb)

    elim_d = BlockEliminated(NonlinearProblem(block_cb_F), (1,))
    @test_throws refusal_dual solve(
        elim_d, SVector(ForwardDiff.Dual(T(1), one(T)), ForwardDiff.Dual(T(3), zero(T))),
        Newton(), T(4); callback = cb)
    @test_throws refusal_dual solve(
        elim_d, SVector{2, T}(T(1), T(3)), Newton(), ForwardDiff.Dual(T(4), one(T));
        callback = cb)
    S_be_d(x, _) = T(1) / 2 * (x[1] - x[2]^2)^2 + T(1) / 4 * (x[2]^2 - T(4))^2
    elim_st_d = BlockEliminated(StationarityProblem(S_be_d), (1,))
    dual_b = [ForwardDiff.Dual(T(0), one(T)), ForwardDiff.Dual(T(0), zero(T))]
    @test_throws refusal_dual solve(
        elim_st_d, T[1, 10], Newton(); b = dual_b, callback = cb)
    solver_es_d = init(elim_st_d, T[4, 2.0001], Newton(; reuse = 5, keep_factor = true))
    solve!(solver_es_d)
    x_es_d_before = copy(solver_es_d.x)
    st_es_d_before = solver_es_d.state
    @test st_es_d_before.outer_state.rule.age > 0
    @test_throws refusal_dual solve!(
        solver_es_d; b = dual_b, refactorize = true, callback = cb)
    @test solver_es_d.x == x_es_d_before
    @test solver_es_d.state === st_es_d_before

    vp_d = VariableProjection(
        LeastSquaresProblem(
            (x, p) -> SVector{5}(
                ntuple(i -> x[1] * exp(-x[2] * T(VP_TS[i])) - p[i], Val(5))), 5),
        (1,))
    p_vp_primal = SVector{5, T}(ntuple(i -> T(VP_YS[i]), Val(5)))
    p_vp_dual = SVector{5}(
        ntuple(i -> ForwardDiff.Dual(T(VP_YS[i]), i == 1 ? one(T) : zero(T)), Val(5)))
    @test_throws refusal_dual solve(
        vp_d, SVector(ForwardDiff.Dual(T(1), one(T)), ForwardDiff.Dual(T(2), zero(T))),
        GaussNewton(), p_vp_primal; callback = cb)
    @test_throws refusal_dual solve(
        vp_d, SVector{2, T}(T(1), T(2)), GaussNewton(), p_vp_dual; callback = cb)

    def_d = Deflated(prob_d, (SVector(T(-2)),))
    @test_throws refusal_dual solve(def_d, d_x0, Newton(), SVector(T(4)); callback = cb)
    @test_throws refusal_dual solve(def_d, SVector(T(3)), Newton(), d_p; callback = cb)
    st_def_d = init_state(m_n, def_d, SVector(T(3)), SVector(T(4)))
    @test_throws refusal_dual solve!!(
        st_def_d, def_d, d_x0, m_n, SVector(T(4)), Options(T); callback = cb)
    @test_throws refusal_dual solve!!(
        st_def_d, def_d, SVector(T(3)), m_n, d_p, Options(T); callback = cb)

    # (b) `StationarityProblem` (R1 and R3): `solve`, `solve!`, `solve!!`
    S_quad(x, p) = T(1) / 2 * sum(abs2, x .- p)
    sp = StationarityProblem(S_quad)
    p_sp_s = SVector{2, T}(2, 3)
    x₀_sp_s = SVector{2, T}(5, 6)
    @test_throws refusal_sp solve(sp, x₀_sp_s, Newton(), p_sp_s; callback = cb)
    @test_throws refusal_sp solve(
        sp, SVector(ForwardDiff.Dual(T(5), one(T)), ForwardDiff.Dual(T(6), zero(T))),
        Newton(), p_sp_s; callback = cb)
    @test_throws refusal_sp solve(
        StationarityProblem((x, _) -> S_quad(x, p_sp_s)), x₀_sp_s; callback = cb)
    st_sp_s = init_state(m_n, sp, x₀_sp_s, p_sp_s)
    @test_throws refusal_sp solve!!(st_sp_s, sp, x₀_sp_s, m_n, p_sp_s, Options(T);
        callback = cb)
    @test_throws refusal_sp solve!!(st_sp_s, sp, x₀_sp_s, m_n, p_sp_s; callback = cb)
    @test solve(sp, x₀_sp_s, Newton(), p_sp_s; callback = nothing)[2].code === SUCCESS

    x₀_sp_a = T[5, 6]
    p_sp_a = T[2, 3]
    solver_sp = init(sp, x₀_sp_a, Newton(; reuse = 3, keep_factor = true), p_sp_a)
    x_before = copy(solver_sp.x)
    p_before = copy(solver_sp.p)
    state_before = solver_sp.state
    x_new = T[8, 9]
    p_new = T[1, 1]
    @test_throws refusal_sp solve!(solver_sp; refactorize = true, callback = cb)
    @test_throws refusal_sp solve!(solver_sp, x_new, p_new; refactorize = true,
        callback = cb)
    @test solver_sp.x == x_before
    @test solver_sp.p == p_before
    @test solver_sp.state === state_before
    @test x_new == T[8, 9]
    @test_throws refusal_sp solve!!(
        solver_sp.state, sp, copy(x₀_sp_a), solver_sp.method, p_sp_a, Options(T);
        callback = cb)
    @test_throws refusal_sp solve!!(
        solver_sp.state, sp, copy(x₀_sp_a), solver_sp.method, p_sp_a; callback = cb)

    # (c) `Deflated(::StationarityProblem, ...)` (R1 and R3): `solve`, `solve!`, `solve!!`
    S_dw(x, p) = T(1) / 4 * (x[1]^2 - p)^2
    sp_dw = StationarityProblem(S_dw)
    dsp_s = Deflated(sp_dw, (SVector{1, T}(T(-2)),))
    @test_throws refusal_dsp solve(dsp_s, SVector{1, T}(T(5)), Newton(), T(4);
        callback = cb)
    @test_throws refusal_dsp solve(
        dsp_s, SVector(ForwardDiff.Dual(T(5), one(T))), Newton(), T(4); callback = cb)
    @test_throws refusal_dsp solve(
        Deflated(StationarityProblem((x, _) -> S_dw(x, T(4))), (SVector{1, T}(T(-2)),)),
        SVector{1, T}(T(5)); callback = cb)
    st_dsp_s = init_state(m_n, dsp_s, SVector{1, T}(T(5)), T(4))
    @test_throws refusal_dsp solve!!(
        st_dsp_s, dsp_s, SVector{1, T}(T(5)), m_n, T(4), Options(T); callback = cb)
    @test_throws refusal_dsp solve!!(
        st_dsp_s, dsp_s, SVector{1, T}(T(5)), m_n, T(4); callback = cb)

    dsp_a = Deflated(sp_dw, (T[-2],))
    solver_dsp = init(dsp_a, T[5], Newton(; reuse = 3, keep_factor = true), T(4))
    x_dsp_before = copy(solver_dsp.x)
    p_dsp_before = solver_dsp.p
    st_dsp_before = solver_dsp.state
    x_dsp_new = T[9]
    @test_throws refusal_dsp solve!(solver_dsp; refactorize = true, callback = cb)
    @test_throws refusal_dsp solve!(solver_dsp, x_dsp_new, T(9); refactorize = true,
        callback = cb)
    @test_throws refusal_dsp solve!(
        solver_dsp, [ForwardDiff.Dual(T(5), one(T))], T(4); callback = cb)
    @test solver_dsp.x == x_dsp_before
    @test solver_dsp.p == p_dsp_before
    @test solver_dsp.state === st_dsp_before
    @test x_dsp_new == T[9]
    @test_throws refusal_dsp solve!!(
        solver_dsp.state, dsp_a, T[5], solver_dsp.method, T(4), Options(T); callback = cb)
    @test_throws refusal_dsp solve!!(
        solver_dsp.state, dsp_a, T[5], solver_dsp.method, T(4); callback = cb)
    @test solve(dsp_a, T[5], Newton(), T(4); callback = nothing)[2].code === SUCCESS

    # (d) `Reparametrized` (R1 and R3): `solve`, `solve!`, `solve!!`
    rep_s = Reparametrized(square_problem(), (y, _) -> y .+ one(T))
    y₀_s = SVector{2, T}(5, 6)
    p_r_s = SVector{2, T}(4, 9)
    @test_throws refusal_rep solve(rep_s, y₀_s, Newton(), p_r_s; callback = cb)
    st_rep_s = init_state(m_n, rep_s, y₀_s, p_r_s)
    @test_throws refusal_rep solve!!(
        st_rep_s, rep_s, y₀_s, m_n, p_r_s, Options(T); callback = cb)
    @test solve(rep_s, y₀_s, Newton(), p_r_s; callback = nothing)[2].code === SUCCESS

    rep_a = Reparametrized(
        NonlinearProblem((y, x, p) -> (y .= x .* x .- p; y)),
        (x, y, _) -> (x .= y .+ one(T); x))
    solver_rep = init(rep_a, T[5, 6], Newton(; reuse = 3, keep_factor = true), T[4, 9])
    y_rep_before = copy(solver_rep.y)
    x_rep_before = copy(solver_rep.x)
    p_rep_before = copy(solver_rep.p)
    st_rep_before = solver_rep.state
    y_rep_new = T[8, 9]
    p_rep_new = T[1, 1]
    @test_throws refusal_rep solve!(solver_rep; refactorize = true, callback = cb)
    @test_throws refusal_rep solve!(solver_rep, y_rep_new, p_rep_new; refactorize = true,
        callback = cb)
    @test_throws refusal_rep solve!(
        solver_rep, [ForwardDiff.Dual(T(5), one(T)), ForwardDiff.Dual(T(6), zero(T))],
        T[4, 9]; callback = cb)
    @test solver_rep.y == y_rep_before
    @test solver_rep.x == x_rep_before
    @test solver_rep.p == p_rep_before
    @test solver_rep.state === st_rep_before
    @test y_rep_new == T[8, 9]
    @test_throws refusal_rep solve!!(
        solver_rep.state, rep_a, T[5, 6], solver_rep.method, T[4, 9], Options(T);
        callback = cb)

    # (e) `Fallback` (R1 and R3): `solve`, `solve!`, `solve!!`
    fb = Fallback(Anderson(4), Newton())
    m_fb = Adapt.adapt(ToReal{T}(), fb)
    @test_throws refusal_fb solve(square_problem(), SVector{2, T}(5, 6), fb, p_r_s;
        callback = cb)
    solver_fb_s = init(square_problem(), SVector{2, T}(5, 6), fb, p_r_s)
    @test_throws refusal_fb solve!(solver_fb_s; callback = cb)
    @test_throws refusal_fb solve!(solver_fb_s, SVector{2, T}(8, 9), SVector{2, T}(1, 1);
        callback = cb)
    @test solver_fb_s.x == SVector{2, T}(5, 6) && solver_fb_s.p == p_r_s
    st_fb_s = init_state(m_fb, square_problem(), SVector{2, T}(5, 6), p_r_s)
    @test_throws refusal_fb solve!!(
        st_fb_s, square_problem(), SVector{2, T}(5, 6), m_fb, p_r_s, Options(T);
        callback = cb)
    @test solve(square_problem(), SVector{2, T}(5, 6), fb, p_r_s;
        callback = nothing)[2].code === SUCCESS

    prob_nl_a = NonlinearProblem((y, x, p) -> (y .= x .* x .- p; y))
    solver_fb = init(prob_nl_a, T[5, 6], fb, T[4, 9])
    x_fb_before = copy(solver_fb.x)
    p_fb_before = copy(solver_fb.p)
    st_fb_before = solver_fb.state
    x_fb_new = T[8, 9]
    p_fb_new = T[1, 1]
    @test_throws refusal_fb solve!(solver_fb; refactorize = true, callback = cb)
    @test_throws refusal_fb solve!(solver_fb, x_fb_new, p_fb_new; refactorize = true,
        callback = cb)
    @test solver_fb.x == x_fb_before
    @test solver_fb.p == p_fb_before
    @test solver_fb.state === st_fb_before
    @test x_fb_new == T[8, 9]
    @test_throws refusal_fb solve!!(
        solver_fb.state, prob_nl_a, T[5, 6], solver_fb.method, T[4, 9], Options(T);
        callback = cb)

    # (f) `Continuation` (R1 and R3): `solve`, `solve!`, `solve!!`
    cont = Continuation(NewtonHomotopy())
    m_cont = Adapt.adapt(ToReal{T}(), cont)
    @test_throws refusal_cont solve(square_problem(), SVector{2, T}(5, 6), cont, p_r_s;
        callback = cb)
    solver_cont_s = init(square_problem(), SVector{2, T}(5, 6), cont, p_r_s)
    @test_throws refusal_cont solve!(solver_cont_s; callback = cb)
    @test_throws refusal_cont solve!(
        solver_cont_s, SVector{2, T}(8, 9), SVector{2, T}(1, 1); callback = cb)
    @test solver_cont_s.x == SVector{2, T}(5, 6) && solver_cont_s.p == p_r_s
    st_cont_s = init_state(m_cont, square_problem(), SVector{2, T}(5, 6), p_r_s)
    @test_throws refusal_cont solve!!(
        st_cont_s, square_problem(), SVector{2, T}(5, 6), m_cont, p_r_s, Options(T);
        callback = cb)
    @test solve(square_problem(), SVector{2, T}(5, 6), cont, p_r_s;
        callback = nothing)[2].code === SUCCESS

    solver_cont = init(prob_nl_a, T[5, 6], cont, T[4, 9])
    x_cont_before = copy(solver_cont.x)
    p_cont_before = copy(solver_cont.p)
    st_cont_before = solver_cont.state
    x_cont_new = T[8, 9]
    p_cont_new = T[1, 1]
    @test_throws refusal_cont solve!(solver_cont; refactorize = true, callback = cb)
    @test_throws refusal_cont solve!(solver_cont, x_cont_new, p_cont_new;
        refactorize = true, callback = cb)
    @test solver_cont.x == x_cont_before
    @test solver_cont.p == p_cont_before
    @test solver_cont.state === st_cont_before
    @test x_cont_new == T[8, 9]
    @test_throws refusal_cont solve!!(
        solver_cont.state, prob_nl_a, T[5, 6], solver_cont.method, T[4, 9], Options(T);
        callback = cb)
end

function solve_cb_nothing(
        state::S, prob::P, x::X, m::M, p::Q, opt::O) where {
        S, P, X, M, Q, O}
    return solve!!(state, prob, x, m, p, opt; callback = nothing)
end

function solve_cb_fn(
        state::S, prob::P, x::X, m::M, p::Q, opt::O, cb::CB) where {
        S, P, X, M, Q, O, CB}
    return solve!!(state, prob, x, m, p, opt; callback = cb)
end

function reset_and_solve_cb(
        state::S, prob::P, x::X, m::M, opt::O, cb::CB) where {S, P, X, M, O, CB}
    fill!(x, one(eltype(x)))
    return solve!!(state, prob, x, m, nothing, opt; callback = cb)
end

@testset "callback = nothing has zero overhead and is inferred in R1, $T" for T in REAL_ELTYPES
    # Positive control: `allocations` detects a real allocation
    @test allocations(collect, T[1, 2]) > 0

    cb_stop2 = (x, Fx, st) -> st.iterations == Int32(2)

    prob_nl = square_problem()
    x₀_nl = SVector{2, T}(30, 50)
    p_nl = SVector{2, T}(4, 9)
    m_nl = Adapt.adapt(ToReal{T}(), Newton())
    opt = Options(T)
    state_nl = init_state(m_nl, prob_nl, x₀_nl, p_nl)
    @test isbits(state_nl)
    x1, st1, _ = @inferred solve!!(state_nl, prob_nl, x₀_nl, m_nl, p_nl, opt)
    x2, st2, _ = @inferred solve_cb_nothing(state_nl, prob_nl, x₀_nl, m_nl, p_nl, opt)
    x3, st3, _ = @inferred solve_cb_fn(state_nl, prob_nl, x₀_nl, m_nl, p_nl, opt, cb_stop2)
    @test x1 == x2 && st1 == st2
    @test st3.code === STALLED && st3.iterations == Int32(2) && x3 != x₀_nl

    prob_sc = LeastSquaresProblem((x, _) -> SVector(x^2 - T(4), x - T(2)), 2)
    x₀_sc = T(30)
    m_sc = Adapt.adapt(ToReal{T}(), GaussNewton())
    state_sc = init_state(m_sc, prob_sc, x₀_sc, nothing)
    @test isbits(state_sc)
    xs1, sts1, _ = @inferred solve!!(state_sc, prob_sc, x₀_sc, m_sc, nothing, opt)
    xs2, sts2, _ = @inferred solve_cb_nothing(state_sc, prob_sc, x₀_sc, m_sc, nothing, opt)
    xs3, sts3, _ = @inferred solve_cb_fn(
        state_sc, prob_sc, x₀_sc, m_sc, nothing, opt, cb_stop2)
    @test xs1 == xs2 && sts1 == sts2
    @test sts3.code === STALLED && sts3.iterations == Int32(2) && xs3 != x₀_sc

    # skipped where a run forces --check-bounds=yes
    if Base.JLOptions().check_bounds != 1
        @test allocations(solve!!, state_nl, prob_nl, x₀_nl, m_nl, p_nl, opt) == 0
        @test allocations(solve_cb_nothing, state_nl, prob_nl, x₀_nl, m_nl, p_nl, opt) == 0
        @test allocations(
            solve_cb_fn, state_nl, prob_nl, x₀_nl, m_nl, p_nl, opt, cb_stop2) ==
              0
        @test allocations(solve!!, state_sc, prob_sc, x₀_sc, m_sc, nothing, opt) == 0
        @test allocations(solve_cb_nothing, state_sc, prob_sc, x₀_sc, m_sc, nothing, opt) ==
              0
        @test allocations(
            solve_cb_fn, state_sc, prob_sc, x₀_sc, m_sc, nothing, opt, cb_stop2) ==
              0

        # Array-backed `NonlinearProblem` hitting `step_converged` allocates nothing with a
        # concrete callback (`_callback_residual_snapshot` copies only for `VariableProjection`)
        prob_step_a = NonlinearProblem(
            (y, x, _) -> (y .= (T(99) / 100) .* x; y),
            (J, x, _) -> (fill!(J, zero(T)); J[1, 1] = one(T); J[2, 2] = one(T); J))
        x_step_a = T[1, 1]
        opt_step_a = Options(
            T; f_abstol = 0, f_reltol = 0, x_abstol = T(1e-3), kappa = T(1) / 1000)
        st_step_a = init_state(m_nl, prob_step_a, x_step_a, nothing)
        cb_false = (x, Fx, st) -> false
        _, st_step_res, _ = reset_and_solve_cb(
            st_step_a, prob_step_a, x_step_a, m_nl, opt_step_a, cb_false)
        @test st_step_res.code === STALLED
        @test allocations(
            reset_and_solve_cb, st_step_a, prob_step_a, x_step_a, m_nl, opt_step_a,
            nothing) == 0
        @test allocations(
            reset_and_solve_cb, st_step_a, prob_step_a, x_step_a, m_nl, opt_step_a,
            cb_false) == 0
    end
end
