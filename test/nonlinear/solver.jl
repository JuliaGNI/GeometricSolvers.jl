# The nonlinear solver loop: `init_state`, `solve!!`, `solve`, the options, the step test, and
# the six `ReturnCode` exits.

using Adapt: Adapt
using ADTypes: AutoForwardDiff
using ForwardDiff: ForwardDiff
using JET: JET
using JLArrays: JLArray
using LinearAlgebra: I, norm
using StaticArrays: SMatrix, SVector
using Test

using GeometricSolvers
using GeometricSolvers: Backtracking, Bisection, JacobianFunction, LINESEARCH_FAILED,
                        LUFactorization, MAXITERS, NONFINITE, Newton, NoRefinement,
                        NonlinearProblem, Options, Picard, QRFactorization, SINGULAR,
                        STALLED, SUCCESS, SolverStatus, Static, StrongWolfe, ToReal, init,
                        init_state, rnorm, solve, solve!!

include("../helpers/matrix.jl")
include("../helpers/r1problems.jl")
include("../helpers/jet.jl")

const N_SOLVER = 4

function solver_allocated(prob, x, m, p)
    return min_allocated(solve, prob, x, m, p)
end

function strip_comments_and_docstrings(path::AbstractString)
    lines = readlines(path)
    code_lines = String[]
    in_doc = false
    for raw in lines
        s = strip(raw)
        if startswith(s, "\"\"\"")
            # A single-line """...""" docstring toggles twice
            if endswith(s, "\"\"\"") && length(s) >= 6
                continue
            end
            in_doc = !in_doc
            continue
        end
        in_doc && continue
        startswith(s, "#") && continue
        # Strip trailing comment
        idx = findfirst('#', raw)
        line = idx === nothing ? raw : raw[1:prevind(raw, idx)]
        push!(code_lines, line)
    end
    return code_lines
end

@testset "init prepares AD or JacobianFunction for each (m.jacobian, prob.J) cell, $T" for T in ELTYPES
    x, p = r1_inputs(T, N_SOLVER)
    prob_no_j = NonlinearProblem(R1Scaled())
    prob_with_j = NonlinearProblem(R1Scaled(), r1_scaled_problem().J)
    custom_j = (y, q) -> r1_scaled_jacobian(y, q)
    b = AutoForwardDiff()

    # The six combinations of m.jacobian and prob.J
    s1 = init_state(Newton(), prob_with_j, x, p)
    @test !(s1 isa NamedTuple)
    @test s1.jacprep === nothing
    @test s1.jvpprep === nothing
    @test isbits(s1)

    s2 = init_state(Newton(), prob_no_j, x, p)
    @test s2.jacprep === b
    @test s2.jvpprep === b
    @test isbits(s2)

    s3 = init_state(Newton(; jacobian = b), prob_no_j, x, p)
    @test s3.jacprep === b
    @test s3.jvpprep === b
    @test isbits(s3)

    s4 = init_state(Newton(; jacobian = b), prob_with_j, x, p)
    @test s4.jacprep === b
    @test s4.jvpprep === nothing
    @test isbits(s4)

    s5 = init_state(Newton(; jacobian = custom_j), prob_with_j, x, p)
    @test s5.jacprep === JacobianFunction(custom_j)
    @test s5.jvpprep === nothing
    @test isbits(s5)

    s6 = init_state(Newton(; jacobian = custom_j), prob_no_j, x, p)
    @test s6.jacprep === JacobianFunction(custom_j)
    @test s6.jvpprep === b
    @test isbits(s6)

    # Picard prepares only jvpprep
    sp1 = init_state(Picard(), prob_with_j, x, p)
    @test !hasfield(typeof(sp1), :jacprep)
    @test sp1.jvpprep === nothing
    @test isbits(sp1)

    sp2 = init_state(Picard(), prob_no_j, x, p)
    @test sp2.jvpprep === b
    @test isbits(sp2)
end

@testset "isbits state for a heap problem and Options conversion" begin
    x = SVector{2, Float64}(3.0, 5.0)
    c = [4.0, 9.0]
    Fc(y, q) = y .^ 2 .- SVector(c[1], c[2])
    prob_c = NonlinearProblem(Fc)
    for m in (Newton(), Picard())
        @test isbits(m)
        @test isbits(init_state(m, prob_c, x, [1.0]))
        @test isbits(solve(prob_c, x, m, [1.0])[2])
    end

    # Options{Float32} passed whole solve a Float32 problem
    prob32 = NonlinearProblem(
        (y, q) -> y .^ 2 .- q,
        (y, q) -> SMatrix{2, 2, Float32}(2 * y[1], 0.0f0, 0.0f0, 2 * y[2]))
    x32 = SVector{2, Float32}(3.0f0, 5.0f0)
    p32 = SVector{2, Float32}(4.0f0, 9.0f0)
    _, st32 = solve(
        prob32, x32, Newton(), p32; options = Options(Float32; f_reltol = 1e-5))
    @test st32 isa SolverStatus{Float32}
    @test st32.code == SUCCESS

    # Options and keyword tolerances together are rejected, not silently merged
    @test_throws ArgumentError solve(
        prob32, x32, Newton(), p32; options = Options(Float32), max_iterations = 1)
end

@testset "options and keywords together raise one message from solve and init" begin
    pr = NonlinearProblem((x, p) -> x .* x .- 2)
    both = (; options = Options(Float64), f_reltol = 1e-3)
    for call in (() -> solve(pr, [1.0], Newton(); both...),
        () -> solve(pr, SVector(1.0), Newton(); both...),
        () -> init(pr, [1.0], Newton(); both...))
        err = try
            call()
        catch e
            e
        end
        @test err isa ArgumentError
        @test err.msg == "pass either `options` or keyword arguments, not both"
    end
end

@testset "an f_reltol by keyword or by Options(Float32) solves alike (F4)" begin
    prob = NonlinearProblem((x, p) -> SVector(x[1]^2 - 2.0f0))
    sts = [solve(prob, SVector(10.0f0), Newton(); kw...)[2]
           for kw in ((; f_reltol = 1e-6), (; options = Options(Float32; f_reltol = 1e-6)))]
    @test all(st -> st.code == SUCCESS, sts)
    @test allequal(st.iterations for st in sts)
    @test allequal(st.fnorm for st in sts)
end

# The default `f_reltol = √eps(Float64)` lies below `eps(Float32)`, so a `Float32` solve that took
# `Options(Float64)` would stall on 37 % of the starts of `x² − 2`. No precision converts to another.
@testset "options of another precision than the iterate raise an ArgumentError: $T" for T in REAL_ELTYPES
    O = T === Float32 ? Float64 : Float32
    prob = NonlinearProblem((x, p) -> x .* x .- T(2))
    x₀ = SVector(T(1.5))
    m = Adapt.adapt(ToReal{T}(), Newton())
    wrong = Options(O)
    @test_throws ArgumentError solve(prob, x₀, Newton(); options = wrong)
    @test_throws ArgumentError init(prob, [T(1.5)], Newton(); options = wrong)
    @test_throws ArgumentError solve!!(
        init_state(m, prob, x₀, nothing), prob, x₀, m, nothing, wrong)
    err = try
        solve(prob, x₀, Newton(); options = wrong)
    catch e
        e
    end
    @test occursin("Options{$O}", err.msg)
    @test occursin("Options($T", err.msg)

    # the options of the iterate's own precision solve it
    right = Options(T)
    @test solve(prob, x₀, Newton(); options = right)[2].code == SUCCESS
    @test solve!!(init_state(m, prob, x₀, nothing), prob, x₀, m, nothing, right)[2].code ==
          SUCCESS
end

@testset "a zero step returns STALLED at once (K13), $R" for R in REAL_ELTYPES
    # the factor of an infinite Jacobian is not singular, and the step -F / Inf is zero
    prob = NonlinearProblem((x, p) -> x * x - 4, (x, p) -> R(Inf))
    x, st = solve(prob, R(3), Newton())
    @test st.code == STALLED
    @test st.iterations == 1
    @test x == 3
    @test st.fnorm == 5
    @test iszero(st.stepnorm)
    # `min_iterations` bounds it: the same zero step repeats until then
    x, st = solve(prob, R(3), Newton(); min_iterations = 3)
    @test st.code == STALLED
    @test st.iterations == 3
    @test x == 3
end

@testset "the step test returns STALLED where the residual test fails, $T" for T in ELTYPES
    R = real(T)
    prob = NonlinearProblem((x, p) -> x * x - 2)
    # Newton's iteration for √2 from 10, by hand: the first step whose norm is at most |x₊| / 2
    x = T(10)
    k = 0
    while true
        d = (x * x - 2) / (2x)
        x -= d
        k += 1
        abs(d) <= abs(x) / 2 && break
    end
    @test k == 4
    # `kappa = 1e-6` keeps the rate test of the same steps off, which under the default
    # `κ = 1/10` and `x_reltol = 0.5` returns `SUCCESS` before the step test holds
    x₄, st = solve(prob, T(10), Newton(); x_reltol = 0.5, f_reltol = 1e-12, kappa = 1e-6)
    @test st.code == STALLED
    @test st.iterations == k
    @test x₄ ≈ x rtol = 8 * eps(R)
    @test st.fnorm > R(1e-12) * rnorm(prob.F(T(10), nothing))
    @test st.fnorm > R(0.08)
    # `min_iterations` bounds the step test
    _, st₆ = solve(
        prob, T(10), Newton(); x_reltol = 0.5, f_reltol = 1e-12, kappa = 1e-6,
        min_iterations = 6)
    @test st₆.code == STALLED
    @test st₆.iterations == 6
    # a step that a radius cuts is no step test: from 1 on x - 2, DogLeg's radius starts at 1e-6
    # and grows by 4 a step, each step far below |x| / 2, and the solve runs to MAXITERS
    if T <: Real
        lin = NonlinearProblem((x, p) -> x - 2, (x, p) -> one(x))
        x_dl, st_dl = solve(lin, T(1), Newton(; globalization = DogLeg(; radius = 1e-6));
            x_reltol = 0.5, max_iterations = 3)
        @test st_dl.code == MAXITERS
        @test st_dl.iterations == 3
        @test 1 < x_dl < 1 + R(1e-4)
    end
    # with the default options the residual test ends the solve
    _, st_ok = solve(prob, T(10), Newton())
    @test st_ok.code == SUCCESS
    @test st_ok.fnorm <= sqrt(eps(R)) * rnorm(prob.F(T(10), nothing))
end

@testset "solve!! and solve: the six ReturnCode exits and edge cases, $T" for T in ELTYPES
    R = real(T)
    x₀ = SVector{2, T}(T(3), T(5))
    p = SVector{2, T}(T(4), T(9))
    prob = NonlinearProblem((y, q) -> y .^ 2 .- q, (y, q) -> diagonal_matrix(T(2) .* y))

    # 1. SUCCESS: residual convergence and agreement between solve and solve!!
    x_sol, st_sol = solve(prob, x₀, Newton(), p)
    m_r = Adapt.adapt(ToReal{R}(), Newton())
    state₀ = init_state(m_r, prob, x₀, p)
    x_sol2, st_sol2, _ = solve!!(state₀, prob, x₀, m_r, p, Options(T))
    @test x_sol === x_sol2
    @test st_sol === st_sol2
    @test st_sol.code == SUCCESS
    @test st_sol.iterations >= 1
    @test st_sol.fnorm <=
          max(Options(T).f_abstol, Options(T).f_reltol * rnorm(prob.F(x₀, p)))
    @test st_sol.step_failures == 0
    @test !st_sol.promoted
    @test isapprox(x_sol, SVector{2, T}(T(2), T(3)); rtol = 10 * sqrt(eps(R)))

    # Exact root: 0 iterations, SUCCESS, x === x_root
    x_root = SVector{2, T}(T(2), T(3))
    x_z, st_z = solve(prob, x_root, Newton(), p)
    @test x_z === x_root
    @test st_z === SolverStatus{R}(SUCCESS, Int32(0), zero(R), zero(R), Int32(0), false)

    # One ulp from a root: default options take >= 1 step; f_abstol = floor takes 0 steps
    x_ulp = SVector{2, T}(T(nextfloat(R(2))), T(3))
    _, st_ulp1 = solve(prob, x_ulp, Newton(), p)
    @test st_ulp1.iterations >= 1
    floor_ulp = rnorm(prob.F(x_ulp, p))
    x_ulp0, st_ulp0 = solve(prob, x_ulp, Newton(), p; f_abstol = floor_ulp)
    @test st_ulp0.code == SUCCESS
    @test st_ulp0.iterations == 0
    @test x_ulp0 === x_ulp

    # Invalid tolerances raise ArgumentError
    @test_throws ArgumentError solve(prob, x_ulp, Newton(), p; f_abstol = NaN)
    @test_throws ArgumentError solve(prob, x_ulp, Newton(), p; x_reltol = -1)

    # All tolerances 0 give SUCCESS at F == 0
    aff = NonlinearProblem(
        (y, q) -> T(2) .* y .- q, (y, q) -> T(2) .* identity_matrix(T, 2))
    x_aff, st_aff = solve(
        aff, x₀, Newton(), SVector{2, T}(T(2), T(2));
        f_abstol = 0, f_reltol = 0, x_abstol = 0, x_reltol = 0)
    @test st_aff.code == SUCCESS
    @test x_aff == SVector{2, T}(one(T), one(T))

    # n = 0 gives SUCCESS after 0 iterations
    x_n0, st_n0 = solve(NonlinearProblem((y, q) -> y), SVector{0, T}(), Newton(), nothing)
    @test st_n0.code == SUCCESS
    @test st_n0.iterations == 0
    @test x_n0 === SVector{0, T}()

    # Already-converged x₀ with min_iterations = 2 runs 2 steps
    _, st_min = solve(prob, x_root, Newton(), p; min_iterations = 2)
    @test st_min.code == SUCCESS
    @test st_min.iterations == 2

    # 2. MAXITERS: max_iterations = 0 off a root vs at a root
    x_m0_start = SVector{2, T}(one(T), one(T))
    x_m0, st_m0 = solve(prob, x_m0_start, Newton(), p; max_iterations = 0)
    @test x_m0 === x_m0_start
    @test st_m0.code == MAXITERS
    @test st_m0.iterations == 0

    x_m0_root, st_m0_root = solve(prob, x_root, Newton(), p; max_iterations = 0)
    @test x_m0_root === x_root
    @test st_m0_root.code == SUCCESS
    @test st_m0_root.iterations == 0

    # 3. SINGULAR: singular Jacobian at x₀ returns SINGULAR at iteration 1 with x === x₀
    prob_sing = NonlinearProblem((y, q) -> SVector(y[1] - one(eltype(y)), y[1] -
                                                                          one(eltype(y))))
    x_sg, st_sg = solve(prob_sing, x₀, Newton(), p)
    @test x_sg === x₀
    @test st_sg.code == SINGULAR
    @test st_sg.iterations == 1
    @test st_sg.fnorm === rnorm(prob_sing.F(x₀, p))
    @test iszero(st_sg.stepnorm)

    # 4. NONFINITE at F(x₀): 0 steps, NONFINITE, x === x₀
    x_nf_start = SVector{2, T}(one(T), one(T))
    p_nf = SVector{2, T}(T(Inf), one(T))
    x_nf0, st_nf0 = solve(prob, x_nf_start, Newton(), p_nf)
    @test x_nf0 === x_nf_start
    @test st_nf0.code == NONFINITE
    @test st_nf0.iterations == 0
    @test !isfinite(st_nf0.fnorm)

    # NONFINITE on a trial step: returns the last finite iterate and its fnorm
    prob_step_nf = NonlinearProblem(
        (y, q) -> y == x₀ ? SVector{2, T}(one(T), one(T)) : SVector{2, T}(T(NaN), one(T)),
        (y, q) -> identity_matrix(T, 2))
    x_snf, st_snf = solve(prob_step_nf, x₀, Newton(), p)
    @test x_snf === x₀
    @test st_snf.code == NONFINITE
    @test st_snf.iterations == 1
    @test isfinite(st_snf.fnorm)
    @test st_snf.fnorm === rnorm(prob_step_nf.F(x₀, p))

    # 5. STALLED: tiny step where x + αd == x triggers STALLED after max_stalls (2)
    big_j = SMatrix{2, 2, T}(R(1e20), zero(T), zero(T), R(1e20))
    prob_stall = NonlinearProblem((y, q) -> y .- q, (y, q) -> big_j)
    x_st_start = SVector{2, T}(T(2), T(2))
    x_st, st_st = solve(
        prob_stall, x_st_start, Newton(; globalization = Backtracking()),
        SVector{2, T}(one(T), one(T)))
    @test x_st === x_st_start
    @test st_st.code == STALLED
    @test st_st.iterations == 2
    @test iszero(st_st.stepnorm)
    @test st_st.step_failures == 0

    # A stalled step whose residual already satisfies f_abstol DOES return SUCCESS
    p_st_one = SVector{2, T}(one(T), one(T))
    fn_st = rnorm(prob_stall.F(x_st_start, p_st_one))
    _, st_st_ok = solve(
        prob_stall, x_st_start, Newton(; globalization = Backtracking()),
        p_st_one; min_iterations = 1, f_abstol = fn_st)
    @test st_st_ok.code == SUCCESS
    @test st_st_ok.iterations == 1

    # Non-consecutive stalls: a successful step between two stalls resets the stall counter
    step_Toggle = Ref(0)
    id2 = identity_matrix(T, 2)
    prob_alt_stall = NonlinearProblem(
        (y, q) -> y .- q,
        (y, q) -> (step_Toggle[] += 1; isodd(step_Toggle[]) ? big_j : R(2) .* id2))
    _, st_alt = solve(
        prob_alt_stall, x_st_start, Newton(; globalization = Backtracking()), p_st_one;
        max_iterations = 3, max_stalls = 2,
        f_abstol = zero(R), f_reltol = zero(R), x_abstol = zero(R), x_reltol = zero(R))
    @test st_alt.code == MAXITERS
    @test st_alt.iterations == 3

    # 6. LINESEARCH_FAILED
    prob_up = NonlinearProblem((y, q) -> y, (y, q) -> -identity_matrix(T, 2))
    x_lf, st_lf = solve(
        prob_up, x₀, Newton(; globalization = Backtracking(; maxiter = 2)), p)
    @test x_lf === x₀
    @test st_lf.code == LINESEARCH_FAILED
    @test st_lf.iterations == 1
    @test st_lf.step_failures == 1
    @test iszero(st_lf.stepnorm)
end

@testset "Inference, zero allocation, and JET.@test_opt on solve, $T" for T in ELTYPES
    prob = NonlinearProblem((y, q) -> y .^ 2 .- q)
    x₀ = SVector{2, T}(T(3), T(5))
    p = SVector{2, T}(T(4), T(9))
    for m in (Newton(), Picard())
        @test (@inferred(solve(prob, x₀, m, p)); true)
        # Under `--check-bounds=yes` a bounds check lets the local `MMatrix` and `MVector`
        # of `StaticLU` escape to the heap, so the `Newton` check is skipped where a run
        # forces `--check-bounds=yes`.
        if Base.JLOptions().check_bounds != 1 || m isa Picard
            @test solver_allocated(prob, x₀, m, p) == 0
        end
    end

    # R3 `solve!(solver)` and `solve!(solver, x, p)` allocate 0 bytes on `Array` after warm-up,
    # with the iterate reset before each call so every measured reading runs the same solve.
    # `Newton()` converges to `SUCCESS`; `Picard()` exercises the `NONFINITE` exit on `prob_r3`.
    prob_r3 = NonlinearProblem((F, y, q) -> (@. F = y * y - q; F))
    x₀_r3 = T[T(3), T(5)]
    p_r3 = T[T(4), T(9)]
    x_work = copy(x₀_r3)
    @test min_allocated(collect, x₀_r3) > 0
    for m in (Newton(), Picard())
        solver1 = init(prob_r3, copy(x₀_r3), m, p_r3)
        @test min_allocated((s, y₀) -> (copyto!(s.x, y₀); solve!(s)), solver1, x₀_r3) == 0
        copyto!(solver1.x, x₀_r3)
        _, st1 = solve!(solver1)
        @test st1.iterations > 0
        m isa Newton && @test st1.code == SUCCESS

        solver2 = init(prob_r3, copy(x₀_r3), m, p_r3)
        @test min_allocated(
            (s, y, y₀, q) -> (copyto!(y, y₀); solve!(s, y, q)),
            solver2, x_work, x₀_r3, p_r3) == 0
        copyto!(x_work, x₀_r3)
        _, st2 = solve!(solver2, x_work, p_r3)
        @test st2.iterations > 0
        m isa Newton && @test st2.code == SUCCESS
    end
end

# The stopping norm of `Options`: the residual test reads `‖F(x)‖∞` under `MaxNorm()`, and
# `status.fnorm` stays `‖F(x)‖₂` under every norm. Each fixture runs on a value iterate, an `Array`
# and a `JLArray`, which refuses scalar indexing.
norm_iterate(::Nothing, v) = SVector{length(v)}(v)
norm_iterate(::Type{B}, v) where {B} = B(v)
norm_problem(::Nothing, f, f!) = NonlinearProblem(f)
norm_problem(::Type, f, f!) = NonlinearProblem(f!)
const NORM_ROUTES = (nothing, ARRAY_BACKENDS...)

norm_lin(x, p) = x .- p
norm_lin!(y, x, p) = (y .= x .- p; y)

@testset "MaxNorm: the residual test reads ‖F‖∞, status.fnorm ‖F‖₂, $B" for B in NORM_ROUTES
    prob = norm_problem(B, norm_lin, norm_lin!)
    x₀ = norm_iterate(B, [0.0, 0.0])
    p = norm_iterate(B, [3.0, 4.0])
    # ‖F(x₀)‖∞ = 4 ≤ 4.5 < 5 = ‖F(x₀)‖₂
    x, st = solve(prob, x₀, Newton(), p; f_abstol = 4.5, f_reltol = 0, norm = MaxNorm())
    @test st.code == SUCCESS
    @test st.iterations == 0
    @test st.fnorm == 5.0
    @test Array(x) == [0.0, 0.0]
    _, st = solve(prob, x₀, Newton(), p; f_abstol = 4.5, f_reltol = 0, norm = L2Norm())
    @test st.code == SUCCESS
    @test st.iterations == 1
    _, st = solve(prob, x₀, Newton(), p; f_abstol = 4.5, f_reltol = 0)
    @test st.iterations == 1
end

# The chord fixture: `F(x) = x - c` with the constant Jacobian `(I - G)⁻¹`, so that the error
# `e = x - c` follows `e₊ = G e` and `F(x_k) = e_k`. From `e₀ = (1, 1)`:
#   k = 0: (1, 1)        ‖·‖∞ = 1,    ‖·‖₂ = 1.4142
#   k = 1: (0.8, 0)      ‖·‖∞ = 0.8,  ‖·‖₂ = 0.8
#   k = 2: (0.6, 0.6)    ‖·‖∞ = 0.6,  ‖·‖₂ = 0.8485
#   k = 3: (0.48, 0)     ‖·‖∞ = 0.48, ‖·‖₂ = 0.48
# so `f_abstol = 0.7` holds at k = 3 in the 2-norm and at k = 2 in the max norm, and
# `f_reltol = 0.65` at k = 1 in the 2-norm, at k = 2 in the max norm, and at k = 1 for a test that
# divides the max norm by the 2-norm of the start.
const NORM_CHORD_G = SMatrix{2, 2}(0.75, 0.75, 0.05, -0.75)
const NORM_CHORD_M = inv(SMatrix{2, 2, Float64}(I) - NORM_CHORD_G)
const NORM_CHORD_C = [1.0, 2.0]
norm_chord_J(x, p) = NORM_CHORD_M
norm_chord_J!(J, x, p) = (copyto!(J, Matrix(NORM_CHORD_M)); J)
norm_chord_newton(::Nothing) = Newton(; jacobian = norm_chord_J)
norm_chord_newton(::Type) = Newton(; jacobian = norm_chord_J!)

@testset "MaxNorm on the chord fixture, $B" for B in NORM_ROUTES
    prob = norm_problem(B, norm_lin, norm_lin!)
    x₀ = norm_iterate(B, NORM_CHORD_C .+ 1)
    p = norm_iterate(B, NORM_CHORD_C)
    m = norm_chord_newton(B)
    for (tol, k_max, k_two) in (((f_abstol = 0.7, f_reltol = 0), 2, 3),
        ((f_abstol = 0, f_reltol = 0.65), 2, 1))
        x, st = solve(prob, x₀, m, p; tol..., norm = MaxNorm())
        @test st.code == SUCCESS
        @test st.iterations == k_max
        @test abs(st.fnorm - norm([0.6, 0.6])) <= 1e-14
        @test all(abs.(Array(x) .- NORM_CHORD_C .- [0.6, 0.6]) .<= 1e-14)
        _, st₂ = solve(prob, x₀, m, p; tol...)
        @test st₂.code == SUCCESS
        @test st₂.iterations == k_two
        _, st_l2 = solve(prob, x₀, m, p; tol..., norm = L2Norm())
        @test st_l2 === st₂
    end
end

# Every method reads the norm: `Picard` on `F(x) = (I - G)(x - c)`, whose error follows `e₊ = G e`.
const NORM_PICARD_A = SMatrix{2, 2, Float64}(I) - NORM_CHORD_G
norm_picard(x, p) = NORM_PICARD_A * (x - p)
norm_picard!(y, x, p) = (y .= Matrix(NORM_PICARD_A) * (x .- p); y)
norm_picard!(y::JLArray, x, p) = (y .= JLArray(Matrix(NORM_PICARD_A)) * (x .- p); y)

@testset "MaxNorm reaches Picard, $B" for B in NORM_ROUTES
    prob = norm_problem(B, norm_picard, norm_picard!)
    x₀ = norm_iterate(B, NORM_CHORD_C .+ 1)
    p = norm_iterate(B, NORM_CHORD_C)
    # the first k at which each norm of `F_k = A Gᵏ e₀` is at most 0.61, on the host
    e = [1.0, 1.0]
    k_inf = k_two = -1
    for k in 0:30
        F = Matrix(NORM_PICARD_A) * e
        k_inf < 0 && maximum(abs, F) <= 0.61 && (k_inf = k)
        k_two < 0 && norm(F) <= 0.61 && (k_two = k)
        e = Matrix(NORM_CHORD_G) * e
    end
    @test k_inf != k_two
    _, st = solve(prob, x₀, Picard(), p; f_abstol = 0.61, f_reltol = 0, norm = MaxNorm())
    @test st.code == SUCCESS
    @test st.iterations == k_inf
    _, st = solve(prob, x₀, Picard(), p; f_abstol = 0.61, f_reltol = 0)
    @test st.code == SUCCESS
    @test st.iterations == k_two
end

@testset "MaxNorm: init and solve! read the norm of their options" begin
    prob = NonlinearProblem(norm_lin!)
    solver = init(prob, [0.0, 0.0], Newton(), [3.0, 4.0];
        f_abstol = 4.5, f_reltol = 0, norm = MaxNorm())
    @test solver.options.norm === MaxNorm()
    _, st = solve!(solver)
    @test st.code == SUCCESS && st.iterations == 0 && st.fnorm == 5.0
end

# `x = cos(p .* x)` componentwise, a contraction that Picard needs tens of steps for, with a distinct
# frequency per component.
pco_residual!(y, x, p) = (y .= x .- cos.(p .* x); y)
pco_no_jacobian!(J, x, p) = throw(ErrorException("the Jacobian is evaluated"))

@testset "solve! takes the options of one call and keeps its own" begin
    p = [0.7, 0.9, 0.5]
    solver = init(
        NonlinearProblem(pco_residual!), zeros(3), Picard(), p; max_iterations = 2)
    stored = solver.options

    x = zeros(3)
    xs, st = solve!(solver, x, p; options = Options(Float64; max_iterations = 100))
    @test st.code == SUCCESS && st.iterations > 2
    @test xs === x
    @test norm(pco_residual!(zeros(3), x, p)) <= 1e-6
    @test solver.options === stored

    # the call without the keyword reads the options of `init` again
    @test solve!(solver, zeros(3), p)[2].code == MAXITERS
    solver.x .= 0
    st₀ = solve!(solver; options = Options(Float64; max_iterations = 100))[2]
    @test st₀.code == SUCCESS && st₀.iterations == st.iterations

    # options of another precision are refused before the solve writes anything
    x₀ = zeros(3)
    held = solver.x
    @test_throws r"^ArgumentError: options are Options\{Float32\}" solve!(
        solver, x₀, p; options = Options(Float32))
    @test x₀ == zeros(3)
    @test solver.x === held
end

@testset "solve! takes the options of one call on a stationarity problem" begin
    pr = StationarityProblem(
        (x, p) -> sum(x .^ 4) / 4 + sum(x .^ 2) / 2 + x[1] * x[3] / 4; b = [1.0, -2.0, 0.5])
    for prob in (pr, BlockEliminated(pr, [1, 2]; outer = [3]), Deflated(pr, [fill(5.0, 3)]))
        solver = init(prob, zeros(3), Newton(); max_iterations = 1)
        @test solve!(solver, zeros(3), nothing)[2].code == MAXITERS
        x, st = solve!(solver, zeros(3), nothing; options = Options(Float64; max_iterations = 50))
        @test st.code == SUCCESS
        # the stationarity equations `x₁³ + x₁ + x₃/4 + 1 = 0`, `x₂³ + x₂ - 2 = 0` and
        # `x₃³ + x₃ + x₁/4 + 1/2 = 0`
        @test norm(x .^ 3 .+ x .+ [x[3], 0, x[1]] ./ 4 .+ [1.0, -2.0, 0.5]) <= 1e-8
        @test solve!(solver, zeros(3), nothing)[2].code == MAXITERS
        x₀ = zeros(3)
        @test_throws r"^ArgumentError: options are Options\{Float32\}" solve!(
            solver, x₀, nothing; options = Options(Float32))
        @test x₀ == zeros(3)
    end
end

# a zero residual at `(√2, ∛3)` that Gauss–Newton does not reach in one step from `(1, 1)`
lsq_residual!(r, x, p) = (r .= (x[1]^2 - 2, x[2]^3 - 3, x[1] * x[2] - sqrt(2) * cbrt(3)); r)

@testset "solve! takes the options of one call on a least-squares problem" begin
    solver = init(LeastSquaresProblem(lsq_residual!, 3), ones(2), GaussNewton(), nothing;
        max_iterations = 1)
    @test solve!(solver, ones(2), nothing)[2].code == MAXITERS
    x, st = solve!(solver, ones(2), nothing; options = Options(Float64; max_iterations = 50))
    @test st.code == SUCCESS
    @test norm(x .- [sqrt(2), cbrt(3)]) <= 1e-8
    @test solve!(solver, ones(2), nothing)[2].code == MAXITERS
    @test solver.options.max_iterations == 1
    x₀ = ones(2)
    @test_throws r"^ArgumentError: options are Options\{Float32\}" solve!(
        solver, x₀, nothing; options = Options(Float32))
    @test x₀ == ones(2)
end

@testset "needs_jacobian: a method of `false` evaluates no Jacobian" begin
    p = [0.7, 0.9, 0.5]
    prob = NonlinearProblem(pco_residual!, pco_no_jacobian!)
    free = (Picard(), Picard(; damping = 0.5, globalization = Static(0.8)), Anderson(4),
        Broyden(3), Repeat(Picard(), 2), Switch(Picard(), Anderson(2)),
        Additive(Picard(), Picard(; damping = 0.5)), Multiplicative(Picard(), Picard()),
        Fallback(Anderson(4), Anderson(Picard(; damping = 0.5), 6)))
    for m in free
        @test !GeometricSolvers.needs_jacobian(m)
        x, st = solve(prob, zeros(3), m, p)
        @test st.code == SUCCESS
        @test norm(pco_residual!(zeros(3), x, p)) <= 1e-6
    end
    # each of these reads the Jacobian, alone or through one member
    reads = (Newton(), Picard(; globalization = Backtracking()), Anderson(Newton()),
        Broyden(Newton()), Repeat(Newton(), 2), Switch(Picard(), Newton()),
        Switch(Newton(), Picard()), Additive(Picard(), Newton()),
        Multiplicative(Newton(), Picard()), Fallback(Newton(), Anderson(4)))
    for m in reads
        @test GeometricSolvers.needs_jacobian(m)
        @test_throws r"^the Jacobian is evaluated" solve(prob, zeros(3), m, p)
    end
end

@testset "JET.@test_opt on solve for Newton() and Picard()" begin
    prob = NonlinearProblem((y, q) -> y .^ 2 .- q)
    for T in ELTYPES, m in (Newton(), Picard())

        x₀ = SVector{2, T}(T(3), T(5))
        p = SVector{2, T}(T(4), T(9))
        @jet JET.@test_opt solve(prob, x₀, m, p)
    end
end

@testset "Storage clause: no direct storage or written-out iterate update" begin
    pkg_root = normpath(joinpath(@__DIR__, "..", ".."))
    files = (
        "src/nonlinear/solver.jl",
        "src/nonlinear/newton.jl",
        "src/nonlinear/picard.jl",
        "src/globalization/linefunction.jl",
        "src/globalization/dogleg.jl"
    )
    bad_storage = r"(\.=|\bsetindex!\b|\bcopyto!\b|\bfill!\b|\bmul!\b|\b[A-Za-z_][A-Za-z0-9_]*\[[^]]+\]\s*=[^=])"
    bad_update = r"[+-]\s*α[A-Za-z0-9_₀-₉]*\s*\*"
    for rel in files
        code_lines = strip_comments_and_docstrings(joinpath(pkg_root, rel))
        @test all(l -> !occursin(bad_storage, l), code_lines)
        @test all(l -> !occursin(bad_update, l), code_lines)
    end
end
