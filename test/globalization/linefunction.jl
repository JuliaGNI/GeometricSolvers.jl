# The line function and globalization bridge.
#
# `LineFunction` wraps `(prob, x, Fx, d, p, jvpprep)` and evaluates the merit
# `φ(α) = ‖F(x + αd, p)‖²` through `norm2` and its directional derivative
# `φ′(α) = 2 rdot(F(x + αd, p), J(x + αd, p)d)` through `jvp!!`. It is a callable struct (not
# `<: Function`), so `isbits(lf)` holds when its fields are `isbits`.

using Adapt: Adapt
using ADTypes: AutoForwardDiff
using ForwardDiff: ForwardDiff
using JLArrays: JLArrays
using StaticArrays: SVector
using Test

using GeometricSolvers
using GeometricSolvers: Backtracking, Bisection, ExactStep, LineFunction, LINESEARCH_FAILED,
                        MeasuredSlope, NONFINITE, Newton, NonlinearProblem, STALLED,
                        SUCCESS,
                        Static, StepInfo, StrongWolfe, ToReal, globalize!!, init_state,
                        jvp!!,
                        linesearch, norm2, prepare_ad, rdot, residual!!, rnorm, solve,
                        solve_batch!, SolverStatus, update_iterate!!, φ, φ′
using GeometricSolvers: Additive, Anderson, BlockEliminated, BroydenUpdate, GMRES,
                        LeastSquaresProblem, Multiplicative, NonMonotoneMerit, Picard,
                        QRFactorization, QuasiNewton, Repeat, Switch, VariableProjection,
                        _eliminated_merit,
                        advance_merit, globalize_merit!!, init_merit, residual_buffer,
                        residual_norm, start!!, start_merit, step!!, sync_merit

include("../helpers/allocations.jl")
include("../helpers/matrix.jl")
include("../helpers/r1problems.jl")

const N_LF = 4

@testset "LineFunction evaluates merit and directional derivative, $T" for T in ELTYPES
    R = real(T)
    perm = r1_shift(T, N_LF)
    x, p = r1_inputs(T, N_LF)
    d = -x ./ T(2)

    # Problem with analytic J = Diagonal(2x) on F(x, p) = x.^2 .- p
    sq_f(y, q) = y .^ 2 .- q
    sq_j(y, q) = diagonal_matrix(y .+ y)
    prob_sq = NonlinearProblem(sq_f, sq_j)
    st_sq = init_state(Newton(), prob_sq, x, p)
    lf_sq = LineFunction(prob_sq, x, sq_f(x, p), d, p, st_sq.jvpprep)
    @test !(lf_sq isa Function)
    @test isbits(lf_sq)

    e₁ = SVector{N_LF, T}(one(T), zero(T), zero(T), zero(T))
    lf_e₁ = LineFunction(prob_sq, x, sq_f(x, p), e₁, p, st_sq.jvpprep)
    for α in (zero(R), R(0.5), one(R))
        xα = update_iterate!!(nothing, x, α, d)
        Fα = sq_f(xα, p)
        Jd = sq_j(xα, p) * d
        if T <: Complex
            @test rdot(Fα, Jd) != real(sum(Fα .* Jd))
        end
        @test φ(lf_sq, α) == norm2(Fα)
        @test lf_sq(α) == norm2(Fα)
        if T <: Real
            @test φ′(lf_sq, α) == 2 * rdot(Fα, Jd)
        else
            @test isapprox(φ′(lf_sq, α), 2 * rdot(Fα, Jd); rtol = 8 * eps(R))
        end
        xα_e = update_iterate!!(nothing, x, α, e₁)
        @test φ′(lf_e₁, α) == 2 * rdot(sq_f(xα_e, p), sq_j(xα_e, p) * e₁)
    end

    # Member operator A != J: φ′ uses the problem's J, never the member's operator A
    id_op(y, q) = identity_matrix(T, N_LF)
    st_a = init_state(Newton(; jacobian = id_op), prob_sq, x, p)
    lf_a = LineFunction(prob_sq, x, sq_f(x, p), d, p, st_a.jvpprep)
    F₀ = sq_f(x, p)
    if T <: Real
        @test φ′(lf_a, zero(R)) == 2 * rdot(F₀, sq_j(x, p) * d)
    else
        @test isapprox(φ′(lf_a, zero(R)), 2 * rdot(F₀, sq_j(x, p) * d); rtol = 8 * eps(R))
    end
    @test φ′(lf_a, zero(R)) != 2 * rdot(F₀, id_op(x, p) * d)

    j_calls = Ref(0)
    aff_f(y, q) = T(2) .* y .- q
    aff_j(y, q) = (j_calls[] += 1; T(2) .* identity_matrix(T, 2))
    aff_a(y, q) = identity_matrix(T, 2)
    prob_aff = NonlinearProblem(aff_f, aff_j)
    solve(
        prob_aff, SVector{2, T}(T(3), T(5)),
        Newton(; jacobian = aff_a, globalization = Backtracking()),
        SVector{2, T}(T(2), T(2)); max_iterations = 1)
    @test j_calls[] == 1

    # AD-backed JVP on R1Coupled
    prob_ad = NonlinearProblem(R1Coupled(perm))
    jvpprep = prepare_ad(AutoForwardDiff(), prob_ad, nothing, x, p)
    lf_ad = LineFunction(prob_ad, x, prob_ad.F(x, p), d, p, jvpprep)
    @test !(lf_ad isa Function)
    @test isbits(lf_ad)

    for α in (zero(R), R(1) / R(4), R(1) / R(2), one(R))
        xα = update_iterate!!(nothing, x, α, d)
        Fα = prob_ad.F(xα, p)
        Jα = r1_coupled_jacobian(xα, p, perm)
        Jvα = jvp!!(nothing, jvpprep, prob_ad, xα, d, p)
        @test φ(lf_ad, α) === norm2(Fα)
        @test φ′(lf_ad, α) === 2 * rdot(Fα, Jvα)
        @test isapprox(φ′(lf_ad, α), 2 * rdot(Fα, Jα * d); rtol = 4 * eps(R))
    end

    # Scalar iterate (Number)
    prob_s = NonlinearProblem(R1ScalarScaled(), r1_scalar_scaled_jacobian)
    lf_s = LineFunction(prob_s, x[1], prob_s.F(x[1], p[1]), d[1], p[1], nothing)
    @test isbits(lf_s)
    αs = R(1) / R(2)
    xαs = update_iterate!!(nothing, x[1], αs, d[1])
    Fαs = prob_s.F(xαs, p[1])
    @test φ(lf_s, αs) === norm2(Fαs)
    @test φ′(lf_s, αs) === 2 * rdot(Fαs, p[1] * d[1])
end

@testset "globalize!! on Static, Backtracking, Bisection, StrongWolfe, $T" for T in ELTYPES
    R = real(T)
    inR(g) = Adapt.adapt(ToReal{R}(), g)
    x = SVector{2, T}(T(2), T(3))
    p = SVector{2, T}(one(T), one(T))
    prob = NonlinearProblem((y, q) -> y .* y .- q, (y, q) -> diagonal_matrix(y .+ y))
    Fx = prob.F(x, p)
    J = prob.J(x, p)
    d = -(J \ Fx)

    # Static takes x + ls.α * d without a line search
    for α in (one(R), R(1) / R(2))
        ls_st = Static(α)
        x₊, F₊, g₊, info = globalize!!(nothing, ls_st, prob, x, Fx, d, p, nothing)
        x_exp = update_iterate!!(nothing, x, α, d)
        F_exp = prob.F(x_exp, p)
        @test x₊ === x_exp
        @test F₊ === F_exp
        @test g₊ === nothing
        @test info ===
              StepInfo{R}(SUCCESS, rnorm(F_exp), abs(α) * rnorm(d), Int32(0), false, false)
    end

    # Static on non-finite trial residual keeps last finite iterate x and Fx
    prob_nf = NonlinearProblem((y, q) -> y[1] == x[1] ? y : SVector{2, T}(T(NaN), zero(T)))
    Fx_nf = prob_nf.F(x, p)
    x_nf, F_nf, _, info_nf = globalize!!(
        nothing, inR(Static()), prob_nf, x, Fx_nf, d, p, nothing)
    @test x_nf === x
    @test F_nf === Fx_nf
    @test info_nf === StepInfo{R}(NONFINITE, rnorm(Fx_nf), rnorm(d), Int32(0), false, false)

    # Backtracking, Bisection, StrongWolfe accept a step that decreases the merit
    for ls in (inR(Backtracking()), inR(Bisection()), inR(StrongWolfe()))
        x₊, F₊, _, info = globalize!!(nothing, ls, prob, x, Fx, d, p, nothing, ExactStep())
        @test info.code == SUCCESS
        @test F₊ === prob.F(x₊, p)
        @test info.fnorm == rnorm(F₊)
        @test info.fnorm < rnorm(Fx)
        @test info.stepnorm > 0
        @test info.failures == 0
        @test !info.promoted
        @test x₊ != x
    end

    # LINESEARCH_FAILED that still decreases φ₀ < φ(0) takes the step and counts 1 failure
    ls_strict = inR(Backtracking(; c₁ = 0.9999, maxiter = 1))
    x_f, F_f, _, info_f = globalize!!(
        nothing, ls_strict, prob, x, Fx, d, p, nothing, ExactStep())
    @test info_f.code == LINESEARCH_FAILED
    @test info_f.failures == Int32(1)
    @test info_f.fnorm < rnorm(Fx)
    @test x_f != x
    @test F_f === prob.F(x_f, p)

    # LINESEARCH_FAILED that does not decrease φ₀ keeps x and Fx with stepnorm = 0
    d_up = -d
    x_up, F_up, _, info_up = globalize!!(
        nothing, inR(Backtracking(; maxiter = 1)), prob, x, Fx, d_up, p, nothing, ExactStep())
    @test info_up.code == LINESEARCH_FAILED
    @test info_up.failures == Int32(1)
    @test x_up === x
    @test F_up === Fx
    @test info_up.fnorm === rnorm(Fx)
    @test iszero(info_up.stepnorm)

    # A residual whose square overflows has a finite norm: the failure reports that norm, not
    # sqrt(φ₀) = Inf
    huge = floatmax(R) / 4
    xb = SVector{2, T}(T(huge), T(huge))
    prob_big = NonlinearProblem((y, q) -> y, (y, q) -> diagonal_matrix(one.(y)))
    @test norm2(xb) === R(Inf)
    for ls in (inR(Backtracking()), inR(Bisection()), inR(StrongWolfe()))
        x_b, _, _, info_b = globalize!!(
            nothing, ls, prob_big, xb, xb, -xb ./ 2, p, nothing, ExactStep())
        @test info_b.code == NONFINITE
        @test isfinite(info_b.fnorm)
        @test info_b.fnorm === rnorm(xb)
        @test x_b === xb
    end
end

# In R1 each trial residual is its own value, so a search that ends on an earlier trial than its
# last returns that trial's residual without evaluating F again: one evaluation of F per counted
# evaluation. The search here enters the zoom with a step below its last trial and stops at its
# iteration cap.
@testset "an R1 StrongWolfe search evaluates F once per counted evaluation" begin
    calls = Ref(0)
    c = -0.6785714285714286
    F(y, q) = (calls[] += 1; sin(q * y) + c)
    J(y, q) = q * cos(q * y)
    prob = NonlinearProblem(F, J)
    x, a = 0.1, 0.3
    Fx = sin(a * x) + c
    lf = LineFunction(prob, x, Fx, -Fx / J(x, a), a, nothing)
    calls[] = 0
    r = linesearch(StrongWolfe(; c₂ = 0.1, maxiter = 3), lf, MeasuredSlope(), Fx^2, 4.0)
    @test r.evaluations == 5
    @test calls[] == r.evaluations
    @test r.residual == sin(a * (x + r.α * lf.d)) + c
end

# Along the residual `F(x) = x - 1` with a direction of 1/50 of the Newton direction the trials
# are 1, 10 and 50. With a wall that the first component of `x` passes at `α = 5`, the trial 10
# is rejected and leaves its residual in the shared buffer `Ft`.
@testset "an expansion returns the residual of its step, $R, $AT" for R in REAL_ELTYPES,
    AT in ARRAY_BACKENDS

    JLArrays.allowscalar(false)
    for (wall, step, trials) in ((R(-Inf), 50, 3), (R(1.9), 1, 2))
        calls = Ref(0)
        F!(y, x, p) = (calls[] += 1; y .= ifelse.(x .< wall, x .+ 10, x .- 1))
        prob = NonlinearProblem(F!)
        x = AT(R[2, 2.2])
        d = (1 .- x) ./ 50
        Fx = x .- 1
        lf = LineFunction(
            prob, x, Fx, d, nothing, nothing, similar(x), similar(x), similar(x))
        ls = Adapt.adapt(ToReal{R}(), Backtracking(; expand = true))
        r = linesearch(ls, lf, 2 * rdot(Fx, d), norm2(Fx), one(R))
        @test r.code == SUCCESS
        @test r.α ≈ step rtol = 160eps(R)
        @test r.evaluations == trials
        # the restoring evaluation is the one that is not counted
        @test calls[] == trials + (step == 1)
        @test Array(r.residual) ≈ Array(x) .+ r.α .* Array(d) .- 1 atol = 8eps(R)
        @test r.φ ≈ norm2(r.residual) rtol = 8eps(R)
    end
end

# The average of Zhang and Hager from its closed form: the merits `φ_0, …, φ_k` with the weights
# `η^(k - i)`, computed in `BigFloat`.
function zhang_hager(η, φs)
    k = length(φs)
    w = [big(η)^(k - i) for i in 1:k]
    return sum(w .* big.(φs)) / sum(w), sum(w)
end

@testset "the average of the merits is that of Zhang and Hager, $R" for R in REAL_ELTYPES
    @testset "the recurrence, η = $η" for η in R.((0.3, 0.85))
        φs = R[4, 1, 3, 0.5, 2, 7, 0.25]
        m = NonMonotoneMerit(φs[1], φs[1], one(R))
        for k in 2:length(φs)
            m = advance_merit(m, η, φs[k])
            C, Q = zhang_hager(η, φs[1:k])
            @test m isa NonMonotoneMerit{R}
            @test m.φ === φs[k]
            # each step rounds the weight, its complement, two products and a sum
            @test m.C ≈ C rtol = 8k * eps(R)
            @test m.Q ≈ Q rtol = 4k * eps(R)
        end
        # a merit that is not finite leaves the average
        for φ₊ in (R(NaN), R(Inf))
            @test advance_merit(m, η, φ₊) === NonMonotoneMerit(φ₊, m.C, m.Q)
        end
    end
    @testset "a long solve does not overflow, η = $η" for η in (R(0.85), prevfloat(one(R)))
        for scale in R.((3e-8, 1, 3e8, floatmax(R) / 8))
            m = NonMonotoneMerit(scale, scale, one(R))
            for k in 1:10_000
                m = advance_merit(m, η, scale * R(1 + k % 3))
            end
            @test isfinite(m.Q) && m.Q ≤ 1.01 * min(10_001, 1 / (1 - η))
            @test 1 ≤ m.C / scale ≤ 3
        end
    end
    @testset "a solve carries it" begin
        g = Adapt.adapt(ToReal{R}(), Backtracking(; nonmonotone = 0.85))
        valley(x, p) = SVector(-400 * x[1] * (x[2] - x[1]^2) - 2 * (1 - x[1]),
            200 * (x[2] - x[1]^2))
        contraction(x, p) = x .- cos.(x) ./ 2
        for (m, F, x) in (
            (Newton(; globalization = g), valley, SVector{2, R}(-1.2, 1)),
            (QuasiNewton(4; globalization = g), valley, SVector{2, R}(-1.2, 1)),
            (Newton(; reuse = 4, update = BroydenUpdate(4), globalization = g), valley,
            SVector{2, R}(-1.2, 1)),
            (Picard(; damping = R(0.2), globalization = g),
            contraction, SVector{2, R}(1, 2)))
            prob = NonlinearProblem(F)
            Fx = F(x, nothing)
            state = start!!(
                init_state(m, prob, x, nothing), m, prob, x, Fx, nothing, rnorm(Fx))
            @test state.merit === NonMonotoneMerit(norm2(Fx), norm2(Fx), one(R))
            y, φs = x, [norm2(Fx)]
            for k in 1:8
                y, Fx, state, info = step!!(state, m, prob, y, Fx, nothing)
                @test info.code == SUCCESS
                push!(φs, norm2(Fx))
                C, Q = zhang_hager(R(0.85), φs)
                @test state.merit.φ === φs[end]
                @test state.merit.C ≈ C rtol = 8 * (k + 1) * eps(R)
                @test state.merit.Q ≈ Q rtol = 4 * (k + 1) * eps(R)
            end
            # the steps of `Newton` raise the merit at least once
            m isa Picard || @test any(>(0), diff(φs))
        end
    end
end

# One globalized step along `d` from the merit `merit`.
function merit_step(ls, prob, x, d, slope, merit)
    return globalize_merit!!(
        nothing, ls, prob, x, prob.F(x, nothing), d, nothing, nothing, slope, merit)
end

@testset "a step that is not taken keeps the average, $R" for R in REAL_ELTYPES
    ls = Adapt.adapt(ToReal{R}(), Backtracking(; nonmonotone = 0.5, maxiter = 1))
    prob = NonlinearProblem((x, p) -> x)
    x = R(2)                                    # the merit 4
    merit = NonMonotoneMerit(R(4), R(20), R(1.5))
    # a rise to 9 below the average 20 is taken: Q₊ = 1.75, C₊ = (0.75 ⋅ 20 + 9) / 1.75
    x₊, F₊, _, info, m = merit_step(ls, prob, x, one(R), -one(R), merit)
    @test (x₊, F₊, info.code) === (R(3), R(3), SUCCESS)
    @test (m.φ, m.Q) === (R(9), R(1.75))
    @test m.C ≈ R(24) / R(1.75) rtol = 8eps(R)
    # the merit of the start is the one that a scalar merit holds: the same step is refused
    x₊, _, _, info, m = merit_step(ls, prob, x, one(R), -one(R), R(4))
    @test (x₊, info.code, m) === (x, LINESEARCH_FAILED, R(4))
    # a rise to 36 above the average, a direction that is not finite, an ascent, and a step
    # to the average itself within its round-off
    for (d, slope, code) in ((R(4), -one(R), LINESEARCH_FAILED), (
        R(NaN), -one(R), NONFINITE),
        (one(R), one(R), LINESEARCH_FAILED), (R(Inf), -one(R), NONFINITE))
        x₊, _, _, info, m = merit_step(ls, prob, x, d, slope, merit)
        @test (x₊, info.code, m) === (x, code, merit)
    end
    at_average = NonMonotoneMerit(R(4), R(9), R(1.5))
    tiny = Adapt.adapt(ToReal{R}(), Backtracking(; c₁ = 1e-20, nonmonotone = 0.5))
    x₊, _, _, info, m = merit_step(tiny, prob, x, one(R), -one(R), at_average)
    @test (x₊, info.code, m) === (x, STALLED, at_average)
    # a failed search whose trial is above φ(0), at 9 below the average 20, and one whose trial
    # is below φ(0): only the second step is taken, and the average holds its merit. The slope
    # demands a decrease of 100.
    demanding = Adapt.adapt(ToReal{R}(),
        Backtracking(; c₁ = 0.5, nonmonotone = 0.5, maxiter = 1))
    x₊, _, _, info, m = merit_step(demanding, prob, x, one(R), R(-200), merit)
    @test (x₊, info.code, m) === (x, LINESEARCH_FAILED, merit)
    x₊, _, _, info, m = merit_step(demanding, prob, x, -one(R), R(-200), merit)
    @test (x₊, info.code) === (one(R), LINESEARCH_FAILED)
    @test (m.φ, m.Q) === (one(R), R(1.75))
    @test m.C ≈ R(16) / R(1.75) rtol = 8eps(R)
end

@testset "the merits of a state follow its method, $R" for R in REAL_ELTYPES
    inR(g) = Adapt.adapt(ToReal{R}(), g)
    x = SVector{2, R}(3, 4)
    on = inR(Backtracking(; nonmonotone = 0.85))
    @test isequal(init_merit(on, x), NonMonotoneMerit(R(NaN), R(NaN), zero(R)))
    @test isbits(init_merit(on, x))
    @test start_merit(on, x) === NonMonotoneMerit(R(25), R(25), one(R))
    for g in (Backtracking(), Backtracking(; expand = true), Backtracking(;
        nonmonotone = 0),
        Bisection(), StrongWolfe())
        @test init_merit(inR(g), x) === R(NaN)
        @test start_merit(inR(g), x) === R(25)
    end
    # the norm of the residual comes from the carried merit, and from the residual where the
    # merit is not finite or below the normal range
    Fx = SVector{2, R}(3, 4)
    @test residual_norm(Fx, NonMonotoneMerit(R(4), R(9), one(R)), R(NaN)) === R(2)
    for φ₀ in (R(NaN), R(Inf), floatmin(R))
        @test residual_norm(Fx, NonMonotoneMerit(φ₀, R(9), one(R)), R(NaN)) === R(5)
    end
    # `Adapt` converts the three numbers
    @test Adapt.adapt(ToReal{R}(), NonMonotoneMerit(0.25, 0.5, 2.0)) ===
          NonMonotoneMerit(R(0.25), R(0.5), R(2))
end

@testset "combinators synchronise the average of a member, $R" for R in REAL_ELTYPES
    g = Backtracking(; nonmonotone = 0.5)
    prob = NonlinearProblem((x, p) -> x)
    x = SVector{2, R}(2, 0)
    synced = NonMonotoneMerit(R(1), R(2), R(1.5))      # C = (0.5 ⋅ 4 + 1) / 1.5
    newton = Adapt.adapt(ToReal{R}(), Newton(; globalization = g))
    picard = Adapt.adapt(ToReal{R}(), Picard(; damping = 0.5, globalization = g))
    for (m, member) in (
        (newton, s -> s), (picard, s -> s),
        (Multiplicative(picard, newton), s -> s.states[2]),
        (Additive(picard, newton), s -> s.states[2]),
        (Repeat(newton, 2), s -> s.state),
        (Switch(picard, newton; threshold = R(0.5)), s -> s.s2),
        (Anderson(picard, Val(2)), s -> s.member_state))
        unstarted = init_state(m, prob, x, nothing)
        @test isequal(member(sync_merit(unstarted, m, R(1))).merit,
            NonMonotoneMerit(R(NaN), R(NaN), zero(R)))
        state = start!!(unstarted, m, prob, x, x, nothing, rnorm(x))
        @test isbits(state)
        @test member(state).merit === NonMonotoneMerit(R(4), R(4), one(R))
        # the merit of the iterate that the state holds moves nothing
        @test member(sync_merit(state, m, R(4))).merit === member(state).merit
        s = @inferred sync_merit(state, m, R(1))
        @test member(s).merit.φ === one(R)
        @test member(s).merit.Q === R(1.5)
        @test member(s).merit.C ≈ synced.C rtol = 8eps(R)
        # a merit that is not finite reaches the state, so that its next step reports it
        bad = member(sync_merit(state, m, R(Inf))).merit
        @test bad === NonMonotoneMerit(R(Inf), R(4), one(R))
    end
    @test isnan(sync_merit(
        start!!(init_state(newton, prob, x, nothing), newton, prob, x, x,
            nothing, rnorm(x)),
        newton,
        R(1)).fnorm)
    # the merit of a monotone search takes the new value, and stays `NaN` before `start!!`
    for m in (Newton(; globalization = Backtracking()),
        Picard(; damping = 0.5, globalization = Backtracking()))
        mono = Adapt.adapt(ToReal{R}(), m)
        unstarted = init_state(mono, prob, x, nothing)
        @test isnan(sync_merit(unstarted, mono, R(1)).merit)
        state = start!!(unstarted, mono, prob, x, x, nothing, rnorm(x))
        @test sync_merit(state, mono, R(1)).merit === one(R)
    end
    # a `Multiplicative` of one member takes the steps of the member
    F(x, p) = SVector(-400 * x[1] * (x[2] - x[1]^2) - 2 * (1 - x[1]), 200 * (x[2] - x[1]^2))
    valley = NonlinearProblem(F)
    x₀ = SVector{2, R}(-1.2, 1)
    alone, composed = solve(valley, x₀, newton), solve(valley, x₀, Multiplicative(newton))
    @test alone[1] === composed[1]
    @test alone[2].iterations == composed[2].iterations
end

# `F = (y + y³ / 4 - z², z³ + y - 2)` with the inner unknown `y`, and the fit of `y exp(-z t)` to
# `2 exp(-0.7 t)`, whose coefficient `y` is linear.
@testset "an elimination counts each outer step once in the average, $R" for R in REAL_ELTYPES
    m = Newton(; linsolve = QRFactorization(),
        globalization = Backtracking(; nonmonotone = 0.5))
    value(x, p) = SVector(x[1] + x[1]^3 / 4 - x[2]^2, x[2]^3 + x[1] - 2)
    in_place(F, x, p) = (F[1] = x[1] + x[1]^3 / 4 - x[2]^2; F[2] = x[2]^3 + x[1] - 2; F)
    ts = SVector(0.0, 0.5, 1.0, 1.5)
    fit(x, p) = x[1] .* exp.(-x[2] .* eltype(x).(ts)) .- eltype(x).(2 .* exp.(-0.7 .* ts))
    fit!(r, x, p) = (r .= x[1] .* exp.(-x[2] .* ts) .- 2 .* exp.(-0.7 .* ts); r)
    for (prob, x) in (
        (BlockEliminated(NonlinearProblem(value), (1,)), SVector{2, R}(1, 2)),
        (BlockEliminated(NonlinearProblem(in_place), (1,)), R[1, 2]),
        (VariableProjection(LeastSquaresProblem(fit, 4), (1,)), SVector{2, R}(1, 0.1)),
        (VariableProjection(LeastSquaresProblem(fit!, 4), (1,)), R[1, 0.1]))
        mR = Adapt.adapt(ToReal{R}(), m)
        state = init_state(mR, prob, x, nothing)
        y = copy(x)
        Fx = x isa SVector ? residual!!(nothing, prob, y, nothing) :
             residual!!(residual_buffer(state), prob, y, nothing)
        state = start!!(state, mR, prob, y, Fx, nothing, rnorm(Fx))
        merit = state.outer_state.merit
        @test merit isa NonMonotoneMerit{R}
        @test (merit.C, merit.Q) === (merit.φ, one(R))
        φs = [merit.φ]
        for k in 1:3
            y, Fx, state, info = step!!(state, mR, prob, y, Fx, nothing)
            @test info.code == SUCCESS
            merit = state.outer_state.merit
            push!(φs, merit.φ)
            C, Q = zhang_hager(R(0.5), φs)
            @test merit.φ ≈ norm2(Fx) rtol = 8eps(R)
            @test merit.C ≈ C rtol = 8 * (k + 1) * eps(R)
            @test merit.Q ≈ Q rtol = 4 * (k + 1) * eps(R)
        end
        z, status = solve(prob, copy(x), m)
        @test status.code == SUCCESS
        @test eltype(z) === R
    end
    # the residual after the elimination replaces the trial of the line search: a step that was
    # taken advances the average from before the step, and one that kept the iterate does not
    g = Adapt.adapt(ToReal{R}(), Backtracking(; nonmonotone = 0.5))
    before = NonMonotoneMerit(R(4), R(4), one(R))
    trial = NonMonotoneMerit(R(2), R(3), R(1.5))
    taken = _eliminated_merit(trial, before, g, SVector{1, R}(1))
    @test (taken.φ, taken.Q) === (one(R), R(1.5))
    @test taken.C ≈ 2 rtol = 8eps(R)
    @test _eliminated_merit(before, before, g, SVector{1, R}(1)) ===
          NonMonotoneMerit(one(R), R(4), one(R))
    # a step to another iterate of exactly the same merit counts as well
    tied = _eliminated_merit(trial, before, g, SVector{1, R}(2))
    @test (tied.φ, tied.Q) === (R(4), R(1.5))
    @test tied.C ≈ 4 rtol = 8eps(R)
end

# `F = (y, f(z))`, where the unit Newton steps go from `z = -1` over 0 to 1 with the merits 4, 1, 1.
@testset "an elimination counts a step between equal merits, $R" for R in REAL_ELTYPES
    f(z) = 3z^4 / 4 + z^3 / 2 - z^2 / 4 - z + 1
    value(x, p) = SVector(x[1], f(x[2]))
    in_place(F, x, p) = (F[1] = x[1]; F[2] = f(x[2]); F)
    m = Adapt.adapt(
        ToReal{R}(), Newton(; globalization = Backtracking(; nonmonotone = 0.5)))
    for (F, x) in ((value, SVector{2, R}(0, -1)), (in_place, R[0, -1]))
        prob = BlockEliminated(NonlinearProblem(F), (1,); linear_inner = true)
        state = init_state(m, prob, x, nothing)
        Fx = x isa SVector ? residual!!(nothing, prob, x, nothing) :
             residual!!(residual_buffer(state), prob, x, nothing)
        state = start!!(state, m, prob, x, Fx, nothing, rnorm(Fx))
        # C₁ = (4 / 2 + 1) / 1.5 = 2 and C₂ = (1.5 ⋅ 2 / 2 + 1) / 1.75 = 10 / 7
        for (z, φ₊, C, Q) in ((0, 1, R(2), 1.5), (1, 1, R(10) / 7, 1.75))
            x, Fx, state, info = step!!(state, m, prob, x, Fx, nothing)
            merit = state.outer_state.merit
            @test info.code == SUCCESS
            @test x[2] ≈ z atol = 8eps(R)
            @test merit.φ ≈ φ₊ rtol = 16eps(R)
            @test merit.C ≈ C rtol = 32eps(R)
            @test merit.Q === R(Q)
        end
    end
end

# F = ∇(100 (x₂ - x₁²)² + (1 - x₁)²), whose zero (1, 1) lies in a curved valley.
@testset "a non-monotone search follows a curved valley, $R" for R in REAL_ELTYPES
    calls = Ref(0)
    function F(x, p)
        eltype(x) === R && (calls[] += 1)
        return SVector(-400 * x[1] * (x[2] - x[1]^2) - 2 * (1 - x[1]), 200 *
                                                                       (x[2] - x[1]^2))
    end
    prob = NonlinearProblem(F)
    x₀ = SVector{2, R}(-1.2, 1)
    f_abstol = R === Float64 ? 1e-10 : 1e-4
    function run(m)
        calls[] = 0
        x, status = solve(prob, x₀, m; f_abstol, f_reltol = 0, max_iterations = 500)
        return x, status, calls[]
    end
    for method in (g -> Newton(; globalization = g), g -> QuasiNewton(4; globalization = g))
        x, status, n = run(method(Backtracking(; nonmonotone = 0.85)))
        @test status.code == SUCCESS
        @test eltype(x) === R
        @test status.fnorm ≤ R(f_abstol)
        # ‖F‖ ≤ f_abstol bounds the error by f_abstol / 0.39, with 0.39 the smallest singular
        # value of the Jacobian at the root
        @test rnorm(x .- 1) ≤ 3 * R(f_abstol)
        x_m, status_m, n_m = run(method(Backtracking()))
        @test status_m.code == SUCCESS
        @test n < n_m
        @test run(method(Backtracking(; nonmonotone = 0.0))) === (x_m, status_m, n_m)
    end
end

@testset "non-monotone solves in every regime, $R" for R in REAL_ELTYPES
    JLArrays.allowscalar(false)
    g = Backtracking(; nonmonotone = 0.85)
    F(x, p) = x .+ x .^ 3 ./ 4 .- eltype(x)(1.25)       # the root 1 of each component
    F!(y, x, p) = (y .= x .+ x .^ 3 ./ 4 .- eltype(x)(1.25); y)
    value, in_place = NonlinearProblem(F), NonlinearProblem(F!)
    methods = (Newton(; globalization = g), QuasiNewton(4; globalization = g),
        Newton(; reuse = 4, update = BroydenUpdate(4), globalization = g),
        Newton(; linsolve = GMRES(), globalization = g),
        Picard(; damping = 0.5, globalization = g),
        Newton(; globalization = Backtracking(; expand = true, nonmonotone = 0.85)),
        Multiplicative(Picard(; damping = 0.5, globalization = g), Newton(;
            globalization = g)),
        Switch(Picard(; damping = 0.5, globalization = g), Newton(; globalization = g);
            threshold = 0.5),
        Anderson(Picard(; damping = 0.5, globalization = g), Val(2)))
    # ‖F‖ ≤ √eps ‖F(x₀)‖ with ‖F(x₀)‖ < 20, and a slope of at least 1
    near(x::Number) = abs(x - 1) ≤ 20 * sqrt(eps(R))
    near(x) = all(near, Array(x))
    for (i, m) in enumerate(methods)
        matrix_free = i == 4
        for x₀ in (R(2), SVector{2, R}(2, 3), R[2, 3], JLArrays.JLArray(R[2, 3]))
            # GMRES serves an array iterate only
            is_array = !(x₀ isa Union{Number, SVector})
            matrix_free && !is_array && continue
            prob = is_array ? in_place : value
            x, status = solve(prob, copy(x₀), m)
            @test status.code == SUCCESS
            @test eltype(x) === R
            @test near(x)
        end
        matrix_free && continue
        x₀ = SVector{2, R}(2, 3)
        mR = Adapt.adapt(ToReal{R}(), m)
        @test isbits(init_state(mR, value, x₀, nothing))
        X = [x₀, SVector{2, R}(-1, 4)]
        S = Vector{SolverStatus{R}}(undef, 2)
        solve_batch!(X, S, value, m)
        @test all(s -> s.code == SUCCESS, S)
        @test all(near, X)
    end
end

# A step from the same iterate each time: the buffers of an array iterate are filled again.
function repeated_step(state, m, prob, x, Fx, x₀, F₀)
    copyto!(x, x₀)
    copyto!(Fx, F₀)
    return step!!(state, m, prob, x, Fx, nothing)
end

@testset "a non-monotone step allocates nothing, $R" for R in REAL_ELTYPES
    g = Backtracking(; nonmonotone = 0.85)
    F(x, p) = x .+ x .^ 3 ./ 4 .- 1
    J(x, p) = diagonal_matrix(1 .+ 3 .* x .^ 2 ./ 4)
    F!(y, x, p) = (y .= x .+ x .^ 3 ./ 4 .- 1; nothing)
    J!(A, x, p) = (fill!(A, 0); for i in eachindex(x)
            A[i, i] = 1 + 3 * x[i]^2 / 4
        end; nothing)
    for m in (Newton(; globalization = g), QuasiNewton(4; globalization = g),
        Newton(; reuse = 4, update = BroydenUpdate(4), globalization = g),
        Picard(; damping = 0.5, globalization = g))
        mR = Adapt.adapt(ToReal{R}(), m)
        prob = NonlinearProblem(F, J)
        x = SVector{2, R}(2, 3)
        Fx = F(x, nothing)
        state = start!!(
            init_state(mR, prob, x, nothing), mR, prob, x, Fx, nothing, rnorm(Fx))
        @test isbits(state)
        x₁, F₁, state₁, info = @inferred step!!(state, mR, prob, x, Fx, nothing)
        @test info.code == SUCCESS && x₁ != x
        @test min_allocated(step!!, state, mR, prob, x, Fx, nothing) == 0
        @test min_allocated(step!!, state₁, mR, prob, x₁, F₁, nothing) == 0

        prob! = NonlinearProblem(F!, J!)
        x₀ = R[2, 3]
        y = copy(x₀)
        state = init_state(mR, prob!, y, nothing)
        Fy = residual!!(residual_buffer(state), prob!, y, nothing)
        F₀ = copy(Fy)
        state = start!!(state, mR, prob!, y, Fy, nothing, rnorm(Fy))
        @test min_allocated(repeated_step, state, mR, prob!, y, Fy, x₀, F₀) == 0
        @test y != x₀
    end
    @test min_allocated(collect, 1:3) > 0
end

@testset "a solve with an option of a search reaches the root, $R" for R in REAL_ELTYPES
    # arctan(x) = 0 from 3, where the full Newton step overshoots
    value = NonlinearProblem((x, p) -> atan.(x))
    in_place = NonlinearProblem((F, x, p) -> (F .= atan.(x); nothing))
    for ls in (Backtracking(; expand = true), StrongWolfe(; approximate = true))
        m = Newton(; globalization = ls)
        mR = Adapt.adapt(ToReal{R}(), m)
        for (prob, x₀) in ((value, R(3)), (value, SVector{2, R}(3, 3)), (in_place, R[3, 3]))
            x, status = solve(prob, x₀, mR)
            @test status.code == SUCCESS
            @test all(abs.(x) .≤ sqrt(eps(R)))
            @test eltype(x) === R
        end
        X = [SVector{1, R}(3), SVector{1, R}(-2)]
        S = Vector{SolverStatus{R}}(undef, 2)
        solve_batch!(X, S, value, m)
        @test all(s -> s.code == SUCCESS, S)
        @test all(x -> abs(x[1]) ≤ sqrt(eps(R)), X)
    end
end
