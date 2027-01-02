# `PseudoTransient`, the pseudo-transient continuation of `Newton`. On a `StationarityProblem`:
# the double well whose saddle `Newton()` reaches and whose minimum the shifted steps reach, the
# parameters and their validation, the rule state that each solve starts at `δ₀` and that a raw
# step without `start!!` reads as `NaN`, the switched evolution relaxation of `δ` and its cap, a
# non-finite residual, the refusals, a linear gradient scaled to the ends of the float range, and
# the kernel path. On a `NonlinearProblem`: the mass of the type and its edges, one step in closed
# form, scalar residuals from which Newton's method diverges, a differential-algebraic system of
# index 1, the matrix-free step against the factorised one, and every regime of the host.

using Adapt: Adapt
using ADTypes: AutoForwardDiff, AutoSparse
using JET: JET, @test_opt
using JLArrays: JLArray
using KernelAbstractions: @Const, @index, @kernel, synchronize
using LinearAlgebra: LinearAlgebra, Diagonal, cond, isposdef, norm
using SparseArrays: SparseMatrixCSC, nnz, sparse
using SparseConnectivityTracer: TracerSparsityDetector
using SparseMatrixColorings: GreedyColoringAlgorithm
using Sparspak: Sparspak
using StaticArrays: SMatrix, SVector, StaticArray
using Test

using GeometricSolvers
using GeometricSolvers: BatchEliminated, BiCGStab, BlockEliminated, CholeskyFactorization,
                        DQGMRES, Deflated, DepositedMoments, EisenstatWalkerChoice1,
                        FixedForcing, JVPFunction, KroneckerFactorization,
                        LDLTFactorization, LeastSquaresProblem, LeftPreconditioned,
                        NONFINITE, NonlinearProblem, Options, PseudoTransient,
                        PseudoTimeStep, Refinement, Reparametrized, SINGULAR, SolverStatus,
                        StationarityProblem, SUCCESS, ToReal, UMFPACKFactorization,
                        factorize!!, init, init_state, jacobian!!, jvp_calls, newton_solve,
                        pt_next_step, regularize!!, residual!!, rnorm, solve, solve!,
                        solve!!, solve_batch!, start!!, step!!, with_rule

include("../helpers/matrix.jl")

# The double well `S(x, y) = (x² − 1)²/4 + y²/2`: a saddle at `(0, 0)` and minima at `(±1, 0)`.
well(x, p) = (x[1]^2 - 1)^2 / 4 + x[2]^2 / 2
well_hessian(x) = Diagonal([3 * x[1]^2 - 1, one(x[1])])
I2(::Type{T}) where {T} = Diagonal(ones(T, 2))

@testset "the double well: the saddle and the minimum" begin
    @testset "$T $(typeof(x₀))" for T in REAL_ELTYPES,
        x₀ in (T[0.1, 1], SVector{2, T}(0.1, 1))

        prob = StationarityProblem(well)
        x, status = solve(prob, x₀, Newton(); max_iterations = 50)
        @test status.code == SUCCESS
        @test isapprox(x, T[0, 0]; atol = sqrt(eps(T)))
        x, status = solve(prob, x₀, Newton(; globalization = PseudoTransient(0.1));
            max_iterations = 50)
        @test status.code == SUCCESS
        @test isapprox(x, T[1, 0]; atol = sqrt(eps(T)))
        @test isposdef(well_hessian(x))
        @test status.iterations <= 50
    end
end

# `S(x) = s (½ xᵀ A x − bᵀ x)`, whose gradient `s (A x − b)` vanishes at `A⁻¹ b = (1, −2)` for
# every scale `s`.
@testset "a linear gradient scaled to the ends of the float range" begin
    A = [3.0 1.0; 1.0 2.0]
    b = [1.0, -3.0]
    @testset "$T s = $s" for T in REAL_ELTYPES,
        s in (4 * sqrt(floatmax(T)), floatmax(T) / 8)

        At, bt = T.(A), T.(b)
        S(x, p) = s * (x' * At * x / 2 - bt' * x)
        x, status = solve(StationarityProblem(S), zeros(T, 2),
            Newton(; globalization = PseudoTransient(0.1)); f_abstol = zero(T))
        @test status.code == SUCCESS
        @test isapprox(x, T[1, -2]; rtol = 64 * eps(T))
    end
end

@testset "the parameters" begin
    pt = PseudoTransient(0.1)
    @test pt.δ₀ == 0.1 && pt.δ_max == 1e12
    pt = PseudoTransient(0.5; δ_max = 4.0)
    @test pt.δ₀ == 0.5 && pt.δ_max == 4.0
    @test PseudoTransient(Float32, 0.1) isa PseudoTransient{Float32}
    for (δ₀, δ_max) in ((0.0, 1.0), (-1.0, 1.0), (NaN, 1.0), (Inf, Inf), (2.0, 1.0),
        (1.0, Inf), (1.0, NaN))
        @test_throws r"^ArgumentError: PseudoTransient requires 0 < δ₀ ≤ δ_max < Inf" PseudoTransient(
            δ₀; δ_max)
    end
    # the reuse of a factor or of a preconditioner, a refinement, and the two linear methods that
    # take no mass
    for linsolve in (LUFactorization(), GMRES(; preconditioner = Diagonal([1.0])))
        @test_throws r"^ArgumentError: Newton with a PseudoTransient globalization takes no reuse" Newton(;
            globalization = PseudoTransient(0.1), linsolve, reuse = 2)
    end
    @test_throws r"^ArgumentError: Newton with a PseudoTransient globalization takes no refinement" Newton(;
        globalization = PseudoTransient(0.1), refinement = Refinement())
    for linsolve in (MINRESQLP(), KroneckerFactorization())
        @test_throws r"^ArgumentError: Newton with a PseudoTransient globalization takes no MINRESQLP" Newton(;
            globalization = PseudoTransient(0.1), linsolve)
    end
end

const PT_METHODS = (LUFactorization(), QRFactorization(), SVDFactorization(),
    CholeskyFactorization(), GMRES(), BiCGStab(), DQGMRES())

@testset "the problems it refuses: $(nameof(typeof(linsolve)))" for linsolve in PT_METHODS
    refusal = r"^ArgumentError: PseudoTransient solves a NonlinearProblem or a StationarityProblem,"
    m = Newton(; globalization = PseudoTransient(0.1), linsolve)
    F!(y, x, p) = (y .= x .- 1; nothing)
    square = NonlinearProblem(F!)
    static = NonlinearProblem((x, p) -> x .- 1)
    # a least-squares problem, in each storage
    lsq = LeastSquaresProblem((y, x, p) -> (y .= [x[1] - 1, x[1] - 2]; nothing), 2)
    @test_throws refusal init(lsq, [0.0], m)
    @test_throws refusal init(
        LeastSquaresProblem((x, p) -> SVector(x[1] - 1, x[1] - 2)), SVector(0.0), m)
    @test_throws refusal init(LeastSquaresProblem((x, p) -> SVector(x - 1, x - 2)), 0.0, m)
    # the problem that a combinator builds for its outer method
    @test_throws refusal init(square, [0.0, 0.0], LeftPreconditioned(m, Newton()))
    for x₀ in ([0.0, 0.0], SVector(0.0, 0.0))
        inner = x₀ isa SVector ? static : square
        @test_throws refusal init(BlockEliminated(inner, 1:1; outer = 2:2), x₀, m)
        @test_throws refusal init(Deflated(inner, (x₀ .+ 1,)), x₀, m)
        chart = x₀ isa SVector ? (y, p) -> 2 .* y : (x, y, p) -> (x .= 2 .* y; nothing)
        @test_throws refusal init(Reparametrized(inner, chart), x₀, m)
    end
    deflated_well = Deflated(StationarityProblem(well), ([1.0, 0.0],))
    @test_throws refusal init(deflated_well, [0.1, 1.0], m)
    batch = BatchEliminated((F, x, moments, shared) -> F,
        NonlinearProblem((y, c) -> y .- 1), [SVector(0.0) for _ in 1:3],
        (moments, Y, shared, ps) -> moments, DepositedMoments((zeros(1) for _ in 1:4)...))
    @test_throws refusal init_state(m, batch, [0.0], nothing)
    # the inner method of `LeftPreconditioned` gets the `NonlinearProblem` itself
    @test init(square, [0.0, 0.0], LeftPreconditioned(Newton(), m)) isa
          GeometricSolvers.NonlinearSolver
end

@testset "a StationarityProblem with E ≠ U" begin
    m = Newton(; globalization = PseudoTransient(0.1))
    # a `StationarityProblem` with `E ≠ U`, whose residual is no gradient, is taken, and the
    # shifted steps reach a root of `F`: `S = x₁² x₂ + x₂³/3 − x₁` with `E = [1]` and `U = [2]`
    # gives `F(x₂) = 2 x₁ x₂ − 1`, whose root at `x₁ = 1/2` is `x₂ = 1`
    S(x, p) = x[1]^2 * x[2] + x[2]^3 / 3 - x[1]
    x, status = solve(StationarityProblem(S; E = [1], U = [2]), [0.5, 2.0], m)
    @test status.code == SUCCESS
    @test x[1] == 0.5 && isapprox(x[2], 1; atol = sqrt(eps()))
end

@testset "the rule state and the evolution of δ" begin
    @testset "$T" for T in REAL_ELTYPES
        m = Newton(; globalization = PseudoTransient(T(0.1); δ_max = T(1e3)))
        prob = StationarityProblem(well)
        s = init_state(m, prob, T[0.1, 1], nothing)
        u = s.u_work
        Fx = residual!!(similar(u), s.rprob, u, nothing)
        # a step on a state that no `start!!` saw reads `δ = NaN` and keeps its iterate
        @test isnan(s.inner.rule.δ)
        u₀ = copy(u)
        u₊, F₊, _, info = step!!(s.inner, m, s.rprob, u, Fx, nothing)
        @test info.code == NONFINITE
        @test u₊ == u₀ && F₊ == Fx
        # `start!!` sets `δ₀`, and each step multiplies `δ` by `‖F(xₖ)‖ / ‖F(xₖ₊₁)‖`, capped at
        # `δ_max`; the step solves `(J + I/δ) d = −F` and accepts it
        inner = start!!(s.inner, m, s.rprob, u, Fx, nothing, sqrt(sum(abs2, Fx)))
        @test inner.rule == PseudoTimeStep(T(0.1))
        δ = T(0.1)
        for k in 1:30
            f = sqrt(sum(abs2, Fx))
            d = -((well_hessian(u) + I2(T) / δ) \ Fx)
            u_expected = u + d
            u, Fx, inner, info = step!!(inner, m, s.rprob, u, Fx, nothing)
            @test info.code == SUCCESS
            @test isapprox(u, u_expected; rtol = 64 * eps(T), atol = 64 * eps(T))
            f₊ = sqrt(sum(abs2, Fx))
            δ = min(δ * (f / f₊), T(1e3))
            @test isapprox(inner.rule.δ, δ; rtol = 64 * eps(T))
            f₊ == 0 && break
        end
        @test inner.rule.δ == T(1e3)
        # a solve leaves `δ = NaN` in the state it returns, and the next solve starts at `δ₀` again
        solver = init(prob, T[0.1, 1], m)
        x, status = solve!(solver)
        @test status.code == SUCCESS
        @test isnan(solver.state.inner.rule.δ)
        x′, status′ = solve!(solver, T[0.1, 1])
        @test x′ == x && status′.iterations == status.iterations
    end
end

@testset "the evolution of δ at the ends of the float range" begin
    # `δ ‖F(xₖ)‖ / ‖F(xₖ₊₁)‖` where the ratio alone underflows to zero, `floatmin / √floatmax`,
    # or overflows, `√floatmax / floatmin`, while `δ₊` is a normal number below the cap; the
    # reference is the product in `BigFloat`, rounded once
    @testset "$T" for T in (Float16, REAL_ELTYPES...)
        pt = PseudoTransient(T, one(T); δ_max = floatmax(T) / 4)
        M = sqrt(floatmax(T))
        for (δ, f, f₊) in ((floatmax(T) / 4, floatmin(T), M), (floatmin(T), M, floatmin(T)))
            expected = T(big(δ) * big(f) / big(f₊))
            @test isfinite(expected) && expected >= floatmin(T) && expected < pt.δ_max
            @test isapprox(pt_next_step(pt, δ, f, f₊), expected; rtol = 8 * eps(T))
        end
        # a residual of zero after the step gives the cap
        @test pt_next_step(pt, one(T), one(T), zero(T)) == pt.δ_max
    end
end

@testset "the guards of a step" begin
    prob = StationarityProblem(well)
    @testset "$T" for T in REAL_ELTYPES
        m = Newton(; globalization = PseudoTransient(T(1)))
        s = init_state(m, prob, T[0, 1], nothing)
        u = s.u_work
        Fx = residual!!(similar(u), s.rprob, u, nothing)
        f = sqrt(sum(abs2, Fx))
        inner = start!!(s.inner, m, s.rprob, u, Fx, nothing, f)
        # `δ = 1` makes `J + I/δ = diag(3x² − 1 + 1, 2)` singular at `x = 0`
        u₀ = copy(u)
        u₊, _, inner₊, info = step!!(inner, m, s.rprob, u, Fx, nothing)
        @test info.code == SINGULAR && u₊ == u₀ && inner₊.rule == inner.rule
        # an infinite pseudo-time step, whose shift `1/δ = 0` is finite, a pseudo-time step of
        # zero, whose shift is not, and a non-finite residual
        for δ in (T(Inf), zero(T))
            u₊, _, _, info = step!!(with_rule(inner, PseudoTimeStep(δ)), m, s.rprob, u, Fx,
                nothing)
            @test info.code == NONFINITE && u₊ == u₀
        end
        u₊, _, _, info = step!!(inner, m, s.rprob, u, fill(T(NaN), 2), nothing)
        @test info.code == NONFINITE && u₊ == u₀
        # at a root the step is zero, and `δ` stays
        root = T[1, 0]
        Fr = residual!!(similar(root), s.rprob, root, nothing)
        r₊, _, inner₊, info = step!!(inner, m, s.rprob, copy(root), Fr, nothing)
        @test info.code == SUCCESS && iszero(info.stepnorm) && r₊ == root
        @test inner₊.rule == inner.rule
        # a regularisation `μ` adds to the shift: `(J + (μ + 1/δ) I) d = −F`
        mμ = Newton(; globalization = PseudoTransient(T(0.25)), regularization = 0.5)
        sμ = init_state(mμ, prob, T[0.1, 1], nothing)
        v = sμ.u_work
        Fv = residual!!(similar(v), sμ.rprob, v, nothing)
        innerμ = start!!(sμ.inner, mμ, sμ.rprob, v, Fv, nothing, sqrt(sum(abs2, Fv)))
        expected = v - (well_hessian(v) + (T(0.5) + 4) * I2(T)) \ Fv
        v₊, _, _, info = step!!(innerμ, mμ, sμ.rprob, copy(v), Fv, nothing)
        @test info.code == SUCCESS
        @test isapprox(v₊, expected; rtol = 64 * eps(T))
    end
end

@testset "a short step is no stall" begin
    # every step is `limited`, so the step test does not end the solve while the shift keeps the
    # steps short, even with a step tolerance far above them
    @testset "$T" for T in REAL_ELTYPES
        x, status = solve(StationarityProblem(well), T[0.1, 1],
            Newton(; globalization = PseudoTransient(0.1)); x_reltol = T(0.5),
            max_iterations = 50)
        @test status.code == SUCCESS
        @test isapprox(x, T[1, 0]; atol = sqrt(eps(T)))
    end
end

@testset "a non-finite residual" begin
    # the gradient `x − 2` turns `NaN` past `x = 1`, which the steps toward 2 cross
    S(x, p) = (x[1] - 2)^2 / 2 + ifelse(x[1] > 1, x[1] * eltype(x)(NaN), zero(x[1]))
    @testset "$T" for T in REAL_ELTYPES
        x, status = solve(StationarityProblem(S), T[0], Newton(;
            globalization = PseudoTransient(0.1)))
        @test status.code == NONFINITE
        @test all(isfinite, x)
    end
end

include("../helpers/jet.jl")

@kernel function pt_kernel!(codes, xs, prob, method, state₀, opt, @Const(x₀s))
    i = @index(Global, Linear)
    @inbounds begin
        x, st, _ = solve!!(state₀, prob, x₀s[i], method, nothing, opt)
        codes[i] = st.code
        xs[i] = x
    end
end

function pt_allocations(state::S, prob::P, x₀::X, m::M, opt::O) where {S, P, X, M, O}
    return min_allocated(solve!!, state, prob, x₀, m, nothing, opt)
end

@testset "the kernel path: host and kernel agree, inferred, allocation-free, $R" for R in REAL_ELTYPES
    prob = StationarityProblem(well)
    m = Adapt.adapt(ToReal{R}(), Newton(; globalization = PseudoTransient(0.1)))
    opt = Options(R; max_iterations = 50)
    x₀s = [SVector{2, R}(0.1, 1), SVector{2, R}(-0.1, 1), SVector{2, R}(0.5, -1),
        SVector{2, R}(-3, 4)]
    host = [solve!!(init_state(m, prob, x₀, nothing), prob, x₀, m, nothing, opt)
            for x₀ in x₀s]
    codes = Vector{GeometricSolvers.ReturnCode}(undef, 4)
    xs = Vector{SVector{2, R}}(undef, 4)
    state₀ = init_state(m, prob, x₀s[1], nothing)
    @test isbits(m) && isbits(state₀)
    pt_kernel!(KA_BACKEND)(codes, xs, prob, m, state₀, opt, x₀s; ndrange = 4)
    synchronize(KA_BACKEND)
    @test codes == [h[2].code for h in host]
    @test xs == [h[1] for h in host]
    @test all(==(SUCCESS), codes)

    @test @inferred(solve!!(state₀, prob, x₀s[1], m, nothing, opt))[2].code == SUCCESS
    # `--check-bounds=yes` lets the static factors' `MMatrix` escape to the heap, so a run that
    # forces it skips this assertion
    if Base.JLOptions().check_bounds != 1
        @test pt_allocations(state₀, prob, x₀s[1], m, opt) == 0
    end
    # the control: the barrier sees an allocation where there is one
    @test allocations(collect, x₀s[1]) > 0
    @jet @test_opt solve!!(state₀, prob, x₀s[1], m, nothing, opt)

    # a device array, with an action that broadcasts: `S(x) = ‖x − 1‖²/2`, minimum at `(1, 1)`
    S(x, p) = sum(abs2, x .- 1) / 2
    x, status = solve(StationarityProblem(S), JLArray(R[0.1, 1]), m; max_iterations = 50)
    @test status.code == SUCCESS
    @test x isa JLArray{R}
    @test isapprox(Array(x), R[1, 1]; atol = sqrt(eps(R)))
end

# ─── Without a mass, a `StationarityProblem` ─────────────────────────────────

@testset "no mass: the steps of (J + (μ + 1/δ) I) d = −F to the last bit, $T" for T in REAL_ELTYPES
    saddle(x, p) = sum(abs2, x) / 2 - sum(x .^ 4) / 4 + x[1] * x[2] / 3
    @testset "δ_max = $δ_max, μ = $μ, x₀ = $x₀" for δ_max in (4.0, 1e12), μ in (0.0, 0.5),
        x₀ in (T[0.1, 1], T[3, -2], T[0, 1e-3])
        m = Adapt.adapt(ToReal{T}(),
            Newton(; globalization = PseudoTransient(0.1; δ_max), regularization = μ))
        for prob in (StationarityProblem(well), StationarityProblem(saddle))
            s = init_state(m, prob, x₀, nothing)
            r = init_state(m, prob, x₀, nothing)
            u, Fu = s.u_work, residual!!(similar(x₀), s.rprob, s.u_work, nothing)
            v, Fv = copy(u), copy(Fu)
            inner = start!!(s.inner, m, s.rprob, u, Fu, nothing, rnorm(Fu))
            δ = T(0.1)
            for _ in 1:40
                f = rnorm(Fv)
                iszero(f) && break
                J = jacobian!!(r.inner.J, r.inner.jacprep, r.rprob, v, nothing)
                fac = factorize!!(
                    r.inner.fac, m.linsolve, regularize!!(J, m.regularization + inv(δ)))
                v .+= newton_solve(r.inner, fac, Fv)
                residual!!(Fv, r.rprob, v, nothing)
                δ = pt_next_step(PseudoTransient(T(0.1), T(δ_max)), δ, f, rnorm(Fv))
                u, Fu, inner, info = step!!(inner, m, s.rprob, u, Fu, nothing)
                @test info.code == SUCCESS
                @test u == v && Fu == Fv && inner.rule.δ === δ
            end
            @test u != x₀ && u isa Vector{T}
        end
    end
end

# ─── `NonlinearProblem` and the mass ─────────────────────────────────────────

# A residual that returns a tuple of its entries, as a problem of the storage of an iterate.
problem_for(f, ::StaticArray) = NonlinearProblem((x, p) -> SVector(f(x)))
problem_for(f, ::AbstractVector) = NonlinearProblem((y, x, p) -> (y .= f(x); nothing))

# The iterate, the residual and the state of `m` at `x₀`, after `start!!`.
function started(m, prob, x₀)
    x = copy(x₀)
    state = init_state(m, prob, x, nothing)
    Fx = residual!!(state.Fx, prob, x, nothing)
    return x, Fx, start!!(state, m, prob, x, Fx, nothing, rnorm(Fx))
end

# The largest error of an entry of `x` relative to the largest entry of the reference.
relative_error(x, ref) = Float64(maximum(abs, big.(x) .- ref) / maximum(abs, ref))

# A mass that has the five-argument `mul!` and nothing else.
struct MassOperator{M}
    M::M
end
function LinearAlgebra.mul!(
        y::AbstractVector, A::MassOperator, v::AbstractVector, α::Number, β::Number)
    return LinearAlgebra.mul!(y, A.M, v, α, β)
end

@testset "the mass type: $R" for R in REAL_ELTYPES
    masses = (
        nothing, 2.0, SVector(2.0, 0.5), SMatrix{2, 2}(1.0, 2.0, 3.0, 4.0), [2.0, 0.5],
        [1.0 3.0; 2.0 4.0])
    adapted = (
        Nothing, R, SVector{2, R}, SMatrix{2, 2, R, 4}, Vector{Float64}, Matrix{Float64})
    @testset "$(typeof(mass))" for (mass, M) in zip(masses, adapted)
        for pt in (PseudoTransient(0.25; δ_max = 8.0, mass),
            PseudoTransient(Float64, 0.25; δ_max = 8, mass), PseudoTransient(0.25, 8.0, mass),
            PseudoTransient{Float64}(0.25, 8.0, mass))
            @test pt isa PseudoTransient{Float64, typeof(mass)}
            @test pt.δ₀ == 0.25 && pt.δ_max == 8.0 && pt.mass === mass
            @test isbits(pt) == !(mass isa Array)
        end
        pt = @inferred PseudoTransient(R, 0.25; δ_max = 8.0, mass)
        @test pt isa PseudoTransient{R, typeof(mass)}
        @test (@inferred PseudoTransient(R(0.25), R(8), mass)) === pt
        m = @inferred Adapt.adapt(ToReal{R}(), PseudoTransient(0.25; δ_max = 8.0, mass))
        @test m isa PseudoTransient{R, M}
        @test m.δ₀ == 0.25 && m.δ_max == 8 && m.mass == mass
    end
    # the two-argument forms, and the defaults
    @test PseudoTransient(R(0.25), R(8)) === PseudoTransient(R, 0.25; δ_max = 8)
    @test PseudoTransient{R}(R(0.25), R(8)) === PseudoTransient(R, 0.25; δ_max = 8)
    @test PseudoTransient(R, 0.25) === PseudoTransient(R(0.25), R(1e12), nothing)
end

# An unsymmetric system of three equations, `F(x) = A₃ x + x³/10 − (1, −2, 3)`, its Jacobian, and
# a mass with a zero and an unsymmetric one.
const A₃ = [4 1 0; -2 5 1; 1 0 3]
function cubic3(x)
    return (4x[1] + x[2] + x[1]^3 / 10 - 1, -2x[1] + 5x[2] + x[3] + x[2]^3 / 10 + 2,
        x[1] + 3x[3] + x[3]^3 / 10 - 3)
end
cubic3_jacobian(x) = A₃ + Diagonal(3 .* x .^ 2 ./ 10)
const W₃ = [2, 0, 1 // 2]
const M₃ = [2 1 0; -1 3 1//2; 1//4 0 1]

static_mass(::Type{T}, ::Nothing) where {T} = nothing
static_mass(::Type{T}, w::Vector) where {T} = SVector{3, T}(w)
static_mass(::Type{T}, D::Diagonal) where {T} = Diagonal(SVector{3, T}(D.diag))
static_mass(::Type{T}, M::Matrix) where {T} = SMatrix{3, 3, T}(M)
array_mass(::Type{T}, ::Nothing) where {T} = nothing
array_mass(::Type{T}, w) where {T} = T.(w)

@testset "one step in closed form: $T, μ = $μ" for T in REAL_ELTYPES, μ in (0, 1 // 2)

    δ = T(1 // 4)
    c = big(μ) + 4
    x₀ = T[1 // 2, -1, 2]
    xb = big.(x₀)
    @test cond(cubic3_jacobian(x₀)) <= 10
    masses = (
        (nothing, Diagonal([1, 1, 1])), (W₃, Diagonal(W₃)), (Diagonal(W₃), Diagonal(W₃)),
        (M₃, M₃))
    @testset "$(typeof(mass)), $(nameof(typeof(linsolve)))" for (mass, M) in masses,
        linsolve in (LUFactorization(), QRFactorization(), SVDFactorization())

        shifted = cubic3_jacobian(xb) + c * big.(M)
        @test cond(Float64.(shifted)) <= 100
        reference = xb - shifted \ collect(cubic3(xb))
        for (x, stored) in (
            (SVector{3, T}(x₀), static_mass(T, mass)), (x₀, array_mass(T, mass)))
            m = Newton(; linsolve, regularization = T(μ),
                globalization = PseudoTransient(δ; δ_max = T(1e3), mass = stored))
            prob = problem_for(cubic3, x)
            x₁, Fx, state = started(m, prob, x)
            x₊, _, _, info = step!!(state, m, prob, x₁, Fx, nothing)
            @test info.code == SUCCESS && info.limited
            @test typeof(x₊) === typeof(x)
            @test relative_error(x₊, reference) <= 1e3 * eps(T)
        end
    end

    # a complex system, `F(z) = B z + z²/10 − (1, 2i)`, with a real mass vector
    C = Complex{T}
    B = [3+1im 1; -1im 2-1im]
    residual2(z) = B * z .+ z .^ 2 ./ 10 .- [1, 2im]
    z₀ = C[1 - 1im, 2 + 1im]
    zb = big.(z₀)
    shifted = B + Diagonal(zb ./ 5) + c * Diagonal([2, 0])
    @test cond(ComplexF64.(shifted)) <= 100
    reference = zb - shifted \ residual2(zb)
    Bs = SMatrix{2, 2, C}(B)
    value = NonlinearProblem((z, p) -> Bs * z .+ z .^ 2 ./ 10 .- SVector{2, C}(1, 2im),
        (z, p) -> Bs + Diagonal(z ./ 5))
    buffered = NonlinearProblem((y, z, p) -> (y .= residual2(z); nothing),
        (J, z, p) -> (J .= B .+ Diagonal(z ./ 5); nothing))
    for (z, prob, mass) in ((SVector{2, C}(z₀), value, SVector{2, T}(2, 0)),
        (z₀, buffered, T[2, 0]))
        m = Newton(; regularization = T(μ),
            globalization = PseudoTransient(δ; δ_max = T(1e3), mass))
        z₁, Fz, state = started(m, prob, z)
        z₊, _, _, info = step!!(state, m, prob, z₁, Fz, nothing)
        @test info.code == SUCCESS
        @test typeof(z₊) === typeof(z)
        @test relative_error(z₊, reference) <= 1e3 * eps(T)
    end

    # a `Number` iterate with a number as its mass: `F(x) = x³/4 + x − 3`
    prob = NonlinearProblem((x, p) -> x^3 / 4 + x - 3)
    m = Newton(; regularization = T(μ),
        globalization = PseudoTransient(δ; δ_max = T(1e3), mass = T(2)))
    x₁ = T(3 // 2)
    b₁ = big(x₁)
    reference = b₁ - (b₁^3 / 4 + b₁ - 3) / (3b₁^2 / 4 + 1 + 2c)
    Fx = prob.F(x₁, nothing)
    state = start!!(init_state(m, prob, x₁, nothing), m, prob, x₁, Fx, nothing, abs(Fx))
    x₊, _, _, info = step!!(state, m, prob, x₁, Fx, nothing)
    @test info.code == SUCCESS
    @test x₊ isa T
    @test abs(x₊ - reference) <= 1e3 * eps(T) * abs(reference)
end

# A symmetric positive definite system `F(x) = S₃ x + x³/10 − (1, −2, 3)` and a symmetric mass.
const S₃ = [4 1 0; 1 5 1; 0 1 3]
function sym3(x)
    return (4x[1] + x[2] + x[1]^3 / 10 - 1, x[1] + 5x[2] + x[3] + x[2]^3 / 10 + 2,
        x[2] + 3x[3] + x[3]^3 / 10 - 3)
end
sym3_jacobian(x) = S₃ + Diagonal(3 .* x .^ 2 ./ 10)
const M₃s = [2 1//2 0; 1//2 3 1//4; 0 1//4 1]

@testset "symmetric factorisations with a symmetric mass: $T, μ = $μ" for T in REAL_ELTYPES,
    μ in (0, 1 // 2)

    δ = T(1 // 4)
    c = big(μ) + 4
    x₀ = T[1 // 2, -1, 2]
    xb = big.(x₀)
    masses = (
        (nothing, Diagonal([1, 1, 1])), (W₃, Diagonal(W₃)), (Diagonal(W₃), Diagonal(W₃)),
        (M₃s, M₃s))
    @testset "$(typeof(mass)), $(nameof(typeof(linsolve)))" for (mass, M) in masses,
        linsolve in (CholeskyFactorization(), LDLTFactorization())

        shifted = sym3_jacobian(xb) + c * big.(M)
        @test isposdef(Float64.(shifted))
        reference = xb - shifted \ collect(sym3(xb))
        for (x, stored) in (
            (SVector{3, T}(x₀), static_mass(T, mass)), (x₀, array_mass(T, mass)))
            m = Newton(; linsolve, regularization = T(μ),
                globalization = PseudoTransient(δ; δ_max = T(1e3), mass = stored))
            prob = problem_for(sym3, x)
            x₁, Fx, state = started(m, prob, x)
            x₊, _, _, info = step!!(state, m, prob, x₁, Fx, nothing)
            @test info.code == SUCCESS && info.limited
            @test typeof(x₊) === typeof(x)
            @test x₊ != x
            @test relative_error(x₊, reference) <= 1e3 * eps(T)
        end
        m = Newton(; linsolve, regularization = T(μ),
            globalization = PseudoTransient(δ; δ_max = T(1e3), mass = array_mass(T, mass)))
        x, status = solve(
            problem_for(sym3, x₀), x₀, m; f_abstol = 1e3 * eps(T), f_reltol = 0)
        @test status.code == SUCCESS
        @test status.iterations > 0
        @test norm(collect(sym3(x))) <= 1e3 * eps(T)
    end
end

# The semi-explicit system of index 1 `(x₁ − x₂²/4, s (x₂³ + x₂ − x₁ − 2))` with the consistent
# start `(−2, 0)`; `s` is the sign of its algebraic equation.
dae(s) = x -> (x[1] - x[2]^2 / 4, s * (x[2]^3 + x[2] - x[1] - 2))
dae_start(::Type{T}, ::Type{SVector}) where {T} = SVector{2, T}(-2, 0)
dae_start(::Type{T}, ::Type{Vector}) where {T} = T[-2, 0]
# `‖F‖ ≤ 16 eps(R)` ends a solve, and no test relative to the start does.
tight(::Type{R}) where {R} = (; f_abstol = 16 * eps(R), f_reltol = 0, max_iterations = 200)

@testset "a mass of zero is Newton's method: $T, $A" for T in REAL_ELTYPES,
    A in (SVector, Vector)

    x₀ = dae_start(T, A)
    prob = problem_for(dae(1), x₀)
    pt = Newton(; globalization = PseudoTransient(T(0.1); mass = zero(x₀)))
    newton = Newton(; globalization = Static(one(T)))
    x, Fx, state = started(pt, prob, x₀)
    y, Fy, state_n = started(newton, prob, x₀)
    steps = 0
    while norm(Fy) > 16 * eps(T) && steps < 50
        x, Fx, state, info = step!!(state, pt, prob, x, Fx, nothing)
        y, Fy, state_n, info_n = step!!(state_n, newton, prob, y, Fy, nothing)
        @test info.code == info_n.code == SUCCESS
        @test relative_error(x, big.(y)) <= 1e3 * eps(T)
        steps += 1
    end
    @test eltype(x) === T
    @test norm(Fy) <= 16 * eps(T) && steps >= 3
end

@testset "a scalar residual that Newton's method diverges on: $T" for T in REAL_ELTYPES
    scalar_problem(f, ::Number) = NonlinearProblem((x, p) -> f(x))
    scalar_problem(f, ::StaticArray) = NonlinearProblem((x, p) -> f.(x))
    scalar_problem(f, ::Vector) = NonlinearProblem((y, x, p) -> (y .= f.(x); nothing))
    @testset "$(typeof(x₀))" for x₀ in (T(3), SVector{1, T}(3), T[3])
        for (f, side, δ₀, root) in ((atan, 1, 1.0, 0), (x -> x^3 + x - 2, -1, 0.1, 1))
            x, status = solve(scalar_problem(f, x₀), side .* x₀,
                Newton(; globalization = PseudoTransient(δ₀)); tight(T)...)
            @test status.code == SUCCESS
            @test status.iterations <= 15
            @test typeof(x) === typeof(x₀)
            @test maximum(abs, x .- root) <= 1e2 * eps(T)
        end
        _, status = solve(
            scalar_problem(atan, x₀), x₀, Newton(; globalization = Static()); tight(T)...)
        @test status.code != SUCCESS
        # `0` is an unstable steady state of `ẋ = atan(x)`
        x, status = solve(scalar_problem(x -> -atan(x), x₀), x₀,
            Newton(; globalization = PseudoTransient(1.0)); tight(T)...)
        @test status.code != SUCCESS
        @test eltype(x) === T
    end
end

@testset "a system of index 1: $T, $A" for T in REAL_ELTYPES, A in (SVector, Vector)

    x₀ = dae_start(T, A)
    mass = A === SVector ? SVector{2, T}(1, 0) : T[1, 0]
    m = Newton(; globalization = PseudoTransient(T(0.1); mass))
    for s in (1, -1)
        x, status = solve(problem_for(dae(s), x₀), x₀, m; tight(T)...)
        @test status.code == SUCCESS
        @test status.iterations <= 25
        @test typeof(x) === typeof(x₀)
        @test norm(dae(1)(x)) <= 16 * eps(T)
    end
    # the sign of the algebraic equation changes no iterate
    probs = (problem_for(dae(1), x₀), problem_for(dae(-1), x₀))
    (x, Fx, state), (y, Fy, state_y) = started.(Ref(m), probs, Ref(x₀))
    for _ in 1:10
        x, Fx, state, _ = step!!(state, m, probs[1], x, Fx, nothing)
        y, Fy, state_y, _ = step!!(state_y, m, probs[2], y, Fy, nothing)
        @test relative_error(y, big.(x)) <= 1e3 * eps(T)
    end
    # without a mass the second equation is a differential one, and unstable for `s = −1`
    _, status = solve(
        probs[2], x₀, Newton(; globalization = PseudoTransient(T(0.1))); tight(T)...)
    @test status.code != SUCCESS
end

# ─── The matrix-free step ────────────────────────────────────────────────────

# `F(x) = A₆ x + x³/20 − b₆` with an unsymmetric tridiagonal `A₆`, a mass vector with two zeros and
# an unsymmetric mass matrix.
const A₆ = [i == j ? 2 + i / 8 : j == i + 1 ? 0.5 : j == i - 1 ? -0.25 : 0.0
            for i in 1:6, j in 1:6]
const b₆ = [5.0, -10, 15, -5, 10, 20]
const W₆ = [1, 2, 0, 1 / 2, 0, 3 / 2]
const M₆ = [i == j ? 1 + i / 10 : j == i + 1 ? 0.3 : j == i - 2 ? -0.2 : 0.0
            for i in 1:6, j in 1:6]
start₆(::Type{T}) where {T} = T[1, -1, 2, 1 // 2, -2, 1]
function problem₆(::Type{T}) where {T}
    A, b = T.(A₆), T.(b₆)
    return NonlinearProblem() do y, x, p
        y .= x .^ 3 ./ 20 .- b
        LinearAlgebra.mul!(y, A, x, true, true)
        return nothing
    end
end

const KRYLOV_METHODS = (GMRES(; maxiter = 100, forcing = FixedForcing(0)),
    GMRES(; maxiter = 100, restart = 3, forcing = FixedForcing(0)),
    BiCGStab(; maxiter = 100, forcing = FixedForcing(0)),
    DQGMRES(; maxiter = 100, forcing = FixedForcing(0)))

@testset "the matrix-free step equals the factorised one: $T, μ = $μ" for T in REAL_ELTYPES,
    μ in (0.0, 0.5)

    prob = problem₆(T)
    A = T.(A₆)
    calls = Ref(0)
    function jvp!(Jv, x, v, p)
        calls[] += 1
        LinearAlgebra.mul!(Jv, A, v)
        Jv .+= 3 .* x .^ 2 .* v ./ 20
        return nothing
    end
    function method(linsolve, mass, jacobian)
        m = Newton(; linsolve, regularization = μ, jacobian,
            globalization = PseudoTransient(0.1; mass))
        return Adapt.adapt(ToReal{T}(), m)
    end
    for (name, mass, dense) in (("nothing", nothing, nothing), ("vector", T.(W₆), T.(W₆)),
        ("Diagonal", Diagonal(T.(W₆)), T.(W₆)), ("matrix", T.(M₆), T.(M₆)),
        ("operator", MassOperator(T.(M₆)), T.(M₆)))
        M = dense === nothing ? LinearAlgebra.I : dense isa Vector ? Diagonal(dense) : dense
        lu = method(LUFactorization(), dense, nothing)
        @testset "$name, $(nameof(typeof(linsolve))), $source" for linsolve in KRYLOV_METHODS,
            (source, jacobian) in (("AD", nothing), ("JVPFunction", JVPFunction(jvp!)))

            mf = method(linsolve, mass, jacobian)
            x, Fx, state = started(lu, prob, start₆(T))
            y, Fy, state_y = started(mf, prob, start₆(T))
            f₀ = norm(Fx)
            calls[] = 0
            for _ in 1:5
                shifted = A + Diagonal(3 .* x .^ 2 ./ 20) + (T(μ) + inv(state.rule.δ)) * M
                @test cond(shifted) <= 10
                x, Fx, state, info = step!!(state, lu, prob, x, Fx, nothing)
                y, Fy, state_y, info_y = step!!(state_y, mf, prob, y, Fy, nothing)
                @test info.code == info_y.code == SUCCESS
                @test info.limited && info_y.limited
                # the state carries the residual norm of the new iterate
                @test state.fnorm == info.fnorm && state_y.fnorm == info_y.fnorm
                @test relative_error(y, big.(x)) <= 1e4 * eps(T)
                @test isapprox(state_y.rule.δ, state.rule.δ; rtol = 1e4 * eps(T))
                @test norm(Fx) >= 1e-3 * f₀
            end
            @test y isa Vector{T} && state_y.rule.δ isa T
            # the product of `J` is counted, and that of the mass is not
            @test jvp_calls(state_y) > 0
            jacobian === nothing || @test jvp_calls(state_y) == calls[]
        end
    end
end

@testset "a product of J in another type: $T" for T in REAL_ELTYPES
    # `jvp_eltype` forms `J v + c M v` in `Float32`, and the steps reach the root of the type `T`
    prob = problem₆(T)
    x_lu, _ = solve(prob, start₆(T), Newton(); f_abstol = 1e3 * eps(T), f_reltol = 0)
    for mass in (nothing, T.(W₆), T.(M₆))
        m = Newton(; linsolve = GMRES(; jvp_eltype = Float32),
            globalization = PseudoTransient(0.1; mass))
        x, status = solve(prob, start₆(T), m; f_abstol = 1e3 * eps(T), f_reltol = 0)
        @test status.code == SUCCESS
        @test x isa Vector{T}
        @test isapprox(x, x_lu; rtol = 1e4 * eps(T))
    end
end

@testset "EisenstatWalkerChoice1 forcing: $T" for T in REAL_ELTYPES
    prob = problem₆(T)
    x₀ = start₆(T)
    x_lu, _ = solve(prob, x₀, Newton(); f_abstol = 1e3 * eps(T), f_reltol = 0)
    ew1 = (GMRES(; maxiter = 100, forcing = EisenstatWalkerChoice1()),
        BiCGStab(; maxiter = 100, forcing = EisenstatWalkerChoice1()),
        DQGMRES(; maxiter = 100, forcing = EisenstatWalkerChoice1()))
    for linsolve in ew1, mass in (nothing, T.(W₆), T.(M₆)), μ in (zero(T), T(0.5))
        m = Adapt.adapt(ToReal{T}(),
            Newton(; linsolve, regularization = μ,
                globalization = PseudoTransient(0.1; mass)))
        x, status = solve(prob, x₀, m; f_abstol = 1e3 * eps(T), f_reltol = 0)
        @test status.code == SUCCESS
        @test status.iterations >= 2
        @test x isa Vector{T}
        @test x != x₀
        @test isapprox(x, x_lu; rtol = 1e4 * eps(T))
    end
end

with_maxiter(::GMRES, maxiter) = GMRES(; maxiter, forcing = FixedForcing(0))
with_maxiter(::BiCGStab, maxiter) = BiCGStab(; maxiter, forcing = FixedForcing(0))
with_maxiter(::DQGMRES, maxiter) = DQGMRES(; maxiter, forcing = FixedForcing(0))

@testset "the guards of the matrix-free step: $T, $(nameof(typeof(linsolve)))" for T in REAL_ELTYPES,
    linsolve in KRYLOV_METHODS

    # `F(x) = D x + x³ − D − 1`, whose root is `(1, 1, 1, 1)`
    D = T[1, 10, 100, 1000]
    prob = NonlinearProblem((y, x, p) -> (y .= D .* x .+ x .^ 3 .- D .- 1; nothing))
    method(ls, δ₀) = Adapt.adapt(
        ToReal{T}(), Newton(; linsolve = ls, globalization = PseudoTransient(δ₀)))
    m = method(linsolve, 0.5)
    start = PseudoTimeStep(T(0.5))
    x₀ = T[2, 2, 2, 2]
    # an exact root
    x, Fx, state = started(m, prob, ones(T, 4))
    @test iszero(Fx)
    x₊, _, state₊, info = step!!(state, m, prob, x, Fx, nothing)
    @test info.code == SUCCESS && iszero(info.stepnorm) && x₊ == ones(T, 4)
    @test state₊.rule == start
    # a pseudo-time step that is zero, infinite or `NaN`
    for δ in (zero(T), T(Inf), T(NaN))
        x, Fx, state = started(m, prob, x₀)
        x₊, _, _, info = step!!(
            with_rule(state, PseudoTimeStep(δ)), m, prob, x, Fx, nothing)
        @test info.code == NONFINITE && x₊ == x₀
    end
    # a residual with a `NaN` entry
    x, _, state = started(m, prob, x₀)
    x₊, _, state₊, info = step!!(state, m, prob, x, T[1, NaN, 1, 1], nothing)
    @test info.code == NONFINITE && x₊ == x₀ && state₊.rule == start
    # a residual that is `NaN` below `x₁ = −1/2`, where the step from zero ends
    trap = NonlinearProblem() do y, x, p
        y .= D .* (x .+ 2)
        @inbounds x[1] < -1 / 2 && (y[1] = eltype(y)(NaN))
        return nothing
    end
    long = method(linsolve, 1e3)
    x, Fx, state = started(long, trap, zeros(T, 4))
    x₊, F₊, state₊, info = step!!(state, long, trap, x, Fx, nothing)
    @test info.code == NONFINITE
    @test iszero(x₊) && F₊ == 2 .* D && state₊.rule == PseudoTimeStep(T(1e3))
    # a product that is `NaN`
    broken = Newton(; linsolve, jacobian = JVPFunction((Jv, x, v, p) -> (Jv .= T(NaN))),
        globalization = PseudoTransient(T(0.5)))
    x, Fx, state = started(broken, prob, x₀)
    x₊, _, state₊, info = step!!(state, broken, prob, x, Fx, nothing)
    @test info.code == NONFINITE && x₊ == x₀ && state₊.rule == start
    # a cap of one inner iteration on a system that needs more: one failure, and the step is taken
    capped = method(with_maxiter(linsolve, 1), 0.5)
    x, Fx, state = started(capped, prob, x₀)
    x₊, _, state₊, info = step!!(state, capped, prob, x, Fx, nothing)
    @test info.code == SUCCESS && info.failures == 1 && info.limited
    @test info.stepnorm > 0 && x₊ != x₀ && state₊.rule != start
    @test x₊ isa Vector{T}
end

# The right preconditioner `diag(a)⁻¹`, which counts its refreshes.
struct DiagonalInverse{V}
    a::V
    inverse::V
    refreshes::Base.RefValue{Int}
end
function GeometricSolvers.refresh!(P::DiagonalInverse, prob, x, Fx, p)
    P.refreshes[] += 1
    P.inverse .= inv.(P.a)
    return nothing
end
GeometricSolvers.apply_preconditioner!(z, P::DiagonalInverse, v) = (z .= P.inverse .* v; z)

@testset "a preconditioner: $T" for T in REAL_ELTYPES
    a = collect(T, range(1, 10^4; length = 40))
    prob = NonlinearProblem((y, x, p) -> (y .= a .* x .- 1; nothing))
    P = DiagonalInverse(a, zeros(T, 40), Ref(0))
    x, status = solve(prob, zeros(T, 40),
        Newton(; linsolve = GMRES(; preconditioner = P), globalization = PseudoTransient(1e-2)))
    @test status.code == SUCCESS
    @test P.refreshes[] == status.iterations > 0
    @test x isa Vector{T}
    # the default residual test, relative to `‖F(0)‖ = √40`
    @test norm(a .* x .- 1) <= 2 * sqrt(eps(T)) * sqrt(T(40))
end

# ─── The edges of the mass ───────────────────────────────────────────────────

@testset "a mass that does not fit: $T" for T in REAL_ELTYPES
    pt(mass, linsolve = LUFactorization()) = Newton(;
        linsolve, globalization = PseudoTransient(0.1; mass))
    number = NonlinearProblem((x, p) -> x - 1)
    value = NonlinearProblem((x, p) -> x .- 1)
    buffered = NonlinearProblem((y, x, p) -> (y .= x .- 1; nothing))
    x, xs = zeros(T, 2), zeros(SVector{2, T})
    # a `Number` iterate takes a number
    for mass in (T[1], SVector{1, T}(1), MassOperator(T[1;;]))
        @test_throws r"^ArgumentError: a Number iterate takes a number as the mass" init(
            number, zero(T), pt(mass))
    end
    # a static iterate takes a static mass
    for mass in (T(1), T[1, 1], T[1 0; 0 1], Diagonal(T[1, 1]), MassOperator(T[1 0; 0 1]))
        @test_throws r"^ArgumentError: a static iterate takes a static mass" init(
            value, xs, pt(mass))
    end
    shape = r"^ArgumentError: the mass of a PseudoTransient must be a vector of length"
    for mass in (SVector{3, T}(1, 1, 1), SVector{1, T}(1), SMatrix{3, 3, T}(M₃),
        SMatrix{1, 2, T}(1, 1), Diagonal(SVector{3, T}(1, 1, 1)))
        @test_throws shape init(value, xs, pt(mass))
    end
    operator = r"^ArgumentError: the mass of a PseudoTransient on an array iterate must be"
    for linsolve in (LUFactorization(), GMRES(), BiCGStab(), DQGMRES())
        for mass in (ones(T, 3), ones(T, 1), ones(T, 3, 3), ones(T, 2, 3), ones(T, 3, 2),
            Diagonal(ones(T, 3)))
            @test_throws shape init(buffered, x, pt(mass, linsolve))
        end
        # a number, and an array that is neither a vector nor a matrix
        for mass in (T(1), ones(T, 2, 2, 1))
            @test_throws operator init(buffered, x, pt(mass, linsolve))
        end
        # a vector of length 2 whose indices are 2 and 3
        offset = view(ones(T, 4), Base.IdentityUnitRange(2:3))
        @test_throws r"^ArgumentError: offset arrays are not supported" init(
            buffered, x, pt(offset, linsolve))
    end
    # an operator needs a matrix-free method
    for linsolve in (LUFactorization(), QRFactorization(), SVDFactorization())
        @test_throws operator init(buffered, x, pt(MassOperator(T[1 0; 0 1]), linsolve))
    end

    # an entry that is not finite, also one that the element type of the iterate does not hold
    finite = r"^ArgumentError: the mass of a PseudoTransient needs entries that are finite"
    for bad in (T(NaN), T(Inf), -T(Inf), big(floatmax(T)) * 2)
        @test_throws finite init(number, zero(T), pt(bad))
        for mass in (SVector(1, bad), SMatrix{2, 2}(1, bad, 0, 1), Diagonal(SVector(1, bad)))
            @test_throws finite init(value, xs, pt(mass))
        end
        for linsolve in (LUFactorization(), GMRES()),
            mass in ([1, bad], [1 0; bad 1], Diagonal([1, bad]))

            @test_throws finite init(buffered, x, pt(mass, linsolve))
        end
    end
    # a complex mass on a real iterate
    real_mass = r"^ArgumentError: the mass of a PseudoTransient on a real iterate must be real"
    @test_throws real_mass init(number, zero(T), pt(Complex{T}(1, 1)))
    @test_throws real_mass init(value, xs, pt(SVector{2, Complex{T}}(1, 1)))
    @test_throws real_mass init(buffered, x, pt(Complex{T}[1, 1]))
    # also where the element type of the mass does not say it
    for linsolve in (LUFactorization(), GMRES())
        @test_throws real_mass init(buffered, x, pt(Any[1, Complex{T}(1, 1)], linsolve))
    end
    # a complex iterate takes one: a step from zero on `F(x) = x − 1` ends at `1 / (1 + M / δ)`
    m = Adapt.adapt(ToReal{T}(), pt(Complex{T}[1, im]))
    z, Fz, state = started(m, buffered, zeros(Complex{T}, 2))
    z, _, _, info = step!!(state, m, buffered, z, Fz, nothing)
    @test info.code == SUCCESS && z isa Vector{Complex{T}}
    @test isapprox(z, inv.(1 .+ 10 .* [1, im]); rtol = 1e2 * eps(T))

    # the sign of an entry and the values of an operator are not checked
    @test init(buffered, x, pt(T[-1, 1])) isa GeometricSolvers.NonlinearSolver
    @test init(buffered, x, pt(MassOperator(T[NaN 0; 0 1]), GMRES())) isa
          GeometricSolvers.NonlinearSolver

    # an empty iterate
    for mass in (nothing, T[], zeros(T, 0, 0)), linsolve in (LUFactorization(), GMRES())

        y, status = solve(buffered, T[], pt(mass, linsolve))
        y_static, status_static = solve(
            buffered, T[], Newton(; linsolve, globalization = Static()))
        @test status.code == status_static.code
        @test y == y_static && y isa Vector{T}
    end
    # an empty static iterate, whose static mass has the element type `Union{}` after `ToReal`
    x₀ = SVector{0, T}()
    opt = Options(T)
    for mass in (nothing, SVector{0, T}(), SMatrix{0, 0, T}(), Diagonal(SVector{0, T}())),
        linsolve in (LUFactorization(), QRFactorization())

        _, status_static = solve(value, x₀, Newton(; linsolve, globalization = Static()))
        y, status = solve(value, x₀, pt(mass, linsolve))
        @test status.code == status_static.code == SUCCESS
        @test y === x₀
        statuses = Vector{SolverStatus{T}}(undef, 2)
        solve_batch!([x₀, x₀], statuses, value, pt(mass, linsolve); options = opt)
        @test all(s -> s.code == SUCCESS, statuses)
    end
end

# The system `(x₂³ + x₂ − 2, x₁³ + x₁ − 2)`, whose Jacobian has no diagonal entry, and whose root is
# `(1, 1)`. The flow leaves the root along `(1, −1)`, so the solves start with a large `δ₀`.
swapped(x) = (x[2]^3 + x[2] - 2, x[1]^3 + x[1] - 2)
function swapped_jacobian!(J, x, p)
    J[1, 2] = 3 * x[2]^2 + 1
    J[2, 1] = 3 * x[1]^2 + 1
    return nothing
end

@testset "the sparse pattern and the shift: $T" for T in REAL_ELTYPES
    autosparse = AutoSparse(
        AutoForwardDiff(); sparsity_detector = TracerSparsityDetector(),
        coloring_algorithm = GreedyColoringAlgorithm())
    detected = problem_for(swapped, T[])
    prototype = NonlinearProblem(
        (y, x, p) -> (y .= swapped(x); nothing), swapped_jacobian!;
        jacobian_prototype = sparse(T[0 1; 1 0]))
    built(prob, mass; kw...) = init(
        prob, T[2, 3 // 2], Newton(; globalization = PseudoTransient(10; mass), kw...);
        f_abstol = 1e2 * eps(T), f_reltol = 0)
    sparse_factor(solver) = solver.state.fac.factors isa SparseMatrixCSC
    function solves(solver)
        x, status = solve!(solver)
        return status.code == SUCCESS && x isa Vector{T} &&
               maximum(abs, x .- 1) <= 1e2 * eps(T)
    end
    # each mass, and whether the pattern without a diagonal holds the shift, which is the same for
    # `μ > 0`, because `μ` multiplies the mass
    lower = T[0 0; 1//2 0]
    masses = (
        (nothing, false), (T[0, 0], true), (T[0, 1], false), (Diagonal(T[0, 0]), true),
        (lower, true), (sparse(lower), true), (T[1 0; 0 0], false),
        (sparse(T[0 0; 0 1]), false))
    for (mass, holds) in masses, μ in (0, 1 // 4)

        solver = built(detected, mass; jacobian = autosparse, regularization = T(μ))
        @test sparse_factor(solver) == holds
        @test solves(solver)
        if holds
            solver = built(prototype, mass; regularization = T(μ))
            @test sparse_factor(solver)
            @test solves(solver)
        else
            @test_throws r"^ArgumentError: the jacobian_prototype lacks the position" built(
                prototype, mass; regularization = T(μ))
        end
        # a matrix-free method reads no pattern
        @test solves(built(prototype, mass; linsolve = GMRES(), regularization = T(μ)))
    end
    # a method with no dense factor, which takes `Float64` alone
    if T === Float64
        umfpack = (; linsolve = UMFPACKFactorization(), jacobian = autosparse)
        @test_throws r"^ArgumentError: UMFPACKFactorization factorises a SparseMatrixCSC" built(
            detected, nothing; umfpack...)
        @test solves(built(detected, T[0, 0]; umfpack...))
    end
    # one step on a sparse Jacobian with every entry equals that on a dense one
    F(x) = (3x[1] + x[2]^2 / 4 - 1, x[1]^2 / 4 + 2x[2] + 1)
    function J!(J, x, p)
        J[1, 1] = 3
        J[1, 2] = x[2] / 2
        J[2, 1] = x[1] / 2
        J[2, 2] = 2
        return nothing
    end
    dense = problem_for(F, T[])
    full = NonlinearProblem((y, x, p) -> (y .= F(x); nothing), J!;
        jacobian_prototype = sparse(ones(T, 2, 2)))
    for mass in (T[2, 1 // 2], T[1 2; 0 1//2], sparse(T[1 2; 0 1//2])),
        prob in (full, dense)

        m = Newton(; globalization = PseudoTransient(T(0.25); mass))
        x, Fx, state = started(m, prob, T[1, 2])
        x, _, _, info = step!!(state, m, prob, x, Fx, nothing)
        M = mass isa Vector ? Diagonal(mass) : Matrix(mass)
        reference = big.([1, 2]) - (big.([3 1; 1//2 2]) + 4M) \ [big(3), big(21) / 4]
        @test info.code == SUCCESS && x isa Vector{T}
        @test relative_error(x, reference) <= 1e3 * eps(T)
    end
    # the shift keeps a position of the pattern where the entry of `J` is zero, as at `x₁ = 0`
    for mass in (T[2, 1 // 2], T[1 2; 0 1//2], sparse(T[1 2; 0 1//2]))
        m = Newton(; globalization = PseudoTransient(T(0.25); mass))
        x, Fx, state = started(m, full, T[0, 2])
        _, _, state, info = step!!(state, m, full, x, Fx, nothing)
        @test info.code == SUCCESS
        @test state.J isa SparseMatrixCSC{T} && nnz(state.J) == 4
    end
end

# The mass of a `StationarityProblem` acts on `x[U]`, in the order of `U`.
@testset "the mass of a StationarityProblem: $T" for T in REAL_ELTYPES
    S(x, p) = x[1]^2 + 2 * x[2]^2 + x[3]^2 / 2 + x[1] * x[2] * x[3] - x[1] - x[3]
    prob = StationarityProblem(S; E = (3, 1), U = (3, 1))
    x₀ = T[1, 2, 3]
    w = T[2, 1 // 2]
    # the gradient and the Hessian in the unknowns `(x₃, x₁)` at `x₀`
    g = big.([3 + 2 - 1, 2 + 6 - 1])
    H = big.([1 2; 2 2])
    unknowns = big.([3, 1]) - (H + 4 * Diagonal(w)) \ g
    reference = [unknowns[2], 2, unknowns[1]]
    for (x, mass, linsolve) in ((x₀, w, LUFactorization()),
        (x₀, w, GMRES(; forcing = FixedForcing(0))),
        (SVector{3, T}(x₀), SVector{2, T}(w), LUFactorization()))
        m = Newton(; linsolve, globalization = PseudoTransient(0.25; mass))
        x₁, status = solve(prob, x, m; max_iterations = 1)
        @test status.iterations == 1
        @test typeof(x₁) === typeof(x)
        @test relative_error(x₁, reference) <= 1e3 * eps(T)
    end
end

# ─── The regimes ─────────────────────────────────────────────────────────────

# The system of index 1 without a scalar index, as a `JLArray` needs it.
function dae_broadcast!(y, x, p)
    @views y[1:1] .= x[1:1] .- x[2:2] .^ 2 ./ 4
    @views y[2:2] .= x[2:2] .^ 3 .+ x[2:2] .- x[1:1] .- 2
    return nothing
end

# One step from `x₀`, on an iterate, a residual and a state that are set to the start first, so that
# each call takes the same step.
function step_from!(state, m, prob, x, x₀, Fx)
    copyto!(x, x₀)
    Fx = residual!!(Fx, prob, x, nothing)
    state = start!!(state, m, prob, x, Fx, nothing, rnorm(Fx))
    return step!!(state, m, prob, x, Fx, nothing)[4]
end
# The bytes of one step from `x₀`, after a check that the step moves the iterate.
function step_allocations(m, prob, x₀)
    state = init_state(m, prob, x₀, nothing)
    x = copy(x₀)
    bytes = min_allocated(step_from!, state, m, prob, x, x₀, state.Fx)
    info = step_from!(state, m, prob, x, x₀, state.Fx)
    @test info.code == SUCCESS && info.stepnorm > 0
    return bytes
end

@testset "the regimes with a mass: $R" for R in REAL_ELTYPES
    tol = 1e2 * sqrt(eps(R))
    pt(mass; kw...) = Adapt.adapt(
        ToReal{R}(), Newton(; globalization = PseudoTransient(0.1; mass), kw...))
    w = SVector{2, R}(1, 0)
    xs = dae_start(R, SVector)
    value = problem_for(dae(1), xs)

    # R1, and R2 on the kernel
    m = pt(w)
    opt = Options(R; tight(R)...)
    state₀ = init_state(m, value, xs, nothing)
    @test isbits(m) && isbits(state₀)
    root, status, _ = solve!!(state₀, value, xs, m, nothing, opt)
    @test status.code == SUCCESS && root isa SVector{2, R} &&
          norm(dae(1)(root)) <= 16 * eps(R)
    starts = [xs, SVector{2, R}(-1, 1), SVector{2, R}(1, 1), SVector{2, R}(3, 0)]
    host = [solve!!(state₀, value, x₀, m, nothing, opt) for x₀ in starts]
    X, statuses = copy(starts), Vector{SolverStatus{R}}(undef, 4)
    solve_batch!(X, statuses, value,
        Newton(; globalization = PseudoTransient(0.1; mass = SVector(1.0, 0.0))); options = opt)
    @test [s.code for s in statuses] == [h[2].code for h in host] == fill(SUCCESS, 4)
    @test [s.iterations for s in statuses] == [h[2].iterations for h in host]
    @test all(isapprox(a, h[1]; rtol = 64 * eps(R)) for (a, h) in zip(X, host))

    Fs = value.F(xs, nothing)
    for mass in (w, Diagonal(w), SMatrix{2, 2, R}(1, 0, 0, 0))
        m₁ = pt(mass)
        s₁ = start!!(
            init_state(m₁, value, xs, nothing), m₁, value, xs, Fs, nothing, rnorm(Fs))
        @test (@inferred step!!(s₁, m₁, value, xs, Fs, nothing))[4].code == SUCCESS
        @jet @test_opt step!!(s₁, m₁, value, xs, Fs, nothing)
        # skipped where a run forces `--check-bounds=yes`, as on the kernel path above
        if Base.JLOptions().check_bounds != 1
            @test min_allocated(step!!, s₁, m₁, value, xs, Fs, nothing) == 0
        end
    end

    # R3 and R5 on `Array` and `JLArray`
    buffered = NonlinearProblem(dae_broadcast!)
    for A in ARRAY_BACKENDS,
        linsolve in (LUFactorization(), GMRES(), BiCGStab(), DQGMRES()),
        mass in (A(R[1, 0]), Diagonal(A(R[1, 0])), A(R[1 0; 0 0]))
        x, status = solve(buffered, A(R[-2, 0]), pt(mass; linsolve); tight(R)...)
        @test status.code == SUCCESS
        @test x isa A{R} && norm(Array(x) - root) <= tol
    end

    # a step on an `Array` iterate allocates nothing, as that of `Static`
    prob = problem₆(R)
    x₀ = start₆(R)
    for linsolve in (LUFactorization(), QRFactorization(), GMRES(), BiCGStab(), DQGMRES())
        newton = Newton(; linsolve, globalization = Static(one(R)))
        @test step_allocations(newton, prob, x₀) == 0
        for mass in (nothing, R.(W₆), Diagonal(R.(W₆)), R.(M₆))
            m₃ = pt(mass; linsolve)
            @test step_allocations(m₃, prob, x₀) == 0
            x, Fx, state = started(m₃, prob, x₀)
            @test (@inferred step!!(state, m₃, prob, x, Fx, nothing))[4].code == SUCCESS
            @jet @test_opt target_modules=(GeometricSolvers,) step!!(
                state, m₃, prob, x, Fx, nothing)
        end
    end
end
