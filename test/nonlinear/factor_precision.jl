# The factor precision `TF` of a `Newton` against the working precision `T`. A `TF` narrower than
# `T` is a mixed-precision solve: the remedy chain of the page *Mixed precision* and a factor slot
# in `T` for its promotion. A `TF` wider than `T` is not: one factorisation in `TF` and one solve
# per step, as with `TF = T`, with no refinement stage, no promotion and no slot in `T`.

using LinearAlgebra: Diagonal, qr
using Random: Random
using StaticArrays: SVector
using Test

using GeometricSolvers
using GeometricSolvers: Backtracking, LeastSquaresProblem, LUFactorization, Newton,
                        NoRefinement, NonlinearProblem, Refinement, SINGULAR, STALLED,
                        SUCCESS, SVDFactorization, Static, init, solve!

const GS = GeometricSolvers

include("../helpers/matrix.jl")
include("../helpers/standard_cells.jl")

# At x₀ = (0, 1) the Jacobian diag(2x₁, 1) is singular and F(x₀) = (-1, 1) has a component
# outside its range: an LU factor is singular there, and the truncated-SVD step stalls.
F_sing!(y, x, p) = (y[1] = x[1]^2 - 1; y[2] = x[2]; y)
F_sing(x, p) = SVector(x[1]^2 - 1, x[2])
const PROB = NonlinearProblem(F_sing!)
const PROB_S = NonlinearProblem(F_sing)

# x² = 2 in each component, from x₀ = (1, 1): a regular problem with the root (√2, √2).
SQRT2(y, x, p) = (y .= x .^ 2 .- 2; y)

factor_kind(::Type{<:SVDFactorization}) = "SVD"
factor_kind(::Type{<:LUFactorization}) = "LU"

function solve_row(prob, x0, m)
    solver = init(prob, x0, m)
    fac_T = prob isa NonlinearProblem && x0 isa Vector ? solver.state.fac_T : nothing
    x, st = solve!(solver)
    return x, st, fac_T
end

@testset "a wider factor at T = Float16 solves without a promotion" begin
    # A refactorisation in `T` of `SVDFactorization(Float32)` at `T = Float16` has no method.
    x0 = Float16[0, 1]
    m = Newton(; linsolve = SVDFactorization(Float32), globalization = Backtracking())
    x, st, fac_T = solve_row(PROB, x0, m)
    @test st.code === STALLED
    @test !st.promoted
    @test st.step_failures == 0
    @test fac_T === nothing
    @test eltype(x) === Float16
    @test x != x0
end

# The precisions of the grid: the real element types of the package and `Float16`, the working
# precision of a caller whose factor is wider. A `TF` is narrower than `T` where it has fewer
# significand bits.
const PRECISIONS = (Float16, REAL_ELTYPES...)
narrower(TF, T) = precision(TF) < precision(real(T))
const PAIRS = [(T, TF) for T in PRECISIONS for TF in PRECISIONS]
const GLOBALIZATIONS = (Static(), Backtracking())

# `(T, TF)` with `TF` wider than `T`: each factor kind under each globalization ends as the solve
# with `TF = T` does, with no stage counted and no promotion.
@testset "wider TF: T = $T, TF = $TF, $(factor_kind(L)), $(nameof(typeof(g)))" for (T, TF) in filter(
        ((T, TF),) -> narrower(T, TF), PAIRS),
    L in (SVDFactorization, LUFactorization),
    g in GLOBALIZATIONS

    x, st, fac_T = solve_row(PROB, T[0, 1], Newton(; linsolve = L(TF), globalization = g))
    @test st.code === (L === LUFactorization ? SINGULAR : STALLED)
    @test !st.promoted
    @test st.step_failures == 0
    @test fac_T === nothing
    @test eltype(x) === T
end

# The rows with `TF = T`, a solve in `T`, and with `TF` narrower than `T`, a mixed-precision
# solve: an LU factor is singular at the first step, the SVD step stalls after 2 steps under
# `Static` and 3 under `Backtracking`, and a narrower factor promotes once, which counts one
# failed stage. The SVD factor in `Float16` has no factorisation method (known issue K190) and
# has no row.
const UNCHANGED = [(T, TF, L, g)
                   for (T, TF) in PAIRS if !narrower(T, TF)
                   for L in (SVDFactorization, LUFactorization)
                   for g in GLOBALIZATIONS if !(L === SVDFactorization && TF === Float16)]

@testset "unchanged: T = $T, TF = $TF, $(factor_kind(L)), $(nameof(typeof(g)))" for (T, TF, L, g) in UNCHANGED
    promoted = narrower(TF, T)
    _, st, fac_T = solve_row(PROB, T[0, 1], Newton(; linsolve = L(TF), globalization = g))
    @test st.code === (L === LUFactorization ? SINGULAR : STALLED)
    @test st.promoted == promoted
    @test st.iterations ==
          (L === LUFactorization ? 1 : g isa Static ? 2 : 3)
    @test st.step_failures == (promoted ? 1 : 0)
    # A narrower factor reserves the slot of its promotion in `T`; a factor in `T` needs none.
    @test (fac_T !== nothing) == (TF !== T)
end

@testset "the slot in T: a narrower factor reserves it, a wider one does not" begin
    @test init(PROB, Float16[0, 1], Newton(; linsolve = SVDFactorization(Float32))).state.fac_T ===
          nothing
    @test init(PROB, Float32[0, 1], Newton(; linsolve = LUFactorization(Float64))).state.fac_T ===
          nothing
    fac_T = init(PROB, Float64[0, 1], Newton(; linsolve = LUFactorization(Float32))).state.fac_T
    @test fac_T isa GS.DenseLU
    @test eltype(fac_T.factors) === Float64
end

@testset "a wider factor on an SVector iterate takes no mixed step" begin
    # `T = Float64` with `LUFactorization(Float32)` is the control: the static path promotes.
    for T in REAL_ELTYPES, TF in filter(!=(T), REAL_ELTYPES)

        promoted = narrower(TF, T)
        failures = promoted ? 1 : 0
        x0 = SVector{2, T}(0, 1)
        _, st, _ = solve_row(PROB_S, x0, Newton(; linsolve = LUFactorization(TF)))
        @test st.code === SINGULAR
        @test st.promoted == promoted
        @test st.step_failures == failures
        x, st, _ = solve_row(PROB_S, x0,
            Newton(; linsolve = SVDFactorization(TF), globalization = Backtracking()))
        @test st.code === STALLED
        @test st.promoted == promoted
        @test st.step_failures == failures
        @test x isa SVector{2, T}
        @test x != x0
    end
end

# The factor precision of a complex iterate is real: `LUFactorization(Float64)` factorises a
# `ComplexF32` Jacobian in `ComplexF64`, which is wider, and a `ComplexF64` one in `ComplexF32`
# with `LUFactorization(Float32)`, which is narrower.
@testset "complex T: the precisions compare by their real types" begin
    G!(y, x, p) = (y .= x .^ 2 .- p; y)
    prob = NonlinearProblem(G!)
    for T in filter(T -> T <: Complex, ELTYPES), TF in filter(!=(real(T)), REAL_ELTYPES)

        wider = narrower(real(T), TF)
        p = T[2, 3 + 1im]
        solver = init(prob, T[1.5, 2.0 + 0.5im], Newton(; linsolve = LUFactorization(TF)), p)
        @test (solver.state.fac_T === nothing) == wider
        @test GS.is_mixed(solver.method, T) == !wider
        x, st = solve!(solver)
        @test st.code === SUCCESS
        @test !st.promoted
        @test st.step_failures == 0
        @test isapprox(x, sqrt.(p); rtol = 8 * sqrt(eps(real(T))))
    end
end

# With a factor in `T`, a `Refinement` on a factor reused for three steps fails on the singular
# system and counts a stage; with a wider factor it has no effect: the solve, the iterate and the
# counts are those of `NoRefinement()`.
@testset "a refinement has no effect with a wider factor: $(factor_kind(L))" for L in (SVDFactorization, LUFactorization)
    T = Float32
    for reuse in (nothing, Int32(3))
        x_ref, st_ref, _ = solve_row(
            PROB, T[0, 1], Newton(; linsolve = L(Float64), reuse))
        x, st, fac_T = solve_row(
            PROB, T[0, 1], Newton(; linsolve = L(Float64), refinement = Refinement(T), reuse))
        @test fac_T === nothing
        @test st.code === st_ref.code
        @test !st.promoted
        @test st.step_failures == 0
        @test st.iterations == st_ref.iterations
        @test isapprox(x, x_ref; atol = 8 * eps(T))
    end
    # A regularised step along a reused factor refines with the product of `J + μ I`: with a
    # wider factor the refinement has no effect there either, and the state holds no buffer for
    # it.
    for (T, TF) in filter(((T, TF),) -> narrower(T, TF), PAIRS)
        rows = map((NoRefinement(), Refinement(T))) do refinement
            m = Newton(; linsolve = L(TF), refinement, regularization = T(1e-3),
                reuse = Int32(3))
            solver = init(NonlinearProblem(SQRT2), T[1, 1], m)
            x, st = solve!(solver)
            x, st, GS.linear_residual_buffer(solver)
        end
        (x_ref, st_ref, _), (x, st, r) = rows
        @test r === nothing
        @test st.code === st_ref.code
        @test st.promoted == st_ref.promoted == false
        @test st.step_failures == st_ref.step_failures == 0
        @test st.iterations == st_ref.iterations
        @test isapprox(x, x_ref; rtol = 8 * eps(T))
        @test x != T[1, 1]
    end
    # the control: the same refinement on a factor in `T` counts the failed stage
    if L === SVDFactorization
        _, st, _ = solve_row(PROB, T[0, 1],
            Newton(; linsolve = L(T), refinement = Refinement(T), reuse = Int32(3)))
        @test st.step_failures == 1
    end
end

# On a fresh factor too: a `Float32` linear residual `B x - b` with singular values 1, 1e-3, 1e-6.
# The direction of the solve in `Float64` is rounded to `Float32`, and `‖B d + F‖` is then of order
# `κ eps(Float32) ‖F‖`, above the threshold of a `Refinement`; its passes would move the step by up
# to `κ eps(Float32)` relative, far beyond the 8 ULPs that this test allows.
@testset "a refinement has no effect on a fresh wider factor" begin
    T = Float32
    for seed in 1:20
        Random.seed!(seed)
        U = Matrix(qr(randn(3, 3)).Q)
        V = Matrix(qr(randn(3, 3)).Q)
        B = T.(U * Diagonal([1, 1.0e-3, 1.0e-6]) * V')
        b = T.(randn(3))
        prob = NonlinearProblem((y, x, p) -> (y .= B * x .- b; y))
        steps = map((NoRefinement(), Refinement(T))) do refinement
            m = Newton(; linsolve = LUFactorization(Float64), refinement)
            first(solve!(init(prob, zeros(T, 3), m; max_iterations = 1)))
        end
        @test isapprox(steps[2], steps[1]; rtol = 8 * eps(T))
        @test steps[1] != zeros(T, 3)
    end
end

# With an analytic Jacobian under `Static`, the Jacobian-vector product of a refinement along a
# reused factor is the only reader of a JVP matrix. A wider factor takes no refinement, so `init`
# holds no such matrix; a factor in `T` or a narrower one holds it, and without `reuse` none does.
@testset "the JVP matrix of a refinement along a reused factor" begin
    J_SQRT2!(J, x, p) = (J .= Diagonal(2 .* x); J)
    prob = NonlinearProblem(SQRT2, J_SQRT2!)
    function jvpprep(T, TF, reuse)
        m = Newton(; linsolve = LUFactorization(TF), globalization = Static(),
            refinement = Refinement(T), reuse)
        return init(prob, T[1, 1], m).state.jvpprep
    end
    for (T, TF) in filter(((T, TF),) -> narrower(T, TF), PAIRS)
        @test jvpprep(T, TF, Int32(3)) === nothing
    end
    # `TF = T`, and the narrower factor of `REAL_ELTYPES`, `Float32` at `T = Float64`
    for (T, TF) in filter(((T, TF),) -> TF === T || narrower(TF, T) && TF in REAL_ELTYPES, PAIRS)
        @test jvpprep(T, TF, Int32(3)) isa GS.JacobianMatrixJVP
    end
    for T in PRECISIONS
        @test jvpprep(T, T, nothing) === nothing
    end
end

@testset "the predicate infers a Bool for the IEEE types" begin
    for T in (Float16, ELTYPES...), TF in PRECISIONS

        m = Newton(; linsolve = LUFactorization(TF))
        @test @inferred(GS.is_mixed(m, T)) == narrower(TF, T)
    end
    @test !GS.is_mixed(Newton(), Float64)
end

# The step kind of a fresh step: a factor in `T` or in a wider precision solves in the precision
# of `T`, so the line search takes the exact slope; a refinement on a factor in `T`, a narrower
# factor outside its promoted solve, a reused factor, a regularisation, an analytic Jacobian and a
# least-squares step measure it.
@testset "the step kind of a fresh step against the factor precision" begin
    J_SQRT2!(J, x, p) = (J .= Diagonal(2 .* x); J)
    lsq = LeastSquaresProblem((y, x, p) -> (y .= x .^ 2 .- 2; y), 2)
    for (T, TF) in filter(((T, TF),) -> narrower(T, TF), PAIRS)
        for refinement in (NoRefinement(), Refinement(T))
            m = Newton(; linsolve = LUFactorization(TF), refinement)
            # `fresh` and the regularisation are run-time values, so the step kind infers the
            # union of both kinds, as with `TF = T`; the precision predicate is a constant
            @test @inferred(Union{GS.ExactStep, GS.MeasuredSlope},
                GS.newton_stepkind(m, T, true)) === GS.ExactStep()
            @test @inferred(GS.is_mixed(m, T)) === false
            @test @inferred(GS.step_refinement(m, T)) === NoRefinement()
            @test GS.newton_stepkind(m, T, false) === GS.MeasuredSlope()
        end
        @test GS.newton_stepkind(
            Newton(; linsolve = LUFactorization(TF), regularization = 1e-3), T, true) ===
              GS.MeasuredSlope()
        @test GS.newton_stepkind(
            Newton(; linsolve = LUFactorization(TF), jacobian = J_SQRT2!), T, true) ===
              GS.MeasuredSlope()
        m = Newton(; linsolve = LUFactorization(TF))
        @test GS.newton_stepkind(lsq, m, T, true) === GS.MeasuredSlope()
        @test GS.newton_stepkind(lsq, m, T, true, true) === GS.MeasuredSlope()
        @test GS.newton_stepkind(Newton(; linsolve = SVDFactorization(TF)), T, true) ===
              GS.ExactStep()
    end
    # a complex iterate compares by its real type; a `BigFloat` factor in the precision of a
    # `BigFloat` iterate solves in `T`
    for T in filter(T -> T <: Complex, ELTYPES),
        TF in filter(TF -> narrower(real(T), TF), PRECISIONS)

        @test GS.newton_stepkind(Newton(; linsolve = LUFactorization(TF)), T, true) ===
              GS.ExactStep()
    end
    @test GS.newton_stepkind(Newton(; linsolve = LUFactorization(BigFloat)), BigFloat, true) ===
          GS.ExactStep()
    for (T, TF) in filter(((T, TF),) -> TF === T, PAIRS)
        @test GS.newton_stepkind(Newton(; linsolve = LUFactorization(TF)), T, true) ===
              GS.ExactStep()
        @test GS.newton_stepkind(
            Newton(; linsolve = LUFactorization(TF), refinement = Refinement(T)), T, true) ===
              GS.MeasuredSlope()
    end
    for (T, TF) in filter(((T, TF),) -> narrower(TF, T), PAIRS)
        m = Newton(; linsolve = LUFactorization(TF))
        @test GS.newton_stepkind(m, T, true, false) === GS.MeasuredSlope()
        @test GS.newton_stepkind(m, T, true, true) === GS.ExactStep()
    end
end

# x² = 2 from (1, 1) under `Backtracking`: a wider factor takes the step of a factor in `T`, with
# the same iterations and the same residual calls, the dual calls of the Jacobian included; a
# measured slope would add a directional derivative per step.
@testset "a wider factor calls the residual as a factor in T does: T = $T, TF = $TF" for (T, TF) in filter(
    ((T, TF),) -> narrower(T, TF), PAIRS)
    rows = map((T, TF)) do TL
        counter = CountedResidual(SQRT2)
        m = Newton(; linsolve = LUFactorization(TL), globalization = Backtracking())
        x, st = solve!(init(NonlinearProblem(counter), T[1, 1], m))
        x, st, counter
    end
    (x_ref, st_ref, c_ref), (x, st, c) = rows
    @test st_ref.code === SUCCESS
    @test st.code === SUCCESS
    @test st.iterations == st_ref.iterations
    @test c.dual == c_ref.dual
    @test c.primal == c_ref.primal
    # the solve stops at the default relative residual tolerance `√eps(T)`
    @test isapprox(x, fill(sqrt(T(2)), 2); rtol = sqrt(eps(T)))
end
