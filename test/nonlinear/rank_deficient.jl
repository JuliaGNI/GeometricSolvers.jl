# `Newton` with a rank-deficient Jacobian: the truncated minimum-norm step of the SVD, with the
# measured slope, on an `SVector`, an `Array` and a `JLArray`; the rank that the status reports
# for `SVDFactorization(; rtol)`; the LU, which reports `SINGULAR`
# where its factorisation meets a zero pivot; and the zero Jacobian, whose SVD factor has rank 0.

using GeometricSolvers
using GeometricSolvers: Backtracking, Bisection, DogLeg, ExactStep, MeasuredSlope, SINGULAR,
                        STALLED, SUCCESS, Static, StrongWolfe, globalize!!,
                        init_globalization
using GPUArraysCore: allowscalar
using JLArrays: JLArray
using LinearAlgebra: norm
using StaticArrays: SMatrix, SVector
using Test

include("../helpers/matrix.jl")

allowscalar(false)

# The rank-1 consistent system `F(x) = (|x|² − 1) w` with `w = (1, 2, 3)`: its Jacobian `2 w xᵀ`
# has rank 1 everywhere, and `F(x) ∈ range J`, so the truncated step is the Newton step. The dense
# form takes the norm by `sum` and the weights by broadcast, so that a `JLArray` runs it without a
# scalar read.
sphere_r1(::Type{T}) where {T} = (x, p) -> SVector{3, T}(1, 2, 3) * (sum(abs2, x) - 1)
sphere_r3!(y, x, p) = (y .= (sum(abs2, x) .- 1) .* (1:length(x)); y)
"The start `(½, ½, ½)` and the problem on the storage `S`: `SVector`, or an array type."
function sphere(::Type{SVector}, ::Type{T}) where {T}
    return NonlinearProblem(sphere_r1(T)), SVector{3, T}(0.5, 0.5, 0.5)
end
function sphere(::Type{AT}, ::Type{T}) where {AT, T}
    return NonlinearProblem(sphere_r3!), AT(T[0.5, 0.5, 0.5])
end

# The full-rank system `x² − 2`, componentwise.
root_r1(x, p) = x .^ 2 .- 2
root_r3!(y, x, p) = (y .= x .^ 2 .- 2; y)
root(::Type{SVector}, ::Type{T}) where {T} = NonlinearProblem(root_r1), SVector{2, T}(3, 5)
root(::Type{AT}, ::Type{T}) where {AT, T} = NonlinearProblem(root_r3!), AT(T[3, 5])

const STORAGES = (SVector, ARRAY_BACKENDS...)

@testset "the rank-1 system" begin
    @testset "SVD with $(nameof(typeof(g))), $T, $(nameof(S))" for T in REAL_ELTYPES,
        g in (Static(), Backtracking(), DogLeg()), S in STORAGES
        prob, x0 = sphere(S, T)
        f0 = norm(sphere_r1(T)(SVector{3, T}(0.5, 0.5, 0.5), nothing))
        _, status = solve(prob, x0, Newton(; linsolve = SVDFactorization(), globalization = g))
        @test status.code === SUCCESS
        @test status.fnorm ≤ Options(T).f_reltol * f0
        @test status.iterations ≥ 1
    end
    # the host LU reports no zero pivot on this matrix: LAPACK's reciprocal multipliers leave a
    # rounding residue
    @testset "LU with $(nameof(typeof(g))), $T, $(nameof(S))" for T in REAL_ELTYPES,
        g in (Static(), Backtracking()), S in (SVector, JLArray)
        prob, x0 = sphere(S, T)
        _, status = solve(prob, x0, Newton(; linsolve = LUFactorization(), globalization = g))
        @test status.code === SINGULAR
    end
end

# The linear system `A x = A [1, 2, 3]` with the singular values of `A` exactly `1, 1e-10, 1e-14`:
# a diagonal with its columns permuted and signed. `rtol` decides how many directions the SVD
# step keeps, and the status reports that rank.
const A_RTOL = [0.0 0.0 1e-14; 1.0 0.0 0.0; 0.0 -1e-10 0.0]
const B_RTOL = A_RTOL * [1.0, 2.0, 3.0]
linear_r1(x, p) = SMatrix{3, 3}(A_RTOL) * x - SVector{3}(B_RTOL)
linear_r3!(y, x, p) = (y .= A_RTOL * x .- B_RTOL; y)
linear_jac_r1(x, p) = SMatrix{3, 3}(A_RTOL)
linear_jac_r3!(J, x, p) = (J .= A_RTOL; J)

@testset "the rank of SVDFactorization(; rtol) in the status, rtol = $rtol, $(nameof(S))" for (
        rtol, r, xr) in ((nothing, 3, [1.0, 2.0, 3.0]), (1e-12, 2, [1.0, 2.0, 0.0]),
        (1e-9, 1, [1.0, 0.0, 0.0])),
    S in (SVector, Array)

    prob, x0 = S === SVector ?
               (NonlinearProblem(linear_r1, linear_jac_r1), zeros(SVector{3})) :
               (NonlinearProblem(linear_r3!, linear_jac_r3!), zeros(3))
    x, status = solve(prob, x0, Newton(; linsolve = SVDFactorization(; rtol)))
    @test status.rank == r
    @test isapprox(Vector(x), xr; rtol = 1e-12)
end

# A globalization that records the step kind `Newton` passes and takes the step of `Static`. The
# step kind has no default, so a call that does not pass one fails.
const KINDS = Any[]
struct Recording{G}
    g::G
end
GeometricSolvers.init_globalization(r::Recording, x) = init_globalization(r.g, x)
function GeometricSolvers.globalize!!(
        g, r::Recording, prob, x, Fx, d, p, jvpprep, stepkind)
    push!(KINDS, stepkind)
    return globalize!!(g, r.g, prob, x, Fx, d, p, jvpprep, stepkind)
end

@testset "the step kind" begin
    @testset "the rank-1 system with the SVD, $T, $(nameof(S))" for T in REAL_ELTYPES,
        S in STORAGES

        prob, x0 = sphere(S, T)
        empty!(KINDS)
        solve(prob, x0,
            Newton(; linsolve = SVDFactorization(), globalization = Recording(Static(one(T)))))
        @test !isempty(KINDS)
        @test all(k -> k === MeasuredSlope(), KINDS)
    end
    @testset "the full-rank system with $(nameof(M)), $T, $(nameof(S))" for T in REAL_ELTYPES,
        M in (SVDFactorization, LUFactorization, QRFactorization), S in STORAGES

        prob, x0 = root(S, T)
        empty!(KINDS)
        _, status = solve(prob, x0,
            Newton(; linsolve = M(), globalization = Recording(Static(one(T)))))
        @test status.code === SUCCESS
        @test !isempty(KINDS)
        @test all(k -> k === ExactStep(), KINDS)
    end
    @testset "the rank-1 system with SVDFactorization($TF) at T = $T, $(nameof(S))" for T in REAL_ELTYPES,
        TF in filter(!=(T), REAL_ELTYPES), S in STORAGES

        prob, x0 = sphere(S, T)
        empty!(KINDS)
        _, status = solve(prob, x0,
            Newton(; linsolve = SVDFactorization(TF),
                globalization = Recording(Static(one(T)))))
        @test status.code === SUCCESS
        @test status.rank == 1
        @test !isempty(KINDS)
        @test all(k -> k === MeasuredSlope(), KINDS)
    end
    # Control: a wider factor precision on a full-rank system takes ExactStep.
    @testset "the full-rank system with wider SVDFactorization(Float64) at T = Float32, $(nameof(S))" for S in STORAGES
        prob, x0 = root(S, Float32)
        empty!(KINDS)
        _, status = solve(prob, x0,
            Newton(; linsolve = SVDFactorization(Float64),
                globalization = Recording(Static(1.0f0))))
        @test status.code === SUCCESS
        @test !isempty(KINDS)
        @test all(k -> k === ExactStep(), KINDS)
    end
end

# `F ≡ (1, 1)` with the analytic `J ≡ 0`: the SVD factor has rank 0 and `SUCCESS`, its step is
# zero, and the loop's zero-step rule returns `STALLED`; `DogLeg` takes no Newton step of zero
# norm, and its zero gradient `Jᵀ F` returns `STALLED` with the iterate kept.
F0_r1(::Type{T}) where {T} = (x, p) -> SVector{2, T}(1, 1)
J0_r1(::Type{T}) where {T} = (x, p) -> zeros(SMatrix{2, 2, T})
F0_r3!(y, x, p) = (y .= 1; y)
J0_r3!(J, x, p) = (J .= 0; J)
function zero_jacobian(::Type{SVector}, ::Type{T}) where {T}
    return NonlinearProblem(F0_r1(T), J0_r1(T)), zeros(SVector{2, T})
end
function zero_jacobian(::Type{AT}, ::Type{T}) where {AT, T}
    return NonlinearProblem(F0_r3!, J0_r3!), AT(zeros(T, 2))
end

@testset "the zero Jacobian" begin
    @testset "SVD with $(nameof(typeof(g))), $T, $(nameof(S))" for T in REAL_ELTYPES,
        g in (Static(), Backtracking(), Bisection(), StrongWolfe()), S in STORAGES
        prob, x0 = zero_jacobian(S, T)
        _, status = solve(prob, x0, Newton(; linsolve = SVDFactorization(), globalization = g))
        @test status.code === STALLED
    end
    @testset "SVD with DogLeg, $T, $(nameof(S))" for T in REAL_ELTYPES, S in STORAGES

        prob, x0 = zero_jacobian(S, T)
        x, status = solve(prob, x0,
            Newton(; linsolve = SVDFactorization(), globalization = DogLeg()))
        @test status.code === STALLED
        @test iszero(Array(x))
    end
    @testset "LU on an SVector, $T" for T in REAL_ELTYPES
        prob, x0 = zero_jacobian(SVector, T)
        _, status = solve(prob, x0, Newton(; linsolve = LUFactorization()))
        @test status.code === SINGULAR
    end
end
