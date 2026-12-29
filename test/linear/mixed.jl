using GeometricSolvers
using GeometricSolvers: DenseLU, DenseQR, DenseSVD,
                        factor_eltype, factorize!!, dense_factor, ldiv!!, returncode
using GPUArraysCore: allowscalar
using LinearAlgebra: cond, norm
using Random: Xoshiro
using Test

include("../helpers/matrix.jl")
include("../helpers/staticsystems.jl")

const MIXED_ELTYPES = filter(T -> sizeof(real(T)) == 8, ELTYPES)

function mixed_factorize_allocs(fac::F, m::M, J::J_) where {F, M, J_}
    return min_allocated(factorize!!, fac, m, J)
end

function mixed_ldiv_allocs(d::D, fac::F, r::R) where {D, F, R}
    return min_allocated(ldiv!!, d, fac, r)
end

@testset "The T ≠ TF method keeps the scaled conversion (check 4)" begin
    @testset "1e-40 and 1e40 with TF = Float32 ($T, n = $n)" for T in MIXED_ELTYPES,
        n in (1, 4, 16)

        TF = Float32
        x = zeros(T, n)
        for (A_s, b_s) in conditioned_systems(1000 + n + hash(T), T, TF, n)
            A = Matrix(A_s)
            b = Vector(b_s)
            b_unit = b ./ maximum(abs, b)
            bnd = bound(A, T, TF)

            for M in (LUFactorization, QRFactorization, SVDFactorization)
                m = M(TF)
                fac = dense_factor(m, nothing, x, nothing)
                copyto!(fac.factors, A)
                fac = factorize!!(fac, m, fac.factors)
                @test returncode(fac) === SUCCESS

                for s in (1e-40, 1e40)
                    r = T(s) .* b_unit
                    r0 = copy(r)
                    d = similar(r)
                    x_sol = @inferred ldiv!!(d, fac, r)
                    @test x_sol === d
                    @test eltype(x_sol) === T
                    @test r == r0
                    @test all(isfinite, x_sol)
                    @test relerr(x_sol, reference(A, r)) <= bnd
                    @test mixed_ldiv_allocs(d, fac, r) == 0
                end
            end
        end
    end

    @testset "a zero right-hand side ($T, n = $n)" for T in MIXED_ELTYPES, n in (1, 4, 16)

        TF = Float32
        x = zeros(T, n)
        A = Matrix(random_matrix(Xoshiro(1100 + n), T, n, 10.0))
        r = zeros(T, n)

        for M in (LUFactorization, QRFactorization, SVDFactorization)
            m = M(TF)
            fac = dense_factor(m, nothing, x, nothing)
            copyto!(fac.factors, A)
            fac = factorize!!(fac, m, fac.factors)
            fill!(fac.rhs, eltype(fac.rhs)(NaN))
            d = ones(T, n)
            x_sol = ldiv!!(d, fac, r)
            @test x_sol === d
            @test eltype(x_sol) === T
            @test !any(isnan, x_sol)
            @test x_sol == zeros(T, n)
        end
    end

    @testset "a non-finite right-hand side ($T)" for T in MIXED_ELTYPES
        TF = Float32
        n = 4
        R = real(T)
        x = zeros(T, n)
        A = Matrix(random_matrix(Xoshiro(1200 + hash(T)), T, n, 10.0))

        for M in (LUFactorization, QRFactorization, SVDFactorization)
            m = M(TF)
            fac = dense_factor(m, nothing, x, nothing)
            copyto!(fac.factors, A)
            fac = factorize!!(fac, m, fac.factors)

            for bad in (R(Inf), -R(Inf), R(NaN))
                r = ones(T, n)
                r[2] = T(bad)
                d = similar(r)
                x_sol = ldiv!!(d, fac, r)
                @test !all(isfinite, x_sol)
            end
        end
    end

    # Without the division by `2^e`, J overflows Float32 at c = 1e39 and is subnormal at c = 1e-40.
    @testset "a Jacobian at an extreme scale ($T, c = $c)" for T in MIXED_ELTYPES,
        c in (1e-40, 1e39)

        TF = Float32
        A = T(c) .* T[2 1 0; 1 3 1; 0 1 4]
        b = T[1, -2, 3]
        x = zeros(T, 3)

        for M in (LUFactorization, QRFactorization, SVDFactorization)
            m = M(TF)
            fac = factorize!!(dense_factor(m, nothing, x, nothing), m, A)
            @test returncode(fac) === SUCCESS
            @test fac.scale_exponent == exponent(4c)
            d = similar(b)
            x_sol = ldiv!!(d, fac, b)
            @test all(isfinite, x_sol)
            @test relerr(x_sol, reference(A, b)) <= bound(A, T, TF)
            @test mixed_factorize_allocs(fac, m, A) == 0
            @test mixed_ldiv_allocs(d, fac, b) == 0
        end
    end

    # A right-hand side near floatmax(T) and a step entry above 1 in the scaled system: the step
    # times s overflows T unless the power of two of s and the 2^-e of J are applied together.
    @testset "a right-hand side near floatmax ($T)" for T in MIXED_ELTYPES
        TF = Float32
        s = 0.6 * floatmax(real(T))
        A0 = T[1 0.1; 0.1 0.25]
        A = T(s) .* A0
        r = T[s, s]
        x = zeros(T, 2)

        for M in (LUFactorization, QRFactorization, SVDFactorization)
            m = M(TF)
            fac = factorize!!(dense_factor(m, nothing, x, nothing), m, A)
            @test returncode(fac) === SUCCESS
            d = similar(x)
            x_sol = ldiv!!(d, fac, r)
            @test all(isfinite, x_sol)
            @test relerr(x_sol, reference(A, r)) <= bound(A0, T, TF)
            @test mixed_ldiv_allocs(d, fac, r) == 0
        end
    end

    # T narrower than TF: the step entry 2^-24 of the scaled system is the smallest subnormal
    # Float16, and half of it rounds to 0 unless frac and the power of two of s are applied before
    # the conversion to T. The identity returns r.
    @testset "T narrower than TF ($M)" for M in (LUFactorization, QRFactorization,
        SVDFactorization)
        A = Float16[1 0; 0 1]
        r = Float16[floatmin(Float16), 1024]
        m = M(Float32)
        fac = factorize!!(dense_factor(m, nothing, zeros(Float16, 2), nothing), m, A)
        @test returncode(fac) === SUCCESS
        x = ldiv!!(similar(r), fac, r)
        @test all(isapprox.(x, r; rtol = 8 * eps(Float16)))
    end
end

@testset "mixed-precision ldiv!! refuses vectors of another length ($T, $A)" for T in MIXED_ELTYPES,
    A in ARRAY_BACKENDS

    allowscalar(false)
    for M in (LUFactorization, CholeskyFactorization, QRFactorization)
        m = M(Float32)
        fac = factorize!!(dense_factor(m, nothing, A(zeros(T, 2)), nothing), m,
            A(T[4 0; 0 9]))
        @test returncode(fac) === SUCCESS
        for k in (0, 1, 3)
            msg_r = Regex("^DimensionMismatch: r has length $k, the factor \\(2, 2\\)")
            msg_d = Regex("^DimensionMismatch: d has length $k, the factor \\(2, 2\\)")
            @test_throws msg_r ldiv!!(A(ones(T, k)), fac, A(ones(T, k)))
            @test_throws msg_r ldiv!!(A(ones(T, 2)), fac, A(ones(T, k)))
            @test_throws msg_d ldiv!!(A(ones(T, k)), fac, A(ones(T, 2)))
        end
    end

    for M in (QRFactorization, SVDFactorization)
        m_rect = M(Float32)
        A_rect = T[4 0; 0 9; 1 1]
        fac_rect = factorize!!(
            GeometricSolvers.init_linear(m_rect, nothing, A(zeros(T, 2)), 3), m_rect,
            A(A_rect))
        @test returncode(fac_rect) === SUCCESS
        r_rect = T[1, 2, 3]
        d_rect = ldiv!!(A(zeros(T, 2)), fac_rect, A(r_rect))
        @test isapprox(Array(d_rect), A_rect \ r_rect; rtol = 64 * eps(Float32))
        for k in (0, 1, 2, 4)
            msg_r = Regex("^DimensionMismatch: r has length $k, the factor \\(3, 2\\)")
            @test_throws msg_r ldiv!!(A(ones(T, 2)), fac_rect, A(ones(T, k)))
        end
        for k in (0, 1, 3, 4)
            msg_d = Regex("^DimensionMismatch: d has length $k, the factor \\(3, 2\\)")
            @test_throws msg_d ldiv!!(A(ones(T, k)), fac_rect, A(ones(T, 3)))
        end
    end
end

@testset "mixed-precision ldiv!! handles a 0 × 0 factor ($T, $A)" for T in MIXED_ELTYPES,
    A in ARRAY_BACKENDS

    allowscalar(false)
    for M in (LUFactorization, QRFactorization, CholeskyFactorization, LDLTFactorization,
        SVDFactorization)
        m = M(Float32)
        fac = factorize!!(dense_factor(m, nothing, A(zeros(T, 0)), nothing), m,
            A(zeros(T, 0, 0)))
        @test returncode(fac) === SUCCESS
        d = A(zeros(T, 0))
        r = A(zeros(T, 0))
        x_sol = @inferred ldiv!!(d, fac, r)
        @test x_sol === d
        @test eltype(x_sol) === T
        @test isempty(x_sol)
        @test_throws r"^DimensionMismatch: r has length 1, the factor \(0, 0\)" ldiv!!(
            d, fac, A(ones(T, 1)))
        @test_throws r"^DimensionMismatch: d has length 1, the factor \(0, 0\)" ldiv!!(
            A(ones(T, 1)), fac, r)
    end
end

@testset "Mixed-precision SVDFactorization(Float16)" begin
    @testset "DenseSVD factorize!! and ldiv!! ($T)" for T in (
        Float32, Float64, ComplexF32, ComplexF64)
        rng = Xoshiro(1300 + hash(T))
        m = SVDFactorization(Float16)

        for (rows, cols) in ((4, 4), (7, 3))
            A_raw = T <: Complex ?
                    Complex.(randn(rng, rows, cols), randn(rng, rows, cols)) :
                    randn(rng, rows, cols)
            b_raw = T <: Complex ? Complex.(randn(rng, rows), randn(rng, rows)) :
                    randn(rng, rows)
            A = T.(A_raw)
            b = T.(b_raw)
            fac = rows == cols ? dense_factor(m, nothing, zeros(T, cols), nothing) :
                  GeometricSolvers.init_linear(m, nothing, zeros(T, cols), rows)
            fac = @inferred factorize!!(fac, m, A)
            @test returncode(fac) === SUCCESS
            @test eltype(fac.factors) === (T <: Complex ? ComplexF16 : Float16)
            d = zeros(T, cols)
            x_sol = @inferred ldiv!!(d, fac, b)
            @test x_sol === d && eltype(x_sol) === T && all(isfinite, x_sol)
            xref = A \ b
            @test norm(x_sol - xref) <= 64 * rows * eps(Float16) * cond(A) * norm(xref)
            @test mixed_factorize_allocs(fac, m, A) == 0
            @test mixed_ldiv_allocs(d, fac, b) == 0

            # Zero and non-finite RHS
            @test ldiv!!(ones(T, cols), fac, zeros(T, rows)) == zeros(T, cols)
            r_bad = copy(b)
            r_bad[1] = T(real(T)(Inf))
            @test !all(isfinite, ldiv!!(similar(d), fac, r_bad))
        end

        # Extreme Jacobian scales outside Float16 range
        scales = sizeof(real(T)) == 4 ? (1.0f-30, 1.0f30) : (1e-40, 1e40)
        for c in scales
            A_sc = T(c) .* T[2 1 0; 1 3 1; 0 1 4]
            b_sc = T[1, -2, 3]
            fac_sc = factorize!!(
                dense_factor(m, nothing, zeros(T, 3), nothing), m, A_sc)
            @test returncode(fac_sc) === SUCCESS
            @test fac_sc.scale_exponent == exponent(4 * real(T)(c))
            d_sc = ldiv!!(zeros(T, 3), fac_sc, b_sc)
            @test all(isfinite, d_sc)
            @test relerr(d_sc, reference(A_sc, b_sc)) <= 64 * eps(Float16) * cond(A_sc)
        end

        # LinearProblem: square, tall, and wide
        for (rows, cols) in ((4, 4), (7, 3), (3, 7))
            A_raw = T <: Complex ?
                    Complex.(randn(rng, rows, cols), randn(rng, rows, cols)) :
                    randn(rng, rows, cols)
            b_raw = T <: Complex ? Complex.(randn(rng, rows), randn(rng, rows)) :
                    randn(rng, rows)
            A = T.(A_raw)
            b = T.(b_raw)
            x, st = solve!(init(LinearProblem(A), m), b)
            @test st.code === SUCCESS
            @test eltype(x) === T && all(isfinite, x)
            xref = A \ b
            @test norm(x - xref) <=
                  64 * max(rows, cols) * eps(Float16) * cond(A) * norm(xref)
        end
    end

    @testset "Newton and LevenbergMarquardt with SVDFactorization(Float16) and Float16" begin
        nl_f!(r, x, p) = (r[1] = x[1]^2 - 2; r[2] = x[2]^2 - 3; r)
        prob_nl = NonlinearProblem(nl_f!)
        for T in (Float32, Float64), g in (Backtracking(), LevenbergMarquardt())

            x_sol, st = solve(
                prob_nl, T[1, 1], Newton(; linsolve = SVDFactorization(Float16),
                    globalization = g))
            @test st.code === SUCCESS
            @test eltype(x_sol) === T
            @test isapprox(x_sol, T[sqrt(real(T)(2)), sqrt(real(T)(3))];
                rtol = 16 * sqrt(eps(T)))
        end

        lsq_f!(r, x, p) = (r[1] = x[1] - 1; r[2] = x[2] - 2; r[3] = x[1] + x[2] - 3; r)
        prob_lsq = LeastSquaresProblem(lsq_f!, 3)
        x_lsq, st_lsq = solve(prob_lsq, Float16[0, 0],
            Newton(; linsolve = SVDFactorization(), globalization = LevenbergMarquardt()))
        @test st_lsq.code === SUCCESS
        @test eltype(x_lsq) === Float16
        @test isapprox(x_lsq, Float16[1, 2]; atol = Float16(1e-2))
    end
end
