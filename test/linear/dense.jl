using GeometricSolvers
using GeometricSolvers: DenseLU, DenseQR, DenseSVD, DeviceLU, DeviceQR, DeviceSVD,
                        factor_diagnostics, factor_eltype, factorize!!, dense_factor,
                        init_linear, ldiv!!, returncode
using GPUArraysCore: allowscalar
using JLArrays: JLArray
using LinearAlgebra: BlasFloat, BlasInt, Diagonal, I, cond, norm, opnorm, qr
using Random: Xoshiro
using Test

include("../helpers/matrix.jl")
include("../helpers/staticsystems.jl")

const DENSE_PRECISION_PAIRS = [(T, TF) for T in ELTYPES for TF in (Nothing, Float32)]

make_method(::Type{M}, ::Type{Nothing}) where {M} = M()
make_method(::Type{M}, ::Type{TF}) where {M, TF} = M(TF)

function dense_factorize_allocs(fac::F, m::M, A::A_) where {F, M, A_}
    return min_allocated(
        (f, meth, mat) -> (copyto!(f.factors, mat); factorize!!(f, meth, f.factors)),
        fac, m, A)
end

function dense_ldiv_allocs(d::D, fac::F, r::R) where {D, F, R}
    return min_allocated(ldiv!!, d, fac, r)
end

function bigfloat_matrix(rng, n::Int, κ::BigFloat)
    U = Matrix(qr(randn(rng, BigFloat, n, n)).Q)
    V = Matrix(qr(randn(rng, BigFloat, n, n)).Q)
    σ = n == 1 ? [one(BigFloat)] :
        [κ^(-(BigFloat(i - 1) / BigFloat(n - 1))) for i in 1:n]
    return U * Diagonal(σ) * V'
end

function bigfloat_ref_and_cond(A::Matrix{BigFloat}, b::Vector{BigFloat})
    default_prec = precision(BigFloat)
    return setprecision(BigFloat, 2 * default_prec) do
        A2 = BigFloat.(A)
        b2 = BigFloat.(b)
        x_ref = A2 \ b2
        κ = opnorm(A2, Inf) * opnorm(inv(A2), Inf)
        return x_ref, κ
    end
end

@testset "The Dense factor types and dense_factor" begin
    @test fieldnames(DenseLU) == (:factors, :ipiv, :rhs, :info, :scale_exponent)
    @test fieldnames(DeviceLU) == (:factors, :ipiv, :rhs, :info, :scale_exponent, :status)
    @test fieldnames(DenseQR) == (:factors, :τ, :work, :rhs, :info, :scale_exponent)
    @test fieldnames(DeviceQR) ==
          (:factors, :τ, :tfactor, :rhs, :info, :scale_exponent, :status)
    @test fieldnames(DenseSVD) ==
          (:factors, :U, :S, :VT, :work, :rwork, :tmp, :rhs, :info, :rank, :scale_exponent)
    @test fieldnames(DeviceSVD) ==
          (:factors, :U, :S, :VT, :V, :σ̂, :flag, :tmp, :rhs, :info, :rank, :scale_exponent)

    @testset "dense_factor builds the factor of its method ($T, TF = $TF)" for (T, TF) in DENSE_PRECISION_PAIRS
        n = 4
        x = zeros(T, n)
        lu_fac = @inferred dense_factor(make_method(LUFactorization, TF), nothing, x, nothing)
        qr_fac = @inferred dense_factor(make_method(QRFactorization, TF), nothing, x, nothing)
        svd_fac = @inferred dense_factor(make_method(SVDFactorization, TF), nothing, x, nothing)

        @test lu_fac isa DenseLU
        @test qr_fac isa DenseQR
        @test svd_fac isa DenseSVD
        @test size(lu_fac.factors) == (4, 4)
        @test size(qr_fac.factors) == (4, 4)
        @test size(svd_fac.factors) == (4, 4)

        x_dev = JLArray(zeros(T, n))
        lu_dev = @inferred dense_factor(make_method(LUFactorization, TF), nothing, x_dev, nothing)
        qr_dev = @inferred dense_factor(make_method(QRFactorization, TF), nothing, x_dev, nothing)
        svd_dev = @inferred dense_factor(make_method(SVDFactorization, TF), nothing, x_dev, nothing)

        @test lu_dev isa DeviceLU
        @test qr_dev isa DeviceQR
        @test svd_dev isa DeviceSVD
        @test size(lu_dev.factors) == (4, 4)
        @test length(lu_dev.status) == 1
        @test size(qr_dev.factors) == (4, 4)
        @test length(qr_dev.status) == 1
        @test size(svd_dev.factors) == (4, 4)
        @test size(svd_dev.V) == (4, 4)
        @test length(svd_dev.σ̂) == 4
        @test length(svd_dev.flag) == 1
    end

    @testset "the types of every pair ($T, TF = $TF)" for (T, TF) in DENSE_PRECISION_PAIRS
        n = 4
        x = zeros(T, n)
        A_s, b_s = first(conditioned_systems(101 + hash((T, TF)), T, TF, n))
        A = Matrix(A_s)
        b = Vector(b_s)
        expect_no_rhs = TF === Nothing || sizeof(real(T)) == 4

        for M in (LUFactorization, QRFactorization, SVDFactorization)
            m = make_method(M, TF)
            F = factor_eltype(m, T)
            fac = dense_factor(m, nothing, x, nothing)
            @test eltype(fac.factors) === F
            @test (fac.rhs === nothing) == expect_no_rhs
            if !expect_no_rhs
                @test fac.rhs isa Vector{F}
                @test length(fac.rhs) == n
            end
            if fac isa DenseLU
                @test eltype(fac.ipiv) === BlasInt
            elseif fac isa DenseSVD
                @test length(fac.rwork) == (F <: Complex ? max(1, 5 * n) : n)
            end

            copyto!(fac.factors, A)
            fac = factorize!!(fac, m, fac.factors)
            @test returncode(fac) === SUCCESS
            @test fac.info == 0

            d = similar(b)
            x_sol = ldiv!!(d, fac, b)
            @test eltype(x_sol) === T
            @test x_sol === d
            @test relerr(x_sol, reference(A, b)) <= bound(A, T, TF)
        end
    end

    @testset "a Jacobian that is not the buffer ($T)" for T in ELTYPES
        n = 4
        x = zeros(T, n)
        A_s, b_s = first(conditioned_systems(201 + hash(T), T, Nothing, n))
        A = Matrix(A_s)
        A0 = copy(A)
        b = Vector(b_s)
        b0 = copy(b)

        for m in (LUFactorization(), QRFactorization(), SVDFactorization())
            fac = dense_factor(m, nothing, x, nothing)
            fill!(fac.factors, zero(T))
            @test A !== fac.factors
            fac = factorize!!(fac, m, A)
            @test A == A0
            @test !iszero(fac.factors)
            @test returncode(fac) === SUCCESS

            # Two solves from one factorisation leave r and factor buffers intact
            factors_after = copy(fac.factors)
            d1 = similar(b)
            x1 = ldiv!!(d1, fac, b)
            @test b == b0
            @test fac.factors == factors_after
            @test relerr(x1, reference(A, b)) <= bound(A, T, Nothing)

            b2 = reverse(b0)
            d2 = similar(b2)
            x2 = ldiv!!(d2, fac, b2)
            @test relerr(x2, reference(A, b2)) <= bound(A, T, Nothing)

            # In-place solve when d === r
            d_inplace = copy(b0)
            @test ldiv!!(d_inplace, fac, d_inplace) === d_inplace
            @test d_inplace == x1
        end
    end

    @testset "a step vector with a stride ($T)" for T in ELTYPES
        n = 4
        A_s, b_s = first(conditioned_systems(251 + hash(T), T, Nothing, n))
        A = Matrix(A_s)
        b = Vector(b_s)
        m = QRFactorization()
        fac = factorize!!(dense_factor(m, nothing, zeros(T, n), nothing), m, A)
        @test_throws ArgumentError ldiv!!(view(zeros(T, n, n), 1, :), fac, b)
    end
end

@testset "No allocation per factorisation and solve (check 1)" begin
    @testset "the allocation of every pair ($T, TF = $TF)" for (T, TF) in DENSE_PRECISION_PAIRS
        n = 8
        x = zeros(T, n)
        rng = Xoshiro(301 + hash((T, TF)))
        A = Matrix(random_matrix(rng, T, n, 10.0))
        b = randn(rng, T, n)
        d = similar(b)

        for M in (LUFactorization, QRFactorization, SVDFactorization)
            m = make_method(M, TF)
            fac = dense_factor(m, nothing, x, nothing)
            ipiv0 = fac isa DenseLU ? fac.ipiv : nothing

            copyto!(fac.factors, A)
            fac = @inferred factorize!!(fac, m, fac.factors)
            copyto!(fac.factors, A)
            fac = @inferred factorize!!(fac, m, fac.factors)
            if fac isa DenseLU
                @test fac.ipiv === ipiv0
            end

            @test @inferred(ldiv!!(d, fac, b)) === d
            @test dense_factorize_allocs(fac, m, A) == 0
            @test dense_ldiv_allocs(d, fac, b) == 0
        end
    end
end

@testset "The method that runs (check 2)" begin
    @testset "which method" begin
        for T in ELTYPES
            x = zeros(T, 4)
            for (m, D) in ((LUFactorization(), DenseLU), (QRFactorization(), DenseQR),
                (SVDFactorization(), DenseSVD))
                fac = dense_factor(m, nothing, x, nothing)
                w = which(factorize!!, Tuple{typeof(fac), typeof(m), typeof(fac.factors)})
                @test w.sig <: Tuple{Any, D{<:StridedMatrix{<:BlasFloat}}, Any, Any}
            end
        end

        xb = zeros(BigFloat, 4)
        for (m, D) in ((LUFactorization(), DenseLU), (QRFactorization(), DenseQR),
            (SVDFactorization(), DenseSVD))
            fac = dense_factor(m, nothing, xb, nothing)
            w = which(factorize!!, Tuple{typeof(fac), typeof(m), typeof(fac.factors)})
            @test !(w.sig <: Tuple{Any, D{<:StridedMatrix{<:BlasFloat}}, Any, Any})
            @test w.sig <: Tuple{Any, D{<:AbstractMatrix}, Any, Any}
        end
    end
end

@testset "A BigFloat system through the generic path (check 2)" begin
    @testset "n = $n" for n in (4, 16)
        rng = Xoshiro(400 + n)
        ε = eps(BigFloat)
        cap = BigFloat(1) / (10 * n * ε)
        κs = exp10.(range(BigFloat(1), log10(cap); length = 4))
        x = zeros(BigFloat, n)

        for κ_target in κs
            A = bigfloat_matrix(rng, n, κ_target)
            b = randn(rng, BigFloat, n)
            x_ref, κ = bigfloat_ref_and_cond(A, b)
            for m in (LUFactorization(), QRFactorization(), SVDFactorization())
                fac = dense_factor(m, nothing, x, nothing)
                copyto!(fac.factors, A)
                fac = factorize!!(fac, m, fac.factors)
                @test returncode(fac) === SUCCESS
                d = similar(b)
                x_sol = ldiv!!(d, fac, b)
                err = maximum(abs, x_sol .- x_ref) / maximum(abs, x_ref)
                @test err <= 4 * n * ε * κ
            end
        end
    end
end

@testset "Generic DenseSVD (Float16, ComplexF16, BigFloat, Complex{BigFloat})" begin
    @testset "square and rectangular reconstruction, orthogonality and ldiv!! ($T)" for T in GENERIC_ELTYPES
        rng = Xoshiro(450 + hash(T))
        R = real(T)
        W = T <: Complex ? ComplexF64 : Float64
        m_svd = SVDFactorization()

        for (m, n) in ((1, 1), (4, 4), (8, 8), (7, 4), (12, 3))
            Q1_raw = T <: Complex ? Complex.(randn(rng, m, n), randn(rng, m, n)) :
                     randn(rng, m, n)
            Q2_raw = T <: Complex ? Complex.(randn(rng, n, n), randn(rng, n, n)) :
                     randn(rng, n, n)
            Q1 = Matrix(qr(Q1_raw).Q)
            Q2 = Matrix(qr(Q2_raw).Q)
            σ_target = n == 1 ? [2.0] : [10.0^(-(i - 1) / (n - 1)) for i in 1:n]
            A = T.(Q1 * Diagonal(σ_target) * Q2')
            A0 = copy(A)
            fac = m == n ? dense_factor(m_svd, nothing, zeros(T, n), nothing) :
                  init_linear(m_svd, nothing, zeros(T, n), m)
            fac = @inferred factorize!!(fac, m_svd, A)
            @test A == A0
            @test fac.info == 0
            @test fac.rank == n
            @test returncode(fac) === SUCCESS
            @test issorted(fac.S; rev = true)
            @test all(isfinite, fac.U) && all(isfinite, fac.S) && all(isfinite, fac.VT)

            if R === Float16
                rec = W.(fac.U) * Diagonal(Float64.(fac.S)) * W.(fac.VT)
                @test norm(rec - W.(A)) <= 16 * m * Float64(eps(R)) * norm(W.(A))
                @test norm(W.(fac.U)' * W.(fac.U) - I) <= 16 * m * Float64(eps(R))
                @test norm(W.(fac.VT) * W.(fac.VT)' - I) <= 16 * n * Float64(eps(R))
            else
                rec = fac.U * Diagonal(fac.S) * fac.VT
                @test norm(rec - A) <= 16 * m * eps(R) * norm(A)
                @test norm(fac.U' * fac.U - I) <= 16 * m * eps(R)
                @test norm(fac.VT * fac.VT' - I) <= 16 * n * eps(R)
            end

            x_raw = T <: Complex ? Complex.(randn(rng, n), randn(rng, n)) : randn(rng, n)
            x_true = T.(x_raw)
            b = A * x_true
            d = similar(x_true)
            x_sol = @inferred ldiv!!(d, fac, b)
            @test x_sol === d
            @test eltype(x_sol) === T
            if R === Float16
                @test norm(W.(x_sol) - W.(x_true)) <=
                      8 * Float64(eps(R)) * cond(W.(A)) * norm(W.(x_true))
                @test norm(W.(A) * W.(x_sol) - W.(b)) <=
                      16 * Float64(eps(R)) * norm(W.(A)) * norm(W.(x_sol))
            else
                @test norm(A * x_sol - b) <= 32 * m * eps(R) * norm(A) * norm(x_sol)
                @test norm(x_sol - x_true) <= 64 * m * eps(R) * norm(x_true) * 1e3
            end

            # Aliasing: J === fac.factors and J === fac.U, and d === r for square
            S_ref = copy(fac.S)
            copyto!(fac.factors, A)
            fac_alias = factorize!!(fac, m_svd, fac.factors)
            @test fac_alias.info == 0 && fac_alias.rank == n
            @test fac_alias.S == S_ref
            copyto!(fac.U, A)
            fac_u = factorize!!(fac, m_svd, fac.U)
            @test fac_u.info == 0 && fac_u.rank == n
            @test fac_u.S == S_ref
            if m == n
                d_in = copy(b)
                @test ldiv!!(d_in, fac, d_in) === d_in
                @test d_in == x_sol
            end
        end

        # Direct rectangular m < n factorisation
        A_wide = T[1 2 3 4; 5 6 7 8]
        fac_w = init_linear(m_svd, nothing, zeros(T, 4), 2)
        fac_w = factorize!!(fac_w, m_svd, A_wide)
        @test fac_w.info == 0 && fac_w.rank == 2 && returncode(fac_w) === SUCCESS
        @test all(iszero, fac_w.U[:, 3:4])
        if R === Float16
            rec_w = W.(fac_w.U) * Diagonal(Float64.(fac_w.S)) * W.(fac_w.VT)
            @test norm(rec_w - W.(A_wide)) <= 32 * Float64(eps(R)) * norm(W.(A_wide))
        else
            rec_w = fac_w.U * Diagonal(fac_w.S) * fac_w.VT
            @test norm(rec_w - A_wide) <= 32 * eps(R) * norm(A_wide)
        end

        if R === Float16
            A4 = T.(T <: Complex ? Complex.(randn(rng, 4, 4), randn(rng, 4, 4)) :
                    randn(rng, 4, 4))
            b4 = T.(T <: Complex ? Complex.(randn(rng, 4), randn(rng, 4)) : randn(rng, 4))
            d4 = similar(b4)
            fac4 = dense_factor(m_svd, nothing, zeros(T, 4), nothing)
            fac4 = factorize!!(fac4, m_svd, A4)
            @test dense_factorize_allocs(fac4, m_svd, A4) == 0
            @test dense_ldiv_allocs(d4, fac4, b4) == 0
        end
    end

    @testset "rank-deficient, negligible-column guard, and factor_diagnostics ($T)" for T in GENERIC_ELTYPES
        rng = Xoshiro(460 + hash(T))
        R = real(T)
        W = T <: Complex ? ComplexF64 : Float64
        m_svd = SVDFactorization()

        for (m, n, r) in ((8, 8, 3), (10, 5, 2))
            B_raw = T <: Complex ? Complex.(randn(rng, m, r), randn(rng, m, r)) :
                    randn(rng, m, r)
            C_raw = T <: Complex ? Complex.(randn(rng, n, r), randn(rng, n, r)) :
                    randn(rng, n, r)
            A = T.(B_raw) * T.(C_raw)'
            x0 = T.(T <: Complex ? Complex.(randn(rng, n), randn(rng, n)) : randn(rng, n))
            b = A * x0
            fac = m == n ? dense_factor(m_svd, nothing, zeros(T, n), nothing) :
                  init_linear(m_svd, nothing, zeros(T, n), m)
            fac = factorize!!(fac, m_svd, A)
            @test fac.info == 0
            @test fac.rank == r
            @test returncode(fac) === SUCCESS
            @test all(iszero, fac.U[:, (r + 1):n])

            d = zeros(T, n)
            ldiv!!(d, fac, b)
            @test all(isfinite, d)
            if R === Float16
                @test norm(W.(A) * W.(d) - W.(b)) <=
                      16 * m * Float64(eps(R)) * opnorm(W.(A), 2) * norm(W.(d))
                @test norm(W.(d)) <= (1 + 16 * m * Float64(eps(R))) * norm(W.(x0))
            else
                @test norm(A * d - b) <= 16 * m * eps(R) * norm(A) * norm(d)
                @test norm(d) <= (1 + 16 * m * eps(R)) * norm(x0)
            end
        end

        # Negligible-column guard matches StaticSVD
        n = 4
        ε = eps(R) / 2
        A_neg = Matrix{T}(I, n, n)
        A_neg[n, n] = zero(T)
        A_neg[1, n] = T(ε)
        fac_neg = factorize!!(
            dense_factor(m_svd, nothing, zeros(T, n), nothing), m_svd, A_neg)
        @test fac_neg.info == 0
        @test fac_neg.rank == n - 1
        @test fac_neg.S[n] == ε

        # Custom rtol
        A_diag = Diagonal(T[one(T), T(0.1), T(0.01), T(0.001)]) |> Matrix
        m_rtol = SVDFactorization(; rtol = 0.05)
        fac_rtol = factorize!!(
            dense_factor(m_rtol, nothing, zeros(T, 4), nothing), m_rtol, A_diag)
        @test fac_rtol.info == 0 && fac_rtol.rank == 2

        # factor_diagnostics on rank-1 rectangular matrix
        A_rk1 = T[1 2; 2 4; 3 6]
        fac_rk1 = factorize!!(
            init_linear(m_svd, nothing, zeros(T, 2), 3), m_svd, A_rk1)
        @test fac_rk1.info == 0 && fac_rk1.rank == 1
        rk_in, rel_in = factor_diagnostics(fac_rk1, T[1, 2, 3])
        @test rk_in == 1 && rel_in <= 16 * eps(R)
        rk_out, rel_out = factor_diagnostics(fac_rk1, T[1, -2, 1])
        @test rk_out == 1 && isapprox(rel_out, one(R); rtol = 16 * eps(R))
    end

    @testset "zero, empty, and non-finite matrices ($T)" for T in GENERIC_ELTYPES
        R = real(T)
        m_svd = SVDFactorization()

        # Zero square and rectangular
        for (m, n) in ((4, 4), (6, 3))
            A_z = zeros(T, m, n)
            fac = m == n ? dense_factor(m_svd, nothing, zeros(T, n), nothing) :
                  init_linear(m_svd, nothing, zeros(T, n), m)
            fac = factorize!!(fac, m_svd, A_z)
            @test fac.info == 0 && fac.rank == 0 && returncode(fac) === SUCCESS
            d = ones(T, n)
            ldiv!!(d, fac, ones(T, m))
            @test d == zeros(T, n)
        end

        # Empty shapes: 0×0, 3×0, 0×3
        for (m, n) in ((0, 0), (3, 0), (0, 3))
            A_e = zeros(T, m, n)
            fac = m == n ? dense_factor(m_svd, nothing, zeros(T, n), nothing) :
                  init_linear(m_svd, nothing, zeros(T, n), m)
            fac = factorize!!(fac, m_svd, A_e)
            @test fac.info == 0 && fac.rank == 0 && returncode(fac) === SUCCESS
            d = ones(T, n)
            ldiv!!(d, fac, zeros(T, m))
            @test d == zeros(T, n)
        end

        # Non-finite entries: info = 1, rank = 0, zero step, U/S/VT untouched
        for bad in (R(NaN), R(Inf), -R(Inf))
            A_bad = T[2 1; 1 3]
            A_bad[2, 1] = T(bad)
            fac = dense_factor(m_svd, nothing, zeros(T, 2), nothing)
            fill!(fac.U, T(7))
            fill!(fac.S, R(7))
            fill!(fac.VT, T(7))
            fac = factorize!!(fac, m_svd, A_bad)
            @test fac.info == 1 && fac.rank == 0 && returncode(fac) === SINGULAR
            @test all(==(T(7)), fac.U) && all(==(R(7)), fac.S) && all(==(T(7)), fac.VT)
            d = ones(T, 2)
            ldiv!!(d, fac, ones(T, 2))
            @test d == zeros(T, 2)
        end
    end

    @testset "subnormal Float16 / ComplexF16 and extreme-scale BigFloat / Complex{BigFloat}" begin
        m_svd = SVDFactorization()

        for T in HALF_ELTYPES
            R = real(T)
            E = exponent(floatmin(R)) - 8
            B = T[i + j for i in 1:4, j in 1:4]
            A = ldexp(one(R), E) * B
            @test all(x -> abs(x) < floatmin(R), A)
            fac_sub = factorize!!(
                dense_factor(m_svd, nothing, zeros(T, 4), nothing), m_svd, A)
            fac_ref = factorize!!(
                dense_factor(m_svd, nothing, zeros(T, 4), nothing), m_svd, B)
            @test fac_sub.info == 0 && fac_sub.rank == fac_ref.rank
            @test all(isfinite, fac_sub.U) && all(isfinite, fac_sub.VT) &&
                  all(isfinite, fac_sub.S)
            @test fac_sub.U == fac_ref.U && fac_sub.VT == fac_ref.VT
            @test all(abs.(fac_sub.S .- ldexp.(fac_ref.S, E)) .<= 8 * nextfloat(zero(R)))
        end

        for T in (BigFloat, Complex{BigFloat}), exp_s in (-5000, 5000)

            A0 = T[2 1 0; 1 3 1; 0 1 4]
            A = ldexp(one(BigFloat), exp_s) .* A0
            b = T[1, -2, 3]
            fac = factorize!!(
                dense_factor(m_svd, nothing, zeros(T, 3), nothing), m_svd, A)
            @test fac.info == 0 && fac.rank == 3 && returncode(fac) === SUCCESS
            @test fac.scale_exponent == exp_s + 2
            d = similar(b)
            ldiv!!(d, fac, b)
            @test all(isfinite, d)
            @test norm(A * d - b) <= 64 * eps(BigFloat) * norm(b)
        end
    end

    @testset "Float16 rtol=0, divisor shift, nullnorm and lm_svd_step edge cases" begin
        # Near-parallel small columns under rtol = 0 must still be rotated
        a = Float16(2^-12)
        A_rtol = Float16[1 0 0; 0 a a; 0 0 0]
        b_rtol = Float16[0, a, 0]
        m0 = SVDFactorization(; rtol = 0)
        fac_rtol = factorize!!(
            dense_factor(m0, nothing, zeros(Float16, 3), nothing), m0, A_rtol)
        @test fac_rtol.info == 0 && fac_rtol.rank == 2
        @test norm(Float64.(fac_rtol.U[:, 1:2])' * Float64.(fac_rtol.U[:, 1:2]) - I) <=
              4 * Float64(eps(Float16))
        x_rtol = ldiv!!(zeros(Float16, 3), fac_rtol, b_rtol)
        @test isapprox(Float64.(x_rtol), [0.0, 0.5, 0.5]; rtol = 4 * Float64(eps(Float16)))

        # divisor_exponent and shifted division must stay finite for small Float16 σ̂ under rtol = 0
        A_shift = Float16[32768 0; 0 Float16(2^-9)]
        fac_shift = factorize!!(
            dense_factor(m0, nothing, zeros(Float16, 2), nothing), m0, A_shift)
        @test fac_shift.info == 0 && fac_shift.rank == 2
        @test ldiv!!(zeros(Float16, 2), fac_shift, Float16[0, 64]) == Float16[0, 32768]
        @test ldiv!!(zeros(Float16, 2), fac_shift, Float16[16384, 64]) ==
              Float16[0.5, 32768]

        # Normalised 64×64 Hadamard matrix: u₁ᴴ r exceeds floatmax(Float16) while results are finite
        H = Float64[1;;]
        for _ in 1:6
            H = [H H; H -H]
        end
        H64 = Float16.(H ./ 8)

        # dense_svd_nullnorm! keeps s = u_jᴴ r in Float32
        r_big = fill(Float16(10000), 64)
        p_buf = zeros(Float16, 64)
        @test GeometricSolvers.dense_svd_nullnorm!(p_buf, H64, 1, r_big) == Float16(0)
        @test min_allocated(GeometricSolvers.dense_svd_nullnorm!, p_buf, H64, 1, r_big) == 0

        # lm_svd_step keeps y_j, c_j and the VTᴴ c accumulation in Float32
        m_svd = SVDFactorization()
        fac_lm = factorize!!(
            dense_factor(m_svd, nothing, zeros(Float16, 64), nothing), m_svd,
            Float16(100) * H64)
        δ_lm = zeros(Float16, 64)
        GeometricSolvers.lm_svd_step(δ_lm, fac_lm, r_big, Float16(1.0))
        @test all(isfinite, δ_lm)
        @test isapprox(Float64(δ_lm[1]), -800.0; rtol = 8 * Float64(eps(Float16)))
        @test min_allocated(
            GeometricSolvers.lm_svd_step, δ_lm, fac_lm, r_big, Float16(1.0)) == 0

        # Accumulating 64 terms of different magnitudes in VTᴴ c must not stall in Float16
        fac_acc = factorize!!(
            dense_factor(m_svd, nothing, zeros(Float16, 64), nothing), m_svd,
            Matrix{Float16}(I, 64, 64))
        fac_acc.U .= Matrix{Float16}(I, 64, 64)
        fac_acc.VT .= H64
        fac_acc.rwork .= one(Float16)
        Fx_acc = Float16[1000.0; fill(Float16(0.2), 63)]
        δ_acc = zeros(Float16, 64)
        GeometricSolvers.lm_svd_step(δ_acc, fac_acc, Fx_acc, Float16(0.0))
        δ_acc_ref = -(Float64.(H64)' * Float64.(Fx_acc))
        @test isapprox(Float64(δ_acc[1]), δ_acc_ref[1]; rtol = 2 * Float64(eps(Float16)))
    end
end

@testset "A singular matrix does not throw (check 3)" begin
    @testset "LU on a zero column and the zero matrix ($T)" for T in (ELTYPES..., BigFloat)
        n = 4
        rng = Xoshiro(501 + hash(T))
        A_col2 = randn(rng, T, n, n)
        A_col2[:, 2] .= zero(T)
        A_zero = zeros(T, n, n)
        x = zeros(T, n)
        m = LUFactorization()

        for A_sing in (A_col2, A_zero)
            fac = dense_factor(m, nothing, x, nothing)
            copyto!(fac.factors, A_sing)
            fac = factorize!!(fac, m, fac.factors)
            @test fac.info > 0
            @test returncode(fac) === SINGULAR
        end
    end

    @testset "QR on a zero column and the zero matrix ($T)" for T in (ELTYPES..., BigFloat)
        n = 4
        rng = Xoshiro(551 + hash(T))
        A_col2 = randn(rng, T, n, n)
        A_col2[:, 2] .= zero(T)
        A_zero = zeros(T, n, n)
        x = zeros(T, n)
        m = QRFactorization()

        fac = dense_factor(m, nothing, x, nothing)
        copyto!(fac.factors, A_col2)
        fac = factorize!!(fac, m, fac.factors)
        @test fac.info == 2
        @test returncode(fac) === SINGULAR
        if T <: BlasFloat
            # The exact zero on the diagonal of `R` gives a non-finite step, as in LU.
            @test !all(isfinite, ldiv!!(zeros(T, n), fac, ones(T, n)))
        end

        copyto!(fac.factors, A_zero)
        fac_z = factorize!!(fac, m, fac.factors)
        @test fac_z.info == 1
        @test returncode(fac_z) === SINGULAR
        if T <: BlasFloat
            @test !all(isfinite, ldiv!!(zeros(T, n), fac_z, ones(T, n)))
        end
    end

    @testset "two equal rows ($T)" for T in ELTYPES
        x = zeros(T, 2)
        for m in (LUFactorization(), QRFactorization())
            rng = Xoshiro(42)
            fac = dense_factor(m, nothing, x, nothing)
            for _ in 1:100
                A = randn(rng, T, 2, 2)
                A[2, :] .= A[1, :]
                copyto!(fac.factors, A)
                fac = factorize!!(fac, m, fac.factors)
                @test all(isfinite, fac.factors)
            end
        end
    end
end

@testset "The size band and conditioned systems (check 5)" begin
    @testset "n = 1 ($T, TF = $TF)" for (T, TF) in DENSE_PRECISION_PAIRS
        rng = Xoshiro(601 + hash((T, TF)))
        a = randn(rng, T)
        iszero(a) && (a = one(T))
        A = fill(a, 1, 1)
        b = [randn(rng, T)]
        iszero(b[1]) && (b[1] = one(T))
        x = zeros(T, 1)
        @test κinf(A) ≈ 1

        for M in (LUFactorization, QRFactorization, SVDFactorization)
            m = make_method(M, TF)
            fac = dense_factor(m, nothing, x, nothing)
            copyto!(fac.factors, A)
            fac = factorize!!(fac, m, fac.factors)
            @test returncode(fac) === SUCCESS
            d = similar(b)
            x_sol = ldiv!!(d, fac, b)
            @test relerr(x_sol, reference(A, b)) <= 4 * epsf(T, TF) * κinf(A)
        end
    end

    @testset "conditioned systems n = $n ($T, TF = $TF)" for n in (4, 16),
        (T, TF) in DENSE_PRECISION_PAIRS

        x = zeros(T, n)
        for (A_s, b_s) in conditioned_systems(700 + n + hash((T, TF)), T, TF, n)
            A = Matrix(A_s)
            b = Vector(b_s)
            xref = reference(A, b)
            bnd = bound(A, T, TF)
            for M in (LUFactorization, QRFactorization, SVDFactorization)
                m = make_method(M, TF)
                fac = dense_factor(m, nothing, x, nothing)
                copyto!(fac.factors, A)
                fac = factorize!!(fac, m, fac.factors)
                @test returncode(fac) === SUCCESS
                d = similar(b)
                x_sol = ldiv!!(d, fac, b)
                @test relerr(x_sol, xref) <= bnd
            end
        end
    end

    @testset "scaled-column same-precision ldiv!! ($T)" for T in ELTYPES
        RT = real(T)
        s = RT === Float32 ? 1.0f20 : 1.0e200
        A_sc = T[T(s) one(T); T(2 * s) T(3)]
        x_expected = T[one(T) / T(s), T(2)]
        b_sc = A_sc * x_expected
        x = zeros(T, 2)
        for m in (LUFactorization(), QRFactorization())
            fac = dense_factor(m, nothing, x, nothing)
            fac = factorize!!(fac, m, A_sc)
            @test returncode(fac) === SUCCESS
            d = ldiv!!(similar(b_sc), fac, b_sc)
            @test isapprox(d, x_expected; rtol = 16 * eps(RT))
        end
    end
end

@testset "The rank-revealing SVD solve (check 5)" begin
    @testset "a consistent rank-deficient system ($T, TF = $TF)" for (T, TF) in DENSE_PRECISION_PAIRS
        n = 16
        r = 5
        m = make_method(SVDFactorization, TF)
        F = factor_eltype(m, T)
        R = real(F)
        ε = eps(R)
        x = zeros(T, n)

        # Standard random rank-5 product B * C' and an equal-row rank-5 product whose
        # smallest positive singular value is near subnormal so a 0 cutoff overflows A * x.
        for variant in (1, 2)
            rng = Xoshiro(42)
            B = R(10) .* randn(rng, T, n, r)
            C = R(10) .* randn(rng, T, n, r)
            if variant == 2
                for i in (r + 1):n
                    B[i, :] .= B[1, :]
                end
                B[r + 1, 1] += T(floatmin(R))
            end
            A = B * C'
            x0 = randn(rng, T, n)
            b = A * x0

            fac = dense_factor(m, nothing, x, nothing)
            copyto!(fac.factors, A)
            fac = factorize!!(fac, m, fac.factors)
            @test fac.info == 0
            @test fac.rank == r
            @test returncode(fac) === SUCCESS

            d = similar(b)
            x_sol = ldiv!!(d, fac, b)
            @test !any(isnan, x_sol)
            @test norm(A * x_sol - b) <= 4 * n * ε * opnorm(A, 2) * norm(x_sol)
            @test norm(x_sol) <= (1 + 4 * n * ε) * norm(x0)
        end
    end

    @testset "the zero matrix ($T)" for T in ELTYPES
        A = zeros(T, 4, 4)
        b = ones(T, 4)
        m = SVDFactorization()
        fac = dense_factor(m, nothing, zeros(T, 4), nothing)
        copyto!(fac.factors, A)
        fac = factorize!!(fac, m, fac.factors)
        @test fac.info == 0
        @test fac.rank == 0
        @test returncode(fac) === SUCCESS
        d = similar(b)
        x_sol = ldiv!!(d, fac, b)
        @test !any(isnan, x_sol)
        @test x_sol == zeros(T, 4)
    end

    @testset "n = 0 ($T)" for T in ELTYPES
        A = zeros(T, 0, 0)
        b = zeros(T, 0)
        m = SVDFactorization()
        fac = dense_factor(m, nothing, zeros(T, 0), nothing)
        fac = factorize!!(fac, m, A)
        @test fac.info == 0
        @test returncode(fac) === SUCCESS
        d = similar(b)
        x_sol = ldiv!!(d, fac, b)
        @test x_sol === d
        @test isempty(x_sol)
    end
end

@testset "No finiteness check on A" begin
    @testset "NaN and ±Inf in A ($T)" for T in ELTYPES
        R = real(T)
        n = 4
        rng = Xoshiro(901 + hash(T))
        A_base = Matrix(random_matrix(rng, T, n, 10.0))
        b = ones(T, n)
        x = zeros(T, n)

        for m in (LUFactorization(), QRFactorization())
            A_nan = copy(A_base)
            A_nan[3, 2] = T(R(NaN))
            fac_nan = dense_factor(m, nothing, x, nothing)
            copyto!(fac_nan.factors, A_nan)
            fac_nan = factorize!!(fac_nan, m, fac_nan.factors)
            d_nan = ldiv!!(similar(b), fac_nan, b)
            @test !all(isfinite, d_nan) || fac_nan.info > 0

            for inf_val in (R(Inf), -R(Inf))
                A_inf = copy(A_base)
                A_inf[1, 1] = T(inf_val)
                fac_inf = dense_factor(m, nothing, x, nothing)
                copyto!(fac_inf.factors, A_inf)
                fac_inf = factorize!!(fac_inf, m, fac_inf.factors)
                # An `Inf` in `J` does not throw; the values of the step are not specified.
                @test (ldiv!!(similar(b), fac_inf, b); true)
                if m isa LUFactorization
                    @test fac_inf.info == 0
                end
            end
        end
    end
end

@testset "the same-type solve scales r by a power of two, $T" for T in REAL_ELTYPES
    @testset "$label, $M" for (label, J, b, xref, with_qr, atol) in extreme_rhs_systems(T),
        M in (SVDFactorization, QRFactorization, LUFactorization)

        M === QRFactorization && !with_qr && continue
        M === LUFactorization && !with_qr && continue
        m = M()
        fac = factorize!!(dense_factor(m, nothing, zeros(T, 4), nothing), m, J)
        d = ldiv!!(similar(b), fac, b)
        @test all(isfinite, d)
        @test relerr(d, xref) <= 100 * eps(T)
        @test all(isapprox.(big.(d), xref; rtol = 100 * eps(T), atol))
        # in place, r === d
        r = copy(b)
        @test ldiv!!(r, fac, r) === r
        @test r == d
    end

    # a solution above floatmax overflows, by design: 2^-(emax + 3) I has the solution 2^(emax + 3)
    @testset "a solution above floatmax overflows, $M" for M in (LUFactorization,
        QRFactorization, SVDFactorization)
        m = M()
        J = ldexp(one(T), -(exponent(floatmax(T)) + 3)) * Matrix{T}(I, 4, 4)
        fac = factorize!!(dense_factor(m, nothing, zeros(T, 4), nothing), m, J)
        @test !any(isfinite, ldiv!!(zeros(T, 4), fac, ones(T, 4)))
    end

    @testset "a zero, non-finite or empty r, $M" for M in (QRFactorization, SVDFactorization)
        m = M()
        fac = factorize!!(
            dense_factor(m, nothing, zeros(T, 4), nothing), m, 2 * Matrix{T}(I, 4, 4))
        @test ldiv!!(ones(T, 4), fac, zeros(T, 4)) == zeros(T, 4)
        for v in (T(Inf), T(NaN))
            @test !all(isfinite, ldiv!!(zeros(T, 4), fac, T[v, 1, 1, 1]))
        end
        fac0 = factorize!!(dense_factor(m, nothing, zeros(T, 0), nothing), m, zeros(T, 0, 0))
        @test isempty(ldiv!!(zeros(T, 0), fac0, zeros(T, 0)))
    end
end

function _ma_alloc(sink::Base.RefValue{Any})
    sink[] = Vector{Float64}(undef, 4)
    return nothing
end

function _ma_spike(calls::Base.RefValue{Int}, sink::Base.RefValue{Any}, spike_at::Int)
    k = calls[] + 1
    calls[] = k
    if k == spike_at
        sink[] = Vector{Float64}(undef, 4)
    end
    return nothing
end

function _ma_kw(sink::Base.RefValue{Any}; alloc::Bool)
    if alloc
        sink[] = Vector{Float64}(undef, 4)
    end
    return nothing
end

function _ma_kw_n(sink::Base.RefValue{Any}; n::Int)
    if n > 0
        sink[] = Vector{Float64}(undef, n)
    end
    return nothing
end

@testset "min_allocated helper" begin
    sink = Ref{Any}(nothing)
    calls = Ref(0)

    # Positive controls with caller-visible escaping heap allocations.
    @test min_allocated(_ma_alloc, sink) > 0
    @test min_allocated(collect, [1.0, 2.0]) > 0

    # Warm-up call runs once before `n` measured readings (default 5, positional `n = 3`).
    calls[] = 0
    @test min_allocated(_ma_spike, calls, sink, 1) == 0
    @test calls[] == 6

    calls[] = 0
    @test min_allocated(3, _ma_spike, calls, sink, 1) == 0
    @test calls[] == 4

    # Interior spike (reading 2 of 5) and final-reading spikes (call `n + 1`).
    calls[] = 0
    @test min_allocated(_ma_spike, calls, sink, 3) == 0

    calls[] = 0
    @test min_allocated(_ma_spike, calls, sink, 6) == 0

    calls[] = 0
    @test min_allocated(3, _ma_spike, calls, sink, 4) == 0

    # Keyword forwarding controls allocation and positional `n` does not collide with `; n`.
    @test min_allocated(_ma_kw, sink; alloc = false) == 0
    @test min_allocated(_ma_kw, sink; alloc = true) > 0
    @test min_allocated(3, _ma_kw, sink; alloc = false) == 0
    @test min_allocated(3, _ma_kw, sink; alloc = true) > 0
    @test min_allocated(3, _ma_kw_n, sink; n = 0) == 0
    @test min_allocated(3, _ma_kw_n, sink; n = 4) > 0
end

@testset "same-type ldiv!! refuses vectors of another length ($T, $A)" for T in ELTYPES,
    A in ARRAY_BACKENDS

    allowscalar(false)
    for M in (LUFactorization, CholeskyFactorization, QRFactorization)
        m = M()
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

    m_qr = QRFactorization()
    fac_rect = factorize!!(
        GeometricSolvers.init_linear(m_qr, nothing, A(zeros(T, 2)), 3), m_qr,
        A(T[4 0; 0 9; 1 1]))
    @test returncode(fac_rect) === SUCCESS
    for k in (0, 1, 2, 4)
        msg_r = Regex("^DimensionMismatch: r has length $k, the factor \\(3, 2\\)")
        @test_throws msg_r ldiv!!(A(ones(T, 2)), fac_rect, A(ones(T, k)))
    end
    for k in (0, 1, 3, 4)
        msg_d = Regex("^DimensionMismatch: d has length $k, the factor \\(3, 2\\)")
        @test_throws msg_d ldiv!!(A(ones(T, k)), fac_rect, A(ones(T, 3)))
    end
end
