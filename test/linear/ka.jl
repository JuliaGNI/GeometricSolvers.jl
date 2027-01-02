using ForwardDiff: ForwardDiff
using GPUArraysCore: AbstractGPUArray, allowscalar
using JLArrays: JLArray, JLMatrix, JLVector
using LinearAlgebra: BlasFloat, Diagonal, I
using Random: Xoshiro
using Test

using GeometricSolvers
using GeometricSolvers: DenseLU, DenseQR, DenseSVD, DeviceLU, DeviceQR, DeviceSVD,
                        LUFactorization, NonlinearProblem, QRFactorization, SVDFactorization
using GeometricSolvers: JACOBI_MAX_SWEEPS, backsolve!, dense_factor, exact_solve,
                        factor_diagnostics, factor_eltype, factorize!!, jacobi_pair,
                        jacobi_rotation, jacobi_tolerance, ldiv!!, returncode
using GeometricSolvers: csr_add!, csr_holds, csr_shift!

include("../helpers/matrix.jl")
include("../helpers/ka_qr.jl")
include("../helpers/ka_lu.jl")
include("../helpers/csr.jl")

const PRECISION_PAIRS = (map(T -> (T, Nothing), ELTYPES)...,
    map(T -> (T, Float32), filter(T -> real(T) === Float64, ELTYPES))...)

allowscalar(false)

function ka_well_conditioned(T::Type, n::Int, seed::Integer = 0x5eed)
    rng = Xoshiro(seed)
    A = randn(rng, T, n, n)
    for i in 1:n
        A[i, i] += T(2 * n)
    end
    b = randn(rng, T, n)
    return A, b
end

function ka_orthonormal_cols(rng, ::Type{T}, n::Int, r::Int) where {T}
    Q = randn(rng, T, n, r)
    for j in 1:r
        for k in 1:(j - 1)
            dot_kj = zero(T)
            for i in 1:n
                dot_kj += conj(Q[i, k]) * Q[i, j]
            end
            for i in 1:n
                Q[i, j] -= dot_kj * Q[i, k]
            end
        end
        nrm2 = zero(real(T))
        for i in 1:n
            nrm2 += abs2(Q[i, j])
        end
        nrm = sqrt(nrm2)
        for i in 1:n
            Q[i, j] /= nrm
        end
    end
    return Q
end

function ka_rank_deficient(seed::Integer, ::Type{T}, n::Int, r::Int) where {T}
    A = zeros(T, n, n)
    r == 0 && return A
    rng = Xoshiro(seed)
    U = ka_orthonormal_cols(rng, T, n, r)
    V = ka_orthonormal_cols(rng, T, n, r)
    for k in 1:r
        σk = T(real(T)(0.5)^(k - 1))
        for j in 1:n
            vjk = σk * conj(V[j, k])
            for i in 1:n
                A[i, j] += U[i, k] * vjk
            end
        end
    end
    return A
end

function effective_factor_eltype(::Type{T}, ::Type{TF}) where {T, TF}
    TF === Nothing && return T
    F = promote_type(Float32, TF)
    return T <: Complex ? Complex{F} : F
end

ka_wide_eltype(::Type{T}) where {T <: Real} = Float64
ka_wide_eltype(::Type{T}) where {T <: Complex} = ComplexF64
ka_integers(::Type{T}, n::Int) where {T} = T[i + j for i in 1:n, j in 1:n]
ka_noop(r, y, p) = nothing

function ka_opnorm_inf(@nospecialize(A::AbstractMatrix))
    n = size(A, 1)
    m = size(A, 2)
    rmax = 0.0
    for i in 1:n
        s = 0.0
        for j in 1:m
            s += Float64(abs(A[i, j]))
        end
        rmax = max(rmax, s)
    end
    return rmax
end

function ka_norm_inf(@nospecialize(v::AbstractVector))
    rmax = 0.0
    for i in eachindex(v)
        rmax = max(rmax, Float64(abs(v[i])))
    end
    return rmax
end

function ka_norm_2(@nospecialize(v::AbstractVector))
    s = 0.0
    for i in eachindex(v)
        s += Float64(abs2(v[i]))
    end
    return sqrt(s)
end

function ka_rel_inf(@nospecialize(x::AbstractVector), @nospecialize(y::AbstractVector))
    num = 0.0
    for i in eachindex(x, y)
        num = max(num, abs(ComplexF64(x[i]) - ComplexF64(y[i])))
    end
    return num / ka_norm_inf(y)
end

function ka_res_norms(
        @nospecialize(A::AbstractMatrix), @nospecialize(x::AbstractVector),
        @nospecialize(b::AbstractVector))
    res_inf = 0.0
    res_2_sq = 0.0
    for i in axes(A, 1)
        s = zero(ComplexF64)
        for j in axes(A, 2)
            s += ComplexF64(A[i, j]) * ComplexF64(x[j])
        end
        ri = abs(s - ComplexF64(b[i]))
        res_inf = max(res_inf, ri)
        res_2_sq += ri * ri
    end
    return res_inf, sqrt(res_2_sq)
end

function ka_svd_orth_and_recon_errs(
        @nospecialize(U::AbstractMatrix), @nospecialize(S::AbstractVector),
        @nospecialize(VT::AbstractMatrix), @nospecialize(A::AbstractMatrix))
    n = size(A, 1)
    err_u = 0.0
    err_vt = 0.0
    err_rec = 0.0
    for i in 1:n
        ru = 0.0
        rvt = 0.0
        rrec = 0.0
        for j in 1:n
            su = zero(ComplexF64)
            svt = zero(ComplexF64)
            srec = zero(ComplexF64)
            for k in 1:n
                su += conj(ComplexF64(U[k, i])) * ComplexF64(U[k, j])
                svt += ComplexF64(VT[i, k]) * conj(ComplexF64(VT[j, k]))
                srec += ComplexF64(U[i, k]) * Float64(S[k]) * ComplexF64(VT[k, j])
            end
            ru += abs(su - (i == j ? 1.0 : 0.0))
            rvt += abs(svt - (i == j ? 1.0 : 0.0))
            rrec += abs(srec - ComplexF64(A[i, j]))
        end
        err_u = max(err_u, ru)
        err_vt = max(err_vt, rvt)
        err_rec = max(err_rec, rrec)
    end
    return err_u, err_vt, err_rec
end

function ka_max_abs_diff(@nospecialize(x::AbstractVector), @nospecialize(y::AbstractVector))
    dmax = 0.0
    for i in eachindex(x, y)
        dmax = max(dmax, abs(ComplexF64(x[i]) - ComplexF64(y[i])))
    end
    return dmax
end

function ka_count_nz(@nospecialize(A::AbstractArray))
    c = 0
    for i in eachindex(A)
        iszero(A[i]) || (c += 1)
    end
    return c
end

function _ka_gauss_solve_and_cond(Ac::Matrix{ComplexF64}, bc::Vector{ComplexF64})
    n = size(Ac, 1)
    anorm = ka_opnorm_inf(Ac)
    aug = zeros(ComplexF64, n, 2 * n + 1)
    for j in 1:n, i in 1:n

        aug[i, j] = Ac[i, j]
    end
    for i in 1:n
        aug[i, n + i] = 1.0 + 0.0im
        aug[i, 2 * n + 1] = bc[i]
    end
    for k in 1:n
        p = k
        amax = abs(aug[k, k])
        for i in (k + 1):n
            ai = abs(aug[i, k])
            if ai > amax
                amax = ai
                p = i
            end
        end
        if p != k
            for j in k:(2 * n + 1)
                aug[k, j], aug[p, j] = aug[p, j], aug[k, j]
            end
        end
        piv_inv = inv(aug[k, k])
        for j in k:(2 * n + 1)
            aug[k, j] *= piv_inv
        end
        for i in 1:n
            i == k && continue
            f = aug[i, k]
            iszero(f) && continue
            for j in k:(2 * n + 1)
                aug[i, j] -= f * aug[k, j]
            end
        end
    end
    x_ref = Vector{ComplexF64}(undef, n)
    Ainv = Matrix{ComplexF64}(undef, n, n)
    for i in 1:n
        x_ref[i] = aug[i, 2 * n + 1]
        for j in 1:n
            Ainv[i, j] = aug[i, n + j]
        end
    end
    return x_ref, anorm * ka_opnorm_inf(Ainv), anorm
end

function _ka_svd_ref_f64(Ar::Matrix{Float64})
    x0 = zeros(Float64, size(Ar, 1))
    prob = NonlinearProblem(x0, ka_noop)
    fac = dense_factor(SVDFactorization(), prob, x0, nothing)
    copyto!(fac.factors, Ar)
    fac = factorize!!(fac, SVDFactorization(), fac.factors)
    return fac.S
end

function ka_ref_solve_and_cond(
        @nospecialize(A::AbstractMatrix), @nospecialize(b::AbstractVector))
    n = size(A, 1)
    Ac = Matrix{ComplexF64}(undef, n, n)
    bc = Vector{ComplexF64}(undef, n)
    for j in 1:n
        bc[j] = ComplexF64(b[j])
        for i in 1:n
            Ac[i, j] = ComplexF64(A[i, j])
        end
    end
    return _ka_gauss_solve_and_cond(Ac, bc)
end

function ka_ref_solve_cond_svd(
        @nospecialize(A::AbstractMatrix), @nospecialize(b::AbstractVector))
    n = size(A, 1)
    x_ref, κ, anorm = ka_ref_solve_and_cond(A, b)
    S_ref = if eltype(A) <: Real
        Ar = Matrix{Float64}(undef, n, n)
        for j in 1:n, i in 1:n

            Ar[i, j] = Float64(A[i, j])
        end
        _ka_svd_ref_f64(Ar)
    else
        Ar2 = Matrix{Float64}(undef, 2 * n, 2 * n)
        for j in 1:n, i in 1:n

            z = ComplexF64(A[i, j])
            Ar2[i, j] = real(z)
            Ar2[i, n + j] = -imag(z)
            Ar2[n + i, j] = imag(z)
            Ar2[n + i, n + j] = real(z)
        end
        S2 = _ka_svd_ref_f64(Ar2)
        Float64[S2[2 * k - 1] for k in 1:n]
    end
    return x_ref, κ, anorm, S_ref
end

function ka_check_inferred_and_scaled(m, prob_dev, x_dev, A_dev, b_dev)
    fac = @inferred dense_factor(m, prob_dev, x_dev, nothing)
    fac = @inferred factorize!!(fac, m, A_dev)
    @test fac.info == 0
    d = @inferred ldiv!!(similar(x_dev), fac, b_dev)
    d_h = Array(d)
    @test all(isfinite, d_h)
    e_sc = fac.scale_exponent + 3
    fac_sc = fac isa DeviceLU ?
             DeviceLU(fac.factors, fac.ipiv, fac.rhs, fac.info, e_sc, fac.status) :
             fac isa DeviceQR ?
             DeviceQR(
        fac.factors, fac.τ, fac.tfactor, fac.rhs, fac.info, e_sc, fac.status) :
             DeviceSVD(fac.factors, fac.U, fac.S, fac.VT, fac.V, fac.σ̂, fac.flag,
        fac.tmp, fac.rhs, fac.info, fac.rank, e_sc)
    d_sc = ldiv!!(similar(x_dev), fac_sc, b_dev)
    @test ka_rel_inf(Array(d_sc), Float64[x / 8.0 for x in d_h]) <= 8 * eps(Float64)
end

@testset "base premise extension to JLArray" begin
    A_cpu = [2.0 1.0; 1.0 3.0]
    b_cpu = [5.0, 7.0]
    x_ref, _, _ = ka_ref_solve_and_cond(A_cpu, b_cpu)

    x_h0 = zeros(Float64, 2)
    prob_h = NonlinearProblem(x_h0, ka_noop)
    fac_h = dense_factor(SVDFactorization(), prob_h, x_h0, nothing)
    copyto!(fac_h.factors, A_cpu)
    fac_h = factorize!!(fac_h, SVDFactorization(), fac_h.factors)
    @test fac_h.info == 0
    @test returncode(fac_h) === SUCCESS
    d_h = ldiv!!(similar(x_h0), fac_h, copy(b_cpu))
    @test ka_rel_inf(d_h, x_ref) <= 64 * eps(Float64)
    fill!(fac_h.factors, 0.0)
    fac_hz = factorize!!(fac_h, SVDFactorization(), fac_h.factors)
    @test fac_hz.info == 0
    @test returncode(fac_hz) === SUCCESS
    @test all(iszero, ldiv!!(similar(x_h0), fac_hz, copy(b_cpu)))

    for m in (LUFactorization(), QRFactorization(), SVDFactorization())
        x = JLArray(zeros(Float64, 2))
        b = JLArray(copy(b_cpu))
        prob = NonlinearProblem(x, ka_noop)
        fac = dense_factor(m, prob, x, nothing)
        copyto!(fac.factors, JLArray(A_cpu))
        fac = factorize!!(fac, m, fac.factors)
        @test fac.info == 0
        @test returncode(fac) === SUCCESS
        d = ldiv!!(similar(x), fac, b)
        @test d isa JLVector{Float64}
        @test ka_rel_inf(Array(d), x_ref) <= 64 * eps(Float64)

        fac_z = dense_factor(m, prob, x, nothing)
        fill!(fac_z.factors, 0.0)
        fac_z = factorize!!(fac_z, m, fac_z.factors)
        if m isa SVDFactorization
            @test fac_z.info == 0
            @test returncode(fac_z) === SUCCESS
            @test all(iszero, Array(fac_z.S))
            @test all(iszero, Array(fac_z.U))
            @test Array(fac_z.VT) == Matrix{Float64}(I, 2, 2)
            d_z = ldiv!!(similar(x), fac_z, b)
            @test all(iszero, Array(d_z))
        else
            @test fac_z.info > 0
            @test returncode(fac_z) === SINGULAR
            @test all(isfinite, Array(fac_z.factors))
        end
    end

    @test JACOBI_MAX_SWEEPS == 30
    @test jacobi_tolerance(16, Float64) == 4.0 * eps(Float64)
    c_rot, s_rot = jacobi_rotation(1.0, 1.0, 1.0)
    @test abs(c_rot - inv(sqrt(2.0))) <= 4 * eps(Float64)
    @test abs(s_rot - inv(sqrt(2.0))) <= 4 * eps(Float64)
    @test minmax(jacobi_pair(4, 0, 0)...) == (1, 4)
end

@testset "KA device LU, QR, and SVD agree with CPU solves on JLArray" begin
    @testset "n = $n" for n in (1, 16)
        for (T, TF) in PRECISION_PAIRS
            A_cpu, b_cpu = ka_well_conditioned(T, n)
            x_ref, κ, anorm_inf, S_ref = ka_ref_solve_cond_svd(A_cpu, b_cpu)
            @test κ <= 10.0

            for M in (LUFactorization, QRFactorization, SVDFactorization)
                m = TF === Nothing ? M() : M(TF)
                TF_eff = effective_factor_eltype(T, TF)
                eps_eff = Float64(eps(real(TF_eff)))

                # Device solve on JLArray (in-place J === fac.factors when TF === Nothing)
                x_dev = JLArray(zeros(T, n))
                b_dev = JLArray(copy(b_cpu))
                prob_dev = NonlinearProblem(x_dev, ka_noop)
                fac_dev = dense_factor(m, prob_dev, x_dev, nothing)
                if TF === Nothing
                    copyto!(fac_dev.factors, JLArray(A_cpu))
                    fac_dev = factorize!!(fac_dev, m, fac_dev.factors)
                else
                    fac_dev = factorize!!(fac_dev, m, JLArray(A_cpu))
                end
                d_dev = ldiv!!(similar(x_dev), fac_dev, b_dev)
                @test fac_dev.info == 0
                @test returncode(fac_dev) === SUCCESS
                @test d_dev isa JLVector{T}

                x_h = Array(d_dev)
                res_inf, res_2 = ka_res_norms(A_cpu, x_h, b_cpu)

                if fac_dev isa DeviceSVD
                    @test size(fac_dev.V) == (n, n)
                    @test eltype(fac_dev.V) === TF_eff
                    @test length(fac_dev.flag) == 1
                    @test eltype(fac_dev.flag) === Int32
                    @test length(fac_dev.σ̂) == n
                    @test eltype(fac_dev.σ̂) === real(TF_eff)
                    S_h = Array(fac_dev.S)
                    @test issorted(S_h; rev = true)
                    @test issorted(Array(fac_dev.σ̂); rev = true)
                    σ1 = S_ref[1]
                    @test ka_max_abs_diff(S_h, S_ref) <= 8 * n * eps_eff * σ1
                    bwd2 = res_2 / (σ1 * ka_norm_2(x_h))
                    @test bwd2 <= 4 * n * eps_eff
                end

                if TF === Nothing
                    bwd = res_inf / (anorm_inf * ka_norm_inf(x_h))
                    @test bwd <= 4 * n * eps_eff
                end

                @test ka_rel_inf(x_h, x_ref) <= 8 * n * eps_eff * κ

                # Out-of-place J !== fac_dev.factors also copies and factors cleanly
                if TF === Nothing && n == 1
                    J_ext = JLArray(copy(A_cpu))
                    fill!(fac_dev.factors, zero(T))
                    fac_dev = factorize!!(fac_dev, m, J_ext)
                    @test fac_dev.info == 0
                    d_ext = ldiv!!(similar(x_dev), fac_dev, b_dev)
                    @test Array(d_ext) == x_h
                end
            end
        end
    end

    @testset "scaled mixed-precision solves on JLArray" begin
        f64_types = filter(T -> real(T) === Float64, ELTYPES)
        scales = ((1e-40, 1e-40), (1e39, 1e39))
        n = 8
        for T in f64_types
            A0, b0 = ka_well_conditioned(T, n)
            x0_ref, κ, _ = ka_ref_solve_and_cond(A0, b0)
            for M in (LUFactorization, QRFactorization, SVDFactorization)
                for (sA, sb) in scales
                    m = M(Float32)
                    A_cpu = T[T(sA) * A0[i, j] for i in 1:n, j in 1:n]
                    b_cpu = T[T(sb) * b0[i] for i in 1:n]
                    x_ref = [(sb / sA) * x0_ref[i] for i in 1:n]

                    x_dev = JLArray(zeros(T, n))
                    b_dev = JLArray(copy(b_cpu))
                    prob_dev = NonlinearProblem(x_dev, ka_noop)
                    fac_dev = dense_factor(m, prob_dev, x_dev, nothing)
                    fac_dev = factorize!!(fac_dev, m, JLArray(A_cpu))
                    @test fac_dev.info == 0
                    @test fac_dev.scale_exponent != 0

                    d_dev = ldiv!!(similar(x_dev), fac_dev, b_dev)
                    x_h = Array(d_dev)
                    @test all(isfinite, x_h)
                    @test ka_rel_inf(x_h, x_ref) <= 8 * n * Float64(eps(Float32)) * κ
                end
            end
        end
    end
end

@testset "disambiguation and scalar-indexing absence on JLArray" begin
    @testset "dispatch to src/linear/ka/ for T = $T" for T in ELTYPES
        x = JLArray(zeros(T, 4))
        prob = NonlinearProblem(x, ka_noop)

        fac_lu = dense_factor(LUFactorization(), prob, x, nothing)
        @test fac_lu isa DeviceLU
        lu_sig = (typeof(fac_lu), LUFactorization{Nothing}, JLMatrix{T})
        m_lu_fac = which(factorize!!, lu_sig)
        m_lu_bs = which(backsolve!, (typeof(fac_lu), JLVector{T}))
        @test endswith(replace(String(m_lu_fac.file), '\\' => '/'), "src/linear/ka/lu.jl")
        @test endswith(replace(String(m_lu_bs.file), '\\' => '/'), "src/linear/ka/lu.jl")

        fac_qr = dense_factor(QRFactorization(), prob, x, nothing)
        @test fac_qr isa DeviceQR
        qr_sig = (typeof(fac_qr), QRFactorization{Nothing}, JLMatrix{T})
        m_qr_fac = which(factorize!!, qr_sig)
        m_qr_bs = which(backsolve!, (typeof(fac_qr), JLVector{T}))
        @test endswith(replace(String(m_qr_fac.file), '\\' => '/'), "src/linear/ka/qr.jl")
        @test endswith(replace(String(m_qr_bs.file), '\\' => '/'), "src/linear/ka/qr.jl")

        fac_svd = dense_factor(SVDFactorization(), prob, x, nothing)
        @test fac_svd isa DeviceSVD
        @test size(fac_svd.V) == (4, 4)
        @test eltype(fac_svd.V) === T
        @test length(fac_svd.flag) == 1
        @test eltype(fac_svd.flag) === Int32
        @test length(fac_svd.σ̂) == 4
        @test eltype(fac_svd.σ̂) === real(T)
        svd_sig = (typeof(fac_svd), SVDFactorization{Nothing}, JLMatrix{T})
        m_svd_fac = which(factorize!!, svd_sig)
        m_svd_bs = which(backsolve!, (typeof(fac_svd), JLVector{T}))
        @test endswith(replace(String(m_svd_fac.file), '\\' => '/'), "src/linear/ka/svd.jl")
        @test endswith(replace(String(m_svd_bs.file), '\\' => '/'), "src/linear/ka/svd.jl")
    end

    @testset "non-BLAS element type Float16 solves through src/linear/ka/{lu,qr}.jl" begin
        T = Float16
        n = 4
        A_cpu, b_cpu = ka_well_conditioned(T, n)
        x_ref, κ, _ = ka_ref_solve_and_cond(A_cpu, b_cpu)
        for (M, file) in ((LUFactorization, "src/linear/ka/lu.jl"),
            (QRFactorization, "src/linear/ka/qr.jl"))
            m = M()
            x = JLArray(zeros(T, n))
            prob = NonlinearProblem(x, ka_noop)
            fac = factorize!!(dense_factor(m, prob, x, nothing), m, JLArray(A_cpu))
            @test fac.info == 0
            m_bs = which(backsolve!, (typeof(fac), JLVector{T}))
            @test endswith(replace(String(m_bs.file), '\\' => '/'), file)
            d = ldiv!!(similar(x), fac, JLArray(b_cpu))
            @test d isa JLVector{T}
            @test ka_rel_inf(Array(d), x_ref) <= 8 * n * Float64(eps(T)) * κ
        end
    end

    # JET.@test_opt on dense_factor, factorize!!, and ldiv!! is in test/linear/ka_large.jl (slow group)
    @testset "no scalar indexing and type inference in dense_factor, factorize!!, ldiv!!" begin
        T = Float64
        A_cpu, b_cpu = ka_well_conditioned(T, 6)
        x_dev = JLArray(zeros(T, 6))
        A_dev = JLArray(A_cpu)
        b_dev = JLArray(copy(b_cpu))
        prob_dev = NonlinearProblem(x_dev, ka_noop)
        ka_check_inferred_and_scaled(LUFactorization(), prob_dev, x_dev, A_dev, b_dev)
        ka_check_inferred_and_scaled(QRFactorization(), prob_dev, x_dev, A_dev, b_dev)
        ka_check_inferred_and_scaled(SVDFactorization(), prob_dev, x_dev, A_dev, b_dev)
    end
end

@testset "pivot search and overflow-safe scaling on JLArray" begin
    @testset "tiny diagonal requiring row exchange in every column, T = $T" for T in ELTYPES
        n = 6
        RT = real(T)
        tiny = eps(RT)^2
        # Permutation matrix shifted by 1 with tiny diagonal entries
        A_cpu = zeros(T, n, n)
        for k in 1:n
            A_cpu[k, k] = T(tiny)
            row = k < n ? k + 1 : 1
            A_cpu[row, k] = T(2) + T(k) / T(n)
        end
        b_cpu = T[T(k) for k in 1:n]
        x_ref, κ, _ = ka_ref_solve_and_cond(A_cpu, b_cpu)

        for m in (LUFactorization(), QRFactorization())
            x_dev = JLArray(zeros(T, n))
            prob = NonlinearProblem(x_dev, ka_noop)
            fac = dense_factor(m, prob, x_dev, nothing)
            copyto!(fac.factors, JLArray(A_cpu))
            fac = factorize!!(fac, m, fac.factors)
            @test fac.info == 0
            d = ldiv!!(similar(x_dev), fac, JLArray(b_cpu))
            @test ka_rel_inf(Array(d), x_ref) <= 8 * n * Float64(eps(RT)) * κ
        end
    end

    @testset "purely imaginary and imaginary-dominant pivots via abs1" begin
        for T in filter(T -> T <: Complex, ELTYPES)
            RT = real(T)
            n = 4
            A_real, b_real = ka_well_conditioned(RT, n)
            A_real[1, 1] = zero(RT)
            A_real[2, 1] = RT(4)
            A_imag = T[T(zero(RT), A_real[i, j]) for i in 1:n, j in 1:n]
            b_imag = T[T(b_real[i], b_real[n - i + 1]) for i in 1:n]

            # Second matrix where |Re(A[1,1])| > |Re(A[2,1])| == 0 but |A[2,1]| == 4 >> |A[1,1]|
            A_dom = copy(A_imag)
            A_dom[1, 1] = T(eps(RT), zero(RT))
            A_dom[2, 1] = T(zero(RT), RT(4))

            for A_cpu in (A_imag, A_dom)
                x_ref, κ, _ = ka_ref_solve_and_cond(A_cpu, b_imag)
                for m in (LUFactorization(), QRFactorization())
                    x_dev = JLArray(zeros(T, n))
                    prob = NonlinearProblem(x_dev, ka_noop)
                    fac = dense_factor(m, prob, x_dev, nothing)
                    copyto!(fac.factors, JLArray(A_cpu))
                    fac = factorize!!(fac, m, fac.factors)
                    @test fac.info == 0
                    d = ldiv!!(similar(x_dev), fac, JLArray(b_imag))
                    @test ka_rel_inf(Array(d), x_ref) <= 8 * n * Float64(eps(RT)) * κ
                end
            end
        end
    end

    @testset "overflow-safe column scaling in QR and multiplier in LU, T = $T" for T in ELTYPES
        RT = real(T)
        W = ka_wide_eltype(T)
        n = 4
        A0, b0 = ka_well_conditioned(T, n)
        big_col = RT === Float32 ? RT(1.0f20) : RT(1e200)
        A_col = copy(A0)
        for i in 1:n
            A_col[i, 1] *= T(big_col)
        end
        b_col = copy(b0)
        x0_ref, κ, _ = ka_ref_solve_and_cond(A0, b_col)
        x_ref_1 = x0_ref[1] / Float64(big_col)
        x_ref_rest = x0_ref[2:end]

        for m in (LUFactorization(), QRFactorization())
            x_dev = JLArray(zeros(T, n))
            prob = NonlinearProblem(x_dev, ka_noop)
            fac = dense_factor(m, prob, x_dev, nothing)
            copyto!(fac.factors, JLArray(A_col))
            fac = factorize!!(fac, m, fac.factors)
            @test fac.info == 0
            @test all(isfinite, Array(fac.factors))
            if m isa QRFactorization
                @test all(isfinite, Array(fac.τ))
            end
            d = ldiv!!(similar(x_dev), fac, JLArray(b_col))
            x_h = Array(d)
            @test all(isfinite, x_h)
            err_col1 = abs(W(x_h[1]) - x_ref_1) / abs(x_ref_1)
            err_rest = ka_rel_inf(x_h[2:end], x_ref_rest)
            @test err_col1 <= 16 * n * Float64(eps(RT)) * κ
            @test err_rest <= 16 * n * Float64(eps(RT)) * κ
        end

        # Near-floatmax (0.6 * floatmax(RT)) reflector, trailing apply, and solve without intermediate overflow
        s_hi = RT(0.6) * floatmax(RT)
        for (A_hi, x_hi) in (
            (T[T(s_hi) zero(T); zero(T) T(s_hi)], T[one(T), one(T)]),
            (T[T(s_hi) T(s_hi); zero(T) T(s_hi)], T[one(T), zero(T)]),
            (T[T(s_hi) zero(T); T(s_hi) T(s_hi)], T[one(T), zero(T)]),
            (T[T(s_hi) zero(T); T(s_hi) T(s_hi)], T[T(RT(0.5)), T(RT(0.5))])
        )
            b_hi = T[A_hi[1, 1] * x_hi[1] + A_hi[1, 2] * x_hi[2],
                A_hi[2, 1] * x_hi[1] + A_hi[2, 2] * x_hi[2]]
            for m in (LUFactorization(), QRFactorization())
                x2 = JLArray(zeros(T, 2))
                prob2 = NonlinearProblem(x2, ka_noop)
                fac_hi = dense_factor(m, prob2, x2, nothing)
                fac_hi = factorize!!(fac_hi, m, JLArray(A_hi))
                @test returncode(fac_hi) === SUCCESS
                @test all(isfinite, Array(fac_hi.factors))
                if m isa QRFactorization
                    @test all(isfinite, Array(fac_hi.τ))
                end
                d_hi = ldiv!!(similar(x2), fac_hi, JLArray(b_hi))
                @test all(isfinite, Array(d_hi))
                @test ka_rel_inf(Array(d_hi), x_hi) <= sqrt(Float64(eps(RT)))
            end
        end

        # Complex overflow-safe multiplier in LU when pivot and subdiagonal are near floatmax
        if T <: Complex
            big_val = floatmax(RT) / RT(8)
            a11 = T(big_val, big_val)
            a12 = T(big_val / RT(2), -big_val / RT(4))
            a21 = T(big_val / RT(2), big_val / RT(2))
            a22 = T(big_val, big_val / RT(2))
            A_big = T[a11 a12; a21 a22]
            b_big = T[T(big_val, zero(RT)), T(zero(RT), big_val)]
            A_unit = W[W(1, 1) W(0.5, -0.25); W(0.5, 0.5) W(1, 0.5)]
            b_unit = W[W(1, 0), W(0, 1)]
            x_ref, _, _ = ka_ref_solve_and_cond(A_unit, b_unit)
            x_dev = JLArray(zeros(T, 2))
            prob = NonlinearProblem(x_dev, ka_noop)
            fac = dense_factor(LUFactorization(), prob, x_dev, nothing)
            copyto!(fac.factors, JLArray(A_big))
            fac = factorize!!(fac, LUFactorization(), fac.factors)
            @test fac.info == 0
            @test all(isfinite, Array(fac.factors))
            d = copy(JLArray(b_big))
            backsolve!(fac, d)
            @test all(isfinite, Array(d))
            @test ka_rel_inf(Array(d), x_ref) <= 32 * Float64(eps(RT))
        end
    end

    @testset "pivot_last_row at n = $n" for n in (17, 64)
        for T in REAL_ELTYPES
            A_cpu = Matrix{T}(I, n, n)
            A_cpu[1, 1] = eps(T)
            A_cpu[n, 1] = T(10)
            A_cpu[1, n] = T(2)
            A_cpu[n, 2] = T(3)
            b_cpu = T[T(i) for i in 1:n]
            x_ref, κ, _ = ka_ref_solve_and_cond(A_cpu, b_cpu)

            x_dev = JLArray(zeros(T, n))
            prob = NonlinearProblem(x_dev, ka_noop)
            m = LUFactorization()
            fac = dense_factor(m, prob, x_dev, nothing)
            fac = factorize!!(fac, m, JLArray(A_cpu))
            @test fac.info == 0
            @test Array(fac.ipiv)[1] == Int32(n)
            d = ldiv!!(similar(x_dev), fac, JLArray(b_cpu))
            @test ka_rel_inf(Array(d), x_ref) <= 8 * n * Float64(eps(T)) * κ
        end
    end

    @testset "workgroup pivot reduction tie-breaking prefers smaller row index" begin
        for (n, r1, r2) in ((16, 2, 5), (260, 2, 258))
            A_cpu = Matrix{Float64}(I, n, n)
            A_cpu[1, 1] = 0.5
            A_cpu[r1, 1] = 4.0
            A_cpu[r2, 1] = -4.0
            x_dev = JLArray(zeros(Float64, n))
            prob = NonlinearProblem(x_dev, ka_noop)
            m = LUFactorization()
            fac = dense_factor(m, prob, x_dev, nothing)
            fac = factorize!!(fac, m, JLArray(A_cpu))
            @test fac.info == 0
            @test Array(fac.ipiv)[1] == Int32(r1)
        end
    end
end

@testset "singular and non-finite inputs on JLArray: $T" for T in ELTYPES
    for M in (LUFactorization, QRFactorization)
        RT = real(T)
        m = M()

        # (a) n x n zero matrix -> info == 1 and finite factors
        n = 4
        x_dev = JLArray(zeros(T, n))
        prob = NonlinearProblem(x_dev, ka_noop)
        fac_zero = dense_factor(m, prob, x_dev, nothing)
        fill!(fac_zero.factors, zero(T))
        fac_zero = factorize!!(fac_zero, m, fac_zero.factors)
        @test fac_zero.info == 1
        @test returncode(fac_zero) === SINGULAR
        @test all(isfinite, Array(fac_zero.factors))

        # (b) Exact zero column k = 2 (and k = 3 also zero so first zero is 2, not 3)
        A_col2 = Matrix{T}(I, n, n)
        A_col2[:, 2] .= zero(T)
        A_col2[:, 3] .= zero(T)
        fac_col2 = dense_factor(m, prob, x_dev, nothing)
        copyto!(fac_col2.factors, JLArray(A_col2))
        fac_col2 = factorize!!(fac_col2, m, fac_col2.factors)
        @test fac_col2.info == 2
        @test all(isfinite, Array(fac_col2.factors))

        # (b2) Zero column k = 2 followed by nonzero columns 3 and 4 -> info stays 2
        A_col2_nz = Matrix{T}(I, n, n)
        A_col2_nz[:, 2] .= zero(T)
        fac_col2_nz = dense_factor(m, prob, x_dev, nothing)
        copyto!(fac_col2_nz.factors, JLArray(A_col2_nz))
        fac_col2_nz = factorize!!(fac_col2_nz, m, fac_col2_nz.factors)
        @test fac_col2_nz.info == 2
        @test all(isfinite, Array(fac_col2_nz.factors))

        # (c) 2 x 2 matrix with two equal rows (scaled and random draws) -> info == 2 for LU
        x2 = JLArray(zeros(T, 2))
        prob2 = NonlinearProblem(x2, ka_noop)
        for scale in (one(RT), floatmax(RT) / RT(8))
            A_eq = T[T(scale) T(2 * scale); T(scale) T(2 * scale)]
            fac_eq = dense_factor(m, prob2, x2, nothing)
            copyto!(fac_eq.factors, JLArray(A_eq))
            fac_eq = factorize!!(fac_eq, m, fac_eq.factors)
            if M === LUFactorization
                @test fac_eq.info == 2
                @test returncode(fac_eq) === SINGULAR
            end
            @test all(isfinite, Array(fac_eq.factors))
        end
        rng_eq = Xoshiro(42)
        for _ in 1:3
            r_eq = randn(rng_eq, T, 2)
            A_eq = T[r_eq[1] r_eq[2]; r_eq[1] r_eq[2]]
            fac_eq = dense_factor(m, prob2, x2, nothing)
            copyto!(fac_eq.factors, JLArray(A_eq))
            fac_eq = factorize!!(fac_eq, m, fac_eq.factors)
            if M === LUFactorization
                @test fac_eq.info == 2
                @test returncode(fac_eq) === SINGULAR
            end
            @test all(isfinite, Array(fac_eq.factors))
        end

        # (d) Non-finite inputs (NaN and Inf) do not throw
        for bad_val in (RT(NaN), RT(Inf))
            A_bad = Matrix{T}(I, n, n)
            A_bad[2, 2] = T(bad_val)
            fac_bad = dense_factor(m, prob, x_dev, nothing)
            copyto!(fac_bad.factors, JLArray(A_bad))
            fac_bad = factorize!!(fac_bad, m, fac_bad.factors)
            d_bad = ldiv!!(similar(x_dev), fac_bad, JLArray(ones(T, n)))
            @test d_bad isa JLVector{T}
        end

        # (e) 0 x 0 empty system does not launch a 0-range kernel or throw
        x0 = JLArray(zeros(T, 0))
        prob0 = NonlinearProblem(x0, ka_noop)
        fac0 = dense_factor(m, prob0, x0, nothing)
        fac0 = factorize!!(fac0, m, fac0.factors)
        @test fac0.info == 0
        d0 = ldiv!!(similar(x0), fac0, JLArray(zeros(T, 0)))
        @test length(d0) == 0
    end
end

@testset "Check 1: Jacobi round-robin schedule coverage and disjointness" begin
    for n in (1, 2, 3, 4, 5, 6, 15, 16)
        m = iseven(n) ? n : n + 1
        pair_counts = zeros(Int, n, n)
        for r in 0:(m - 2)
            round_counts = zeros(Int, n)
            for k in 0:(m ÷ 2 - 1)
                p0, q0 = jacobi_pair(n, r, k)
                p, q = ifelse(p0 < q0, (p0, q0), (q0, p0))
                if q <= n
                    @test 1 <= p < q <= n
                    round_counts[p] += 1
                    round_counts[q] += 1
                    pair_counts[p, q] += 1
                end
            end
            @test maximum(round_counts; init = 0) <= 1
        end
        @test sum(pair_counts) == n * (n - 1) ÷ 2
        for p in 1:n, q in (p + 1):n

            @test pair_counts[p, q] == 1
        end
    end
end

@testset "Check 2: no race across columns and bit-identical repeated runs on JLArray" begin
    for n in (15, 16), T in ELTYPES

        RT = real(T)
        A_cpu, b_cpu = ka_well_conditioned(T, n, 0x1234 + n)
        m = SVDFactorization()

        x1 = JLArray(zeros(T, n))
        prob1 = NonlinearProblem(x1, ka_noop)
        fac1 = dense_factor(m, prob1, x1, nothing)
        copyto!(fac1.factors, JLArray(A_cpu))
        fac1 = factorize!!(fac1, m, fac1.factors)
        d1 = ldiv!!(similar(x1), fac1, JLArray(b_cpu))

        x2 = JLArray(zeros(T, n))
        prob2 = NonlinearProblem(x2, ka_noop)
        fac2 = dense_factor(m, prob2, x2, nothing)
        copyto!(fac2.factors, JLArray(A_cpu))
        fac2 = factorize!!(fac2, m, fac2.factors)
        d2 = ldiv!!(similar(x2), fac2, JLArray(b_cpu))

        @test fac1.info == 0
        @test fac2.info == 0
        @test Array(fac1.U) == Array(fac2.U)
        @test Array(fac1.S) == Array(fac2.S)
        @test Array(fac1.VT) == Array(fac2.VT)
        @test Array(fac1.V) == Array(fac2.V)
        @test Array(fac1.σ̂) == Array(fac2.σ̂)
        @test Array(d1) == Array(d2)

        err_u, err_vt, err_rec = ka_svd_orth_and_recon_errs(
            Array(fac1.U), Array(fac1.S), Array(fac1.VT), A_cpu)
        @test err_u <= 8 * n * eps(RT)
        @test err_vt <= 8 * n * eps(RT)
        @test err_rec <= 8 * n * eps(RT) * ka_opnorm_inf(A_cpu)
    end

    @testset "equal-column-norm rotation (alpha == beta) on JLArray, T = $T" for T in ELTYPES
        RT = real(T)
        m = SVDFactorization()
        for A_eqnorm in (
            T[2 1; 1 2],
            T[2 -1; -1 2]
        )
            n = size(A_eqnorm, 1)
            b_eq = T[T(i) for i in 1:n]
            x_ref, _, _ = ka_ref_solve_and_cond(A_eqnorm, b_eq)
            x_dev = JLArray(zeros(T, n))
            prob = NonlinearProblem(x_dev, ka_noop)
            fac = dense_factor(m, prob, x_dev, nothing)
            fac = factorize!!(fac, m, JLArray(A_eqnorm))
            @test fac.info == 0
            err_u, _, _ = ka_svd_orth_and_recon_errs(
                Array(fac.U), Array(fac.S), Array(fac.VT), A_eqnorm)
            @test err_u <= 8 * n * eps(RT)
            d = ldiv!!(similar(x_dev), fac, JLArray(b_eq))
            @test ka_rel_inf(Array(d), x_ref) <= 8 * n * Float64(eps(RT))
        end
    end
end

@testset "Check 4: SVD subnormal prescaling and rank-deficient termination traps on JLArray" begin
    @testset "4(a) subnormal ldexp prescaling matches integer matrix bit for bit" begin
        for (T, TF) in PRECISION_PAIRS
            n = 4
            m = TF === Nothing ? SVDFactorization() : SVDFactorization(TF)
            F = effective_factor_eltype(T, TF)
            R = real(F)
            E = exponent(floatmin(R)) - 8
            B_cpu = ka_integers(T, n)
            A_cpu = T[T(ldexp(one(R), E)) * B_cpu[i, j] for i in 1:n, j in 1:n]
            @test ka_opnorm_inf(A_cpu) / n < Float64(floatmin(R))

            x_dev = JLArray(zeros(T, n))
            prob = NonlinearProblem(x_dev, ka_noop)
            fac = factorize!!(dense_factor(m, prob, x_dev, nothing), m, JLArray(A_cpu))
            fac_ref = factorize!!(dense_factor(m, prob, x_dev, nothing), m, JLArray(B_cpu))

            @test fac.info == 0
            @test all(isfinite, Array(fac.U))
            @test all(isfinite, Array(fac.VT))
            @test all(isfinite, Array(fac.S))
            @test Array(fac.U) == Array(fac_ref.U)
            @test Array(fac.VT) == Array(fac_ref.VT)
            S_ref = Array(fac_ref.S)
            @test Array(fac.S) == R[ldexp(S_ref[i], E) for i in 1:n]
        end
    end

    @testset "4(b) singular value above floatmax(R) leaves solve finite via σ̂" begin
        for (T, TF) in PRECISION_PAIRS
            n = 4
            m = TF === Nothing ? SVDFactorization() : SVDFactorization(TF)
            F = effective_factor_eltype(T, TF)
            R = real(F)
            s_half = R(0.5) * floatmax(R)
            s_eighth = R(0.125) * floatmax(R)
            s_quarter = R(0.25) * floatmax(R)
            A_cpu = T[i == j ? T(s_half + s_eighth) : T(s_half) for i in 1:n, j in 1:n]
            b_cpu = fill(T(s_quarter), n)
            # Closed-form solution for (s_half * ones(n, n) + s_eighth * I) * x = s_quarter * ones(n)
            x_ref = fill(2.0 / (4 * n + 1), n)
            κ = Float64(4 * n + 1)

            x_dev = JLArray(zeros(T, n))
            prob = NonlinearProblem(x_dev, ka_noop)
            fac = factorize!!(dense_factor(m, prob, x_dev, nothing), m, JLArray(A_cpu))
            @test fac.info == 0
            @test returncode(fac) === SUCCESS
            @test !isfinite(Array(fac.S)[1])
            @test all(isfinite, Array(fac.σ̂))

            d = ldiv!!(similar(x_dev), fac, JLArray(b_cpu))
            x_h = Array(d)
            @test all(isfinite, x_h)
            @test ka_rel_inf(x_h, x_ref) <= 8 * n * Float64(eps(R)) * κ
        end
    end

    @testset "4(c) rank-deficient matrices terminate with exact rank and minimum-norm step" begin
        for (T, TF) in PRECISION_PAIRS, r in (5, 1, 0)

            n = 16
            m = TF === Nothing ? SVDFactorization() : SVDFactorization(TF)
            F = effective_factor_eltype(T, TF)
            R = real(F)
            tol = jacobi_tolerance(n, R)
            A_cpu = ka_rank_deficient(100r + n, T, n, r)

            x_dev = JLArray(zeros(T, n))
            prob = NonlinearProblem(x_dev, ka_noop)
            fac = factorize!!(dense_factor(m, prob, x_dev, nothing), m, JLArray(A_cpu))

            @test fac.info == 0
            @test returncode(fac) === SUCCESS
            S_h = Array(fac.S)
            @test issorted(S_h; rev = true)
            cutoff = tol * S_h[1]
            num_rank = 0
            if S_h[1] > zero(R)
                for s in S_h
                    s > cutoff && (num_rank += 1)
                end
            end
            @test num_rank == r
            @test fac.rank == r
            @test S_h[r + 1] <= cutoff
            if r >= 1
                @test S_h[r] > cutoff
            end

            U_h = Array(fac.U)
            @test all(isfinite, U_h)
            @test ka_count_nz(@view(U_h[:, (r + 1):n])) == 0

            x0_cpu = randn(Xoshiro(400r + n), T, n)
            b_cpu = zeros(T, n)
            for j in 1:n, i in 1:n

                b_cpu[i] += A_cpu[i, j] * x0_cpu[j]
            end
            d = ldiv!!(similar(x_dev), fac, JLArray(b_cpu))
            x_h = Array(d)
            @test all(isfinite, x_h)
            if r == 0
                @test all(iszero, x_h)
                b_arb = randn(Xoshiro(999 + n), T, n)
                d_arb = ldiv!!(similar(x_dev), fac, JLArray(b_arb))
                @test all(iszero, Array(d_arb))
            else
                res_inf, res_2 = ka_res_norms(A_cpu, x_h, b_cpu)
                @test res_inf <= 4 * n * eps(R) * ka_opnorm_inf(A_cpu) * ka_norm_inf(x_h)
                @test res_2 <= 4 * n * eps(R) * S_h[1] * ka_norm_2(x_h)
                @test ka_norm_2(x_h) <= (1 + 4 * n * eps(R)) * ka_norm_2(x0_cpu)
            end
        end

        # Sub-cutoff positive singular value σ̂[2] = tol / 4 > 0 is truncated by tol * σ̂[1]
        for (T, TF) in PRECISION_PAIRS
            n = 4
            m = TF === Nothing ? SVDFactorization() : SVDFactorization(TF)
            F = effective_factor_eltype(T, TF)
            R = real(F)
            tol = jacobi_tolerance(n, R)
            A_sub = zeros(T, n, n)
            A_sub[1, 1] = one(T)
            A_sub[2, 2] = T(tol / R(4))
            b_sub = ones(T, n)
            x_dev = JLArray(zeros(T, n))
            prob = NonlinearProblem(x_dev, ka_noop)
            fac = factorize!!(dense_factor(m, prob, x_dev, nothing), m, JLArray(A_sub))
            @test fac.info == 0
            @test Array(fac.σ̂)[2] > zero(R)
            @test Array(fac.σ̂)[2] <= tol * Array(fac.σ̂)[1]
            @test ka_count_nz(@view(Array(fac.U)[:, 2:n])) == 0
            d = ldiv!!(similar(x_dev), fac, JLArray(b_sub))
            d_h = Array(d)
            @test abs(d_h[1] - one(T)) <= 4 * eps(R)
            @test all(iszero, d_h[2:n])

            # Direct backsolve! check when U[:, 2] is non-zero so ka_svd_ut_mul_scale_kernel!'s own
            # guard on fac.rank is exercised independently of U column zeroing
            if TF === Nothing
                copyto!(fac.U, JLArray(Matrix{F}(I, n, n)))
                copyto!(fac.VT, JLArray(Matrix{F}(I, n, n)))
                d_bs = JLArray(ones(F, n))
                backsolve!(fac, d_bs)
                d_bs_h = Array(d_bs)
                @test abs(d_bs_h[1] - one(F)) <= 4 * eps(R)
                @test all(iszero, d_bs_h[2:n])
            end
        end
    end

    @testset "4(d) negligible column below jacobi_tolerance(n, R) is skipped and zeroed in U" begin
        for (T, TF) in PRECISION_PAIRS
            m = TF === Nothing ? SVDFactorization() : SVDFactorization(TF)
            F = effective_factor_eltype(T, TF)
            R = real(F)

            # n = 4 with column norm 0.5 * eps(R) * σ₁
            n4 = 4
            ε4 = eps(R) / R(2)
            A4 = Matrix{T}(I, n4, n4)
            A4[n4, n4] = zero(T)
            A4[1, n4] = T(ε4)
            x4 = JLArray(zeros(T, n4))
            prob4 = NonlinearProblem(x4, ka_noop)
            fac4 = factorize!!(dense_factor(m, prob4, x4, nothing), m, JLArray(A4))
            @test fac4.info == 0
            @test Array(fac4.S)[n4] == ε4
            @test all(iszero, Array(fac4.U)[:, n4])
            @test ka_count_nz(Array(fac4.VT)) == n4

            # n = 16 with column norm 2 * eps(R) = 0.5 * jacobi_tolerance(16, R) (between eps(R) and tol)
            n16 = 16
            ε16 = R(2) * eps(R)
            A16 = Matrix{T}(I, n16, n16)
            A16[n16, n16] = zero(T)
            A16[1, n16] = T(ε16)
            x16 = JLArray(zeros(T, n16))
            prob16 = NonlinearProblem(x16, ka_noop)
            fac16 = factorize!!(dense_factor(m, prob16, x16, nothing), m, JLArray(A16))
            @test fac16.info == 0
            @test Array(fac16.S)[n16] == ε16
            @test all(iszero, Array(fac16.U)[:, n16])
            @test ka_count_nz(Array(fac16.VT)) == n16
        end

        for T in REAL_ELTYPES
            n = 16
            tol = jacobi_tolerance(n, T)
            ε = T(0.5) * tol
            A_noise = zeros(T, n, n)
            A_noise[1, 1] = one(T)
            for j in 2:n, i in 1:n

                A_noise[i, j] = (ε / sqrt(T(n))) * ((i + j) % 2 == 0 ? one(T) : -one(T))
            end
            x_dev = JLArray(zeros(T, n))
            prob = NonlinearProblem(x_dev, ka_noop)
            m = SVDFactorization()
            fac_noise = factorize!!(dense_factor(m, prob, x_dev, nothing), m, JLArray(A_noise))
            @test fac_noise.info == 0
            @test ka_count_nz(@view(Array(fac_noise.U)[:, 2:n])) == 0
            @test ka_count_nz(Array(fac_noise.VT)) == n
        end
    end

    @testset "4(e) non-finite inputs and 0 x 0 system on JLArray" begin
        for (T, TF) in PRECISION_PAIRS
            m = TF === Nothing ? SVDFactorization() : SVDFactorization(TF)
            RT = real(T)
            for n in (1, 4)
                x_dev = JLArray(zeros(T, n))
                prob = NonlinearProblem(x_dev, ka_noop)

                A_nan = fill(T(RT(NaN)), n, n)
                fac_nan = factorize!!(dense_factor(m, prob, x_dev, nothing), m, JLArray(A_nan))
                @test fac_nan.info == 1
                @test returncode(fac_nan) === SINGULAR
                d_nan = ldiv!!(similar(x_dev), fac_nan, JLArray(ones(T, n)))
                @test d_nan isa JLVector{T}

                A_inf = Matrix{T}(I, n, n)
                A_inf[1, 1] = T(RT(Inf))
                fac_inf = factorize!!(dense_factor(m, prob, x_dev, nothing), m, JLArray(A_inf))
                @test fac_inf.info == 1
                @test returncode(fac_inf) === SINGULAR
                d_inf = ldiv!!(similar(x_dev), fac_inf, JLArray(ones(T, n)))
                @test d_inf isa JLVector{T}
            end

            x2 = JLArray(zeros(T, 2))
            prob2 = NonlinearProblem(x2, ka_noop)
            A_part = T[zero(T) T(RT(NaN)); zero(T) zero(T)]
            fac_part = factorize!!(dense_factor(m, prob2, x2, nothing), m, JLArray(A_part))
            @test fac_part.info == 1
            @test returncode(fac_part) === SINGULAR

            x0 = JLArray(zeros(T, 0))
            prob0 = NonlinearProblem(x0, ka_noop)
            fac0 = factorize!!(dense_factor(m, prob0, x0, nothing), m, JLArray(zeros(T, 0, 0)))
            @test fac0.info == 0
            d0 = ldiv!!(similar(x0), fac0, JLArray(zeros(T, 0)))
            @test length(d0) == 0
        end
    end
end

@testset "the same-type solve scales r by a power of two on JLArray, $T" for T in REAL_ELTYPES
    @testset "$label, $M" for (label, J, b, xref, with_qr, atol) in extreme_rhs_systems(T),
        M in (SVDFactorization, QRFactorization, LUFactorization)

        M === QRFactorization && !with_qr && continue
        M === LUFactorization && !with_qr && continue
        m = M()
        x = JLArray(zeros(T, 4))
        fac = factorize!!(dense_factor(m, NonlinearProblem(x, ka_noop), x, nothing), m, JLArray(J))
        d = ldiv!!(similar(x), fac, JLArray(b))
        @test d isa JLVector{T}
        h = Array(d)
        @test all(isfinite, h)
        @test maximum(abs, big.(h) .- xref) / maximum(abs, xref) <= 100 * eps(T)
        @test all(isapprox.(big.(h), xref; rtol = 100 * eps(T), atol))
    end

    # a solution above floatmax overflows, by design: 2^-(emax + 3) I has the solution 2^(emax + 3)
    @testset "a solution above floatmax overflows, $M" for M in (QRFactorization,
        SVDFactorization)
        m = M()
        x = JLArray(zeros(T, 4))
        J = ldexp(one(T), -(exponent(floatmax(T)) + 3)) * Matrix{T}(I, 4, 4)
        fac = factorize!!(dense_factor(m, NonlinearProblem(x, ka_noop), x, nothing), m, JLArray(J))
        @test !any(isfinite, Array(ldiv!!(similar(x), fac, JLArray(ones(T, 4)))))
    end
end

@testset "exact_solve and factor_diagnostics on DeviceLU, DeviceQR, DeviceSVD" begin
    x = JLArray(zeros(Float64, 4))
    prob = NonlinearProblem(x, ka_noop)
    A_full = JLArray(Matrix{Float64}(I, 4, 4))
    r_dev = JLArray([1.0, 2.0, 3.0, 4.0])
    fnorm = sqrt(30.0)

    fac_lu = factorize!!(
        dense_factor(LUFactorization(), prob, x, nothing), LUFactorization(), copy(A_full))
    @test exact_solve(fac_lu) === true
    rk_lu, nn_lu = factor_diagnostics(similar(x), fac_lu, r_dev, fnorm)
    @test rk_lu === Int32(-1) && isnan(nn_lu)

    fac_qr = factorize!!(
        dense_factor(QRFactorization(), prob, x, nothing), QRFactorization(), copy(A_full))
    @test exact_solve(fac_qr) === true
    rk_qr, nn_qr = factor_diagnostics(similar(x), fac_qr, r_dev, fnorm)
    @test rk_qr === Int32(-1) && isnan(nn_qr)

    fac_svd = factorize!!(
        dense_factor(SVDFactorization(), prob, x, nothing), SVDFactorization(), copy(A_full))
    @test exact_solve(fac_svd) === true
    rk_svd, nn_svd = factor_diagnostics(similar(x), fac_svd, r_dev, fnorm)
    @test rk_svd === Int32(4) && isapprox(nn_svd, 0.0; atol = 8 * eps(Float64) * fnorm)

    A_rank2_cpu = zeros(Float64, 4, 4)
    A_rank2_cpu[1, 1] = 2.0
    A_rank2_cpu[2, 2] = 1.0
    fac_svd_r2 = factorize!!(fac_svd, SVDFactorization(), JLArray(A_rank2_cpu))
    @test exact_solve(fac_svd_r2) === false
    rk, nn = factor_diagnostics(similar(x), fac_svd_r2, r_dev, fnorm)
    @test rk === Int32(2)
    @test isapprox(nn, hypot(3.0, 4.0); rtol = 8 * eps(Float64))

    m_svd_f32 = SVDFactorization(Float32)
    fac_svd_f32 = factorize!!(
        dense_factor(m_svd_f32, prob, x, nothing), m_svd_f32, JLArray(A_rank2_cpu))
    @test exact_solve(fac_svd_f32) === false
    r_scaled = JLArray([16.0, 32.0, 48.0, 64.0])
    rk_f32, nn_f32 = factor_diagnostics(
        similar(x), fac_svd_f32, r_scaled, 16.0 * fnorm)
    @test rk_f32 === Int32(2)
    @test isapprox(nn_f32, hypot(48.0, 64.0); rtol = 8 * eps(Float32))
    r_scaled3 = JLArray([3.0, 6.0, 9.0, 12.0])
    rk_f32_3, nn_f32_3 = factor_diagnostics(
        similar(x), fac_svd_f32, r_scaled3, 3.0 * fnorm)
    @test rk_f32_3 === Int32(2)
    @test isapprox(nn_f32_3, hypot(9.0, 12.0); rtol = 8 * eps(Float32))
    r_zero = JLArray(zeros(Float64, 4))
    rk_zero, nn_zero = factor_diagnostics(similar(x), fac_svd_f32, r_zero, 0.0)
    @test rk_zero === Int32(2) && nn_zero === 0.0
end

# The shapes of the blocked Householder QR with the block size `b = KA_QR_BLOCK = 16`: one column;
# a partial panel, one full panel, and a full panel and a partial one (`b - 1`, `b`, `b + 3`); the
# same at two panels (`2b - 1`, `2b`, `2b + 3`); several panels; and a rectangular matrix.
const KA_QR_SHAPES = ((1, 1), (15, 15), (16, 16), (19, 19), (31, 31), (32, 32), (35, 35),
    (130, 130), (40, 35))

# The device buffers of `ka_qr!` for `n` columns: `τ`, the triangular factor `T` of the compact WY
# form and the status.
function ka_qr_buffers(::Type{F}, n::Int) where {F}
    b = GeometricSolvers.KA_QR_BLOCK
    return JLArray(zeros(F, n)), JLArray(zeros(F, b, b)), JLArray(zeros(Int32, 1))
end

# `ka_qr!` on a copy of the host matrix `A`: the factor and `τ` on the host, and `info`.
function ka_qr_on_device(A::Matrix{F}) where {F}
    A_dev = JLArray(A)
    τ, Tw, status = ka_qr_buffers(F, size(A, 2))
    info = GeometricSolvers.ka_qr!(A_dev, τ, Tw, status)
    return Array(A_dev), Array(τ), info
end

@testset "blocked Householder QR launches at most 2⌈n/b⌉ + 1 kernels on JLArray" begin
    b = GeometricSolvers.KA_QR_BLOCK
    @test b == 16
    @testset "(m, n) = ($m, $n)" for (m, n) in KA_QR_SHAPES
        A, _ = ka_qr_matrix(Xoshiro(0x1a + m + n), Float64, m, n, 10)
        A_dev = JLArray(A)
        τ, Tw, status = ka_qr_buffers(Float64, n)
        backend = KAQRCountingBackend(KernelAbstractions.get_backend(A_dev))
        info = GeometricSolvers.ka_qr!(backend, A_dev, τ, Tw, status)
        @test info == 0
        # one panel kernel per panel and one trailing update per panel but the last, the fill of
        # the status buffer not counted; with the fill the count is within the bound
        @test backend.launches[] == 2 * cld(n, b) - 1
        @test backend.launches[] + 1 <= 2 * cld(n, b) + 1
        # the factor of the counted launches is the factor of `ka_qr!`
        F_ref, τ_ref, _ = ka_qr_on_device(A)
        @test ka_qr_disagreement(Array(A_dev), Array(τ), F_ref, τ_ref) <= 8 * eps(Float64)
    end

    @testset "n = 0 returns 0 and launches nothing" begin
        A_dev = JLArray(zeros(Float64, 0, 0))
        τ, Tw, status = ka_qr_buffers(Float64, 0)
        backend = KAQRCountingBackend(KernelAbstractions.get_backend(A_dev))
        # the status buffer is not filled either
        fill!(status, Int32(-1))
        @test GeometricSolvers.ka_qr!(backend, A_dev, τ, Tw, status) == 0
        @test backend.launches[] == 0
        @test Array(status) == Int32[-1]
    end

    @testset "a buffer of T of another size is refused before a launch" begin
        b = GeometricSolvers.KA_QR_BLOCK
        # the larger buffer first: without the check, a smaller one is written past its end
        for dims in ((b, b + 1), (b - 1, b), (1, 1))
            A_dev = JLArray(Matrix{Float64}(I, 4, 4))
            τ, _, status = ka_qr_buffers(Float64, 4)
            backend = KAQRCountingBackend(KernelAbstractions.get_backend(A_dev))
            r = @test_throws DimensionMismatch("the buffer of T is not KA_QR_BLOCK × KA_QR_BLOCK") GeometricSolvers.ka_qr!(
                backend, A_dev, τ, JLArray(zeros(dims)), status)
            r isa Test.Pass || break
            @test backend.launches[] == 0
            @test Array(A_dev) == Matrix{Float64}(I, 4, 4)
        end
    end

    @testset "a buffer of T of another element type is refused before a launch" begin
        b = GeometricSolvers.KA_QR_BLOCK
        A_dev = JLArray(Matrix{Float64}(I, 4, 4))
        τ, _, status = ka_qr_buffers(Float64, 4)
        backend = KAQRCountingBackend(KernelAbstractions.get_backend(A_dev))
        Tw32 = JLArray(zeros(Float32, b, b))
        # the signature refuses the buffer, so the error is a `MethodError` with no message of
        # the package
        # ast-grep-ignore: test-throws-bare-type
        @test_throws MethodError GeometricSolvers.ka_qr!(backend, A_dev, τ, Tw32, status)
        # ast-grep-ignore: test-throws-bare-type
        @test_throws MethodError GeometricSolvers.ka_qr!(A_dev, τ, Tw32, status)
        @test backend.launches[] == 0
        @test Array(A_dev) == Matrix{Float64}(I, 4, 4)
    end
end

@testset "blocked Householder QR factor on JLArray: $T, (m, n) = ($m, $n)" for T in ELTYPES,
    (m, n) in (KA_QR_SHAPES..., (200, 130))

    W = ka_qr_wide(T)
    tol = 16 * n * Float64(eps(real(T)))
    A, κ = ka_qr_matrix(Xoshiro(0xdc + m + n), T, m, n, 100)
    @test κ <= 100
    F_dev, τ_dev, info = ka_qr_on_device(A)
    @test info == 0
    # `A = Q R`, with `Q` formed from the stored reflectors in the wide type
    R = W[i <= j ? F_dev[i, j] : zero(W) for i in 1:n, j in 1:n]
    Q = ka_qr_thin_q(F_dev, τ_dev, W)
    A_w = W.(A)
    @test norm(A_w - Q * R) <= tol * norm(A_w)
    @test norm(Q' * Q - I) <= tol
    # `R`, the reflectors and `τ` of the unblocked algorithm in the same precision: the phase of
    # `R`'s diagonal and the `τ` convention of `ka_qr_backsolve!`
    F_ref, τ_ref, info_ref = ka_qr_reference!(copy(A))
    @test info_ref == 0
    @test ka_qr_disagreement(F_dev, τ_dev, F_ref, τ_ref) <= tol
end

@testset "blocked Householder QR backward error of the solve: $T, κ∞ = $κ_t" for T in ELTYPES,
    κ_t in (10, 1000)

    R = real(T)
    W = ka_qr_wide(T)
    m_qr = QRFactorization()
    @testset "(m, n) = ($m, $n)" for (m, n) in (KA_QR_SHAPES..., (200, 130))
        A, κ = ka_qr_matrix(Xoshiro(0x5b + m + n + κ_t), T, m, n, κ_t)
        # a single column has κ∞ = 1
        @test n == 1 ? isapprox(κ, 1; rtol = 8 * eps(Float64)) : 0.99 * κ_t <= κ <= κ_t
        A_w = W.(A)
        if m == n
            b = ka_qr_randn(Xoshiro(0x5c + n), T, n)
            x_dev = JLArray(zeros(T, n))
            prob = NonlinearProblem(x_dev, ka_noop)
            fac = factorize!!(dense_factor(m_qr, prob, x_dev, nothing), m_qr, JLArray(A))
            @test fac.info == 0
            x = W.(Array(ldiv!!(similar(x_dev), fac, JLArray(b))))
        else
            # a consistent right-hand side, so that the least-squares solution solves `A x = b`
            b = T.(A_w * W.(ka_qr_randn(Xoshiro(0x5c + n), T, n)))
            A_dev = JLArray(A)
            τ, Tw, status = ka_qr_buffers(T, n)
            @test GeometricSolvers.ka_qr!(A_dev, τ, Tw, status) == 0
            d = GeometricSolvers.ka_qr_backsolve!(A_dev, τ, JLArray(b))
            x = W.(Array(d)[1:n])
        end
        b_w = W.(b)
        bwd = norm(A_w * x - b_w) / (opnorm(A_w) * norm(x) + norm(b_w))
        @test bwd <= 16 * n * Float64(eps(R))
    end
end

@testset "blocked Householder QR status: zero column at k = $k, $T" for T in ELTYPES,
    k in (1, 32, 33, 35)

    n = 35
    A, _ = ka_qr_matrix(Xoshiro(0x57 + k), T, n, n, 10)
    A[:, k] .= zero(T)
    F_dev, τ_dev, info = ka_qr_on_device(A)
    @test info == k
    @test τ_dev[k] == 0
    @test iszero(F_dev[k, k])
    @test all(isfinite, F_dev) && all(isfinite, τ_dev)
    # a second zero column after the first: the first zero diagonal entry of `R` is the status
    if k < n
        A[:, n] .= zero(T)
        _, τ2, info2 = ka_qr_on_device(A)
        @test info2 == k
        @test τ2[k] == 0 && τ2[n] == 0
    end
    # the columns after the zero one are factorised as the reference factorises them
    F_ref, τ_ref, info_ref = ka_qr_reference!(copy(A))
    F2, τ2, _ = ka_qr_on_device(A)
    @test info_ref == k
    @test ka_qr_disagreement(F2, τ2, F_ref, τ_ref) <= 16 * n * Float64(eps(real(T)))
end

@testset "blocked Householder QR edges on JLArray: $T" for T in ELTYPES
    n = 35
    A, _ = ka_qr_matrix(Xoshiro(0xed), T, n, n, 10)

    # NaN in columns 1 and 33: no throw, a non-finite `R`, and the status the reference computes
    A_nan = copy(A)
    A_nan[3, 1] = T(NaN)
    A_nan[5, 33] = T(NaN)
    F_nan, _, info_nan = ka_qr_on_device(A_nan)
    _, _, info_nan_ref = ka_qr_reference!(copy(A_nan))
    @test !all(isfinite, F_nan[1:n, 1:n])
    @test info_nan == info_nan_ref

    # Inf in column 33 of an otherwise finite matrix: no throw, a non-finite factor
    A_inf = copy(A)
    A_inf[5, 33] = T(Inf)
    F_inf, _, info_inf = ka_qr_on_device(A_inf)
    _, _, info_inf_ref = ka_qr_reference!(copy(A_inf))
    @test !all(isfinite, F_inf)
    @test info_inf == info_inf_ref

    # the triangular factor buffer is the factor's own: `factorize!!` passes it on
    x = JLArray(zeros(T, n))
    m_qr = QRFactorization()
    fac = dense_factor(m_qr, NonlinearProblem(x, ka_noop), x, nothing)
    @test fac.tfactor isa JLArray{T, 2}
    @test size(fac.tfactor) == (GeometricSolvers.KA_QR_BLOCK, GeometricSolvers.KA_QR_BLOCK)
    fac2 = factorize!!(fac, m_qr, JLArray(A))
    @test fac2.tfactor === fac.tfactor
    @test fac2.factors === fac.factors && fac2.τ === fac.τ
    # the rectangular factor of a least-squares problem has the same buffer
    fac_ls = GeometricSolvers.init_linear(m_qr, nothing, x, n + 5)
    @test fac_ls.tfactor isa JLArray{T, 2}
    @test size(fac_ls.tfactor) ==
          (GeometricSolvers.KA_QR_BLOCK, GeometricSolvers.KA_QR_BLOCK)
end

# Each column is scaled by its largest entry, as in the unblocked algorithm: at a matrix scaled to
# an end of the exponent range the factor is finite where the reference is, and agrees with it there
@testset "blocked Householder QR at scale $label: $T" for T in REAL_ELTYPES,
    (label, s) in (("4√floatmax", 4 * sqrt(floatmax(T))), ("floatmax/8", floatmax(T) / 8),
        ("floatmin", floatmin(T)))

    n = 35
    A, _ = ka_qr_matrix(Xoshiro(0x5ca1e), T, n, n, 100)
    A_s = A .* s
    @test all(isfinite, A_s)
    F_dev, τ_dev, info = ka_qr_on_device(A_s)
    F_ref, τ_ref, info_ref = ka_qr_reference!(copy(A_s))
    @test info == info_ref
    @test isfinite.(F_dev) == isfinite.(F_ref)
    @test isfinite.(τ_dev) == isfinite.(τ_ref)
    @test ka_qr_disagreement(F_dev, τ_dev, F_ref, τ_ref) <= 16 * n * Float64(eps(T))
end

# Columns whose norm is close to `floatmax`, right of the first panel: the update of a trailing
# column scales it by a power of two, so the factor is finite where the reference is
@testset "blocked Householder QR of columns of norm near floatmax: $T" for T in ELTYPES
    R = real(T)
    # 130 columns of entries `1 + 0.1 randn`, the largest entry `floatmax / 8`: the reference
    # overflows in a few entries, the factor in the same ones
    M = ones(130, 130) .+ 0.1 .* randn(Xoshiro(2), 130, 130)
    A = T.(M ./ maximum(abs, M)) .* (floatmax(R) / 8)
    @test all(isfinite, A)
    F_dev, τ_dev, info = ka_qr_on_device(A)
    F_ref, τ_ref, info_ref = ka_qr_reference!(copy(A))
    @test info == info_ref == 0
    @test isfinite.(F_dev) == isfinite.(F_ref)
    @test ka_qr_disagreement(F_dev, τ_dev, F_ref, τ_ref) <= 16 * 130 * Float64(eps(R))
    # 20 nearly parallel columns of entries `1 + 10⁻³ randn`, the largest column norm
    # `0.9 floatmax`, imaginary in a complex type: the factor is finite, and it is `2^k` times the
    # factor of `2^-k A` in `R`, with the same reflectors and `τ`
    M2 = ones(20, 20) .+ 1e-3 .* randn(Xoshiro(1), 20, 20)
    A2 = (T <: Complex ? T(im) : one(T)) .*
         T.(M2 .* (0.9 * floatmax(R) / maximum(norm.(eachcol(M2)))))
    @test all(isfinite, A2)
    F2, τ2, info2 = ka_qr_on_device(A2)
    @test info2 == 0
    @test all(isfinite, F2) && all(isfinite, τ2)
    k = exponent(floatmax(R)) - 4
    F1, τ1, _ = ka_qr_on_device(A2 .* R(2)^(-k))
    F1_k = [i <= j ? F1[i, j] * R(2)^k : F1[i, j] for i in 1:20, j in 1:20]
    @test ka_qr_disagreement(F2, τ2, F1_k, τ1) <= 8 * Float64(eps(R))
    # a trailing column of entries near `floatmin` below a first entry `floatmax / 4`: the scale
    # is taken from rows `k₀:m` of the column, row `k₀ = 1` included
    n = 35
    A3, _ = ka_qr_matrix(Xoshiro(0x70), T, n, n, 10)
    A3[:, 20] .*= T(4 * floatmin(R))
    A3[1, 20] = T(floatmax(R) / 4)
    F3, τ3, info3 = ka_qr_on_device(A3)
    F3_ref, τ3_ref, info3_ref = ka_qr_reference!(copy(A3))
    @test info3 == info3_ref == 0
    @test all(isfinite, F3_ref) && all(isfinite, F3)
    @test ka_qr_disagreement(F3, τ3, F3_ref, τ3_ref) <= 16 * n * Float64(eps(R))
end

# The 17 × 17 identity with `2^(exponent(floatmax) ÷ 2)` in row 1 and `4 floatmin` on the diagonal
# of column 17: the first panel changes only the signs of rows 1:16 of column 17, so `R[17, 17]` is
# `-4 floatmin`. The trailing update scales a column down only near `floatmax`, at or above
# `2^(exponent(floatmax) - ka_qr_headroom(17) + 1)`, so it keeps the small entry, directly and
# through `factorize!!`
@testset "blocked Householder QR keeps a small pivot below a large trailing entry: $T" for T in ELTYPES
    R = real(T)
    small = 4 * floatmin(R)
    A = Matrix{T}(I, 17, 17)
    A[1, 17] = ldexp(one(R), exponent(floatmax(R)) ÷ 2)
    A[17, 17] = small
    F, _, info = ka_qr_on_device(A)
    @test info == 0
    @test isapprox(F[17, 17], -small; rtol = 8 * eps(R))
    m = QRFactorization()
    x_dev = JLArray(zeros(T, 17))
    fac = dense_factor(m, NonlinearProblem(x_dev, ka_noop), x_dev, nothing)
    fac = factorize!!(fac, m, JLArray(A))
    @test fac.info == 0
    @test isapprox(Array(fac.factors)[17, 17], -ldexp(small, -fac.scale_exponent);
        rtol = 8 * eps(R))
    # `2^p` in row 1 and `2^-p` on the diagonal, `p` = 112 in `Float32` and 900 in `Float64`: a
    # column whose largest entry is far above `2^(exponent(floatmax) ÷ 2)` and below the headroom
    # is not scaled, so `2^-p` stays in the normal range and the factor agrees with the reference
    p = R == Float32 ? 112 : 900
    Ap = Matrix{T}(I, 17, 17)
    Ap[1, 17] = ldexp(one(R), p)
    Ap[17, 17] = ldexp(one(R), -p)
    Fp, τp, infop = ka_qr_on_device(Ap)
    Fp_ref, τp_ref, infop_ref = ka_qr_reference!(copy(Ap))
    @test infop == infop_ref == 0
    @test isapprox(Fp[17, 17], -ldexp(one(R), -p); rtol = 8 * eps(R))
    @test ka_qr_disagreement(Fp, τp, Fp_ref, τp_ref) <= 16 * 17 * Float64(eps(R))
end

# The headroom of a trailing column of `len` rows is the smallest `h` with
# `2^h ≥ 16 KA_QR_BLOCK √len`. An `IEEEFloat` column is scaled up to [1, 2) below 1, down to
# [2^t, 2^(t + 1)), `t = exponent(floatmax) - h`, at or above `2^(t + 1)`, and not otherwise;
# where `t < 0`, every column is scaled to [2^t, 2^(t + 1))
@testset "blocked Householder QR headroom of a trailing column" begin
    b = GeometricSolvers.KA_QR_BLOCK
    headroom = GeometricSolvers.ka_qr_headroom
    trailing_exponent = GeometricSolvers.ka_qr_trailing_exponent
    lens = vcat(1:4096, [2^20 - 1, 2^20, 2^20 + 1, 10^9])
    @test all(len -> 2.0^headroom(len) >= 16 * b * sqrt(len), lens)
    @test all(len -> 2.0^(headroom(len) - 1) < 16 * b * sqrt(len), lens)
    @test headroom(17) == 11 && headroom(64) == 11 && headroom(65) == 12
    # `Float64`, 17 rows: `t = 1012`
    @test trailing_exponent(Float64, 2.0^900, 2.0^900, 17) == 0
    @test trailing_exponent(Float64, 2.0^1012, 2.0^1012, 17) == 0
    @test trailing_exponent(Float64, 2.0^1015, 2.0^1015, 17) == 3
    @test trailing_exponent(Float64, 2.0^-5, 2.0^-5, 17) == -5
    @test trailing_exponent(Float64, 1.0, 1.0, 17) == 0
    # `Float16`, `2^20` rows: `h = 18`, `t = -3`
    @test trailing_exponent(Float16, Float16(2)^-5, Float16(2)^-5, 2^20) == -2
    @test trailing_exponent(Float16, Float16(8), Float16(8), 2^20) == 6
end

# A `ForwardDiff.Dual` column of norm near `floatmax`: the trailing update scales its value and
# partials by one power of two, so the factor is finite in its values and partials
@testset "blocked Householder QR of Dual columns of norm near floatmax: $R" for R in REAL_ELTYPES
    D(x, p) = ForwardDiff.Dual(x, p)
    value(x) = ForwardDiff.value.(x)
    partial(x) = map(y -> ForwardDiff.partials(y, 1), x)
    dual_finite(x) = isfinite(ForwardDiff.value(x)) &&
                     all(isfinite, ForwardDiff.partials(x))
    M2 = ones(20, 20) .+ 1e-3 .* randn(Xoshiro(1), 20, 20)
    A2 = R.(M2 .* (0.9 * floatmax(R) / maximum(norm.(eachcol(M2)))))
    @test all(isfinite, A2)
    Ad = D.(A2, one(R))
    F2, τ2, info2 = ka_qr_on_device(Ad)
    @test info2 == 0
    @test all(dual_finite, F2) && all(dual_finite, τ2)
    # a complex matrix of `Dual` real and imaginary parts
    Ac = complex.(D.(A2, one(R)), D.(A2 ./ 4, zero(R)))
    Fc, τc, infoc = ka_qr_on_device(Ac)
    @test infoc == 0
    @test all(z -> dual_finite(real(z)) && dual_finite(imag(z)), Fc)
    @test all(z -> dual_finite(real(z)) && dual_finite(imag(z)), τc)
    # the factor is `2^k` times the factor of `2^-k A`, with the same reflectors and `τ`, in the
    # values; the partials are compared on a direction of the size of `A2`, because the partials
    # of the reflectors and `τ` in the direction of ones are subnormal
    k = exponent(floatmax(R)) - 4
    F1, τ1, _ = ka_qr_on_device(Ad .* R(2)^(-k))
    F1_k = [i <= j ? F1[i, j] * R(2)^k : F1[i, j] for i in 1:20, j in 1:20]
    @test ka_qr_disagreement(value(F2), value(τ2), value(F1_k), value(τ1)) <=
          8 * Float64(eps(R))
    Ap = D.(A2, A2 .* R.(1 .+ 0.1 .* randn(Xoshiro(3), 20, 20)))
    Fp, τp, infop = ka_qr_on_device(Ap)
    @test infop == 0
    @test all(dual_finite, Fp) && all(dual_finite, τp)
    Fq, τq, _ = ka_qr_on_device(Ap .* R(2)^(-k))
    Fq_k = [i <= j ? Fq[i, j] * R(2)^k : Fq[i, j] for i in 1:20, j in 1:20]
    @test ka_qr_disagreement(value(Fp), value(τp), value(Fq_k), value(τq)) <=
          8 * Float64(eps(R))
    @test ka_qr_disagreement(partial(Fp), partial(τp), partial(Fq_k), partial(τq)) <=
          8 * Float64(eps(R))
    # through `factorize!!` of `QRFactorization()` on a `JLArray`
    m = QRFactorization()
    x_dev = JLArray(zeros(eltype(Ad), 20))
    fac = dense_factor(m, NonlinearProblem(x_dev, ka_noop), x_dev, nothing)
    fac = factorize!!(fac, m, JLArray(Ad))
    @test fac isa DeviceQR
    @test fac.info == 0
    @test all(dual_finite, Array(fac.factors)) && all(dual_finite, Array(fac.τ))
end

struct KAQRNestedTag end

# A `ForwardDiff.Dual` whose value and partials differ widely in size: the power of two of a
# trailing column is taken from its largest component, value or partial, and scales a `Dual`
# column only down, to `2^(exponent(floatmax) ÷ 2)`, and only so far that its largest value stays
# at least `floatmin · 2^precision`
@testset "blocked Householder QR of Dual values and partials apart in size: $R" for R in REAL_ELTYPES
    D(x, p) = ForwardDiff.Dual(x, p)
    value(x) = ForwardDiff.value.(x)
    partials_finite(x) = all(isfinite, ForwardDiff.partials(x))
    dual_finite(x) = isfinite(ForwardDiff.value(x)) && partials_finite(x)
    nested_finite(x) = dual_finite(ForwardDiff.value(x)) &&
                       all(dual_finite, ForwardDiff.partials(x))
    to_norm(X, s) = R.(Float64.(X) .* (s / maximum(norm.(eachcol(Float64.(X))))))
    function via_factorize(A)
        m = QRFactorization()
        x_dev = JLArray(zeros(eltype(A), size(A, 2)))
        fac = dense_factor(m, NonlinearProblem(x_dev, ka_noop), x_dev, nothing)
        fac = factorize!!(fac, m, JLArray(A))
        return Array(fac.factors), Array(fac.τ), fac.info
    end
    # values of order one, partials of column norm `0.9 floatmax`
    @testset "values of order one, partials near floatmax, n = $n" for n in (20, 35)
        M2 = ones(n, n) .+ 1e-3 .* randn(Xoshiro(1), n, n)
        A = D.(R.(M2), to_norm(M2, 0.9 * floatmax(R)))
        F, τ, info = ka_qr_on_device(A)
        @test info == 0
        @test all(dual_finite, F) && all(dual_finite, τ)
        F_s, τ_s, info_s = via_factorize(A)
        @test info_s == 0
        @test all(dual_finite, F_s) && all(dual_finite, τ_s)
        # a nested `Dual` whose inner partials are the large ones
        A_n = ForwardDiff.Dual{KAQRNestedTag}.(A, one.(A))
        F_n, τ_n, info_n = ka_qr_on_device(A_n)
        @test info_n == 0
        @test all(nested_finite, F_n) && all(nested_finite, τ_n)
        # a nested `Dual` whose outer partials carry the large inner partials
        A_o = ForwardDiff.Dual{KAQRNestedTag}.(D.(R.(M2), one(R)),
            D.(zero(R), to_norm(M2, 0.9 * floatmax(R))))
        F_o, τ_o, info_o = ka_qr_on_device(A_o)
        @test info_o == 0
        @test all(nested_finite, F_o) && all(nested_finite, τ_o)
    end
    # a complex matrix of real values near `floatmin` and imaginary values of order one, whose
    # imaginary partials have column norm `0.9 floatmax`: the imaginary values bound the scale too
    M2 = ones(20, 20) .+ 1e-3 .* randn(Xoshiro(1), 20, 20)
    A_c = complex.(D.(R.(M2) .* floatmin(R), zero(R)),
        D.(R.(M2), to_norm(M2, 0.9 * floatmax(R))))
    F_c, τ_c, info_c = ka_qr_on_device(A_c)
    @test info_c == 0
    @test all(z -> dual_finite(real(z)) && dual_finite(imag(z)), F_c)
    @test all(z -> dual_finite(real(z)) && dual_finite(imag(z)), τ_c)
    n = 35
    A3 = first(ka_qr_matrix(Xoshiro(7), R, n, n, 10))
    # small values, partials of column norm `0.9 floatmax`: the values agree with the host
    # reference of the plain matrix
    @testset "values $vs times a matrix of κ∞ = 10, partials near floatmax" for vs in (1e-3, 1e-6)
        V = A3 .* R(vs)
        F, τ, info = ka_qr_on_device(D.(V, to_norm(A3, 0.9 * floatmax(R))))
        @test info == 0
        @test all(partials_finite, F) && all(partials_finite, τ)
        F_ref, τ_ref, info_ref = ka_qr_reference!(copy(V))
        @test info_ref == 0
        @test ka_qr_disagreement(value(F), value(τ), F_ref, τ_ref) <=
              16 * n * Float64(eps(R))
    end
    # values far below the partials: the scale of a `Dual` column keeps its values normal, so the
    # values agree with the host reference of the plain matrix; the partials are not finite here
    vs_far = R === Float32 ? 1e-25 : 1e-200
    @testset "values $vs_far times a matrix of κ∞ = 10, partials near floatmax" begin
        V = A3 .* R(vs_far)
        F, τ, info = ka_qr_on_device(D.(V, to_norm(A3, 0.9 * floatmax(R))))
        @test info == 0
        F_ref, τ_ref, info_ref = ka_qr_reference!(copy(V))
        @test info_ref == 0
        @test ka_qr_disagreement(value(F), value(τ), F_ref, τ_ref) <=
              16 * n * Float64(eps(R))
    end
    # small upper triangular values whose entries above the diagonal are `g` times the diagonal,
    # partials of column norm `0.9 floatmax`: each reflector is a unit vector, so the factor is
    # exact; the scale keeps the largest value of a column at least `floatmin · 2^precision`, so
    # the entries `g ≥ 2^-precision` times it stay normal, and the values of the factor agree
    # entry by entry with the host reference of the plain matrix
    @testset "graded upper triangular values far below the partials" begin
        vsc, g = R === Float32 ? (2.0^-60, 2.0^-20) : (2.0^-480, 2.0^-50)
        rng = Xoshiro(11)
        U = [i == j ? 1 + 0.1 * rand(rng) : (i < j ? g * (1 + rand(rng)) : 0.0)
             for i in 1:n, j in 1:n]
        V = R.(U .* vsc)
        F, _, info = ka_qr_on_device(D.(V, to_norm(U, 0.9 * floatmax(R))))
        F_ref, _, info_ref = ka_qr_reference!(copy(V))
        @test info == 0 && info_ref == 0
        F_v = value(F)
        @test all(abs(F_v[i, j] - F_ref[i, j]) <= 8 * eps(R) * abs(F_ref[i, j])
        for j in 1:n for i in 1:j)
    end
    # values of order one, a first partial of column norm `0.9 floatmax` and a second one far
    # smaller: the scale of a `Dual` column goes down only to `2^(exponent(floatmax) ÷ 2)`, so the
    # second partials agree with those of the matrix that carries the second partial alone
    @testset "a partial near floatmax beside a partial far below one" begin
        M2 = ones(n, n) .+ 1e-3 .* randn(Xoshiro(1), n, n)
        P1 = to_norm(M2, 0.9 * floatmax(R))
        P2 = R.(M2 .* (Float64(floatmin(R)) *
                 2.0^(exponent(floatmax(R)) ÷ 2 + precision(R))))
        A_2 = [ForwardDiff.Dual(R(M2[i, j]), P1[i, j], P2[i, j]) for i in 1:n, j in 1:n]
        F_2, τ_2, info_2 = ka_qr_on_device(A_2)
        F_1, τ_1, info_1 = ka_qr_on_device(D.(R.(M2), P2))
        @test info_2 == 0 && info_1 == 0
        partial(x, k) = map(y -> ForwardDiff.partials(y, k), x)
        @test ka_qr_disagreement(partial(F_2, 2), partial(τ_2, 2), partial(F_1, 1),
            partial(τ_1, 1)) <= 8 * Float64(eps(R))
    end
    # one column of values `vs_far` times those of a matrix of κ∞ = 10 and partials of column
    # norm `0.2 floatmax`, through `factorize!!` and `ldiv!!`: the values of `x` agree entry by
    # entry with `x` of the plain matrix
    @testset "factorize!! and ldiv!! of one column of small values and large partials" begin
        function solve_on_device(A::Matrix{F}, b::Vector{F}) where {F}
            m = QRFactorization()
            x_dev = JLArray(zeros(F, n))
            fac = dense_factor(m, NonlinearProblem(x_dev, ka_noop), x_dev, nothing)
            fac = factorize!!(fac, m, JLArray(A))
            x = Array(ldiv!!(JLArray(zeros(F, n)), fac, JLArray(b)))
            return x, fac.info
        end
        V = copy(A3)
        V[:, 20] .*= R(vs_far)
        P = ones(R, n, n)
        P[:, 20] .= to_norm(A3[:, 20:20], 0.2 * floatmax(R))
        b = R.(randn(Xoshiro(5), n))
        x_d, info_d = solve_on_device(D.(V, P), D.(b, zero(R)))
        x_p, info_p = solve_on_device(V, b)
        @test info_d == 0 && info_p == 0
        @test all(isfinite, x_p)
        @test maximum(abs.(value(x_d) .- x_p) ./ abs.(x_p)) <= 16 * n * eps(R)
    end
    # values near `floatmin`; partials of one in the columns of the first panel and of the size of
    # the values right of it
    V = A3 .* floatmin(R)
    P = copy(V)
    P[:, 1:GeometricSolvers.KA_QR_BLOCK] .= one(R)
    F, τ, info = ka_qr_on_device(D.(V, P))
    @test info == 0
    @test all(partials_finite, F) && all(partials_finite, τ)
    # values of order one with one column near `floatmin`, partials 2, through `factorize!!`
    M = ones(130, 130) .+ 0.1 .* randn(Xoshiro(2), 130, 130)
    M[:, 20] .*= 4 * floatmin(R)
    F, τ, info = via_factorize(D.(R.(M), R(2)))
    @test info == 0
    @test all(dual_finite, F) && all(dual_finite, τ)
    # values near `floatmin`, partials of one
    M2 = ones(20, 20) .+ 1e-3 .* randn(Xoshiro(1), 20, 20)
    F, τ, info = ka_qr_on_device(D.(R.(M2) .* floatmin(R), one(R)))
    @test info == 0
    @test all(partials_finite, F) && all(partials_finite, τ)
end

# A complex matrix of `ForwardDiff.Dual` entries with many partials, the element type whose panel
# kernel needs the most workgroup memory of the Metal rows: the values of the factor agree with the
# host reference of the same matrix, and every value and partial is finite
@testset "blocked Householder QR of a complex Dual matrix of $N partials" for N in (8, 12)
    n = 35
    A, _ = ka_qr_matrix(Xoshiro(7), ComplexF32, n, n, 10)
    rng = Xoshiro(8)
    dual(x) = ForwardDiff.Dual{Nothing}(x,
        ForwardDiff.Partials(ntuple(_ -> Float32(randn(rng)), Val(N))))
    Ad = [complex(dual(real(z)), dual(imag(z))) for z in A]
    @test eltype(Ad) === Complex{ForwardDiff.Dual{Nothing, Float32, N}}
    value(z) = complex(ForwardDiff.value(real(z)), ForwardDiff.value(imag(z)))
    finite(z) = all(isfinite, ForwardDiff.partials(real(z))) &&
                all(isfinite, ForwardDiff.partials(imag(z))) && isfinite(value(z))
    F, τ, info = ka_qr_on_device(Ad)
    @test info == 0
    @test all(finite, F) && all(finite, τ)
    F_ref, τ_ref, info_ref = ka_qr_reference!(copy(Ad))
    @test info_ref == 0
    @test ka_qr_disagreement(value.(F), value.(τ), value.(F_ref), value.(τ_ref)) <=
          16 * n * Float64(eps(Float32))
end

# The sizes of the blocked LU with the block size `b = KA_LU_BLOCK = 16`: one column; a partial
# panel, one full panel, a full panel and a last panel of one column, and a full panel and a
# partial one (`b - 1`, `b`, `b + 1`, `b + 3`); the same at two panels (`2b - 1`, `2b`, `2b + 1`,
# `2b + 3`); and several panels.
const KA_LU_SIZES = (1, 15, 16, 17, 19, 31, 32, 33, 35, 130)

# The device buffers of `ka_lu!` for `n` columns: the pivot rows and the status.
ka_lu_buffers(n::Int) = JLArray(zeros(Int32, n)), JLArray(zeros(Int32, 1))

# `ka_lu!` on a copy of the host matrix `A`: the factor and the pivot rows on the host, and `info`.
function ka_lu_on_device(A::Matrix)
    A_dev = JLArray(A)
    ipiv, status = ka_lu_buffers(size(A, 1))
    info = GeometricSolvers.ka_lu!(A_dev, ipiv, status)
    return Array(A_dev), Array(ipiv), info
end

# A seeded `n × n` matrix of condition `κ∞` within 1 % below `κ` whose rows are permuted, so that
# the pivot of each column is the row that holds its diagonal entry before the permutation.
function ka_lu_permuted(rng, ::Type{T}, n::Int, κ::Real) where {T}
    A, κ∞ = ka_qr_matrix(rng, T, n, n, κ)
    return A[sortperm(rand(rng, n)), :], κ∞
end

@testset "blocked LU launches at most 2⌈n/b⌉ + 1 kernels on JLArray" begin
    b = GeometricSolvers.KA_LU_BLOCK
    @test b == 16
    @testset "n = $n" for n in KA_LU_SIZES
        A = ka_qr_randn(Xoshiro(0x1b + n), Float64, n, n)
        A_dev = JLArray(A)
        ipiv, status = ka_lu_buffers(n)
        backend = KALUCountingBackend(KernelAbstractions.get_backend(A_dev))
        info = GeometricSolvers.ka_lu!(backend, A_dev, ipiv, status)
        @test info == 0
        # one panel kernel per panel, and one kernel per panel but the last that applies the
        # panel's row exchanges to the columns left and right of it, solves for the rows of `U`
        # right of the panel and updates the rows below them; with the fill of the status buffer,
        # which the count leaves out, that is `2⌈n/b⌉`, within the bound `2⌈n/b⌉ + 1`
        @test backend.launches[] == 2 * cld(n, b) - 1
        # the factor of the counted launches is the factor of `ka_lu!`
        F, ipiv_h, _ = ka_lu_on_device(A)
        @test Array(ipiv) == ipiv_h
        @test ka_lu_disagreement(Array(A_dev), F) <= 8 * eps(Float64)
    end

    @testset "n = 0 returns 0 and launches nothing" begin
        A_dev = JLArray(zeros(Float64, 0, 0))
        ipiv, status = ka_lu_buffers(0)
        backend = KALUCountingBackend(KernelAbstractions.get_backend(A_dev))
        # the status buffer is not filled either
        fill!(status, Int32(-1))
        @test GeometricSolvers.ka_lu!(backend, A_dev, ipiv, status) == 0
        @test backend.launches[] == 0
        @test Array(status) == Int32[-1]
    end
end

@testset "blocked LU refuses buffers of other shapes on JLArray" begin
    ipiv, status = ka_lu_buffers(5)
    @test_throws r"^DimensionMismatch: the LU factors have size \(5, 3\), expected a square matrix$" GeometricSolvers.ka_lu!(
        JLArray(ones(5, 3)), ipiv, status)
    @test_throws r"^DimensionMismatch: the LU factors have size \(3, 5\), expected a square matrix$" GeometricSolvers.ka_lu!(
        JLArray(ones(3, 5)), ipiv, status)
    @test_throws r"^DimensionMismatch: ipiv has length 2, expected 5$" GeometricSolvers.ka_lu!(
        JLArray(ones(5, 5)), JLArray(zeros(Int32, 2)), status)
    @test_throws r"^DimensionMismatch: the status buffer is empty$" GeometricSolvers.ka_lu!(
        JLArray(ones(5, 5)), ipiv, JLArray(zeros(Int32, 0)))
    @test_throws r"^DimensionMismatch: ipiv has length 5, expected 0$" GeometricSolvers.ka_lu!(
        JLArray(zeros(0, 0)), ipiv, status)
end

@testset "blocked LU factor on JLArray: $T, n = $n" for T in ELTYPES,
    n in (1, 15, 16, 17, 19, 31, 32, 33, 35, 65, 130)

    tol = 16 * n * Float64(eps(real(T)))
    # the first seed whose pivot candidates are apart by more than `tol` in the reference, so that
    # a factor of another order of summation has the same pivot rows
    local A, ipiv_ref, gap
    for seed in 1:32
        A = ka_qr_randn(Xoshiro(0x1c + 256 * seed + n), T, n, n)
        _, ipiv_ref, info_ref, gap = ka_lu_reference!(copy(A))
        info_ref == 0 && gap > tol && break
    end
    @test gap > tol
    F, ipiv, info = ka_lu_on_device(A)
    @test info == 0
    @test ipiv == ipiv_ref
    err, ρ = ka_lu_backward_error(A, F, ipiv)
    @test err <= tol * ρ
end

@testset "blocked LU backward error of the solve: $T, κ∞ = $κ_t" for T in ELTYPES,
    κ_t in (10, 1000)

    R = real(T)
    W = ka_lu_wide(T)
    m_lu = LUFactorization()
    @testset "n = $n" for n in (1, 15, 16, 17, 19, 31, 32, 33, 35, 65, 130)
        A, κ = ka_lu_permuted(Xoshiro(0x5d + n + κ_t), T, n, κ_t)
        # a single column has κ∞ = 1
        @test n == 1 ? isapprox(κ, 1; rtol = 8 * eps(Float64)) : 0.99 * κ_t <= κ <= κ_t
        b = ka_qr_randn(Xoshiro(0x5e + n), T, n)
        x_dev = JLArray(zeros(T, n))
        prob = NonlinearProblem(x_dev, ka_noop)
        fac = factorize!!(dense_factor(m_lu, prob, x_dev, nothing), m_lu, JLArray(A))
        @test fac isa DeviceLU
        @test fac.info == 0
        x = W.(Array(ldiv!!(similar(x_dev), fac, JLArray(b))))
        A_w, b_w = W.(A), W.(b)
        bwd = norm(A_w * x - b_w) / (opnorm(A_w) * norm(x) + norm(b_w))
        @test bwd <= 16 * n * Float64(eps(R))
    end
end

@testset "blocked LU status: zero column at k = $k, $T" for T in ELTYPES,
    k in (1, 32, 33, 35)

    n = 35
    tol = 16 * n * Float64(eps(real(T)))
    A, _ = ka_lu_permuted(Xoshiro(0x58 + k), T, n, 10)
    A[:, k] .= zero(T)
    F, ipiv, info = ka_lu_on_device(A)
    @test info == k
    @test iszero(F[k, k])
    # the factorisation continues past the zero pivot and creates no `NaN`
    @test all(isfinite, F)
    @test all(j -> ipiv[j] in j:n, 1:n)
    # the columns after the zero one are factorised as the reference factorises them
    F_ref, ipiv_ref, info_ref, _ = ka_lu_reference!(copy(A))
    @test info_ref == k
    @test ipiv == ipiv_ref
    @test ka_lu_disagreement(F, F_ref) <= tol
    # a second zero column after the first: the first zero pivot is the status
    if k < n
        A[:, n] .= zero(T)
        F2, _, info2 = ka_lu_on_device(A)
        @test info2 == k
        @test iszero(F2[k, k]) && iszero(F2[n, n])
    end
end

# A column whose pivot is zero is used in no update: an `Inf` in its pivot row, in the panel and
# right of it, stays the one entry of `U` that is not finite, and no `NaN` reaches the rows below
@testset "blocked LU status: Inf in the row of a zero pivot at k = $k, $T" for T in ELTYPES,
    k in (5, 33)

    n = 35
    A, _ = ka_qr_matrix(Xoshiro(0x59 + k), T, n, n, 10)
    A[:, k] .= zero(T)
    # the pivots of the other columns are their diagonal entries, so row `k` stays in place
    _, ipiv_ref, _, _ = ka_lu_reference!(copy(A))
    @test ipiv_ref == 1:n
    for j in (k + 1, n)
        A_inf = copy(A)
        A_inf[k, j] = T(Inf)
        F, ipiv, info = ka_lu_on_device(A_inf)
        @test info == k
        @test ipiv == 1:n
        @test count(!isfinite, F) == 1 && !isfinite(F[k, j])
    end
end

@testset "blocked LU pivot ties pick the first row: $T" for T in ELTYPES
    n = 300
    @test GeometricSolvers.KA_LU_PANEL_WORKGROUP == 256
    # a tie between rows `r₁ < r₂` of column `c`, where the work-item `(i - c) mod 256 + 1` of the
    # panel kernel reads row `i`: in two work-items, in one work-item (`r₂ = r₁ + 256`), with `r₁`
    # in the later work-item (`(33, 288, 290)`), rows 32 and 33 at the end of the second panel,
    # and the diagonal row in the last panel
    for (c, r₁, r₂) in ((1, 2, 5), (1, 3, 259), (33, 288, 290), (33, 40, 300), (31, 32, 33),
        (299, 299, 300))
        A = Matrix{T}(I, n, n) .* T(0.5)
        A[r₁, c] = T(4)
        # `|re| + |im|` ties, not `abs`
        A[r₂, c] = T <: Complex ? T(-2, 2) : T(-4)
        A[c, c] = c == r₁ ? T(4) : T(0.5)
        F, ipiv, info = ka_lu_on_device(A)
        @test info == 0
        @test ipiv[c] == r₁
        F_ref, ipiv_ref, _, _ = ka_lu_reference!(copy(A))
        @test ipiv == ipiv_ref
        @test ka_lu_disagreement(F, F_ref) <= 8 * Float64(eps(real(T)))
    end
end

@testset "blocked LU edges on JLArray: $T" for T in ELTYPES
    n = 35
    A, _ = ka_lu_permuted(Xoshiro(0xee), T, n, 10)
    # NaN or Inf in the pivot columns 1 and 33: no throw, a pivot row of each column in `k:n`, a
    # factor that is not finite, and the pivot rows and the non-finite entries of the reference
    for bad in (T(NaN), T(Inf))
        A_bad = copy(A)
        A_bad[3, 1] = bad
        A_bad[5, 33] = bad
        F, ipiv, _ = ka_lu_on_device(A_bad)
        @test all(j -> ipiv[j] in j:n, 1:n)
        @test !all(isfinite, F)
        F_ref, ipiv_ref, _, _ = ka_lu_reference!(copy(A_bad))
        @test ipiv == ipiv_ref
        @test isfinite.(F) == isfinite.(F_ref)
        # an `Inf` is a largest candidate; a `NaN` below the diagonal ranks below every other one
        @test isnan(bad) ? ipiv[1] != 3 : ipiv[1] == 3
        # a column of `NaN` only, right of a finite factor: the diagonal row is the pivot
        A_col = copy(A)
        A_col[:, 33] .= T(NaN)
        F_col, ipiv_col, _ = ka_lu_on_device(A_col)
        @test all(j -> ipiv_col[j] in j:n, 1:n)
        @test !all(isfinite, F_col)
        @test all(isfinite, F_col[:, 1:32])
        @test ipiv_col[33] == 33
        F_col_ref, ipiv_col_ref, _, _ = ka_lu_reference!(copy(A_col))
        @test ipiv_col == ipiv_col_ref
        @test isfinite.(F_col) == isfinite.(F_col_ref)
    end
    # a `NaN` on the diagonal is the pivot of its column, in the first column of a panel and in
    # the second, on a matrix whose pivots are its diagonal entries, also above an `Inf`
    A_d, _ = ka_qr_matrix(Xoshiro(0x5e), T, n, n, 10)
    @test ka_lu_reference!(copy(A_d))[2] == 1:n
    for c in (1, 2), below in (false, true)

        A_nan = copy(A_d)
        A_nan[c, c] = T(NaN)
        below && (A_nan[c + 3, c] = T(Inf))
        F, ipiv, _ = ka_lu_on_device(A_nan)
        @test ipiv[c] == c
        @test !all(isfinite, F)
        F_ref, ipiv_ref, _, _ = ka_lu_reference!(copy(A_nan))
        @test ipiv_ref[c] == c
        @test ipiv == ipiv_ref
        @test isfinite.(F) == isfinite.(F_ref)
    end
    # a `NaN` below a zero pivot is used in no update: in the rows of the panel `(5, 10)` and in
    # the rows below it `(5, 20)`, `(17, 35)`, it stays the one entry that is not finite, as in the
    # reference
    for (k, r) in ((5, 10), (5, 20), (17, 35))
        A_z, _ = ka_qr_matrix(Xoshiro(0x59 + k), T, n, n, 10)
        A_z[:, k] .= zero(T)
        A_z[r, k] = T(NaN)
        F, ipiv, info = ka_lu_on_device(A_z)
        F_ref, ipiv_ref, info_ref, _ = ka_lu_reference!(copy(A_z))
        @test info == info_ref == k
        @test ipiv == ipiv_ref
        @test isfinite.(F) == isfinite.(F_ref)
    end
    # one column, and a matrix of one entry that is zero
    F1, ipiv1, info1 = ka_lu_on_device(T[3;;])
    @test F1 == T[3;;] && ipiv1 == Int32[1] && info1 == 0
    F0, ipiv0, info0 = ka_lu_on_device(zeros(T, 1, 1))
    @test iszero(F0[1, 1]) && ipiv0 == Int32[1] && info0 == 1
end

# The multipliers are those of the unblocked algorithm: at a matrix scaled to an end of the
# exponent range the factor is finite where the reference is, and agrees with it there
@testset "blocked LU at scale $label: $T" for T in REAL_ELTYPES,
    (label, s) in (("4√floatmax", 4 * sqrt(floatmax(T))), ("floatmax/8", floatmax(T) / 8),
        ("floatmin", floatmin(T)))

    n = 35
    A, _ = ka_lu_permuted(Xoshiro(0x5ca1f), T, n, 100)
    A_s = A .* s
    @test all(isfinite, A_s)
    F, ipiv, info = ka_lu_on_device(A_s)
    F_ref, ipiv_ref, info_ref, _ = ka_lu_reference!(copy(A_s))
    @test info == info_ref
    @test ipiv == ipiv_ref
    @test isfinite.(F) == isfinite.(F_ref)
    @test ka_lu_disagreement(F, F_ref) <= 16 * n * Float64(eps(T))
end

# A matrix at `floatmax(T) / 8` whose reference elimination overflows to `Inf` and then to `NaN`:
# the factor has the pivot rows of the reference and is finite exactly where the reference is
@testset "blocked LU at floatmax/8 where the reference overflows: $T" for T in REAL_ELTYPES
    n = 35
    tol = 16 * n * Float64(eps(T))
    # the matrix of the factor testset at `n = 35`
    local A
    for seed in 1:32
        A = ka_qr_randn(Xoshiro(0x1c + 256 * seed + n), T, n, n)
        _, _, info_ref, gap = ka_lu_reference!(copy(A))
        info_ref == 0 && gap > tol && break
    end
    A_s = A .* (floatmax(T) / 8)
    @test all(isfinite, A_s)
    F, ipiv, info = ka_lu_on_device(A_s)
    F_ref, ipiv_ref, info_ref, _ = ka_lu_reference!(copy(A_s))
    @test any(isnan, F_ref) && any(isfinite, F_ref)
    @test info == info_ref
    @test ipiv == ipiv_ref
    @test isfinite.(F) == isfinite.(F_ref)
    @test ka_lu_disagreement(F, F_ref) <= tol
end

# Two equal rows cancel exactly: the multiplier of a row by its twin is one, also for a complex
# entry, where `z / z` is not one for some `z`
@testset "blocked LU of two equal rows is singular: $T" for T in ELTYPES
    rng = Xoshiro(42)
    infos = map(1:100) do _
        r = randn(rng, T, 2)
        ka_lu_on_device(T[r[1] r[2]; r[1] r[2]])[3]
    end
    @test count(==(2), infos) == 100
end

# The workgroup memory of the kernels grows with the size of the element type; the values of the
# factor agree with the host reference of the same matrix
@testset "blocked LU of a complex Dual matrix of $N partials" for N in (8, 12)
    n = 35
    A, _ = ka_lu_permuted(Xoshiro(9), ComplexF32, n, 10)
    rng = Xoshiro(10)
    dual(x) = ForwardDiff.Dual{Nothing}(x,
        ForwardDiff.Partials(ntuple(_ -> Float32(randn(rng)), Val(N))))
    Ad = [complex(dual(real(z)), dual(imag(z))) for z in A]
    @test eltype(Ad) === Complex{ForwardDiff.Dual{Nothing, Float32, N}}
    value(z) = complex(ForwardDiff.value(real(z)), ForwardDiff.value(imag(z)))
    finite(z) = all(isfinite, ForwardDiff.partials(real(z))) &&
                all(isfinite, ForwardDiff.partials(imag(z))) && isfinite(value(z))
    F, ipiv, info = ka_lu_on_device(Ad)
    @test info == 0
    @test all(finite, F)
    F_ref, ipiv_ref, info_ref, _ = ka_lu_reference!(copy(Ad))
    @test info_ref == 0
    @test ipiv == ipiv_ref
    @test ka_lu_disagreement(value.(F), value.(F_ref)) <= 16 * n * Float64(eps(Float32))
end

@testset "DeviceLU on a JLArray: a vector of another length ($T)" for T in ELTYPES
    allowscalar(false)
    m = LUFactorization()
    fac = factorize!!(dense_factor(m, nothing, JLArray(zeros(T, 2)), nothing), m,
        JLArray(T[4 0; 0 9]))
    @test fac isa DeviceLU
    @test returncode(fac) === SUCCESS
    for k in (0, 1, 3)
        msg = Regex("^DimensionMismatch: d has length $k, the LU factor \\(2, 2\\)")
        @test_throws msg backsolve!(fac, JLArray(ones(T, k)))
        @test_throws msg GeometricSolvers.ka_lu_backsolve!(
            fac.factors, fac.ipiv, JLArray(ones(T, k)))
    end
end

@testset "DeviceQR on a JLArray: a vector of another length ($T)" for T in ELTYPES
    allowscalar(false)
    m = QRFactorization()
    fac = factorize!!(dense_factor(m, nothing, JLArray(zeros(T, 2)), nothing), m,
        JLArray(T[4 0; 0 9]))
    @test fac isa DeviceQR
    @test returncode(fac) === SUCCESS
    for k in (0, 1, 3)
        msg = Regex("^DimensionMismatch: d has length $k, the QR factor \\(2, 2\\)")
        @test_throws msg backsolve!(fac, JLArray(ones(T, k)))
        @test_throws msg GeometricSolvers.ka_qr_backsolve!(
            fac.factors, fac.τ, JLArray(ones(T, k)))
    end

    fac_rect = factorize!!(
        GeometricSolvers.init_linear(m, nothing, JLArray(zeros(T, 2)), 3), m,
        JLArray(T[4 0; 0 9; 1 1]))
    @test fac_rect isa DeviceQR
    @test returncode(fac_rect) === SUCCESS
    for k in (0, 1, 2, 4)
        msg_d = Regex("^DimensionMismatch: d has length $k, the QR factor \\(3, 2\\)")
        msg_rhs = Regex("^DimensionMismatch: rhs has length $k, the QR factor \\(3, 2\\)")
        @test_throws msg_d backsolve!(fac_rect, JLArray(ones(T, k)))
        @test_throws msg_rhs GeometricSolvers.backsolve_shifted!(
            fac_rect, JLArray(ones(T, 2)), JLArray(ones(T, k)))
    end
    for k in (0, 1, 3, 4)
        msg = Regex("^DimensionMismatch: d has length $k, the QR factor \\(3, 2\\)")
        @test_throws msg GeometricSolvers.backsolve_shifted!(
            fac_rect, JLArray(ones(T, k)), JLArray(ones(T, 3)))
    end
end

@testset "DeviceSVD on a JLArray: a vector of another length ($T)" for T in ELTYPES
    allowscalar(false)
    m = SVDFactorization()
    fac = factorize!!(dense_factor(m, nothing, JLArray(zeros(T, 2)), nothing), m,
        JLArray(T[4 0; 0 9]))
    @test fac isa DeviceSVD
    @test returncode(fac) === SUCCESS
    for k in (0, 1, 3)
        msg_r = Regex("^DimensionMismatch: r has length $k, the SVD factor \\(2, 2\\)")
        msg_d = Regex("^DimensionMismatch: d has length $k, the SVD factor \\(2, 2\\)")
        @test_throws msg_d backsolve!(fac, JLArray(ones(T, k)))
        @test_throws msg_r GeometricSolvers.backsolve_shifted!(fac, JLArray(ones(T, k)))
        @test_throws msg_r GeometricSolvers.backsolve_shifted!(
            fac, JLArray(ones(T, 2)), JLArray(ones(T, k)))
        @test_throws msg_d GeometricSolvers.backsolve_shifted!(
            fac, JLArray(ones(T, k)), JLArray(ones(T, 2)))
        @test_throws msg_r GeometricSolvers.ka_svd_backsolve!(
            fac, JLArray(ones(T, 2)), JLArray(ones(T, k)), false)
        @test_throws msg_d GeometricSolvers.ka_svd_backsolve!(
            fac, JLArray(ones(T, k)), JLArray(ones(T, 2)), false)
    end

    A_rect = T[4 0; 0 9; 1 1]
    fac_rect = factorize!!(
        GeometricSolvers.init_linear(m, nothing, JLArray(zeros(T, 2)), 3), m,
        JLArray(A_rect))
    @test fac_rect isa DeviceSVD
    @test returncode(fac_rect) === SUCCESS
    rhs_rect = T[1, 2, 3]
    d_in = JLArray(copy(rhs_rect))
    @test backsolve!(fac_rect, d_in) === d_in
    @test isapprox(Array(d_in)[1:2],
        GeometricSolvers.ldexp2.(A_rect \ rhs_rect, fac_rect.scale_exponent);
        rtol = 64 * eps(real(T)))
    fac_rect_zero = factorize!!(
        GeometricSolvers.init_linear(m, nothing, JLArray(zeros(T, 2)), 3), m,
        JLArray(zeros(T, 3, 2)))
    d_zero = JLArray(ones(T, 3))
    @test backsolve!(fac_rect_zero, d_zero) === d_zero
    @test Array(d_zero)[1:2] == zeros(T, 2)
    for k in (0, 1, 2, 4)
        msg_d_rect = Regex("^DimensionMismatch: d has length $k, the SVD factor \\(3, 2\\)")
        msg_r = Regex("^DimensionMismatch: r has length $k, the SVD factor \\(3, 2\\)")
        @test_throws msg_d_rect backsolve!(fac_rect, JLArray(ones(T, k)))
        @test_throws msg_r GeometricSolvers.backsolve_shifted!(
            fac_rect, JLArray(ones(T, 2)), JLArray(ones(T, k)))
        @test_throws msg_r GeometricSolvers.ka_svd_backsolve!(
            fac_rect, JLArray(ones(T, 2)), JLArray(ones(T, k)), false)
    end
    for k in (0, 1, 3, 4)
        msg_d = Regex("^DimensionMismatch: d has length $k, the SVD factor \\(3, 2\\)")
        @test_throws msg_d GeometricSolvers.backsolve_shifted!(
            fac_rect, JLArray(ones(T, k)), JLArray(ones(T, 3)))
        @test_throws msg_d GeometricSolvers.ka_svd_backsolve!(
            fac_rect, JLArray(ones(T, k)), JLArray(ones(T, 3)), false)
    end

    fac_empty = factorize!!(dense_factor(m, nothing, JLArray(zeros(T, 0)), nothing), m,
        JLArray(zeros(T, 0, 0)))
    @test fac_empty isa DeviceSVD
    @test returncode(fac_empty) === SUCCESS
    @test_throws r"^DimensionMismatch: r has length 1, the SVD factor \(0, 0\)" GeometricSolvers.ka_svd_backsolve!(
        fac_empty, JLArray(zeros(T, 0)), JLArray(ones(T, 1)), false)
    @test_throws r"^DimensionMismatch: d has length 1, the SVD factor \(0, 0\)" GeometricSolvers.ka_svd_backsolve!(
        fac_empty, JLArray(ones(T, 1)), JLArray(zeros(T, 0)), false)
end

@testset "the shift of a CSR matrix: $T on $S" for T in ELTYPES, S in (Array, JLArray)
    # row 3 holds its diagonal entry alone, and `J` is not symmetric, in values and in pattern
    J = T[4 1 0 0; 0 5 2 0; 0 0 6 0; 3 0 7 8]
    w = T[2, 0, 3, 1 // 2]
    # not symmetric, and zero outside the pattern of `J`
    M = T[2 3 0 0; 0 0 5 0; 0 0 1 0; 7 0 0 1//2]
    c = real(T)(3) / 4
    # each mass and its dense form
    masses = (("I", I, Matrix{T}(I, 4, 4)), ("vector", S(w), Matrix(Diagonal(w))),
        ("dense", S(M), M), ("CSR", csr_arrays(S, M), M))
    @testset "$name" for (name, mass, reference) in masses
        a = csr_arrays(S, J)
        @test csr_holds(a.rowptr, a.colval, mass)
        @test csr_shift!(a.nzval, a.rowptr, a.colval, c, mass) === a.nzval
        # each value is a small dyadic rational, so the sums are exact
        @test Array(a.nzval) == csr_arrays(Array, J .+ c .* reference).nzval
        # a shift that is not finite reaches the entries of the mass alone
        b = csr_arrays(S, J)
        csr_shift!(b.nzval, b.rowptr, b.colval, real(T)(Inf), mass)
        touched = [!iszero(reference[i, j]) for i in 1:4 for j in 1:4 if !iszero(J[i, j])]
        @test .!isfinite.(Array(b.nzval)) == touched
    end
    @testset "a dense matrix shifted by a CSR mass" begin
        D = S(copy(J))
        @test csr_add!(D, c, csr_arrays(S, M)) === D
        @test Array(D) == J .+ c .* M
        # a stored zero in the CSR mass adds nothing even when `c` is not finite
        M0 = (;
            rowptr = S(Int32[1, 3, 4]), colval = S(Int32[1, 2, 2]), nzval = S(T[1, 0, 2]))
        D0 = S(T[1 2; 3 4])
        csr_add!(D0, real(T)(Inf), M0)
        @test .!isfinite.(Array(D0)) == Bool[true false; false true]
    end
    @testset "a pattern that lacks a position" begin
        # the pattern has no diagonal entry in row 2, and no entry (1, 3)
        P = csr_arrays(S, T[1 1 0; 1 0 1; 0 0 1])
        holds(mass) = csr_holds(P.rowptr, P.colval, mass)
        @test !holds(I)
        @test !holds(S(T[1, 1, 1]))
        @test holds(S(T[1, 0, 1]))
        for (i, j, held) in ((1, 2, true), (2, 1, true), (1, 3, false), (3, 1, false))
            E = zeros(T, 3, 3)
            E[i, j] = 1
            @test holds(S(E)) == held
            @test holds(csr_arrays(S, E)) == held
        end
    end
    @testset "0 × 0" begin
        P = csr_arrays(S, zeros(T, 0, 0))
        @test csr_holds(P.rowptr, P.colval, I)
        @test isempty(csr_shift!(P.nzval, P.rowptr, P.colval, c, I))
    end
end
