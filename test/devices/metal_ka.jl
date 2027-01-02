using ForwardDiff: ForwardDiff
using GPUArraysCore: allowscalar
using LinearAlgebra: BLAS, Diagonal, I, cond, norm, opnorm, qr
using Metal
using Random: Xoshiro
using Test

using GeometricSolvers
using GeometricSolvers: DeviceCholesky, DeviceLDLT, DeviceLU, DeviceQR, DeviceSVD
using GeometricSolvers: CholeskyFactorization, LDLTFactorization, LUFactorization, Newton,
                        NonlinearProblem
using GeometricSolvers: Options, QRFactorization, SVDFactorization
using GeometricSolvers: backsolve!, dense_factor, factorize!!, init, init_linear,
                        jacobi_tolerance, ldiv!!, returncode, solve, solve!

include("../helpers/matrix.jl")
include("../helpers/metal_device.jl")
include("../helpers/ka_qr.jl")
include("../helpers/ka_lu.jl")
include("../helpers/csr.jl")

if Metal.functional() && !on_virtual_gpu()
    allowscalar(false)
    old_blas_threads = BLAS.get_num_threads()
    BLAS.set_num_threads(1)

    const METAL_ELTYPES = filter(T -> real(T) === Float32, ELTYPES)

    function metal_well_conditioned(T::Type, n::Int, seed::Integer = 0x5eed)
        rng = Xoshiro(seed)
        if n <= 256
            A = randn(rng, T, n, n) + T(2 * n) * I
        else
            A = Matrix{T}(Diagonal(T(2 * n) .+ randn(rng, T, n)))
            A[1:16, 1:16] .+= randn(rng, T, 16, 16)
            A[(n - 15):n, (n - 15):n] .+= randn(rng, T, 16, 16)
        end
        b = randn(rng, T, n)
        return A, b
    end

    function metal_rank_deficient(seed::Integer, ::Type{T}, n::Int, r::Int) where {T}
        rng = Xoshiro(seed)
        U = Matrix{T}(qr(randn(rng, T, n, n)).Q)
        V = Matrix{T}(qr(randn(rng, T, n, n)).Q)
        Σ = real(T)[i <= r ? real(T)(0.5)^(i - 1) : zero(real(T)) for i in 1:n]
        return U * Diagonal(Σ) * V'
    end

    metal_wide_eltype(::Type{T}) where {T <: Real} = Float64
    metal_wide_eltype(::Type{T}) where {T <: Complex} = ComplexF64
    metal_noop(r, y, p) = nothing

    @testset "Metal KA LU and QR agree with CPU solves at n = $n" for n in (1, 16, 256)
        @testset "T = $T" for T in METAL_ELTYPES
            for M in (LUFactorization, QRFactorization)
                m = M()
                A_cpu, b_cpu = metal_well_conditioned(T, n)
                κ = Float64(cond(A_cpu, Inf))
                @test κ <= 10.0

                x_cpu_init = zeros(T, n)
                prob_cpu = NonlinearProblem(x_cpu_init, metal_noop)
                fac_cpu = dense_factor(m, prob_cpu, x_cpu_init, nothing)
                copyto!(fac_cpu.factors, A_cpu)
                fac_cpu = factorize!!(fac_cpu, m, fac_cpu.factors)
                @test fac_cpu.info == 0
                d_cpu = ldiv!!(similar(x_cpu_init), fac_cpu, copy(b_cpu))

                x_dev = MtlArray(zeros(T, n))
                b_dev = MtlArray(b_cpu)
                prob_dev = NonlinearProblem(x_dev, metal_noop)
                fac_dev = dense_factor(m, prob_dev, x_dev, nothing)
                @test fac_dev isa (M === LUFactorization ? DeviceLU : DeviceQR)
                copyto!(fac_dev.factors, MtlArray(A_cpu))
                fac_dev = factorize!!(fac_dev, m, fac_dev.factors)
                @test fac_dev.info == 0
                @test returncode(fac_dev) === SUCCESS
                d_dev = ldiv!!(similar(x_dev), fac_dev, b_dev)
                @test d_dev isa MtlVector{T}

                x_h = Array(d_dev)
                eps32 = Float64(eps(Float32))
                bwd = norm(A_cpu * x_h - b_cpu, Inf) / (opnorm(A_cpu, Inf) * norm(x_h, Inf))
                @test bwd <= 4 * n * eps32

                fwd = norm(x_h - d_cpu, Inf) / norm(d_cpu, Inf)
                @test fwd <= 8 * n * eps32 * κ
            end
        end
    end

    # Metal has no vendor QR, so `factorize!!` runs the blocked KA kernels: with
    # `KA_QR_BLOCK = 16`, two full panels and a partial one at n = 35, nine panels at n = 130
    @testset "Metal KA blocked QR at n = $n: $T" for n in (35, 130), T in METAL_ELTYPES

        W = metal_wide_eltype(T)
        tol = 16 * n * Float64(eps(Float32))
        A, κ = ka_qr_matrix(Xoshiro(0xd4 + n), T, n, n, 100)
        @test κ <= 100
        b = ka_qr_randn(Xoshiro(0xd5 + n), T, n)
        m = QRFactorization()
        x_dev = MtlArray(zeros(T, n))
        fac = dense_factor(m, NonlinearProblem(x_dev, metal_noop), x_dev, nothing)
        @test fac isa DeviceQR
        fac = factorize!!(fac, m, MtlArray(A))
        @test fac.info == 0
        @test which(factorize!!, (typeof(fac), typeof(m), MtlMatrix{T})).module ===
              GeometricSolvers
        # the factor is that of `A / 2^e`, a power of two that the load chooses
        A_e = A .* T(2.0^(-fac.scale_exponent))
        F_dev, τ_dev = Array(fac.factors), Array(fac.τ)
        R = W[i <= j ? F_dev[i, j] : zero(W) for i in 1:n, j in 1:n]
        Q = ka_qr_thin_q(F_dev, τ_dev, W)
        @test norm(W.(A_e) - Q * R) <= tol * norm(W.(A_e))
        @test norm(Q' * Q - I) <= tol
        F_ref, τ_ref, _ = ka_qr_reference!(copy(A_e))
        @test ka_qr_disagreement(F_dev, τ_dev, F_ref, τ_ref) <= tol
        x = W.(Array(ldiv!!(similar(x_dev), fac, MtlArray(b))))
        bwd = norm(W.(A) * x - W.(b)) / (opnorm(W.(A)) * norm(x) + norm(W.(b)))
        @test bwd <= tol

        # a zero column in the third panel, the last one at n = 35, and NaN in the first and the
        # third panel
        A_z = copy(A)
        A_z[:, 33] .= zero(T)
        fac_z = factorize!!(fac, m, MtlArray(A_z))
        @test fac_z.info == 33
        @test Array(fac_z.τ)[33] == 0
        A_nan = copy(A)
        A_nan[3, 1] = T(NaN32)
        A_nan[5, 33] = T(NaN32)
        fac_nan = factorize!!(fac, m, MtlArray(A_nan))
        @test !all(isfinite, Array(fac_nan.factors))
        @test fac_nan.info == ka_qr_reference!(A_nan .* T(2.0^(-fac_nan.scale_exponent)))[3]
    end

    # A complex matrix of `ForwardDiff.Dual` entries with many partials: the panel kernel's
    # workgroup memory grows with the size of the element type and fits the 32 KiB of Metal here;
    # the values of the factor agree with the host reference of the same matrix
    @testset "Metal KA blocked QR of a complex Dual matrix of $N partials" for N in (8, 12)
        n = 35
        b = GeometricSolvers.KA_QR_BLOCK
        A, _ = ka_qr_matrix(Xoshiro(7), ComplexF32, n, n, 10)
        rng = Xoshiro(8)
        dual(x) = ForwardDiff.Dual{Nothing}(x,
            ForwardDiff.Partials(ntuple(_ -> Float32(randn(rng)), Val(N))))
        Ad = [complex(dual(real(z)), dual(imag(z))) for z in A]
        F = eltype(Ad)
        @test F === Complex{ForwardDiff.Dual{Nothing, Float32, N}}
        value(z) = complex(ForwardDiff.value(real(z)), ForwardDiff.value(imag(z)))
        finite(z) = all(isfinite, ForwardDiff.partials(real(z))) &&
                    all(isfinite, ForwardDiff.partials(imag(z))) && isfinite(value(z))
        A_dev = MtlArray(Ad)
        τ_dev = MtlArray(zeros(F, n))
        info = GeometricSolvers.ka_qr!(
            A_dev, τ_dev, MtlArray(zeros(F, b, b)), MtlArray(zeros(Int32, 1)))
        @test info == 0
        F_dev, τ_h = Array(A_dev), Array(τ_dev)
        @test all(finite, F_dev) && all(finite, τ_h)
        F_ref, τ_ref, info_ref = ka_qr_reference!(copy(Ad))
        @test info_ref == 0
        @test ka_qr_disagreement(value.(F_dev), value.(τ_h), value.(F_ref), value.(τ_ref)) <=
              16 * n * Float64(eps(Float32))
    end

    # `factorize!!` of a real `Float32` matrix runs MPS on Metal, so these rows call the KA
    # factorisation `ka_factorize_lu!` directly: with `KA_LU_BLOCK = 16`, two full panels and a
    # partial one at n = 35, nine panels at n = 130
    @testset "Metal KA blocked LU at n = $n: $T" for n in (35, 130), T in METAL_ELTYPES

        tol = 16 * n * Float64(eps(Float32))
        # the first seed whose pivot candidates are apart by more than `tol` in the reference
        local A, ipiv_ref, gap
        for seed in 1:32
            A = ka_qr_randn(Xoshiro(0xd6 + 256 * seed + n), T, n, n)
            _, ipiv_ref, info_ref, gap = ka_lu_reference!(copy(A))
            info_ref == 0 && gap > tol && break
        end
        @test gap > tol
        m = LUFactorization()
        x_dev = MtlArray(zeros(T, n))
        fac = dense_factor(m, NonlinearProblem(x_dev, metal_noop), x_dev, nothing)
        @test fac isa DeviceLU
        fac = GeometricSolvers.ka_factorize_lu!(fac, MtlArray(A))
        @test fac.info == 0
        # the factor is that of `A / 2^e`, a power of two that the load chooses
        A_e = A .* T(2.0^(-fac.scale_exponent))
        F_dev, ipiv_dev = Array(fac.factors), Array(fac.ipiv)
        @test ipiv_dev == ipiv_ref
        err, ρ = ka_lu_backward_error(A_e, F_dev, ipiv_dev)
        @test err <= tol * ρ
        b = ka_qr_randn(Xoshiro(0xd7 + n), T, n)
        W = metal_wide_eltype(T)
        x = W.(Array(GeometricSolvers.ka_lu_backsolve!(fac.factors, fac.ipiv, MtlArray(b))))
        A_w = W.(A_e)
        bwd = norm(A_w * x - W.(b)) / (opnorm(A_w) * norm(x) + norm(W.(b)))
        @test bwd <= tol

        # a zero column in the third panel, a second one in the last panel, and NaN in the first
        # and the third panel
        A_z = copy(A)
        A_z[:, 33] .= zero(T)
        A_z[:, n] .= zero(T)
        # against the reference of the matrix that the load scales: the pivot rows of the
        # sub-group reduction of `@groupreduce` on Metal and the entries that are finite
        fac_z = GeometricSolvers.ka_factorize_lu!(fac, MtlArray(A_z))
        @test fac_z.info == 33
        @test all(isfinite, Array(fac_z.factors))
        _, ipiv_zr, _, _ = ka_lu_reference!(A_z .* T(2.0^(-fac_z.scale_exponent)))
        @test Array(fac_z.ipiv) == ipiv_zr
        A_nan = copy(A)
        A_nan[3, 1] = T(NaN32)
        A_nan[5, 33] = T(NaN32)
        fac_nan = GeometricSolvers.ka_factorize_lu!(fac, MtlArray(A_nan))
        F_nanr, ipiv_nanr, _, _ = ka_lu_reference!(A_nan .*
                                                   T(2.0^(-fac_nan.scale_exponent)))
        @test Array(fac_nan.ipiv) == ipiv_nanr
        @test !all(isfinite, Array(fac_nan.factors))
        @test isfinite.(Array(fac_nan.factors)) == isfinite.(F_nanr)

        # a tie in column 33 between rows 96 and 98, which two work-items hold: the first row
        if n == 130
            A_t = Matrix{T}(I, n, n) .* T(0.5)
            A_t[96, 33] = T(4)
            A_t[98, 33] = T(-4)
            fac_t = GeometricSolvers.ka_factorize_lu!(fac, MtlArray(A_t))
            @test fac_t.info == 0
            @test Array(fac_t.ipiv)[33] == 96
        end
    end

    # A complex matrix of `ForwardDiff.Dual` entries with many partials: the workgroup memory of
    # the LU kernels grows with the size of the element type and fits the 32 KiB of Metal here;
    # the values of the factor agree with the host reference of the same matrix
    @testset "Metal KA blocked LU of a complex Dual matrix of $N partials" for N in (8, 12)
        n = 35
        A, _ = ka_qr_matrix(Xoshiro(9), ComplexF32, n, n, 10)
        A = A[sortperm(rand(Xoshiro(9), n)), :]
        rng = Xoshiro(10)
        dual(x) = ForwardDiff.Dual{Nothing}(x,
            ForwardDiff.Partials(ntuple(_ -> Float32(randn(rng)), Val(N))))
        Ad = [complex(dual(real(z)), dual(imag(z))) for z in A]
        F = eltype(Ad)
        @test F === Complex{ForwardDiff.Dual{Nothing, Float32, N}}
        value(z) = complex(ForwardDiff.value(real(z)), ForwardDiff.value(imag(z)))
        finite(z) = all(isfinite, ForwardDiff.partials(real(z))) &&
                    all(isfinite, ForwardDiff.partials(imag(z))) && isfinite(value(z))
        A_dev = MtlArray(Ad)
        ipiv_dev = MtlArray(zeros(Int32, n))
        info = GeometricSolvers.ka_lu!(A_dev, ipiv_dev, MtlArray(zeros(Int32, 1)))
        @test info == 0
        F_dev = Array(A_dev)
        @test all(finite, F_dev)
        F_ref, ipiv_ref, info_ref, _ = ka_lu_reference!(copy(Ad))
        @test info_ref == 0
        @test Array(ipiv_dev) == ipiv_ref
        @test ka_lu_disagreement(value.(F_dev), value.(F_ref)) <=
              16 * n * Float64(eps(Float32))
    end

    @testset "Metal KA LDLT on Hermitian indefinite matrices: $T, n = $n" for T in METAL_ELTYPES,
        n in (2, 16, 65)

        # A zero-diagonal matrix forces the 2 × 2 pivot blocks; a diagonally dominant one takes
        # 1 × 1 pivots, whose step is `one(F) / d11` because a `ComplexF32` Metal build rejects
        # `inv` of a complex value
        rng = Xoshiro(0x1d17 + n)
        S = Matrix{T}(randn(rng, T, n, n))
        H = T <: Real ? (S + transpose(S)) / 2 : (S + S') / 2
        A_z = copy(H)
        for i in 1:n
            A_z[i, i] = zero(T)
        end
        A_d = H + T(4 * n) * I
        b = randn(rng, T, n)

        for A in (A_z, A_d)
            m = LDLTFactorization()
            fac = dense_factor(m, nothing, MtlArray(b), nothing)
            @test fac isa DeviceLDLT
            fac = factorize!!(fac, m, MtlArray(A))
            @test fac.info == 0
            @test fac.hermitian === true
            @test returncode(fac) === SUCCESS
            # the pivot record names the branch: a negative entry is a 2 × 2 block
            piv = Array(fac.ipiv)
            @test A === A_z ? any(<(0), piv) : all(>(0), piv)
            d = ldiv!!(similar(MtlArray(b)), fac, MtlArray(b))
            @test d isa MtlVector{T}
            x = Array(d)
            bwd = norm(A * x - b) / (opnorm(A) * norm(x) + norm(b))
            @test bwd <= 10 * n * eps(Float32)
        end
    end

    @testset "Metal KA Cholesky agrees with the host DenseCholesky: $T, n = $n" for T in METAL_ELTYPES,
        n in (1, 4, 64, 65, 128)

        # one workgroup of 64 work-items: below it, at it and above it; `G Gᴴ / n + I` is
        # Hermitian positive definite, and the bound takes its `κ∞`
        rng = Xoshiro(0xc401 + n)
        G = randn(rng, T, n, n)
        A = G * G' / n + Matrix{T}(I, n, n)
        A = (A + A') / 2
        b = randn(rng, T, n)
        κ = Float64(cond(A, Inf))
        m = CholeskyFactorization()
        fh = factorize!!(dense_factor(m, nothing, b, nothing), m, A)
        xh = ldiv!!(similar(b), fh, b)
        fac = dense_factor(m, nothing, MtlArray(b), nothing)
        @test fac isa DeviceCholesky
        fac = factorize!!(fac, m, MtlArray(A))
        @test fac.info == 0
        @test returncode(fac) === SUCCESS
        d = ldiv!!(similar(MtlArray(b)), fac, MtlArray(b))
        @test d isa MtlVector{T}
        x = Array(d)
        @test norm(x - xh, Inf) <= 8 * n * eps(Float32) * κ * norm(xh, Inf)
        L = Array(fac.factors)
        @test all(iszero, (L[i, j] for j in 2:n for i in 1:(j - 1)))
        @test norm(L * L' - A, Inf) <= 8 * n * eps(Float32) * opnorm(A, Inf)
    end

    @testset "Metal KA Cholesky: not positive definite, non-finite and Hermitian: $T" for T in METAL_ELTYPES
        m = CholeskyFactorization()
        device_factor(A) = factorize!!(
            dense_factor(m, nothing, MtlArray(zeros(T, size(A, 1))), nothing), m, MtlArray(A))
        fac = device_factor(Matrix(Diagonal(T[1, 2, -1, 3])))
        @test fac.info == 3
        @test returncode(fac) === SINGULAR
        A = Matrix(Diagonal(fill(T(2), 80)))
        A[70, 70] = -1
        @test device_factor(A).info == 70
        for n in (4, 65)
            A = Matrix(Diagonal(fill(T(2), n)))
            A[n, 1] = T(NaN)
            fac = device_factor(A)
            @test fac.info == 1
            @test fac.scale_exponent == 0
        end
        if T <: Complex
            # Hermitian with non-real off-diagonal entries: `L Lᴴ` is `A`, `L Lᵀ` is not
            A = T[4 1+2im 0.5-1im; 1-2im 5 2im; 0.5+1im -2im 6]
            fac = device_factor(A)
            @test fac.info == 0
            L = Array(fac.factors)
            @test norm(L * L' - A, Inf) <= 8 * 3 * eps(Float32) * opnorm(A, Inf)
            @test norm(L * transpose(L) - A, Inf) > 1
        end
    end

    # The Apple GPU flushes subnormals to zero in its arithmetic, so the load kernel reads the
    # largest entry and its exponent from the bits: a matrix of subnormal entries takes the host's
    # scale and factorises in the normal range.
    @testset "Metal KA Cholesky of a matrix of subnormal entries: $T" for T in METAL_ELTYPES
        W = T <: Real ? T[2 0.3 0 0; 0.3 2 0.3 0; 0 0.3 2 0.3; 0 0 0.3 2] :
            T[2 0.3+0.1im 0 0; 0.3 2 0.3im 0; 0 0.3 2 0.3-0.2im; 0 0 0.3 2]
        A0 = W' * W
        κ = Float64(cond(A0, 1))
        @test κ <= 16
        kA = exponent(nextfloat(0.0f0)) + 4
        A = GeometricSolvers.ldexp2.(A0, kA)
        b = GeometricSolvers.ldexp2.(T[1, 2, 3, 4], kA + 70)
        @test maximum(a -> max(abs(real(a)), abs(imag(a))), A) < floatmin(Float32)
        xref = big.(A) \ big.(b)
        m = CholeskyFactorization()
        fh = factorize!!(dense_factor(m, nothing, b, nothing), m, A)
        fac = factorize!!(dense_factor(m, nothing, MtlArray(b), nothing), m, MtlArray(A))
        @test returncode(fac) === SUCCESS
        @test fac.scale_exponent == fh.scale_exponent < 0
        x = Array(ldiv!!(similar(MtlArray(b)), fac, MtlArray(b)))
        @test Float64(norm(big.(x) - xref) / norm(xref)) <= 32 * eps(Float32) * 16
    end

    # The load kernel takes the scale of a `ForwardDiff.Dual` matrix from the bits of its values:
    # a normal matrix, a matrix of entries below `floatmin(Float32)` and a matrix of zero values
    # and partials 1, which keeps `e = 0`, take the code and the scale of the host.
    @testset "Metal KA Cholesky of a ForwardDiff.Dual matrix: $R" for R in filter(
        T -> T <: Real, METAL_ELTYPES)
        W = R[4 1 0; 1 4 1; 0 1 4]
        b = ForwardDiff.Dual.(R[1, 2, 3], zero(R))
        m = CholeskyFactorization()
        for (J, code, e) in ((ForwardDiff.Dual.(W, one(R)), SUCCESS, 0),
            (ForwardDiff.Dual.(W .* ldexp(one(R), -130), one(R)), SUCCESS, -128),
            (ForwardDiff.Dual.(zero(W), one(R)), SINGULAR, 0))
            fh = factorize!!(dense_factor(m, nothing, b, nothing), m, J)
            fac = factorize!!(dense_factor(m, nothing, MtlArray(b), nothing), m, MtlArray(J))
            @test returncode(fac) === returncode(fh) === code
            @test fac.scale_exponent == fh.scale_exponent == e
        end
    end

    @testset "Metal KA SVD agrees with CPU LAPACK gesvd at n = $n" for n in (1, 16, 10^3)
        @testset "T = $T" for T in METAL_ELTYPES
            m = SVDFactorization()
            A_cpu, b_cpu = metal_well_conditioned(T, n)
            κ = Float64(cond(A_cpu, Inf))
            @test κ <= 10.0

            x_cpu_init = zeros(T, n)
            prob_cpu = NonlinearProblem(x_cpu_init, metal_noop)
            fac_cpu = dense_factor(m, prob_cpu, x_cpu_init, nothing)
            copyto!(fac_cpu.factors, A_cpu)
            fac_cpu = factorize!!(fac_cpu, m, fac_cpu.factors)
            @test fac_cpu.info == 0
            d_cpu = ldiv!!(similar(x_cpu_init), fac_cpu, copy(b_cpu))

            x_dev = MtlArray(zeros(T, n))
            b_dev = MtlArray(b_cpu)
            prob_dev = NonlinearProblem(x_dev, metal_noop)
            fac_dev = dense_factor(m, prob_dev, x_dev, nothing)
            @test fac_dev isa DeviceSVD
            copyto!(fac_dev.factors, MtlArray(A_cpu))
            fac_dev = factorize!!(fac_dev, m, fac_dev.factors)
            @test fac_dev.info == 0
            @test returncode(fac_dev) === SUCCESS
            d_dev = ldiv!!(similar(x_dev), fac_dev, b_dev)
            @test d_dev isa MtlVector{T}

            S_dev = Array(fac_dev.S)
            @test issorted(S_dev; rev = true)
            eps32 = Float64(eps(Float32))
            @test maximum(abs.(S_dev .- fac_cpu.S)) <= 8 * n * eps32 * fac_cpu.S[1]

            x_h = Array(d_dev)
            bwd = norm(A_cpu * x_h - b_cpu, Inf) / (opnorm(A_cpu, Inf) * norm(x_h, Inf))
            @test bwd <= 4 * n * eps32
            bwd2 = norm(A_cpu * x_h - b_cpu) / (fac_cpu.S[1] * norm(x_h))
            @test bwd2 <= 4 * n * eps32

            fwd = norm(x_h - d_cpu, Inf) / norm(d_cpu, Inf)
            @test fwd <= 8 * n * eps32 * κ
        end
    end

    # the singular values 1, 1e-10, 1e-14, `3 × 3` and `5 × 3`: a diagonal with its columns
    # permuted and signed. The host rank and the kernel that zeroes the columns of `U` past it
    # both take the cutoff of `rtol`.
    @testset "Metal KA SVD with SVDFactorization(; rtol), $(mr) × 3, $m" for mr in (3, 5),
        (m, r) in ((SVDFactorization(), 1), (SVDFactorization(Float32; rtol = 1e-9), 1),
            (SVDFactorization(Float32; rtol = 1e-12), 2),
            (SVDFactorization(; rtol = 1e-12), 2), (SVDFactorization(Float32; rtol = 0), 3))

        A = zeros(Float32, mr, 3)
        A[2, 1], A[3, 2], A[1, 3] = 1, -1.0f-10, 1.0f-14
        x = MtlArray(zeros(Float32, 3))
        fac = factorize!!(init_linear(m, nothing, x, mr == 3 ? nothing : mr), m, MtlArray(A))
        @test fac isa DeviceSVD
        @test fac.info == 0
        @test fac.rank == r
        @test all(iszero, Array(fac.U)[:, (r + 1):end])
    end

    @testset "Metal KA SVD bit-identical repeated runs and traps: $T" for T in METAL_ELTYPES
        m = SVDFactorization()
        W = metal_wide_eltype(T)
        for n in (15, 16)
            A_cpu, b_cpu = metal_well_conditioned(T, n, 0x2222 + n)
            x1 = MtlArray(zeros(T, n))
            prob1 = NonlinearProblem(x1, metal_noop)
            fac1 = factorize!!(dense_factor(m, prob1, x1, nothing), m, MtlArray(A_cpu))
            d1 = ldiv!!(similar(x1), fac1, MtlArray(b_cpu))

            x2 = MtlArray(zeros(T, n))
            prob2 = NonlinearProblem(x2, metal_noop)
            fac2 = factorize!!(dense_factor(m, prob2, x2, nothing), m, MtlArray(A_cpu))
            d2 = ldiv!!(similar(x2), fac2, MtlArray(b_cpu))

            @test fac1.info == 0
            @test fac2.info == 0
            @test Array(fac1.U) == Array(fac2.U)
            @test Array(fac1.S) == Array(fac2.S)
            @test Array(fac1.VT) == Array(fac2.VT)
            @test Array(fac1.V) == Array(fac2.V)
            @test Array(fac1.σ̂) == Array(fac2.σ̂)
            @test Array(d1) == Array(d2)
        end

        # Subnormal prescaling bit for bit against integer matrix
        E = exponent(floatmin(Float32)) - 8
        B_cpu = T[i + j for i in 1:4, j in 1:4]
        A_sub = ldexp(1.0f0, E) .* B_cpu
        x4 = MtlArray(zeros(T, 4))
        prob4 = NonlinearProblem(x4, metal_noop)
        fac_sub = factorize!!(dense_factor(m, prob4, x4, nothing), m, MtlArray(A_sub))
        fac_ref = factorize!!(dense_factor(m, prob4, x4, nothing), m, MtlArray(B_cpu))
        @test fac_sub.info == 0
        @test Array(fac_sub.U) == Array(fac_ref.U)
        @test Array(fac_sub.VT) == Array(fac_ref.VT)
        @test Array(fac_sub.S) == ldexp.(Array(fac_ref.S), E)

        # Singular value above floatmax(Float32) leaves solve finite via σ̂
        A_hi = fill(T(0.5f0 * floatmax(Float32)), 4, 4) +
               Matrix{T}(Diagonal(fill(T(0.125f0 * floatmax(Float32)), 4)))
        b_hi = fill(T(0.25f0 * floatmax(Float32)), 4)
        x_hi_ref = fill(2.0 / 17.0, 4)
        κ_hi = 17.0
        fac_hi = factorize!!(dense_factor(m, prob4, x4, nothing), m, MtlArray(A_hi))
        @test fac_hi.info == 0
        @test !isfinite(Array(fac_hi.S)[1])
        @test all(isfinite, Array(fac_hi.σ̂))
        d_hi = ldiv!!(similar(x4), fac_hi, MtlArray(b_hi))
        @test all(isfinite, Array(d_hi))
        rel_hi = norm(W.(Array(d_hi)) - x_hi_ref, Inf) / norm(x_hi_ref, Inf)
        @test rel_hi <= 8 * 4 * Float64(eps(Float32)) * κ_hi

        # Rank-deficient matrices at n = 16 for r in (5, 1, 0)
        n16 = 16
        tol16 = jacobi_tolerance(n16, Float32)
        x16 = MtlArray(zeros(T, n16))
        prob16 = NonlinearProblem(x16, metal_noop)
        for r in (5, 1, 0)
            A_rk = metal_rank_deficient(100r + n16, T, n16, r)
            fac_rk = factorize!!(dense_factor(m, prob16, x16, nothing), m, MtlArray(A_rk))
            @test fac_rk.info == 0
            @test returncode(fac_rk) === SUCCESS
            S_rk = Array(fac_rk.S)
            num_rk = S_rk[1] == 0.0f0 ? 0 : count(>(tol16 * S_rk[1]), S_rk)
            @test num_rk == r
            @test fac_rk.rank == r
            @test all(iszero, Array(fac_rk.U)[:, (r + 1):n16])
            x0_rk = randn(Xoshiro(400r + n16), T, n16)
            b_rk = A_rk * x0_rk
            d_rk = ldiv!!(similar(x16), fac_rk, MtlArray(b_rk))
            x_rk = Array(d_rk)
            @test all(isfinite, x_rk)
            if r == 0
                @test all(iszero, x_rk)
            else
                @test norm(A_rk * x_rk - b_rk) <=
                      4 * n16 * eps(Float32) * S_rk[1] * norm(x_rk)
                @test norm(x_rk) <= (1 + 4 * n16 * eps(Float32)) * norm(x0_rk)
            end
        end

        # Negligible column of norm 0.5 * eps(Float32) and 2 * eps(Float32) at n = 16
        ε32 = 0.5f0 * eps(Float32)
        A_neg = Matrix{T}(I, 4, 4)
        A_neg[4, 4] = zero(T)
        A_neg[1, 4] = T(ε32)
        fac_neg = factorize!!(dense_factor(m, prob4, x4, nothing), m, MtlArray(A_neg))
        @test fac_neg.info == 0
        @test Array(fac_neg.S)[4] == ε32
        @test all(iszero, Array(fac_neg.U)[:, 4])
        @test count(!iszero, Array(fac_neg.VT)) == 4

        ε16 = 2.0f0 * eps(Float32)
        A_neg16 = Matrix{T}(I, n16, n16)
        A_neg16[n16, n16] = zero(T)
        A_neg16[1, n16] = T(ε16)
        fac_neg16 = factorize!!(dense_factor(m, prob16, x16, nothing), m, MtlArray(A_neg16))
        @test fac_neg16.info == 0
        @test Array(fac_neg16.S)[n16] == ε16
        @test all(iszero, Array(fac_neg16.U)[:, n16])
        @test count(!iszero, Array(fac_neg16.VT)) == n16

        # Non-finite NaN (at n = 1, n = 4, and partial-NaN 2x2) sets info == 1
        x1 = MtlArray(zeros(T, 1))
        prob1 = NonlinearProblem(x1, metal_noop)
        fac_nan1 = factorize!!(
            dense_factor(m, prob1, x1, nothing), m, MtlArray(fill(T(NaN32), 1, 1)))
        @test fac_nan1.info == 1
        @test returncode(fac_nan1) === SINGULAR

        A_nan = fill(T(NaN32), 4, 4)
        fac_nan = factorize!!(dense_factor(m, prob4, x4, nothing), m, MtlArray(A_nan))
        @test fac_nan.info == 1
        @test returncode(fac_nan) === SINGULAR

        x2 = MtlArray(zeros(T, 2))
        prob2 = NonlinearProblem(x2, metal_noop)
        A_part = T[zero(T) T(NaN32); zero(T) zero(T)]
        fac_part = factorize!!(dense_factor(m, prob2, x2, nothing), m, MtlArray(A_part))
        @test fac_part.info == 1
        @test returncode(fac_part) === SINGULAR

        # Dispatch and workspace sizes on MtlArray
        @test fac_sub isa DeviceSVD
        @test size(fac_sub.V) == (4, 4)
        @test length(fac_sub.flag) == 1
        @test length(fac_sub.σ̂) == 4
        m_svd_fac = which(
            factorize!!, (typeof(fac_sub), SVDFactorization{Nothing}, MtlMatrix{T}))
        m_svd_bs = which(backsolve!, (typeof(fac_sub), MtlVector{T}))
        @test endswith(replace(String(m_svd_fac.file), '\\' => '/'), "src/linear/ka/svd.jl")
        @test endswith(replace(String(m_svd_bs.file), '\\' => '/'), "src/linear/ka/svd.jl")
    end

    @testset "Metal pivot search, scaling, singular, and non-finite: $T" for T in METAL_ELTYPES
        W = metal_wide_eltype(T)
        for M in (LUFactorization, QRFactorization)
            m = M()
            n = 6
            tiny = eps(Float32)^2
            A_tiny = zeros(T, n, n)
            for k in 1:n
                A_tiny[k, k] = T(tiny)
                row = k < n ? k + 1 : 1
                A_tiny[row, k] = T(2) + T(k) / T(n)
            end
            b_tiny = T[T(k) for k in 1:n]
            x_ref = W.(A_tiny) \ W.(b_tiny)
            κ = cond(W.(A_tiny), Inf)

            x_dev = MtlArray(zeros(T, n))
            prob = NonlinearProblem(x_dev, metal_noop)
            fac = dense_factor(m, prob, x_dev, nothing)
            copyto!(fac.factors, MtlArray(A_tiny))
            fac = factorize!!(fac, m, fac.factors)
            @test fac.info == 0
            d = ldiv!!(similar(x_dev), fac, MtlArray(b_tiny))
            rel = norm(W.(Array(d)) - x_ref, Inf) / norm(x_ref, Inf)
            @test rel <= 8 * n * Float64(eps(Float32)) * κ

            if M === LUFactorization
                for n_piv in (17, 64)
                    A_piv = Matrix{T}(I, n_piv, n_piv)
                    A_piv[1, 1] = T(eps(Float32))
                    A_piv[n_piv, 1] = T(10)
                    A_piv[1, n_piv] = T(2)
                    A_piv[n_piv, 2] = T(3)
                    b_piv = T[T(i) for i in 1:n_piv]
                    x_piv_ref = W.(A_piv) \ W.(b_piv)
                    κ_piv = cond(W.(A_piv), Inf)
                    x_piv_dev = MtlArray(zeros(T, n_piv))
                    prob_piv = NonlinearProblem(x_piv_dev, metal_noop)
                    fac_piv = factorize!!(
                        dense_factor(m, prob_piv, x_piv_dev, nothing), m, MtlArray(A_piv))
                    @test fac_piv.info == 0
                    @test Array(fac_piv.ipiv)[1] == Int32(n_piv)
                    d_piv = ldiv!!(similar(x_piv_dev), fac_piv, MtlArray(b_piv))
                    rel_piv = norm(W.(Array(d_piv)) - x_piv_ref, Inf) / norm(x_piv_ref, Inf)
                    @test rel_piv <= 8 * n_piv * Float64(eps(Float32)) * κ_piv
                end
            end

            # Column scaled by 1.0f20
            A0, _ = metal_well_conditioned(T, 4)
            A0[:, 1] .*= 1.0f20
            x4 = MtlArray(zeros(T, 4))
            prob4 = NonlinearProblem(x4, metal_noop)
            fac_sc = dense_factor(m, prob4, x4, nothing)
            copyto!(fac_sc.factors, MtlArray(A0))
            fac_sc = factorize!!(fac_sc, m, fac_sc.factors)
            @test fac_sc.info == 0
            @test all(isfinite, Array(fac_sc.factors))

            # Singular zero matrix and zero column 2
            fac_z = dense_factor(m, prob4, x4, nothing)
            fill!(fac_z.factors, zero(T))
            fac_z = factorize!!(fac_z, m, fac_z.factors)
            @test fac_z.info == 1
            @test returncode(fac_z) === SINGULAR
            @test all(isfinite, Array(fac_z.factors))

            A_c2 = Matrix{T}(I, 4, 4)
            A_c2[:, 2] .= zero(T)
            copyto!(fac_z.factors, MtlArray(A_c2))
            fac_z = factorize!!(fac_z, m, fac_z.factors)
            @test fac_z.info == 2
            @test all(isfinite, Array(fac_z.factors))

            # 2x2 equal rows
            A_eq = T[1 2; 1 2]
            x2 = MtlArray(zeros(T, 2))
            prob2 = NonlinearProblem(x2, metal_noop)
            fac_eq = dense_factor(m, prob2, x2, nothing)
            copyto!(fac_eq.factors, MtlArray(A_eq))
            fac_eq = factorize!!(fac_eq, m, fac_eq.factors)
            if M === LUFactorization
                @test fac_eq.info == 2
                @test returncode(fac_eq) === SINGULAR
            end
            @test all(isfinite, Array(fac_eq.factors))

            # Non-finite input does not throw
            A_nan = Matrix{T}(I, 4, 4)
            A_nan[2, 2] = T(NaN32)
            copyto!(fac_z.factors, MtlArray(A_nan))
            fac_z = factorize!!(fac_z, m, fac_z.factors)
            d_nan = ldiv!!(similar(x4), fac_z, MtlArray(ones(T, 4)))
            @test d_nan isa MtlVector{T}
        end
    end

    @testset "R3 Newton on MtlVector{Float32} with LUFactorization, QRFactorization, SVDFactorization" begin
        function d7_F!(F, x, p)
            n = length(x)
            @views begin
                @. F[1:1] = (4.0f0 + 0.5f0 * x[1:1]^2) * x[1:1] - x[2:2] - 1.0f0
                @. F[2:(n - 1)] = -x[1:(n - 2)] +
                                  (4.0f0 + 0.5f0 * x[2:(n - 1)]^2) * x[2:(n - 1)] -
                                  x[3:n] - 1.0f0
                @. F[n:n] = -x[(n - 1):(n - 1)] +
                            (4.0f0 + 0.5f0 * x[n:n]^2) * x[n:n] - 1.0f0
            end
            return F
        end
        prob_d7 = NonlinearProblem(d7_F!)
        x0_cpu = fill(0.2f0, 64)
        for M in (LUFactorization, QRFactorization, SVDFactorization)
            method = Newton(; linsolve = M(), globalization = GeometricSolvers.Static())
            x_cpu, st_cpu = solve(prob_d7, copy(x0_cpu), method)
            x_gpu, st_gpu = solve(prob_d7, MtlArray(x0_cpu), method)
            @test st_gpu.code === SUCCESS
            @test x_gpu isa MtlVector{Float32}
            @test st_gpu.iterations == st_cpu.iterations
            @test norm(Array(x_gpu) - x_cpu) / norm(x_cpu) <= 1.0f-5
            if M === SVDFactorization
                @test st_gpu.rank == Int32(64)
                @test isfinite(st_gpu.nullnorm)
            else
                @test st_gpu.rank == Int32(-1)
                @test isnan(st_gpu.nullnorm)
            end
            @test isfinite(st_gpu.gradratio)

            solver = init(prob_d7, MtlArray(x0_cpu), method)
            x_gpu2, st_gpu2 = solve!(solver)
            @test st_gpu2.code === SUCCESS
            @test Array(x_gpu2) == Array(x_gpu)
        end

        # Rank-deficient Jacobian on MtlVector{Float32} with SVDFactorization populates status diagnostics
        f_sing_mtl!(r, y, p) = (r .= y .^ 2 .- p; r)
        j_sing_mtl!(J, y, p) = (fill!(J, 0.0f0); J)
        prob_sing = NonlinearProblem(f_sing_mtl!, j_sing_mtl!)
        _, st_sing = solve(
            prob_sing, MtlArray(Float32[2, 3]),
            Newton(; linsolve = SVDFactorization()), MtlArray(Float32[1, 1]))
        @test st_sing.rank == Int32(0)
        @test isfinite(st_sing.nullnorm) && st_sing.nullnorm > 0.0f0
        @test st_sing.gradratio == 0.0f0
    end

    # The kernels of `linear/ka/csr.jl`, which the CUDSS extension calls, on a real GPU.
    @testset "the shift of a CSR matrix on Metal: $T" for T in METAL_ELTYPES
        J = T[4 1 0 0; 0 5 2 0; 0 0 6 0; 3 0 7 8]
        M = T[2 3 0 0; 0 0 5 0; 0 0 1 0; 7 0 0 1//2]
        w = T[2, 0, 3, 1 // 2]
        c = 0.75f0
        for (mass, reference) in ((I, Matrix{T}(I, 4, 4)), (
            MtlArray(w), Matrix(Diagonal(w))),
            (MtlArray(M), M), (csr_arrays(MtlArray, M), M))
            a = csr_arrays(MtlArray, J)
            @test GeometricSolvers.csr_holds(a.rowptr, a.colval, mass)
            GeometricSolvers.csr_shift!(a.nzval, a.rowptr, a.colval, c, mass)
            @test Array(a.nzval) == csr_arrays(Array, J .+ c .* reference).nzval
            b = csr_arrays(MtlArray, T[4 1 0 0; 0 5 2 0; 0 0 0 1; 3 0 7 8])
            @test !GeometricSolvers.csr_holds(b.rowptr, b.colval, mass)
        end
        D = GeometricSolvers.csr_add!(MtlArray(J), c, csr_arrays(MtlArray, M))
        @test Array(D) == J .+ c .* M
    end

    BLAS.set_num_threads(old_blas_threads)
elseif Metal.functional()
    @test_skip on_virtual_gpu()  # issue #34
else
    @test_skip Metal.functional()
end
