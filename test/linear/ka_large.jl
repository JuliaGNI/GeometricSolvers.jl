using GPUArraysCore: allowscalar
using JET: JET
using JLArrays: JLArray, JLVector
using LinearAlgebra: BLAS, I, LAPACK, norm, opnorm
using Random: Xoshiro
using Test

using GeometricSolvers
using GeometricSolvers: LUFactorization, NonlinearProblem, QRFactorization, SVDFactorization
using GeometricSolvers: factorize!!, dense_factor, ldiv!!, returncode

include("../helpers/matrix.jl")

# On a Julia it does not support, JET loads empty stubs that throw. JET 0.12 exports
# `JET_AVAILABLE` to say so; JET 0.9 and 0.10 name the same flag `JET_LOADABLE`.
const JET_WORKS = isdefined(JET, :JET_AVAILABLE) ? JET.JET_AVAILABLE : JET.JET_LOADABLE

const PRECISION_PAIRS = (map(T -> (T, Nothing), ELTYPES)...,
    map(T -> (T, Float32), filter(T -> real(T) === Float64, ELTYPES))...)

allowscalar(false)

ka_noop(r, y, p) = nothing

@testset "KA device SVD agrees with CPU LAPACK gesvd at n = 129 on JLArray" begin
    n = 129
    old_threads = BLAS.get_num_threads()
    try
        BLAS.set_num_threads(min(2, old_threads))
        @testset "SVD ($T, n = $n)" for T in REAL_ELTYPES
            rng = Xoshiro(0x5eed + hash(T))
            A_cpu = randn(rng, T, n, n) + T(2 * n) * I
            b_cpu = randn(rng, T, n)

            A64 = Float64.(A_cpu)
            anorm = opnorm(A64, Inf)
            _, ipiv, _ = LAPACK.getrf!(A64)
            LAPACK.getri!(A64, ipiv)
            κ = anorm * opnorm(A64, Inf)
            @test κ <= 10.0

            m = SVDFactorization()
            x_cpu_init = zeros(T, n)
            prob_cpu = NonlinearProblem(x_cpu_init, ka_noop)
            fac_cpu = dense_factor(m, prob_cpu, x_cpu_init, nothing)
            copyto!(fac_cpu.factors, A_cpu)
            fac_cpu = factorize!!(fac_cpu, m, fac_cpu.factors)
            @test fac_cpu.info == 0
            x_cpu = ldiv!!(similar(x_cpu_init), fac_cpu, copy(b_cpu))

            x_dev_init = JLArray(zeros(T, n))
            b_dev = JLArray(copy(b_cpu))
            prob_dev = NonlinearProblem(x_dev_init, ka_noop)
            fac_dev = dense_factor(m, prob_dev, x_dev_init, nothing)
            copyto!(fac_dev.factors, JLArray(A_cpu))
            fac_dev = factorize!!(fac_dev, m, fac_dev.factors)
            @test fac_dev.info == 0
            @test returncode(fac_dev) === SUCCESS
            d_dev = ldiv!!(similar(x_dev_init), fac_dev, b_dev)
            @test d_dev isa JLVector{T}

            S_dev = Array(fac_dev.S)
            @test issorted(S_dev; rev = true)
            @test maximum(abs.(S_dev .- fac_cpu.S)) <= 8 * n * eps(T) * fac_cpu.S[1]

            x_dev = Array(d_dev)
            @test norm(A_cpu * x_dev - b_cpu, Inf) <=
                  4 * n * eps(T) * anorm * norm(x_dev, Inf)
            @test norm(A_cpu * x_dev - b_cpu) <=
                  4 * n * eps(T) * opnorm(A_cpu) * norm(x_dev)
            @test norm(x_dev - x_cpu, Inf) / norm(x_cpu, Inf) <= 8 * n * eps(T) * κ

            GC.gc()
        end
    finally
        BLAS.set_num_threads(old_threads)
    end
end

# n > 2 KA_LU_WORKGROUP = 2 KA_QR_WORKGROUP, so that the strided row loops of the workgroup solve
# kernels `ka_lu_perm_l_kernel!` and `ka_qr_qadj_kernel!` take more than one stride.
@testset "KA device LU and QR solves agree with CPU LAPACK at n = 130 on JLArray" begin
    n = 130
    @testset "$M ($T, n = $n)" for T in ELTYPES, M in (LUFactorization, QRFactorization)

        rng = Xoshiro(0x50b5 + hash(T))
        A_cpu = randn(rng, T, n, n) + T(2 * n) * I
        b_cpu = randn(rng, T, n)
        A_wide = promote_type(T, Float64).(A_cpu)
        x_ref = A_wide \ promote_type(T, Float64).(b_cpu)
        anorm = opnorm(A_cpu, Inf)
        κ = opnorm(A_wide, Inf) * opnorm(inv(A_wide), Inf)
        @test κ <= 10.0

        m = M()
        x_dev_init = JLArray(zeros(T, n))
        prob_dev = NonlinearProblem(x_dev_init, ka_noop)
        fac_dev = factorize!!(dense_factor(m, prob_dev, x_dev_init, nothing), m, JLArray(A_cpu))
        @test returncode(fac_dev) === SUCCESS
        d_dev = ldiv!!(similar(x_dev_init), fac_dev, JLArray(b_cpu))
        @test d_dev isa JLVector{T}

        x_dev = Array(d_dev)
        @test norm(A_cpu * x_dev - b_cpu, Inf) <=
              4 * n * eps(real(T)) * anorm * norm(x_dev, Inf)
        @test norm(x_dev - x_ref, Inf) / norm(x_ref, Inf) <= 8 * n * eps(real(T)) * κ
    end
end

@testset "JET.@test_opt on dense_factor, factorize!!, and ldiv!! for KA factorizations on JLArray" begin
    if JET_WORKS
        for (T, TF) in PRECISION_PAIRS
            for M in (LUFactorization, QRFactorization, SVDFactorization)
                m = TF === Nothing ? M() : M(TF)
                x_dev = JLArray(zeros(T, 4))
                b_dev = JLArray(ones(T, 4))
                prob_dev = NonlinearProblem(x_dev, ka_noop)
                JET.@test_opt target_modules = (GeometricSolvers,) dense_factor(
                    m, prob_dev, x_dev, nothing)
                fac = dense_factor(m, prob_dev, x_dev, nothing)
                JET.@test_opt target_modules = (GeometricSolvers,) factorize!!(
                    fac, m, fac.factors)
                JET.@test_opt target_modules = (GeometricSolvers,) ldiv!!(
                    similar(x_dev), fac, b_dev)
            end
        end
    else
        @test_skip JET_WORKS  # issue #8
    end
end
