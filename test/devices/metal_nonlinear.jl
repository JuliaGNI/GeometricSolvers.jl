# The R1 nonlinear loop and the R2 solve_batch! on Metal.

using Adapt: Adapt
using GPUArraysCore: GPUArraysCore
using KernelAbstractions: @index, @kernel, get_backend, synchronize
using LinearAlgebra: Diagonal, SymTridiagonal, mul!
using Metal: Metal
using StaticArrays: SMatrix, SVector
using Test

using GeometricSolvers
using GeometricSolvers: Additive, Anderson, Backtracking, BlockEliminated, DogLeg,
                        FixedWeights,
                        LUFactorization, Multiplicative, Newton, NonlinearProblem,
                        OptimalWeights, Options, PerSystem, Picard, QRFactorization, Repeat,
                        SINGULAR, SUCCESS, SolverStatus, Static, StrongWolfe, Switch,
                        ToReal, init_state,
                        isconverged, solve, solve_batch!, solve!!

include("../helpers/matrix.jl")
include("../helpers/r1problems.jl")
include("../helpers/metal_device.jl")

const N_METAL_NL = 4
const B_METAL_NL = 8

@kernel function metal_singular_kernel!(codes, xs, @Const(prob), @Const(x₀))
    i = @index(Global, Linear)
    @inbounds begin
        x, st = solve(prob, x₀, Newton())
        codes[i] = Int32(st.code)
        xs[i] = x
    end
end

@kernel function metal_newton_solve_kernel!(codes, xs, @Const(prob), @Const(x₀), @Const(p))
    i = @index(Global, Linear)
    @inbounds begin
        x, st = solve(prob, x₀, Newton(), p)
        codes[i] = Int32(st.code)
        xs[i] = x
    end
end

@kernel function metal_picard_solve_kernel!(codes, xs, @Const(prob), @Const(x₀), @Const(p))
    i = @index(Global, Linear)
    @inbounds begin
        m = Adapt.adapt(ToReal{Float32}(), Picard(; damping = 0.7))
        x, st = solve(prob, x₀, m, p)
        codes[i] = Int32(st.code)
        xs[i] = x
    end
end

@kernel function solve_nonlinear_kernel!(xs_out, codes_out, iters_out, @Const(xs_in),
        @Const(ps_in), prob, method, state₀, opt)
    i = @index(Global, Linear)
    @inbounds begin
        x, st, _ = solve!!(state₀, prob, xs_in[i], method, ps_in[i], opt)
        xs_out[i] = x
        codes_out[i] = Int32(st.code)
        iters_out[i] = st.iterations
    end
end

@testset "Metal R1 nonlinear kernel" begin
    if Metal.functional() && !on_virtual_gpu()
        for T in filter(T -> real(T) === Float32, ELTYPES)
            R = real(T)

            # 1. Singular start inside a kernel calling solve
            x₀_s = SVector{2, T}(zero(T), zero(T))
            prob_s = NonlinearProblem((y, _) -> y .* y .- one(eltype(y)))
            codes_s = Metal.MtlArray(zeros(Int32, 2))
            xs_s = Metal.MtlArray([x₀_s, x₀_s])
            backend = get_backend(xs_s)
            metal_singular_kernel!(backend)(codes_s, xs_s, prob_s, x₀_s; ndrange = 2)
            synchronize(backend)
            @test all(==(Int32(SINGULAR)), Array(codes_s))
            @test all(x -> x === x₀_s, Array(xs_s))

            # 2. Newton solve inside a kernel on y .* y .- q from (3, 5) with p = (4, 9)
            x₀_c = SVector{2, T}(T(3), T(5))
            p_c = SVector{2, T}(T(4), T(9))
            prob_c = NonlinearProblem((y, q) -> y .* y .- q)
            _, st_host = solve(prob_c, x₀_c, Newton(), p_c)
            codes_c = Metal.MtlArray(zeros(Int32, 2))
            xs_c = Metal.MtlArray([x₀_c, x₀_c])
            metal_newton_solve_kernel!(backend)(
                codes_c, xs_c, prob_c, x₀_c, p_c; ndrange = 2)
            synchronize(backend)
            xs_c_got = Array(xs_c)
            @test all(==(Int32(SUCCESS)), Array(codes_c))
            @test all(==(Int32(st_host.code)), Array(codes_c))
            @test eltype(xs_c_got[1]) === T
            @test all(
                x -> isapprox(x, SVector{2, T}(T(2), T(3)); rtol = 10 * sqrt(eps(R))),
                xs_c_got)

            # 3. solve!! batch kernel on R1Coupled and R1Scaled
            perm = r1_shift(T, N_METAL_NL)
            x₀, p₀ = r1_inputs(T, N_METAL_NL)
            xs_host = [x₀ .+ T(k) / T(20) for k in 1:B_METAL_NL]
            ps_host = [p₀ .+ T(k) / T(30) for k in 1:B_METAL_NL]

            prob_ad = NonlinearProblem(R1Coupled(perm))
            prob_j = NonlinearProblem(
                R1Coupled(perm), (y, q) -> r1_coupled_jacobian(y, q, perm))
            opt = Options(T)

            xs_dev = Metal.MtlArray(xs_host)
            ps_dev = Metal.MtlArray(ps_host)
            xs_out = similar(xs_dev)
            codes_out = Metal.MtlArray(zeros(Int32, B_METAL_NL))
            iters_out = Metal.MtlArray(zeros(Int32, B_METAL_NL))

            for ls in (LUFactorization(), QRFactorization()),
                glob in (Static(), Backtracking()),
                prob in (prob_ad, prob_j)
                m = Adapt.adapt(
                    ToReal{R}(), Newton(; linsolve = ls, globalization = glob))
                state₀ = init_state(m, prob, x₀, p₀)
                @test isbits(prob)
                @test isbits(m)
                @test isbits(state₀)
                @test isbits(opt)

                solve_nonlinear_kernel!(backend)(
                    xs_out, codes_out, iters_out, xs_dev, ps_dev,
                    prob, m, state₀, opt; ndrange = B_METAL_NL)
                synchronize(backend)

                xs_got = Array(xs_out)
                codes_got = Array(codes_out)
                iters_got = Array(iters_out)
                for k in 1:B_METAL_NL
                    x_ref, st_ref, _ = solve!!(
                        state₀, prob, xs_host[k], m, ps_host[k], opt)
                    @test codes_got[k] == Int32(SUCCESS)
                    @test codes_got[k] == Int32(st_ref.code)
                    @test iters_got[k] == st_ref.iterations
                    @test isapprox(
                        xs_got[k], x_ref; rtol = 10 * eps(R), atol = 10 * eps(R))
                end
            end

            # Picard batch kernel on Metal
            prob_pic = NonlinearProblem(R1Scaled())
            ps_pic_host = [SVector{N_METAL_NL, T}([T(1) / T(2) for _ in 1:N_METAL_NL])
                           for _ in 1:B_METAL_NL]
            ps_pic_dev = Metal.MtlArray(ps_pic_host)
            for glob in (Static(), Backtracking())
                m_pic = Adapt.adapt(
                    ToReal{R}(), Picard(; damping = 0.8, globalization = glob))
                state_pic = init_state(m_pic, prob_pic, x₀, ps_pic_host[1])
                @test isbits(m_pic)
                @test isbits(state_pic)

                solve_nonlinear_kernel!(backend)(
                    xs_out, codes_out, iters_out, xs_dev, ps_pic_dev,
                    prob_pic, m_pic, state_pic, opt; ndrange = B_METAL_NL)
                synchronize(backend)

                xs_got = Array(xs_out)
                codes_got = Array(codes_out)
                for k in 1:B_METAL_NL
                    x_ref, _, _ = solve!!(
                        state_pic, prob_pic, xs_host[k], m_pic, ps_pic_host[k], opt)
                    @test codes_got[k] == Int32(SUCCESS)
                    @test isapprox(
                        xs_got[k], x_ref; rtol = 10 * eps(R), atol = 10 * eps(R))
                end
            end

            # Anderson R1 batch kernel on Metal
            m_and = Adapt.adapt(
                ToReal{R}(), Anderson(Picard(; damping = 0.5f0), Val(2)))
            state_and = init_state(m_and, prob_pic, x₀, ps_pic_host[1])
            @test isbits(m_and)
            @test isbits(state_and)
            solve_nonlinear_kernel!(backend)(
                xs_out, codes_out, iters_out, xs_dev, ps_pic_dev,
                prob_pic, m_and, state_and, opt; ndrange = B_METAL_NL)
            synchronize(backend)
            xs_and_got = Array(xs_out)
            codes_and_got = Array(codes_out)
            for k in 1:B_METAL_NL
                x_ref, _, _ = solve!!(
                    state_and, prob_pic, xs_host[k], m_and, ps_pic_host[k], opt)
                @test codes_and_got[k] == Int32(SUCCESS)
                @test isapprox(
                    xs_and_got[k], x_ref; rtol = 10 * eps(R), atol = 10 * eps(R))
            end
        end

        # 4. Picard solve inside a kernel with Adapt.adapt(ToReal{Float32}(), Picard(; damping = 0.7))
        x₀_p = SVector{2, Float32}(3.0f0, 5.0f0)
        p_p = SVector{2, Float32}(2.0f0, 4.0f0)
        prob_p = NonlinearProblem((y, q) -> y .- q)
        codes_p = Metal.MtlArray(zeros(Int32, 2))
        xs_p = Metal.MtlArray([x₀_p, x₀_p])
        backend_p = get_backend(xs_p)
        metal_picard_solve_kernel!(backend_p)(codes_p, xs_p, prob_p, x₀_p, p_p; ndrange = 2)
        synchronize(backend_p)
        xs_p_got = Array(xs_p)
        @test all(==(Int32(SUCCESS)), Array(codes_p))
        @test eltype(xs_p_got[1]) === Float32
        @test all(
            x -> isapprox(x, p_p; rtol = 10 * sqrt(eps(Float32))), xs_p_got)

        # 5. R1 BlockEliminated with inner options in a solve!! kernel: the inner solve rebuilds
        # its options in the precision of the iterate through the positional `Options{R}`.
        # F = (y² - z, z + y - p) with p = 6 has the root (y, z) = (2, 4) for y > 0.
        prob_el = NonlinearProblem((x, q) -> SVector(x[1]^2 - x[2], x[2] + x[1] - q))
        elim = Adapt.adapt(ToReal{Float32}(),
            BlockEliminated(prob_el, (1,); outer = (2,),
                inner_options = Options(Float32; f_abstol = 1.0f-6)))
        m_el = Adapt.adapt(ToReal{Float32}(), Newton())
        xs_el_host = [SVector{2, Float32}(1.5f0 + k / 100.0f0, 3.0f0) for k in 1:B_METAL_NL]
        ps_el_host = fill(6.0f0, B_METAL_NL)
        state_el = init_state(m_el, elim, xs_el_host[1], ps_el_host[1])
        @test isbits(elim)
        @test isbits(state_el)
        xs_el = Metal.MtlArray(xs_el_host)
        xs_el_out = similar(xs_el)
        codes_el = Metal.MtlArray(zeros(Int32, B_METAL_NL))
        iters_el = Metal.MtlArray(zeros(Int32, B_METAL_NL))
        backend_el = get_backend(xs_el)
        solve_nonlinear_kernel!(backend_el)(
            xs_el_out, codes_el, iters_el, xs_el, Metal.MtlArray(ps_el_host),
            elim, m_el, state_el, Options(Float32); ndrange = B_METAL_NL)
        synchronize(backend_el)
        # The residual test stops at ‖F‖ ≤ √eps ‖F(x₀)‖, so the iterate is within a few √eps of
        # the root, whose Jacobian has a condition number of order one.
        @test all(==(Int32(SUCCESS)), Array(codes_el))
        @test all(x -> isapprox(x, SVector(2.0f0, 4.0f0); rtol = 10 * sqrt(eps(Float32))),
            Array(xs_el_out))

        # 6. R2 solve_batch! on Metal (per-system status and return-code count forms)
        @testset "Metal R2 solve_batch!" begin
            GPUArraysCore.allowscalar(false)
            for T in filter(T -> real(T) === Float32, ELTYPES)
                R = real(T)
                perm = r1_shift(T, N_METAL_NL)
                x₀, p₀ = r1_inputs(T, N_METAL_NL)
                xs_host = [x₀ .+ T(k) / T(20) for k in 1:B_METAL_NL]
                ps_host = [p₀ .+ T(k) / T(30) for k in 1:B_METAL_NL]
                prob_j = NonlinearProblem(
                    R1Coupled(perm), (y, q) -> r1_coupled_jacobian(y, q, perm))
                prob_ad = NonlinearProblem(R1Coupled(perm))

                for m in (
                        Newton(),
                        Newton(; globalization = DogLeg()),
                        Newton(; reuse = 2),
                        Newton(; globalization = Backtracking(), reuse = 2),
                    # the pairs of a `BroydenUpdate` in the state of the kernel
                        Newton(;
                        globalization = Backtracking(), reuse = 3,
                        update = BroydenUpdate(2)),
                        Additive(Newton(), Picard(; damping = 0.1)),
                        Additive(
                        Newton(), Picard(; damping = 0.1);
                        weights = FixedWeights(0.8, 0.2)),
                        Multiplicative(Picard(; damping = 0.1), Newton()),
                        Repeat(Newton(), 2),
                        Switch(Picard(; damping = 0.1), Newton(); threshold = 0.9)
                    ),
                    prob in (prob_j, prob_ad)

                    m_dev = Adapt.adapt(ToReal{R}(), m)
                    opt = Options(R)
                    state₀ = init_state(m_dev, prob, x₀, p₀)

                    X_dev = Metal.MtlArray(xs_host)
                    S_dev = Metal.MtlArray(Vector{SolverStatus{R}}(undef, B_METAL_NL))
                    P_dev = PerSystem(Metal.MtlArray(ps_host))

                    ret_S = solve_batch!(X_dev, S_dev, prob, m, P_dev)
                    @test ret_S === S_dev

                    xs_got = Array(X_dev)
                    st_got = Array(S_dev)
                    for k in 1:B_METAL_NL
                        x_ref, st_ref, _ = solve!!(
                            state₀, prob, xs_host[k], m_dev, ps_host[k], opt)
                        @test st_got[k].code == SUCCESS
                        @test st_got[k].code == st_ref.code
                        @test st_got[k].iterations == st_ref.iterations
                        @test isapprox(
                            xs_got[k], x_ref; rtol = 8 * eps(R), atol = 8 * eps(R))
                    end

                    X_dev2 = Metal.MtlArray(xs_host)
                    counts = solve_batch!(X_dev2, prob, m, P_dev)
                    @test isconverged(counts)
                    @test counts.SUCCESS == B_METAL_NL
                    @test sum(counts) == B_METAL_NL
                    xs_got2 = Array(X_dev2)
                    for k in 1:B_METAL_NL
                        @test isapprox(
                            xs_got2[k], xs_got[k]; rtol = 8 * eps(R), atol = 8 * eps(R))
                    end
                end

                # Picard(; damping = 0.7) and Anderson(Picard(; damping = 0.7), Val(2)) on
                # R1Scaled with Options{R} / keyword tolerances
                prob_pic = NonlinearProblem(R1Scaled())
                ps_pic_host = [SVector{N_METAL_NL, T}([T(1) / T(2) for _ in 1:N_METAL_NL])
                               for _ in 1:B_METAL_NL]
                opt_pic = Options(R; f_abstol = 1e-5, f_reltol = 1e-5)
                P_pic = PerSystem(Metal.MtlArray(ps_pic_host))
                for m_pic in (Picard(; damping = 0.7),
                    Anderson(Picard(; damping = 0.7), Val(2)))
                    m_pic_dev = Adapt.adapt(ToReal{R}(), m_pic)
                    state_pic = init_state(m_pic_dev, prob_pic, x₀, ps_pic_host[1])

                    X_pic = Metal.MtlArray(xs_host)
                    S_pic = Metal.MtlArray(Vector{SolverStatus{R}}(undef, B_METAL_NL))
                    solve_batch!(X_pic, S_pic, prob_pic, m_pic, P_pic; options = opt_pic)
                    xs_pic_got = Array(X_pic)
                    st_pic_got = Array(S_pic)
                    for k in 1:B_METAL_NL
                        x_ref, st_ref, _ = solve!!(
                            state_pic, prob_pic, xs_host[k], m_pic_dev, ps_pic_host[k],
                            opt_pic)
                        @test st_pic_got[k].code == SUCCESS
                        @test st_pic_got[k].iterations == st_ref.iterations
                        @test isapprox(
                            xs_pic_got[k], x_ref; rtol = 8 * eps(R), atol = 8 * eps(R))
                    end

                    X_pic2 = Metal.MtlArray(xs_host)
                    counts_pic = solve_batch!(
                        X_pic2, prob_pic, m_pic, P_pic; f_abstol = 1e-5, f_reltol = 1e-5)
                    @test isconverged(counts_pic)
                    @test counts_pic.SUCCESS == B_METAL_NL

                    # AbstractRange order (B_METAL_NL:-1:1 and 1:B_METAL_NL) on MtlArray
                    for rng in (1:B_METAL_NL, B_METAL_NL:-1:1)
                        X_ord = Metal.MtlArray(xs_host)
                        S_ord = Metal.MtlArray(Vector{SolverStatus{R}}(undef, B_METAL_NL))
                        solve_batch!(X_ord, S_ord, prob_pic, m_pic, P_pic;
                            order = rng, options = opt_pic)
                        xs_ord_got = Array(X_ord)
                        for k in 1:B_METAL_NL
                            @test isapprox(
                                xs_ord_got[k], xs_pic_got[k]; rtol = 8 * eps(R),
                                atol = 8 * eps(R))
                        end
                    end
                end
            end
        end
    elseif Metal.functional()
        @test_skip on_virtual_gpu()  # issue #34
    else
        @test_skip Metal.functional()
    end
end

# The options of the line searches in the R2 kernel: arctan(x) = 0 from starts where the full
# Newton step overshoots, with the return codes of the same batch on the host.
@testset "Metal: the options of the line searches" begin
    if Metal.functional() && !on_virtual_gpu()
        GPUArraysCore.allowscalar(false)
        prob = NonlinearProblem((x, p) -> atan.(x))
        starts = [SVector(1.5f0 + k / 4.0f0) for k in 1:B_METAL_NL]
        for globalization in (Backtracking(; expand = true),
            Backtracking(; nonmonotone = 0.85), StrongWolfe(; approximate = true))
            m = Newton(; globalization)
            X, X_cpu = Metal.MtlArray(starts), copy(starts)
            S = Metal.MtlArray(Vector{SolverStatus{Float32}}(undef, B_METAL_NL))
            S_cpu = Vector{SolverStatus{Float32}}(undef, B_METAL_NL)
            # near the root |x| ≈ |arctan(x)|, so the absolute tolerance bounds the error
            tolerances = (; f_abstol = sqrt(eps(Float32)) / 2, f_reltol = 0)
            solve_batch!(X, S, prob, m; tolerances...)
            solve_batch!(X_cpu, S_cpu, prob, m; tolerances...)
            @test map(s -> s.code, Array(S)) == map(s -> s.code, S_cpu)
            @test all(s -> s.code == SUCCESS, Array(S))
            @test all(x -> abs(x[1]) ≤ sqrt(eps(Float32)), Array(X))
            @test Array(X) != starts
        end
    elseif Metal.functional()
        @test_skip on_virtual_gpu()  # issue #34
    else
        @test_skip Metal.functional()
    end
end

# A non-monotone search along the curved valley of `100 (x₂ - x₁²)² + (1 - x₁)²`: the state of the
# R2 kernel carries the average of the merits, and steps raise the merit on the way to `(1, 1)`.
@testset "Metal: a non-monotone Backtracking" begin
    if Metal.functional() && !on_virtual_gpu()
        GPUArraysCore.allowscalar(false)
        prob = NonlinearProblem((x, p) -> SVector(
            -400 * x[1] * (x[2] - x[1]^2) - 2 * (1 - x[1]), 200 * (x[2] - x[1]^2)))
        starts = [SVector(-1.2f0 + k / 20.0f0, 1.0f0) for k in 1:B_METAL_NL]
        g = Backtracking(; nonmonotone = 0.85)
        for m in (Newton(; globalization = g), Newton(; globalization = g, reuse = 4))
            X, X_cpu = Metal.MtlArray(starts), copy(starts)
            S = Metal.MtlArray(Vector{SolverStatus{Float32}}(undef, B_METAL_NL))
            S_cpu = Vector{SolverStatus{Float32}}(undef, B_METAL_NL)
            # the smallest singular value of the Jacobian at the root is 0.39, so the tolerance
            # bounds the error by √eps
            tolerances = (; f_abstol = 0.39f0 * sqrt(eps(Float32)), f_reltol = 0,
                max_iterations = 1000)
            solve_batch!(X, S, prob, m; tolerances...)
            solve_batch!(X_cpu, S_cpu, prob, m; tolerances...)
            @test map(s -> s.code, Array(S)) == map(s -> s.code, S_cpu)
            @test all(s -> s.code == SUCCESS, Array(S))
            @test all(x -> maximum(abs, x .- 1) ≤ sqrt(eps(Float32)), Array(X))
        end
    elseif Metal.functional()
        @test_skip on_virtual_gpu()  # issue #34
    else
        @test_skip Metal.functional()
    end
end

# `BlockFilter` on two coupled fields of 20 points each, whose first step is damped: an R3 solve on an
# `MtlArray` against the same solve on the host.
metal_fields!(y, x, K) = (mul!(y, K, atan.(x .- 1)); y)
metal_fields_jacobian!(J, x, K) = (J .= K ./ (1 .+ (transpose(x) .- 1) .^ 2); J)

@testset "Metal: BlockFilter" begin
    if Metal.functional() && !on_virtual_gpu()
        GPUArraysCore.allowscalar(false)
        n = 20
        L = Matrix(SymTridiagonal(fill(4.0f0, n), fill(-1.0f0, n - 1)))
        C = Matrix(Diagonal(fill(0.5f0, n)))
        K = [L -C; 0.01f0*C 0.01f0*L]
        x₀ = [fill(4.0f0, n); fill(0.9f0, n)]
        prob = NonlinearProblem(metal_fields!, metal_fields_jacobian!)
        m = Newton(; globalization = BlockFilter(BlockPartition(2n, 2; overlap = 0)))
        tolerances = (; f_abstol = 0, f_reltol = 1.0f-5)
        x_cpu, status_cpu = solve(prob, x₀, m, K; tolerances...)
        x, status = solve(prob, Metal.MtlArray(x₀), m, Metal.MtlArray(K); tolerances...)
        @test x isa Metal.MtlVector{Float32}
        @test status_cpu.code == status.code == SUCCESS
        @test maximum(abs, Array(x) .- x_cpu) ≤ 1.0f-3
        @test maximum(abs, Array(x) .- 1) ≤ 1.0f-3
    elseif Metal.functional()
        @test_skip on_virtual_gpu()  # issue #34
    else
        @test_skip Metal.functional()
    end
end

# `NaturalMonotonicity` on the Rosenbrock system from eight starts, whose first steps are damped:
# the R2 kernel of `solve_batch!` against the same batch on the host, and an R3 `MtlArray` solve.
metal_rosen(x, p) = SVector(10 * (x[2] - x[1]^2), 1 - x[1])

function metal_rosen!(y, x, p)
    @views begin
        y[1:1] .= 10 .* (x[2:2] .- x[1:1] .^ 2)
        y[2:2] .= 1 .- x[1:1]
    end
    return y
end

@testset "Metal: NaturalMonotonicity" begin
    if Metal.functional() && !on_virtual_gpu()
        GPUArraysCore.allowscalar(false)
        prob = NonlinearProblem(metal_rosen)
        m = Newton(; globalization = NaturalMonotonicity())
        xs_host = [SVector{2, Float32}(-1.2 - 0.3k, 1 + 0.25k) for k in 1:B_METAL_NL]
        X, S = copy(xs_host), Vector{SolverStatus{Float32}}(undef, B_METAL_NL)
        solve_batch!(X, S, prob, m)
        X_dev = Metal.MtlArray(xs_host)
        S_dev = Metal.MtlArray(Vector{SolverStatus{Float32}}(undef, B_METAL_NL))
        solve_batch!(X_dev, S_dev, prob, m)
        @test all(s -> s.code == SUCCESS, S)
        @test [s.code for s in Array(S_dev)] == [s.code for s in S]
        for x in (X..., Array(X_dev)...)
            @test maximum(abs, x .- 1) ≤ 1.0f-3
        end

        x, status = solve(
            NonlinearProblem(metal_rosen!), Metal.MtlArray(Float32[-1.2, 1]), m)
        @test x isa Metal.MtlVector{Float32}
        @test status.code == SUCCESS
        @test maximum(abs, Array(x) .- 1) ≤ 1.0f-3

        # rejected and stalled `x₊ == x` branches on `MtlArray` without scalar indexing
        unmoved! = NonlinearProblem(
            (y, x, p) -> (y .= one(Float32); y), (J, x, p) -> (J .= p; J))
        x_stall, st_stall = solve(
            unmoved!, Metal.MtlArray(ones(Float32, 2)), m,
            Metal.MtlArray(Float32[4/eps(Float32) 0; 0 4/eps(Float32)]))
        @test st_stall.code == STALLED && Array(x_stall) == Float32[1, 1]
        x_fail, st_fail = solve(
            unmoved!, Metal.MtlArray(ones(Float32, 2)), m,
            Metal.MtlArray(Float32[1 0; 0 1]))
        @test st_fail.code == LINESEARCH_FAILED && Array(x_fail) == Float32[1, 1]
    elseif Metal.functional()
        @test_skip on_virtual_gpu()  # issue #34
    else
        @test_skip Metal.functional()
    end
end

# `LevenbergMarquardt` with its three options on the same system and starts, with the SVD step: the R2
# kernel of `solve_batch!` against the same batch on the host, and an R3 `MtlArray` solve against the
# host solve.
@testset "Metal: the options of LevenbergMarquardt" begin
    if Metal.functional() && !on_virtual_gpu()
        GPUArraysCore.allowscalar(false)
        prob = NonlinearProblem(metal_rosen)
        m = Newton(; linsolve = SVDFactorization(),
            globalization = LevenbergMarquardt(;
                update = :nielsen, residual_power = 1.5, geodesic = true))
        # `‖F‖ ≤ 1e-4` bounds the distance to the root by `3e-4`; the default relative tolerance of
        # the far starts does not bound it by `1e-3`
        tolerances = (; f_abstol = 1.0f-4, f_reltol = 0)
        xs_host = [SVector{2, Float32}(-1.2 - 0.3k, 1 + 0.25k) for k in 1:B_METAL_NL]
        X, S = copy(xs_host), Vector{SolverStatus{Float32}}(undef, B_METAL_NL)
        solve_batch!(X, S, prob, m; tolerances...)
        X_dev = Metal.MtlArray(xs_host)
        S_dev = Metal.MtlArray(Vector{SolverStatus{Float32}}(undef, B_METAL_NL))
        solve_batch!(X_dev, S_dev, prob, m; tolerances...)
        @test all(s -> s.code == SUCCESS, S)
        @test [s.code for s in Array(S_dev)] == [s.code for s in S]
        for x in (X..., Array(X_dev)...)
            @test maximum(abs, x .- 1) ≤ 1.0f-3
        end

        prob! = NonlinearProblem(metal_rosen!)
        x_cpu, status_cpu = solve(prob!, Float32[-1.2, 1], m; tolerances...)
        x, status = solve(prob!, Metal.MtlArray(Float32[-1.2, 1]), m; tolerances...)
        @test x isa Metal.MtlVector{Float32}
        @test status_cpu.code == status.code == SUCCESS
        @test maximum(abs, x_cpu .- 1) ≤ 1.0f-3
        @test maximum(abs, Array(x) .- 1) ≤ 1.0f-3
    elseif Metal.functional()
        @test_skip on_virtual_gpu()  # issue #34
    else
        @test_skip Metal.functional()
    end
end

# `PseudoTransient` with the mass `(1, 0)` on the system of index 1 `(x₁ − x₂²/4, x₂³ + x₂ − x₁ − 2)`:
# the R2 kernel of `solve_batch!` with a static mass against the same batch on the host, and R3 and
# R5 `MtlArray` solves with an `MtlArray` mass against the host solves.
metal_dae(x, p) = SVector(x[1] - x[2]^2 / 4, x[2]^3 + x[2] - x[1] - 2)

function metal_dae!(y, x, p)
    @views begin
        y[1:1] .= x[1:1] .- x[2:2] .^ 2 ./ 4
        y[2:2] .= x[2:2] .^ 3 .+ x[2:2] .- x[1:1] .- 2
    end
    return y
end

@testset "Metal: PseudoTransient with a mass" begin
    if Metal.functional() && !on_virtual_gpu()
        GPUArraysCore.allowscalar(false)
        # `‖F‖ ≤ 1e-5` puts an iterate well within `1e-3` of the root
        tolerances = (; f_abstol = 1.0f-5, f_reltol = 0, max_iterations = 200)
        pt(mass; kw...) = Newton(; globalization = PseudoTransient(0.1; mass), kw...)
        root, status = solve(
            NonlinearProblem(metal_dae), SVector(-2.0, 0.0), Newton(); f_abstol = 1e-14, f_reltol = 0)
        @test status.code == SUCCESS

        prob = NonlinearProblem(metal_dae)
        m = pt(SVector(1.0, 0.0))
        xs_host = [SVector{2, Float32}(-2 + 0.25k, 0.125k) for k in 0:(B_METAL_NL - 1)]
        X, S = copy(xs_host), Vector{SolverStatus{Float32}}(undef, B_METAL_NL)
        solve_batch!(X, S, prob, m; tolerances...)
        X_dev = Metal.MtlArray(xs_host)
        S_dev = Metal.MtlArray(Vector{SolverStatus{Float32}}(undef, B_METAL_NL))
        solve_batch!(X_dev, S_dev, prob, m; tolerances...)
        @test all(s -> s.code == SUCCESS, S)
        @test [s.code for s in Array(S_dev)] == [s.code for s in S]
        for x in (X..., Array(X_dev)...)
            @test maximum(abs, x - root) ≤ 1.0f-3
        end

        prob! = NonlinearProblem(metal_dae!)
        for linsolve in (LUFactorization(), GMRES()),
            mass in (Float32[1, 0], Float32[1 0; 0 0])

            x_cpu, status_cpu = solve(prob!, Float32[-2, 0], pt(mass; linsolve); tolerances...)
            x, status = solve(prob!, Metal.MtlArray(Float32[-2, 0]),
                pt(Metal.MtlArray(mass); linsolve); tolerances...)
            @test x isa Metal.MtlVector{Float32}
            @test status_cpu.code == status.code == SUCCESS
            @test maximum(abs, x_cpu - root) ≤ 1.0f-3
            @test maximum(abs, Array(x) - root) ≤ 1.0f-3
        end
    elseif Metal.functional()
        @test_skip on_virtual_gpu()  # issue #34
    else
        @test_skip Metal.functional()
    end
end

# `Newton(; best = true)` and the max-norm stopping test on the device: the R2 kernel of
# `solve_batch!` holds the record of the best iterate in its `isbits` state, and an R3 `MtlArray`
# solve takes the max norm through one device reduction.
metal_no_root(x, p) = x .* x .+ one(eltype(x))

function metal_d7!(F, x, p)
    n = length(x)
    @views begin
        @. F[1:1] = (4.0f0 + 0.5f0 * x[1:1]^2) * x[1:1] - x[2:2] - 1.0f0
        @. F[2:(n - 1)] = -x[1:(n - 2)] + (4.0f0 + 0.5f0 * x[2:(n - 1)]^2) * x[2:(n - 1)] -
                          x[3:n] - 1.0f0
        @. F[n:n] = -x[(n - 1):(n - 1)] + (4.0f0 + 0.5f0 * x[n:n]^2) * x[n:n] - 1.0f0
    end
    return F
end

@testset "Metal: best = true and MaxNorm" begin
    if Metal.functional() && !on_virtual_gpu()
        GPUArraysCore.allowscalar(false)
        R = Float32
        prob = NonlinearProblem(metal_no_root)
        xs_host = [SVector(0.5f0 + R(k) / 1000) for k in 1:B_METAL_NL]
        m = Newton(; best = true)
        # the host reference takes the method in `R`, as `solve_batch!` adapts it
        m_dev = Adapt.adapt(ToReal{R}(), m)
        m_false = Adapt.adapt(ToReal{R}(), Newton())
        state₀ = init_state(m_dev, prob, xs_host[1], nothing)
        for opt in (Options(R; max_iterations = 8), Options(R; max_iterations = 8, norm = MaxNorm()))
            X = Metal.MtlArray(xs_host)
            S = Metal.MtlArray(Vector{SolverStatus{R}}(undef, B_METAL_NL))
            solve_batch!(X, S, prob, m; options = opt)
            xs_got = Array(X)
            st_got = Array(S)
            for k in 1:B_METAL_NL
                x_ref, st_ref, _ = solve!!(state₀, prob, xs_host[k], m_dev, nothing, opt)
                _, st_false, _ = solve!!(
                    init_state(m_false, prob, xs_host[k], nothing), prob, xs_host[k],
                    m_false, nothing, opt)
                @test st_ref.fnorm < st_false.fnorm    # the host restores an earlier iterate
                @test st_got[k].code == st_ref.code
                @test st_got[k].iterations == st_ref.iterations
                @test isapprox(xs_got[k], x_ref; rtol = 8 * eps(R), atol = 8 * eps(R))
            end
        end

        # R3: the max norm of an `MtlArray` residual stops at the iteration of the host
        prob_d7 = NonlinearProblem(metal_d7!)
        x0_cpu = fill(0.2f0, 64)
        method = Newton(; linsolve = LUFactorization())
        _, st_two = solve(prob_d7, copy(x0_cpu), method; f_abstol = 1.0f-3, f_reltol = 0)
        _, st_cpu = solve(prob_d7, copy(x0_cpu), method;
            f_abstol = 1.0f-3, f_reltol = 0, norm = MaxNorm())
        x_gpu, st_gpu = solve(prob_d7, Metal.MtlArray(x0_cpu), method;
            f_abstol = 1.0f-3, f_reltol = 0, norm = MaxNorm())
        @test st_cpu.code == SUCCESS
        @test st_gpu.code == SUCCESS
        @test x_gpu isa Metal.MtlVector{Float32}
        @test st_gpu.iterations == st_cpu.iterations
        @test st_cpu.iterations <= st_two.iterations
    elseif Metal.functional()
        @test_skip on_virtual_gpu()  # issue #34
    else
        @test_skip Metal.functional()
    end
end
