# `LevenbergMarquardt`, the damped-step globalization of `Newton`: the parameters and their
# validation, the concrete type inferred from runtime arguments and from the `Val` form of
# `scaling`, the adapted damping, the rule state and its fail-closed initialisation, the damped
# step against the damped normal equations in every element type and on both array ranks, the one
# factorisation per Jacobian across rejected trials, the one triangularisation of `[J | -F]` per
# outer step of the stacked solve, the truncation of the ranks the factor drops, the damping in the
# units of `Jᴴ J` at both ends of the scale and around the `4 eps` floor, the gain ratio at a
# positive `ρ_accept` and at a trial that leaves the residual where it was, the `STALLED` return at
# `μ_max` and the finite damping it keeps there, the rejection of a non-finite trial residual and
# of a non-finite damped step, the refusal of the stacked solve on a device array and of a sparse
# `jacobian_prototype`, the stacked step against the closed form in `Complex{BigFloat}`, the
# standard reference column and the ten cells that the standard set excepts, the storage and
# allocations of the state and of every path, and the solve of a `StationarityProblem`. The last
# testset covers the options `update`, `residual_power` and `geodesic`.
#
# The cases that need the step in closed form take a linear problem with an analytic `J` and one
# `step!!`, so that the expected `δ` is the solution of `(Jᴴ J + μ D²) δ = -Jᴴ F` computed
# directly, in the working precision or in `Complex{BigFloat}`, with `D` the identity or, under
# `scaling = :diagonal`, the diagonal of the floored column norms. `μ` is absolute, measured in the
# units of `Jᴴ J`, so the reference takes it as it is and a factor's power-of-two scale reaches the
# step only through `Jᴴ J`.

using Adapt: Adapt
using ForwardDiff: ForwardDiff
using GPUArraysCore: allowscalar
using JET: JET, @test_opt
using JLArrays: JLArray
using LinearAlgebra: Diagonal, I, cond, mul!, norm, opnorm, qr
using Random: Xoshiro
using SparseArrays: sparse
using StaticArrays: @SMatrix, @SVector, SMatrix, SVector
using Test

using GeometricSolvers
using GeometricSolvers: LMSvd, LinearMethod, dense_factor, factorize!!, finish!!,
                        init_globalization, init_state, lm_acceleration,
                        lm_accepted_damping, lm_damping_diagonal,
                        lm_norm_diff_rel, lm_pred_rel, lm_qr_prepare, lm_svd_coord,
                        lm_trial_factor, norm2, rdot, rnorm, start!!, step!!

include("../helpers/matrix.jl")
include("../helpers/standard_cells.jl")
include("../helpers/jet.jl")

allowscalar(false)

# A linear method that counts its factorisations, so that a test can see how many times a step
# factorises `J`: the SVD step factorises once per outer step, however many trials it rejects.
# Every other call is the wrapped method's.
struct CountingFactorization{M <: LinearMethod} <: LinearMethod{Nothing}
    method::M
    count::Base.RefValue{Int}
end

GeometricSolvers.lm_svd_path(::CountingFactorization, ::Val{:none}) = true
function GeometricSolvers.factorize!!(fac, m::CountingFactorization, J)
    m.count[] += 1
    return GeometricSolvers.factorize!!(fac, m.method, J)
end
function GeometricSolvers.init_linear(m::CountingFactorization, pattern, x::AbstractVector)
    GeometricSolvers.init_linear(m.method, pattern, x)
end

# A linear method that counts the triangularisation of `[J | -F]`, the `O(n³)` reduction that an
# outer step of the stacked solve does once. That path never calls `factorize!!`, so the count is
# on the hook the reduction goes through.
struct CountingStacked{M <: LinearMethod} <: LinearMethod{Nothing}
    method::M
    count::Base.RefValue{Int}
end

function GeometricSolvers.lm_stacked_factor!(m::CountingStacked, R₀, c₀, J, Fx)
    m.count[] += 1
    return GeometricSolvers.lm_qr_factor!(R₀, c₀, J, Fx)
end
function GeometricSolvers.init_linear(m::CountingStacked, pattern, x::AbstractVector)
    GeometricSolvers.init_linear(m.method, pattern, x)
end

# A dense Jacobian with no zero entry: the imaginary part is separated from the real one per entry.
# `N` is a `Val` so that the matrix is a concrete `SMatrix` at the call site, which an allocation
# measurement needs.
function lm_test_matrix(::Val{N}, ::Type{T}) where {N, T}
    return SMatrix{N, N, T}(ntuple(
        i -> T((i * 7) % 5 + 2) +
             (T <: Complex ? T(im) * T((i * 3) % 4 + 1) : zero(T)),
        Val(N * N)))
end

# The right-hand side `b` of the linear system `F(x) = J x - b`.
function lm_test_rhs(::Val{N}, ::Type{T}) where {N, T}
    return SVector{N, T}(ntuple(i -> T(i) - T(N) / 2, Val(N)))
end

# The Jacobian of the scalar case is negative on a real element type and complex on a complex one:
# the reduction of the 1×1 system keeps the entry's sign in the pivot that `givens` returns, and
# the trial divides by that pivot, so `abs` of the pivot and `|J|` of the entry differ from them.
lm_test_matrix(::Val{1}, ::Type{T}) where {T <: Real} = SMatrix{1, 1, T}((-T(4),))
function lm_test_matrix(::Val{1}, ::Type{T}) where {T <: Complex}
    SMatrix{1, 1, T}((T(-4) + T(4im),))
end

# `δ(μ) = -(Jᴴ J + μ D²)⁻¹ Jᴴ F` for the damping diagonal `d`, computed in `Complex{BigFloat}`: the
# reference that carries none of the step's own rounding, so that the tolerance left is the step's
# and is measured against `eps(real(T)) · κ(J)`.
function lm_stacked_reference(J, F, μ, d)
    B = Complex{BigFloat}
    n = size(J, 1)
    Jb = [B(J[i, j]) for i in 1:n, j in 1:n]
    Fb = [B(F[i]) for i in 1:n]
    A = Jb' * Jb
    for i in 1:n
        A[i, i] += B(μ) * B(d[i])^2
    end
    return -(A \ (Jb' * Fb))
end

# The error of one stacked step against `lm_stacked_reference`, relative to `‖δ‖ · eps(R) · κ(J)`.
function lm_stacked_error(δ, δ_ref, J, ::Type{R}) where {R}
    scale = Float64(norm(δ_ref)) * eps(R) * cond(ComplexF64.(J))
    return norm(ComplexF64.(δ) - ComplexF64.(δ_ref)) / scale
end

# The iterate of the `N`-dimensional case: a `Number` for `N = 1`, which is the scalar path of the
# stacked solve, and an `SVector` above it.
lm_test_iterate(::Val{1}, ::Type{T}) where {T} = zero(T)
lm_test_iterate(::Val{N}, ::Type{T}) where {N, T} = zero(SVector{N, T})

# One accepted trial of the stacked solve on the dense system of `lm_test_matrix`, with its
# `StepInfo` and the error of its step against the closed form.
function lm_stacked_case(::Val{N}, ::Type{T}, ls, sc, μ₀) where {N, T}
    R = real(T)
    J = lm_test_matrix(Val(N), T)
    b = lm_test_rhs(Val(N), T)
    prob = NonlinearProblem((x, _) -> J * x - b, (_, _) -> J)
    m = Newton(;
        linsolve = ls,
        globalization = LevenbergMarquardt(R; μ₀ = μ₀, μ_min = μ₀, scaling = sc))
    x0 = lm_test_iterate(Val(N), T)
    Fx = prob.F(x0, nothing)
    st = start!!(init_state(m, prob, x0, nothing), m, prob, x0, Fx, nothing, rnorm(Fx))
    x1, _, _, info = step!!(st, m, prob, x0, Fx, nothing)
    d_diag = lm_damping_diagonal(J, Val(sc))
    return info, lm_stacked_error(x1 - x0, lm_stacked_reference(J, Fx, μ₀, d_diag), J, R)
end

# The same for the scalar iterate of `Val(1)`, whose Jacobian, residual and step are numbers and
# whose factor is the `1×1` matrix the reduction of `[J | -F]` leaves.
function lm_stacked_case(::Val{1}, ::Type{T}, ls, sc, μ₀) where {T}
    R = real(T)
    J = lm_test_matrix(Val(1), T)[1, 1]
    b = lm_test_rhs(Val(1), T)[1]
    prob = NonlinearProblem((x, _) -> J * x - b, (_, _) -> J)
    m = Newton(;
        linsolve = ls,
        globalization = LevenbergMarquardt(R; μ₀ = μ₀, μ_min = μ₀, scaling = sc))
    x0 = zero(T)
    Fx = prob.F(x0, nothing)
    st = start!!(init_state(m, prob, x0, nothing), m, prob, x0, Fx, nothing, rnorm(Fx))
    x1, _, _, info = step!!(st, m, prob, x0, Fx, nothing)
    Jm = SMatrix{1, 1, T}((J,))
    d_diag = lm_damping_diagonal(Jm, Val(sc))
    # `lm_stacked_error` measures over the iterate's coordinate vector, and the scalar step is its
    # one coordinate.
    err = lm_stacked_error(
        [x1 - x0], lm_stacked_reference(Jm, SVector{1, T}((Fx,)), μ₀, d_diag), Jm, R)
    return info, err
end

# The same trial on an array iterate, whose factor and elimination buffers are the state's.
function lm_stacked_case_r3(::Val{N}, ::Type{T}, sc) where {N, T}
    R = real(T)
    J = lm_test_matrix(Val(N), T)
    b = lm_test_rhs(Val(N), T)
    Jd, bd = Matrix(J), Vector(b)
    prob = NonlinearProblem(
        (F, x, _) -> (mul!(F, Jd, x); F .-= bd; nothing),
        (Jm, _, _) -> (copyto!(Jm, Jd); nothing))
    m = Newton(;
        linsolve = QRFactorization(),
        globalization = LevenbergMarquardt(R; μ₀ = 1.0, μ_min = 1.0, scaling = sc))
    solver = init(prob, zeros(T, N), m)
    prob.F(solver.state.Fx, solver.x, nothing)
    st = start!!(
        solver.state, m, prob, solver.x, solver.state.Fx, nothing, rnorm(solver.state.Fx))
    x1, _, _, info = step!!(st, m, prob, solver.x, solver.state.Fx, nothing)
    d_diag = lm_damping_diagonal(J, Val(sc))
    return info, lm_stacked_error(
        Array(x1), lm_stacked_reference(J, -b, 1.0, d_diag), J, R)
end

# The bytes one `step!!` on a value iterate allocates, through a function barrier: `N` and `T` are
# static parameters, so the barrier's argument has a concrete type.
function lm_r1_allocations(::Val{N}, ::Type{T}, ls, sc) where {N, T}
    J = lm_test_matrix(Val(N), T)
    b = lm_test_rhs(Val(N), T)
    prob = NonlinearProblem((x, _) -> J * x - b, (_, _) -> J)
    m = Newton(; linsolve = ls, globalization = LevenbergMarquardt(real(T); scaling = sc))
    x0 = lm_test_iterate(Val(N), T)
    Fx = prob.F(x0, nothing)
    st = start!!(init_state(m, prob, x0, nothing), m, prob, x0, Fx, nothing, rnorm(Fx))
    args = (st, m, prob, x0, Fx, nothing)
    return allocations(t -> step!!(t[1], t[2], t[3], t[4], t[5], t[6]), args)
end

# The same for a scalar iterate, where the Jacobian is the one entry and not a `1×1` matrix.
function lm_r1_allocations(::Val{1}, ::Type{T}, ls, sc) where {T}
    J = lm_test_matrix(Val(1), T)[1, 1]
    b = lm_test_rhs(Val(1), T)[1]
    prob = NonlinearProblem((x, _) -> J * x - b, (_, _) -> J)
    m = Newton(; linsolve = ls, globalization = LevenbergMarquardt(real(T); scaling = sc))
    x0 = zero(T)
    Fx = prob.F(x0, nothing)
    st = start!!(init_state(m, prob, x0, nothing), m, prob, x0, Fx, nothing, rnorm(Fx))
    args = (st, m, prob, x0, Fx, nothing)
    return allocations(t -> step!!(t[1], t[2], t[3], t[4], t[5], t[6]), args)
end

# The damped step `(Jᴴ J + μ I) δ = -Jᴴ F` solved directly, for a linear problem `F = J x - b`
# from `x₀ = 0` at the start of a solve. `μ` is in the units of `Jᴴ J`.
function damped_reference(A, b, μ)
    return -((transpose(A) * A + μ * SMatrix{2, 2, eltype(A)}(I)) \
             (transpose(A) * (-b)))
end

# The same with Marquardt's column scaling, `D = diag(dᵢ²)`, `dᵢ = max(‖A[:, i]‖, √eps · maxⱼ dⱼ)`.
function damped_reference_diagonal(A, b, μ)
    R = real(eltype(A))
    d = [norm(A[:, i]) for i in 1:2]
    floor = iszero(maximum(d)) ? one(R) : sqrt(eps(R)) * maximum(d)
    D = SMatrix{2, 2, R}(max(d[1], floor)^2, 0, 0, max(d[2], floor)^2)
    return -((transpose(A) * A + μ * D) \ (transpose(A) * (-b)))
end

# Constructors called from a runtime context: `@inferred` on a literal keyword value would see a
# constant, so each value reaches the constructor as an argument of a function.
function lm_kw(::Type{R}, ::Val{k}, v) where {R, k}
    LevenbergMarquardt(R; NamedTuple{(k,)}((v,))...)
end
function lm_all(::Type{R}, μ₀, μ_min, μ_max, μ_decrease, μ_increase, ρ_accept) where {R}
    return LevenbergMarquardt(R; μ₀, μ_min, μ_max, μ_decrease, μ_increase, ρ_accept)
end
lm_scaling(::Type{R}, μ₀, scaling) where {R} = LevenbergMarquardt(R; μ₀, scaling)

@testset "LevenbergMarquardt" begin
    @testset "Constructor, validation and Adapt (MU9)" begin
        lm = LevenbergMarquardt()
        @test lm.μ₀ === 1e-6
        @test lm.μ_min === max(1e-15, 4 * eps(Float64))
        @test lm.μ_max === 1e12
        @test lm.μ_decrease === 1.0 / 3.0
        @test lm.μ_increase === 4.0
        @test lm.ρ_accept === 0.0
        @test lm.scaling === Val(:none)

        lm32 = LevenbergMarquardt(Float32; μ₀ = 1e-4, scaling = :diagonal)
        @test lm32 isa LevenbergMarquardt{Float32}
        @test lm32.μ₀ === 1.0f-4
        @test lm32.μ_min === 4 * eps(Float32)
        @test lm32.scaling === Val(:diagonal)

        @test_throws ArgumentError LevenbergMarquardt(; μ_min = 0.0)
        @test_throws ArgumentError LevenbergMarquardt(; μ_min = -1e-12)
        @test_throws ArgumentError LevenbergMarquardt(; μ₀ = 1e-16, μ_min = 1e-12)
        @test_throws ArgumentError LevenbergMarquardt(; μ₀ = 1e13, μ_max = 1e12)
        @test_throws ArgumentError LevenbergMarquardt(; μ_max = Inf)
        @test_throws ArgumentError LevenbergMarquardt(; μ_decrease = 0.0)
        @test_throws ArgumentError LevenbergMarquardt(; μ_decrease = 1.0)
        @test_throws ArgumentError LevenbergMarquardt(; μ_increase = 1.0)
        @test_throws ArgumentError LevenbergMarquardt(; ρ_accept = -0.1)
        @test_throws ArgumentError LevenbergMarquardt(; ρ_accept = 1.0)
        @test_throws ArgumentError LevenbergMarquardt(; scaling = :bad)
        @test_throws ArgumentError Newton(; globalization = LevenbergMarquardt(), reuse = 2)

        # MU9: without `Adapt.@adapt_structure` the fields stay `Float64` under `ToReal{Float32}()`
        adapted = Adapt.adapt(GeometricSolvers.ToReal{Float32}(), lm)
        @test adapted isa LevenbergMarquardt{Float32}
        @test adapted.μ₀ === Float32(1e-6)
        @test adapted.μ_decrease === Float32(1.0 / 3.0)
        @test adapted.scaling === Val(:none)
    end

    @testset "The constructor infers a concrete type from runtime arguments, $R" for R in REAL_ELTYPES
        values = (μ₀ = 1e-3, μ_min = 1e-12, μ_max = 1e10, μ_decrease = 0.5,
            μ_increase = 3.0, ρ_accept = 0.1)
        for (k, v) in pairs(values), x in (v, R(v))

            lm = @inferred lm_kw(R, Val(k), x)
            @test lm isa LevenbergMarquardt{R, Val{:none}}
            @test getfield(lm, k) === R(v)
        end
        lm = @inferred lm_all(R, 1e-3, 1e-12, 1e10, 0.5, 3.0, 0.1)
        @test lm isa LevenbergMarquardt{R, Val{:none}}
        @test (lm.μ₀, lm.μ_min, lm.μ_max, lm.μ_decrease, lm.μ_increase, lm.ρ_accept) ===
              map(R, (1e-3, 1e-12, 1e10, 0.5, 3.0, 0.1))

        # The `Val` form of each scaling gives the type of its `Symbol` form.
        for s in (:none, :diagonal)
            lm = @inferred lm_scaling(R, 1e-3, Val(s))
            @test typeof(lm) ===
                  LevenbergMarquardt{R, Val{s}, Val{:multiplicative}, Nothing, Val{false}}
            @test lm.scaling === Val(s)
            @test lm.μ₀ === R(1e-3)
            @test typeof(LevenbergMarquardt(R; μ₀ = 1e-3, scaling = s)) === typeof(lm)
            # A runtime `Symbol` gives the same value, through a dynamic type.
            @test lm_scaling(R, 1e-3, s) === lm
        end

        # An invalid scaling raises the same error as a `Symbol` and as a `Val`.
        for bad in (:foo, :Diagonal)
            msg = "LevenbergMarquardt requires scaling ∈ (:none, :diagonal); got scaling = " *
                  repr(bad)
            @test_throws ArgumentError(msg) LevenbergMarquardt(R; scaling = bad)
            @test_throws ArgumentError(msg) LevenbergMarquardt(R; scaling = Val(bad))
            @test_throws ArgumentError(msg) lm_scaling(R, 1e-3, Val(bad))
        end
        @test_throws r"^TypeError: in keyword argument scaling, expected Union\{Symbol, Val\}" LevenbergMarquardt(
            R; scaling = "none")
    end

    @testset "Damped step against the damped normal equations in ELTYPES" begin
        for R in REAL_ELTYPES
            A = @SMatrix [R(3) R(1); R(1) R(2)]
            b = @SVector [R(4), R(3)]
            μ0 = R(1e-2)
            prob = NonlinearProblem((x, _) -> A * x - b, (_, _) -> A)
            opts = Options(R; f_abstol = R(1e-30), f_reltol = R(0), max_iterations = 1)
            δ_none = damped_reference(A, b, μ0)
            δ_diag = damped_reference_diagonal(A, b, μ0)
            for (ls, D) in ((SVDFactorization(), δ_none), (QRFactorization(), δ_none),
                (LUFactorization(), δ_none))
                x, _ = solve(
                    prob, zero(SVector{2, R}),
                    Newton(;
                        linsolve = ls,
                        globalization = LevenbergMarquardt(R; μ₀ = μ0, μ_min = μ0)),
                    nothing; options = opts)
                @test isapprox(x, D; rtol = 100 * eps(R))
            end
            # `scaling = :diagonal` takes the stacked QR path for every linear method.
            for ls in (SVDFactorization(), QRFactorization(), LUFactorization())
                x, _ = solve(
                    prob, zero(SVector{2, R}),
                    Newton(;
                        linsolve = ls,
                        globalization = LevenbergMarquardt(R; μ₀ = μ0, μ_min = μ0,
                            scaling = :diagonal)),
                    nothing; options = opts)
                @test isapprox(x, δ_diag; rtol = 100 * eps(R))
            end
        end
        # A zero Jacobian column still receives positive damping under `:diagonal`.
        A = @SMatrix [3.0 0.0; 1.0 0.0]
        b = @SVector [4.0, 3.0]
        prob = NonlinearProblem((x, _) -> A * x - b, (_, _) -> A)
        x, _ = solve(
            prob, zero(SVector{2, Float64}),
            Newton(;
                linsolve = QRFactorization(),
                globalization = LevenbergMarquardt(; μ₀ = 1e-2, μ_min = 1e-2,
                    scaling = :diagonal)),
            nothing; options = Options(Float64; f_abstol = 1e-30, f_reltol = 0.0,
                max_iterations = 1))
        @test all(isfinite, x)
        @test isapprox(x, damped_reference_diagonal(A, b, 1e-2); rtol = 1e-10)

        # The same zero column on R3, where the stacked QR reads an `Array` Jacobian: without the
        # floor its damping row is zero, the back-substitution meets a zero pivot and the trial is
        # a failure.
        prob_d = NonlinearProblem(
            (F, x, _) -> (F .= A * x .- b; nothing),
            (J, _, _) -> (J .= A; nothing))
        x_d, _ = solve(
            prob_d, zeros(2),
            Newton(;
                linsolve = QRFactorization(),
                globalization = LevenbergMarquardt(; μ₀ = 1e-2, μ_min = 1e-2,
                    scaling = :diagonal)),
            nothing; options = Options(Float64; f_abstol = 1e-30, f_reltol = 0.0,
                max_iterations = 1))
        @test all(isfinite, x_d)
        @test isapprox(Vector(x_d), Vector(damped_reference_diagonal(A, b, 1e-2));
            rtol = 1e-10)

        # D2: a zero Jacobian floors every column norm at `one(R)`.
        @test lm_damping_diagonal(zero(SMatrix{2, 2, Float64}), Val(:diagonal)) ==
              SVector(1.0, 1.0)

        # D2's floor is `√eps(R) · maxⱼ dⱼ`, and not `eps(R) · maxⱼ dⱼ`: a column norm between the
        # two lies on the scale of the matrix and still takes the floor.
        @test lm_damping_diagonal(@SMatrix([1.0 0.0; 0.0 1e-12]), Val(:diagonal)) ==
              SVector(1.0, sqrt(eps(Float64)))
        @test lm_damping_diagonal(@SMatrix([1.0e8 0.0; 0.0 1.0e-4]), Val(:diagonal)) ==
              SVector(1.0e8, sqrt(eps(Float64)) * 1.0e8)
        # A column norm above the floor is kept as it is.
        @test lm_damping_diagonal(@SMatrix([1.0 0.0; 0.0 0.5]), Val(:diagonal)) ==
              SVector(1.0, 0.5)

        # A scalar iterate takes the 1×1 stacked solve: `(J² + μ d²) δ = J b` for `F = J x - b`.
        for ls in (QRFactorization(), LUFactorization()), sc in (:none, :diagonal)

            J, b, μ0 = 3.0, 4.0, 1e-2
            prob = NonlinearProblem((x, _) -> J * x - b, (_, _) -> J)
            x, _ = solve(
                prob, 0.0,
                Newton(;
                    linsolve = ls,
                    globalization = LevenbergMarquardt(; μ₀ = μ0, μ_min = μ0,
                        scaling = sc)),
                nothing; options = Options(Float64; f_abstol = 1e-30, f_reltol = 0.0,
                    max_iterations = 1))
            d = sc === :none ? 1.0 : J
            @test isapprox(x, J * b / (J^2 + μ0 * d^2); rtol = 1e-12)
        end
    end

    @testset "Check 1: quadratic tail at μ_min in REAL_ELTYPES (MU1)" begin
        for R in REAL_ELTYPES
            prob = NonlinearProblem((x, _) -> SVector(x[1]^2 - 2, x[2]^2 - 3))
            # `μ_min` below the floor `4 eps(R)` of the schedule, so the floor is what the damping
            # reaches and not the field.
            μ_bottom = 4 * eps(R)
            m = Newton(;
                linsolve = SVDFactorization(),
                globalization = LevenbergMarquardt(R; μ₀ = 10 * eps(R),
                    μ_min = eps(R) / 16))
            x = SVector{2, R}(2, 2)
            Fx = prob.F(x, nothing)
            st = init_state(m, prob, x, nothing)
            st = start!!(st, m, prob, x, Fx, nothing, rnorm(Fx))
            fnorms = R[rnorm(Fx)]
            mus = R[]
            for _ in 1:30
                x, Fx, st, info = step!!(st, m, prob, x, Fx, nothing)
                push!(fnorms, info.fnorm)
                push!(mus, st.rule.μ)
                info.fnorm <= 100 * eps(R) && break
            end
            @test length(mus) >= 2
            # MU1: a damping that is not lowered after an accepted step stays at `μ₀`
            @test all(==(μ_bottom), mus[(end - 2):end])
            # the residual falls quadratically from the first step at the floor onwards
            for k in max(1, length(mus) - 2):(length(fnorms) - 1)
                fnorms[k] <= 100 * eps(R) && continue
                # the last step of a converged solve sits at the rounding level of `R`
                fnorms[k + 1] <= 100 * eps(R) && continue
                @test fnorms[k + 1] <= 2 * fnorms[k]^2
            end
        end
    end

    @testset "Check 2: rank-one consistent system in R1 and R3 (MU2)" begin
        prob_r1 = NonlinearProblem(
            (x, _) -> SVector(x[1] + x[2] - 2, 2 * (x[1] + x[2]) - 4),
            (_, _) -> @SMatrix [1.0 1.0; 2.0 2.0 + 1e-16])
        x_r1, st_r1 = solve(
            prob_r1, SVector(0.0, 0.0),
            Newton(; linsolve = SVDFactorization(), globalization = LevenbergMarquardt()))
        @test st_r1.code == SUCCESS
        @test norm(x_r1 - SVector(1.0, 1.0)) <= 1e-6

        prob_r3 = NonlinearProblem(
            (F, x, _) -> (F[1] = x[1] + x[2] - 2; F[2] = 2 * (x[1] + x[2]) - 4; nothing),
            (J, _, _) -> (J[1, 1] = 1; J[1, 2] = 1; J[2, 1] = 2; J[2, 2] = 2 + 1e-16;
                nothing))
        x_r3, st_r3 = solve(
            prob_r3, [0.0, 0.0],
            Newton(; linsolve = SVDFactorization(), globalization = LevenbergMarquardt()))
        @test st_r3.code == SUCCESS
        @test norm(x_r3 - [1.0, 1.0]) <= 1e-6
    end

    @testset "Check 2b: a rank the factor drops is not stepped along (MU2)" begin
        # `J = diag(1, 1e-16)` is rank one at the cutoff `√n eps σ₁`, and the residual has a
        # component along the dropped left singular vector: the step must not move along it.
        J1 = @SMatrix [1.0 0.0; 0.0 1e-16]
        b1 = @SVector [1.0, 1.0]
        prob = NonlinearProblem((F, x, _) -> (F .= J1 * x .- b1; nothing),
            (J, _, _) -> (J .= J1; nothing))
        m = Newton(;
            linsolve = SVDFactorization(),
            globalization = LevenbergMarquardt(; μ₀ = 1e-14, μ_min = 1e-14))
        solver = init(prob, [0.0, 0.0], m)
        prob.F(solver.state.Fx, solver.x, nothing)
        state = start!!(
            solver.state, solver.method, solver.prob, solver.x, solver.state.Fx, nothing,
            rnorm(solver.state.Fx))
        x1, _, _, info = step!!(
            state, solver.method, solver.prob, solver.x, solver.state.Fx, nothing)
        @test info.code == SUCCESS
        @test isapprox(x1[1], 1.0; atol = 1e-9)
        @test abs(x1[2]) <= 1e-6

        # The same on R1: the static factor zeroes the column beyond its rank, so this pins the
        # truncated step of the value-iterate path against the closed form.
        prob_r1 = NonlinearProblem((x, _) -> J1 * x - b1, (_, _) -> J1)
        m_r1 = Newton(;
            linsolve = SVDFactorization(),
            globalization = LevenbergMarquardt(; μ₀ = 1e-14, μ_min = 1e-14))
        x0_r1 = zero(SVector{2, Float64})
        Fx0_r1 = prob_r1.F(x0_r1, nothing)
        st_r1 = start!!(
            init_state(m_r1, prob_r1, x0_r1, nothing), m_r1, prob_r1, x0_r1, Fx0_r1, nothing,
            rnorm(Fx0_r1))
        x1_r1, _, _, info_r1 = step!!(st_r1, m_r1, prob_r1, x0_r1, Fx0_r1, nothing)
        @test info_r1.code == SUCCESS
        @test isapprox(x1_r1[1], 1.0; atol = 1e-9)
        @test abs(x1_r1[2]) <= 1e-6

        # A dropped singular value that is exactly zero, on the no-damping path: the static
        # factor zeroes the column beyond its rank, and the coordinate weight of a zero `σ̂` with
        # no damping is `0/0`. The loop must stop at the rank, so the first trial is the truncated
        # step and it is accepted; a sum over `N` forms the `NaN` and rejects the trial.
        J0 = @SMatrix [1.0 0.0; 0.0 0.0]
        b0 = @SVector [1.0, 1.0]
        prob0 = NonlinearProblem((x, _) -> J0 * x - b0, (_, _) -> J0)
        m0 = Newton(;
            linsolve = SVDFactorization(),
            globalization = LevenbergMarquardt(; μ₀ = 1e-16, μ_min = 1e-16))
        x0_s = zero(SVector{2, Float64})
        Fx0_s = prob0.F(x0_s, nothing)
        st0_s = start!!(
            init_state(m0, prob0, x0_s, nothing), m0, prob0, x0_s, Fx0_s, nothing,
            rnorm(Fx0_s))
        x1_s, _, _, info_s = step!!(st0_s, m0, prob0, x0_s, Fx0_s, nothing)
        @test info_s.code == SUCCESS
        @test info_s.failures == 0
        @test all(isfinite, x1_s)
        @test isapprox(x1_s[1], 1.0; atol = 1e-9)
        @test iszero(x1_s[2])
    end

    @testset "Check 3: one Jacobian and one factorisation per step (MU3)" begin
        jac_calls = Ref(0)
        factors = Ref(0)
        prob = NonlinearProblem(
            (x, _) -> norm(x) > 1.5 ? SVector(NaN, NaN) : SVector(x[1] - 1, x[2] - 1),
            (_, _) -> (jac_calls[] += 1; @SMatrix [0.01 0.0; 0.0 0.01]))
        m = Newton(;
            linsolve = CountingFactorization(SVDFactorization(), factors),
            globalization = LevenbergMarquardt())
        x = SVector(0.0, 0.0)
        Fx = prob.F(x, nothing)
        st = init_state(m, prob, x, nothing)
        st = start!!(st, m, prob, x, Fx, nothing, rnorm(Fx))
        _, _, _, info = step!!(st, m, prob, x, Fx, nothing)
        @test info.code == SUCCESS
        @test info.failures >= 2
        # MU3: a factorisation inside the trial loop evaluates the Jacobian once per trial
        @test jac_calls[] == 1
        # MU3: and it factorises once per trial, where the step factorises once per outer step
        @test factors[] == 1
        # the accepted trial's damping had grown past `μ₀`, so the step is a limited one
        @test info.limited
    end

    @testset "Check 3b: the stacked solve reduces [J | -F] once per step (MU3)" begin
        # The stacked path never calls `factorize!!`: its `O(n³)` work per step is the
        # triangularisation of `[J | -F]`, which `CountingStacked` counts. A count above one is a
        # trial that factorises `J` again after a rejected damping.
        F_nan(x) = norm(x) > 1.5 ? SVector(NaN, NaN) : SVector(x[1] - 1, x[2] - 1)
        J_small = @SMatrix [0.01 0.0; 0.0 0.01]
        for (ls, sc) in ((QRFactorization(), :none), (LUFactorization(), :none),
            (SVDFactorization(), :diagonal))
            count = Ref(0)
            prob = NonlinearProblem((x, _) -> F_nan(x), (_, _) -> J_small)
            m = Newton(;
                linsolve = CountingStacked(ls, count),
                globalization = LevenbergMarquardt(; scaling = sc))
            x = SVector(0.0, 0.0)
            Fx = prob.F(x, nothing)
            st = start!!(
                init_state(m, prob, x, nothing), m, prob, x, Fx, nothing, rnorm(Fx))
            _, _, _, info = step!!(st, m, prob, x, Fx, nothing)
            @test info.code == SUCCESS
            @test info.failures >= 2
            @test count[] == 1
        end
        # The same on an array iterate, where the factor lives in the buffers of the state.
        for (ls, sc) in ((QRFactorization(), :none), (LUFactorization(), :none),
            (SVDFactorization(), :diagonal))
            count = Ref(0)
            prob = NonlinearProblem(
                (F, x, _) -> (copyto!(F, F_nan(x)); nothing),
                (J, _, _) -> (copyto!(J, J_small); nothing))
            m = Newton(;
                linsolve = CountingStacked(ls, count),
                globalization = LevenbergMarquardt(; scaling = sc))
            solver = init(prob, [0.0, 0.0], m)
            prob.F(solver.state.Fx, solver.x, nothing)
            st = start!!(
                solver.state, m, prob, solver.x, solver.state.Fx, nothing,
                rnorm(solver.state.Fx))
            _, _, _, info = step!!(st, m, prob, solver.x, solver.state.Fx, nothing)
            @test info.code == SUCCESS
            @test info.failures >= 2
            @test count[] == 1
        end
    end

    @testset "Check 4: STALLED at μ_max and a non-finite trial (MU4, MU5)" begin
        prob = NonlinearProblem((x, _) -> SVector(x[1]^2 + 1, x[2]))
        m = Newton(; linsolve = SVDFactorization(), globalization = LevenbergMarquardt())
        x0 = SVector(0.0, 0.0)
        x, st = solve(prob, x0, m)
        # MU4: another return code in place of `STALLED`
        @test st.code == STALLED
        @test x === x0
        @test st.gradratio == 0
        @test st.step_failures >= 25

        # A non-finite trial residual is a rejection, not an error: `F` is `NaN` above `x₁ = 5`,
        # and the first trials of `x₀ = (0.1, 0)` overshoot to `x₁ ≈ 16` from `μ₀ = 1e-2`.
        # MU5: returning `NONFINITE` at the first non-finite trial instead of rejecting it.
        function F_barrier(x, _)
            return x[1] > 5 ? SVector(NaN, NaN) : SVector(x[1]^2 - 4, x[2])
        end
        function J_barrier(x, _)
            return SMatrix{2, 2, Float64}(2 * x[1], 0.0, 0.0, 1.0)
        end
        prob_nan = NonlinearProblem(F_barrier, J_barrier)
        x0 = SVector(0.1, 0.0)
        m_nan = Newton(;
            linsolve = SVDFactorization(),
            globalization = LevenbergMarquardt(; μ₀ = 1e-2))
        Fx0 = prob_nan.F(x0, nothing)
        st = init_state(m_nan, prob_nan, x0, nothing)
        st = start!!(st, m_nan, prob_nan, x0, Fx0, nothing, rnorm(Fx0))
        x1, _, _, info = step!!(st, m_nan, prob_nan, x0, Fx0, nothing)
        @test info.code == SUCCESS
        @test info.failures >= 1
        @test all(isfinite, x1)
        @test info.fnorm < rnorm(Fx0)
    end

    @testset "Check 4b: STALLED with μ_max above floatmax / μ_increase" begin
        # The constructor allows a `μ_max` above `floatmax(R) / μ_increase`, and the last
        # rejection then overflows `μ`. The state must keep a finite damping: a non-finite one
        # reads as the un-started state on the stall that follows, and the solve would end
        # `NONFINITE` where it stalled.
        prob = NonlinearProblem((x, _) -> SVector(x[1]^2 + 1, x[2]))
        for R in REAL_ELTYPES, μ_max in (floatmax(R) / 2, floatmax(R)),
            ls in (SVDFactorization(), QRFactorization())
            m = Newton(;
                linsolve = ls, globalization = LevenbergMarquardt(R; μ_max = μ_max))
            x0 = zero(SVector{2, R})
            x, st = solve(prob, x0, m)
            @test st.code == STALLED
            @test x === x0
        end
    end

    @testset "Check 5: the standard reference column" begin
        @test length(STANDARD_COLUMNS) == 19
        @test "Newton LevenbergMarquardt SVD" in first.(STANDARD_COLUMNS)
        lm_column = STANDARD_COLUMNS[findfirst(
            c -> first(c) == "Newton LevenbergMarquardt SVD", STANDARD_COLUMNS)]
        @test last(lm_column).linsolve isa SVDFactorization
        @test last(lm_column).globalization isa LevenbergMarquardt
    end

    @testset "Check 1b: the ten cells the standard set excepts (Done when 1)" begin
        # `Done when 1` reads: on every full-rank problem of the standard set where `Newton()` with
        # `Backtracking()` returns `SUCCESS`, the `"Newton LevenbergMarquardt SVD"` cell returns
        # `SUCCESS` too, except at the ten cells below. Each is a case the specification states:
        # P1 at `u0`, in both precisions; P8 at `u0` in `Float64`; P11 at `u0`, in both; P15 and
        # P16 at `u0` and `10u0` in `Float64`; and P3 at `u0` in `Float32`. The reference column is
        # `Newton()` with its default `LUFactorization()`, so that no column is chosen to fit the
        # outcome. At P8 `u0` in `Float32`, the reference column ends `LINESEARCH_FAILED` under the
        # recursive LU of `LUFactorization()` (the row is flagged unstable), so the clause does not
        # apply there.
        excepted = Set([(1, "u0", Float32), (1, "u0", Float64),
            (8, "u0", Float64),
            (11, "u0", Float32), (11, "u0", Float64),
            (15, "u0", Float64), (15, "10u0", Float64),
            (16, "u0", Float64), (16, "10u0", Float64),
            (3, "u0", Float32)])
        @test length(excepted) == 10
        column(name) = last(STANDARD_COLUMNS[findfirst(c -> first(c) == name, STANDARD_COLUMNS)])
        @test column("Newton Backtracking LU").linsolve isa LUFactorization

        # An excepted cell is one that the reference table does not record as `SUCCESS`.
        cells = read_table(STANDARD_REFERENCE)
        reference = Dict(cell_key(c) => c
        for c in cells if c.column == "Newton LevenbergMarquardt SVD")
        for (problem, start, T) in excepted
            cell = reference[(problem, start, "Newton LevenbergMarquardt SVD", string(T))]
            @test cell.code != "SUCCESS"
        end

        # ... and the ten are the whole of the difference: a cell where the reference column
        # succeeds and the damped SVD column does not is one of them, so that no failure of the
        # damping lies outside the cells the specification states.
        reference_ok = Set((c.problem, c.start, c.eltype)
        for c in cells
        if c.column == "Newton Backtracking LU" && c.code == "SUCCESS")
        svd_ok = Set((c.problem, c.start, c.eltype)
        for c in cells
        if c.column == "Newton LevenbergMarquardt SVD" && c.code == "SUCCESS")
        @test setdiff(reference_ok, svd_ok) ==
              Set((problem, start, string(T)) for (problem, start, T) in excepted)

        # The last cell, run: problem 3 (Powell badly scaled, full rank at its root) from `u0`
        # in `Float32`. `Newton()` with `Backtracking()` returns `SUCCESS`, while the `Float32` SVD
        # truncates `J` to rank one and the damped SVD step stalls at `‖F‖ = 6.7e-3`; the same
        # damping on the stacked QR and LU steps returns `SUCCESS`.
        sp = STANDARD_PROBLEMS[3]
        x₀ = Dict(standard_starts(sp, Float32))["u0"]
        opts = Options(Float32; max_iterations = STANDARD_MAX_ITERATIONS)
        _, st_bt = solve(
            sp.prob, copy(x₀), column("Newton Backtracking LU"), nothing; options = opts)
        _, st_svd = solve(sp.prob, copy(x₀),
            Newton(; linsolve = SVDFactorization(),
                globalization = LevenbergMarquardt(Float32)), nothing; options = opts)
        _, st_qr = solve(sp.prob, copy(x₀),
            Newton(; linsolve = QRFactorization(),
                globalization = LevenbergMarquardt(Float32)), nothing; options = opts)
        _, st_lu = solve(sp.prob, copy(x₀),
            Newton(; linsolve = LUFactorization(),
                globalization = LevenbergMarquardt(Float32)), nothing; options = opts)
        @test st_bt.code == SUCCESS
        @test string(st_svd.code) ==
              reference[(3, "u0", "Newton LevenbergMarquardt SVD", "Float32")].code
        @test st_qr.code == SUCCESS
        @test st_lu.code == SUCCESS
    end

    @testset "Check 6a: stacked QR against the normal equations (MU6)" begin
        J_ill = @SMatrix [1.0 1.0; 1.0 1.0 + 1e-8]
        x_true = @SVector [1.0, -1.0]
        b_ill = J_ill * x_true
        prob = NonlinearProblem((x, _) -> J_ill * x - b_ill, (_, _) -> J_ill)
        # MU6: the normal equations lose this to a relative error of `κ ≈ 1e8`.
        @test norm((transpose(J_ill) * J_ill + 1e-16 * SMatrix{2, 2, Float64}(I)) \
                   (transpose(J_ill) * (-b_ill)) - x_true) > 1e-6
        for ls in (QRFactorization(), LUFactorization())
            x, st = solve(
                prob, SVector(0.0, 0.0),
                Newton(;
                    linsolve = ls,
                    globalization = LevenbergMarquardt(; μ₀ = 1e-16, μ_min = 1e-16)),
                nothing;
                options = Options(Float64; f_abstol = 1e-14, f_reltol = 0.0))
            @test st.code == SUCCESS
            @test norm(x - x_true) < 1e-6
        end
    end

    @testset "Check 6b: the damping is absolute in the units of Jᴴ J (MU7)" begin
        x_star = SVector(1.0, -2.0)
        # One damped step from `x₀ = (3, 3)` solves `(Jᴴ J + μ) δ = -Jᴴ F`. At `2^400 (x - x*)`
        # the damping `μ = 1e-6` is below the rounding of `σ² = 2^800`, so the step is the undamped
        # one; at `2^-400 (x - x*)` it is far above `σ² = 2^-800`, so the iterate does not move and
        # every trial is rejected. A weight or a stacked damping that carries the factor's `2^e`,
        # in either direction, fails one of the two.
        for exponent_shift in (400, -400)
            s = ldexp(1.0, exponent_shift)
            J_ext = @SMatrix [s 0.0; 0.0 s]
            b_ext = J_ext * x_star
            prob = NonlinearProblem((x, _) -> J_ext * x - b_ext, (_, _) -> J_ext)
            x0 = SVector(3.0, 3.0)
            Fx0 = prob.F(x0, nothing)
            for ls in (SVDFactorization(), QRFactorization(), LUFactorization())
                m = Newton(;
                    linsolve = ls,
                    globalization = LevenbergMarquardt(; μ₀ = 1e-6, μ_min = 1e-6))
                state = init_state(m, prob, x0, nothing)
                state = start!!(state, m, prob, x0, Fx0, nothing, rnorm(Fx0))
                x1, _, _, info = step!!(state, m, prob, x0, Fx0, nothing)
                if exponent_shift > 0
                    @test info.code == SUCCESS
                    @test isapprox(x1, x_star; rtol = 1e-12)
                else
                    @test info.code == STALLED
                    @test x1 == x0
                end
            end
        end

        # The dense path damps the same way: the stacked QR of an `Array` Jacobian carries `√μ`
        # and not the factor's `2^e` either.
        for exponent_shift in (400, -400)
            s = ldexp(1.0, exponent_shift)
            J_d = [s 0.0; 0.0 s]
            b_d = J_d * [1.0, -2.0]
            prob_d = NonlinearProblem(
                (F, x, _) -> (F .= J_d * x .- b_d; nothing),
                (Jm, _, _) -> (Jm .= J_d; nothing))
            m_d = Newton(;
                linsolve = QRFactorization(),
                globalization = LevenbergMarquardt(; μ₀ = 1e-6, μ_min = 1e-6))
            solver = init(prob_d, [3.0, 3.0], m_d)
            prob_d.F(solver.state.Fx, solver.x, nothing)
            state = start!!(
                solver.state, solver.method, solver.prob, solver.x, solver.state.Fx, nothing,
                rnorm(solver.state.Fx))
            x1, _, _, info = step!!(
                state, solver.method, solver.prob, solver.x, solver.state.Fx, nothing)
            if exponent_shift > 0
                @test info.code == SUCCESS
                @test isapprox(Array(x1), [1.0, -2.0]; rtol = 1e-12)
            else
                @test info.code == STALLED
                @test Array(x1) == [3.0, 3.0]
            end
        end

        # `2^{-e} √μ` overflows at the bottom of the factor's scale range: `matrix_exponent`
        # clamps `e` at `-1023`, and `2^1023 √(1e12)` is above `floatmax`. The weight is then
        # below the rounding of `x`, so the coordinate is dropped and never formed as a `NaN`.
        @test lm_svd_coord(1.0, 0, 1.0, 1e-6) > 0
        @test iszero(lm_svd_coord(1.0, -1023, 1.0, 1e12))
        # The rescaled form squares neither `σ̂` nor `2^{-e} √μ`: at `e = -561` with `μ = 4 eps`
        # the product `2^{-2e} μ` is above `floatmax`, while the weight
        # `2^{-e} σ̂/(σ̂² + 2^{-2e} μ)` is `2^-511`, which a form that squares either one loses to
        # zero.
        @test lm_svd_coord(1.0, -561, 1.0, 4 * eps(Float64)) == ldexp(1.0, -511)

        # The two assertions of the specification's Check 6b. The default `μ₀` cannot move an
        # iterate of the `2^-400` scale; `μ₀ = 1e-16`, below `4 eps(Float64)`, is no damping at
        # all, which is the truncated Newton step and converges at once.
        s_low = ldexp(1.0, -400)
        J_low = @SMatrix [s_low 0.0; 0.0 s_low]
        b_low = J_low * x_star
        prob_low = NonlinearProblem((x, _) -> J_low * x - b_low, (_, _) -> J_low)
        # The residual of this scale is `√2 · 2^-400`, so the absolute tolerance has to go below
        # it: a fixed `1e-12` would make the stopping test hold before the first step.
        opts_low = Options(Float64; f_abstol = s_low * 1e-12, f_reltol = 1e-12)
        x0_low = zero(SVector{2, Float64})
        Fx0_low = prob_low.F(x0_low, nothing)
        x_default, st_default = solve(
            prob_low, x0_low,
            Newton(; linsolve = SVDFactorization(), globalization = LevenbergMarquardt()),
            nothing; options = opts_low)
        @test st_default.code == STALLED
        @test x_default == x0_low

        m_tiny = Newton(;
            linsolve = SVDFactorization(),
            globalization = LevenbergMarquardt(; μ₀ = 1e-16, μ_min = 1e-16))
        state_tiny = start!!(
            init_state(m_tiny, prob_low, x0_low, nothing), m_tiny, prob_low, x0_low, Fx0_low,
            nothing, rnorm(Fx0_low))
        # `start!!` stores `μ₀` as it is; the trial step, not the schedule, takes it as no damping.
        @test state_tiny.rule.μ === 1e-16
        x_tiny, st_tiny = solve(prob_low, x0_low, m_tiny, nothing; options = opts_low)
        @test st_tiny.code == SUCCESS
        @test norm(x_tiny - x_star) < 1e-6

        # The top of the range converges with `SVDFactorization()`.
        s_high = ldexp(1.0, 400)
        J_high = @SMatrix [s_high 0.0; 0.0 s_high]
        b_high = J_high * x_star
        prob_high = NonlinearProblem((x, _) -> J_high * x - b_high, (_, _) -> J_high)
        x_high, st_high = solve(
            prob_high, x0_low,
            Newton(; linsolve = SVDFactorization(), globalization = LevenbergMarquardt()),
            nothing;
            options = Options(Float64; f_abstol = s_high * 1e-12, f_reltol = 1e-12))
        @test st_high.code == SUCCESS
        @test norm(x_high - x_star) < 1e-6
    end

    @testset "Check 6c: fail-closed rule state (MU8)" begin
        prob = NonlinearProblem(
            (x, _) -> SVector(x[1] - 1, x[2] - 2),
            (_, _) -> SMatrix{2, 2, Float64}(1.0, 0.0, 0.0, 1.0))
        m = Newton(;
            linsolve = SVDFactorization(),
            globalization = LevenbergMarquardt(; μ₀ = 1e-6, μ_min = 5e-7,
                μ_decrease = 0.25))
        x0 = SVector(0.0, 0.0)
        Fx0 = prob.F(x0, nothing)
        st0 = init_state(m, prob, x0, nothing)
        @test isnan(st0.rule.μ)
        # MU8: a rule state initialised to `μ₀` would step here instead of failing closed
        x_bad, Fx_bad, st_bad, info_bad = step!!(st0, m, prob, x0, Fx0, nothing)
        @test info_bad.code == NONFINITE
        @test x_bad === x0
        @test Fx_bad === Fx0
        @test isnan(st_bad.rule.μ)

        st1 = start!!(st0, m, prob, x0, Fx0, nothing, rnorm(Fx0))
        @test st1.rule.μ === 1e-6
        x1, Fx1, st2, info1 = step!!(st1, m, prob, x0, Fx0, nothing)
        @test info1.code == SUCCESS
        @test st2.rule.μ === 5e-7
        # MU8: without the reset in `finish!!` the state keeps the last damping
        _, _, st_fin = finish!!(
            st2, m, prob, x1, Fx1,
            SolverStatus{Float64}(
                SUCCESS, Int32(1), info1.fnorm, info1.stepnorm, Int32(0), false))
        @test isnan(st_fin.rule.μ)

        # A residual that is zero already returns `SUCCESS` with no step, before any trial.
        Fx_zero = zero(x0)
        st_zero = start!!(st0, m, prob, x0, Fx_zero, nothing, rnorm(Fx_zero))
        x_z, _, _, info_z = step!!(st_zero, m, prob, x0, Fx_zero, nothing)
        @test info_z.code == SUCCESS
        @test info_z.stepnorm == 0
        @test x_z === x0

        # And before the Jacobian is read: a non-finite `J` at a root is not a failed step.
        prob_root = NonlinearProblem(
            (x, _) -> zero(x),
            (_, _) -> SMatrix{2, 2, Float64}(NaN, NaN, NaN, NaN))
        st_root = start!!(
            init_state(m, prob_root, x0, nothing), m, prob_root, x0, Fx_zero, nothing,
            rnorm(Fx_zero))
        x_root, _, _, info_root = step!!(st_root, m, prob_root, x0, Fx_zero, nothing)
        @test info_root.code == SUCCESS
        @test info_root.stepnorm == 0
        @test x_root === x0
    end

    @testset "Check 6d: R1 and R3 storage, Float32/Float64, Array and JLArray" begin
        prob = NonlinearProblem((x, _) -> SVector(x[1]^2 - 2, x[2]^2 - 3))
        m = Newton(; linsolve = SVDFactorization(), globalization = LevenbergMarquardt())
        x0 = SVector(2.0, 2.0)
        Fx0 = prob.F(x0, nothing)
        st = @inferred init_state(m, prob, x0, nothing)
        @test isbits(st)
        if Base.JLOptions().check_bounds != 1
            @test allocations(s -> init_state(m, prob, s, nothing), x0) == 0
        end
        st = @inferred start!!(st, m, prob, x0, Fx0, nothing, rnorm(Fx0))
        @inferred step!!(st, m, prob, x0, Fx0, nothing)
        if Base.JLOptions().check_bounds != 1
            @test allocations(s -> step!!(s, m, prob, x0, Fx0, nothing), st) == 0
            @test allocations(collect, x0) > 0
        end
        @jet begin
            @test_opt solve(prob, x0, m)
            @test_opt solve(NonlinearProblem((x, _) -> x^2 - 2, (x, _) -> 2x), 1.5, m)
        end

        # A scalar iterate: the one-dimensional case of the same value-iterate path.
        prob_scalar = NonlinearProblem((x, _) -> x^2 - 2, (x, _) -> 2 * x)
        x_sc, st_sc = solve(prob_scalar, 1.5, m)
        @test st_sc.code == SUCCESS
        @test isapprox(x_sc, sqrt(2.0); atol = 1e-8)

        prob_r3 = NonlinearProblem((F, x, _) -> (F[1] = x[1]^2 - 2; F[2] = x[2]^2 - 3; F))
        for ls in (SVDFactorization(), QRFactorization(), LUFactorization())
            solver = init(prob_r3, [2.0, 2.0], Newton(;
                linsolve = ls, globalization = LevenbergMarquardt()))
            _, st_r3 = solve!(solver)
            @test st_r3.code == SUCCESS
            x0_r3 = [2.0, 2.0]
            if Base.JLOptions().check_bounds != 1
                @test min_allocated(solver, prob_r3, x0_r3) do s, pr, x0_
                    copyto!(s.x, x0_)
                    pr.F(s.state.Fx, s.x, nothing)
                    st_step = start!!(
                        s.state, s.method, pr, s.x, s.state.Fx, nothing, rnorm(s.state.Fx))
                    return step!!(st_step, s.method, pr, s.x, s.state.Fx, nothing)
                end == 0
            end
        end

        # Float32 on R1 and R3, and the device path under `allowscalar(false)`.
        m32 = Newton(;
            linsolve = SVDFactorization(), globalization = LevenbergMarquardt(Float32))
        prob32 = NonlinearProblem((x, _) -> SVector(x[1]^2 - 2.0f0, x[2]^2 - 3.0f0))
        x32, st32 = solve(prob32, SVector(2.0f0, 2.0f0), m32)
        @test st32.code == SUCCESS
        @test isapprox(x32, SVector(sqrt(2.0f0), sqrt(3.0f0)); atol = 1e-5)
        prob32_r3 = NonlinearProblem(
            (F, x, _) -> (F[1] = x[1]^2 - 2.0f0; F[2] = x[2]^2 - 3.0f0; F))
        x32b, st32b = solve(prob32_r3, Float32[2.0, 2.0], m32)
        @test st32b.code == SUCCESS
        @test isapprox(x32b, Float32[sqrt(2.0f0), sqrt(3.0f0)]; atol = 1e-5)

        prob_jl = NonlinearProblem((F, x, _) -> (F .= x .^ 2 .- 4.0; nothing))
        x_jl, st_jl = solve(prob_jl, JLArray([3.0, 3.0]), m)
        @test st_jl.code == SUCCESS
        @test isapprox(Array(x_jl), [2.0, 2.0]; atol = 1e-8)
    end

    @testset "Complex problems in ELTYPES" begin
        for T in filter(T -> T <: Complex, ELTYPES)
            A = SMatrix{2, 2, T}(T(2), T(1) + im, T(1) - im, T(3))
            b = SVector{2, T}(T(1), T(2))
            x_star = A \ b
            prob = NonlinearProblem((x, _) -> A * x - b, (_, _) -> A)
            for ls in (SVDFactorization(), QRFactorization(), LUFactorization())
                x, st = solve(
                    prob, zero(SVector{2, T}),
                    Newton(;
                        linsolve = ls,
                        globalization = LevenbergMarquardt(real(T))))
                @test st.code == SUCCESS
                @test isapprox(x, x_star; atol = sqrt(eps(real(T))))
            end
        end
    end

    @testset "Check 6e: R3 in ELTYPES, both scalings, both backends" begin
        # The damped step of every element type and linear method on an array iterate: the dense
        # SVD, the dense stacked QR and Marquardt's scaling are separate code from the static
        # ones, and a complex `T` separates `conj` from no `conj` in either.
        for AT in ARRAY_BACKENDS, T in ELTYPES,
            ls in (SVDFactorization(), QRFactorization(), LUFactorization()),
            sc in (:none, :diagonal)
            A = T[3 1; 1 2] + (T <: Complex ? T[0 im; -im 0] : zeros(T, 2, 2))
            b = T[4, 3]
            Ad, bd = AT(A), AT(b)
            prob = NonlinearProblem(
                (F, x, _) -> (mul!(F, Ad, x); F .-= bd; nothing),
                (J, _, _) -> (copyto!(J, Ad); nothing))
            m = Newton(;
                linsolve = ls,
                globalization = LevenbergMarquardt(real(T); scaling = sc))
            if AT === JLArray && !(ls isa SVDFactorization && sc === :none)
                # The stacked path indexes scalars: a device iterate is refused at `init` rather
                # than throwing "Scalar indexing is disallowed" at its first trial, and the
                # message names the step a device iterate takes.
                err = try
                    init(prob, AT(zeros(T, 2)), m)
                    nothing
                catch e
                    e
                end
                @test err isa ArgumentError
                msg = err isa ArgumentError ? err.msg : ""
                pattern = "^a device array iterate takes LevenbergMarquardt\\(\\) with " *
                          "SVDFactorization\\(\\) and scaling = :none only"
                @test occursin(Regex(pattern), msg)
            else
                x, st = solve(prob, AT(zeros(T, 2)), m)
                @test st.code == SUCCESS
                @test norm(Array(x) - A \ b) <= sqrt(eps(real(T)))
            end
        end
    end

    @testset "Check 6f: the stacked step against the closed form in ELTYPES (MU10)" begin
        # The Givens rotations of the stacked solve carry `-conj(sn)`; with `-sn` the rotation is
        # not unitary and the step is wrong on a complex element type and only there. One accepted
        # trial at `μ₀` compares the step with `-(Jᴴ J + μ D²)⁻¹ Jᴴ F` computed in
        # `Complex{BigFloat}`. The tolerance is `64 eps(R) κ(J)`, a multiple of the `eps · κ` a
        # factorisation of this size costs: the measured error of the step is at most `1.2` of
        # that unit (`0.19` at `n = 3` and `4`), and the error of the dropped `conj` is above
        # `1e5` units. `Val(1)` is the scalar step, whose pivot is the signed `J` itself, so its
        # fixture is negative on a real element type: a positive entry could not tell that pivot
        # from its modulus.
        for nv in (Val(1), Val(3), Val(4)), T in ELTYPES,
            ls in (QRFactorization(), LUFactorization()), sc in (:none, :diagonal),
            μ₀ in (1.0, 4.0)
            info, err = lm_stacked_case(nv, T, ls, sc, μ₀)
            @test info.code == SUCCESS
            @test info.failures == 0
            @test err <= 64.0
        end
        # The same on an array iterate, whose factor and elimination run on the state's buffers.
        for nv in (Val(3), Val(4)), T in ELTYPES, sc in (:none, :diagonal)
            info, err = lm_stacked_case_r3(nv, T, sc)
            @test info.code == SUCCESS
            @test info.failures == 0
            @test err <= 64.0
        end
    end

    @testset "Check 6g: the R1 step allocates nothing on every path" begin
        # The stacked solve keeps `(R₀, c₀, d_diag)` as values and builds its elimination copies
        # in the call that reads them, so no mutable array crosses a call or a loop iteration.
        # The factor's `SMatrix` field carries its length parameter: without it the field type is
        # the `SMatrix{N, N, T}` alias with `L` free, and the workspace is not `isbits`.
        @test isbits(GeometricSolvers.lm_qr_prepare(
            QRFactorization(), nothing, nothing,
            lm_test_matrix(Val(2), Float64), lm_test_rhs(Val(2), Float64), Val(:none)))
        # `--check-bounds=yes` lets `StaticArrays`' `MMatrix` escape to the heap and skips the
        # assertion, which `run-tests.jl` runs with that flag on a Julia before 1.13.
        if Base.JLOptions().check_bounds != 1
            @test allocations(collect, [1.0, 2.0]) > 0
            for nv in (Val(1), Val(2), Val(4)), T in ELTYPES,
                ls in (SVDFactorization(), QRFactorization(), LUFactorization()),
                sc in (:none, :diagonal)
                @test lm_r1_allocations(nv, T, ls, sc) == 0
            end
        end
    end

    @testset "Check 6h: a non-finite damped step is a rejected trial" begin
        # `J = diag(1, 1e-6)` in `Float32` keeps `σ₂` above the factor's cutoff, and a residual of
        # `1e38` overflows the truncated step at `σ₂`: `1e38 / 1e-6` is `Inf`. That trial is a
        # rejection, and the residual is not evaluated at the non-finite iterate it would build;
        # once `μ` brings the damped step into the finite range, the trial reduces `‖F‖` and is
        # accepted.
        J = SMatrix{2, 2, Float32}([1.0 0.0; 0.0 1e-6])
        b = SVector{2, Float32}(-1.0e38, -1.0e38)
        finite_x = Bool[]
        F(x, _) = (push!(finite_x, all(isfinite, x)); J * x - b)
        prob = NonlinearProblem(F, (_, _) -> J)
        m = Newton(;
            linsolve = SVDFactorization(),
            globalization = LevenbergMarquardt(Float32; μ₀ = 1.0f-14, μ_min = 1.0f-14))
        x0 = zero(SVector{2, Float32})
        Fx = prob.F(x0, nothing)
        st = start!!(init_state(m, prob, x0, nothing), m, prob, x0, Fx, nothing, rnorm(Fx))
        empty!(finite_x)
        x1, _, _, info = step!!(st, m, prob, x0, Fx, nothing)
        @test info.code == SUCCESS
        @test info.failures >= 1
        @test all(isfinite, x1)
        @test info.fnorm < rnorm(Fx)
        # The rejections of a non-finite step cost no residual evaluation, so the loop evaluates
        # `F` fewer times than the total number of trials (`info.failures + 1`).
        @test !isempty(finite_x)
        @test all(finite_x)
        @test length(finite_x) < Int(info.failures) + 1

        # A scalar iterate is the 1×1 case of the same solve, whose step is one rotation and one
        # division rather than a call of `lm_qr_solve!`, and it reports a non-finite step as a
        # rejected trial the same way. `J = 1e-6` and a residual of `3e38` overflow the damped
        # minimiser `-J F / (J² + μ)` in `Float32` until `μ` brings the step into the finite
        # range, so the smallest trials are rejected without calling `F` and the first finite
        # damped trial is accepted.
        for ls in (QRFactorization(), LUFactorization()),
            μ₀ in (1.0f-14, 1.0f-20)

            Js = 1.0f-6
            bs = -3.0f38
            scales = Bool[]
            Fs(x, _) = (push!(scales, isfinite(x)); Js * x - bs)
            prob_s = NonlinearProblem(Fs, (_, _) -> Js)
            m_s = Newton(; linsolve = ls,
                globalization = LevenbergMarquardt(Float32; μ₀ = μ₀, μ_min = μ₀))
            x_s = 0.0f0
            Fx_s = prob_s.F(x_s, nothing)
            st_s = start!!(init_state(m_s, prob_s, x_s, nothing), m_s, prob_s, x_s, Fx_s,
                nothing, rnorm(Fx_s))
            empty!(scales)
            x_s1, _, _, info_s = step!!(st_s, m_s, prob_s, x_s, Fx_s, nothing)
            @test info_s.code == SUCCESS
            @test info_s.failures >= 2
            @test isfinite(x_s1)
            @test info_s.fnorm < rnorm(Fx_s)
            @test !isempty(scales)
            @test all(scales)
            @test length(scales) < Int(info_s.failures)
        end
    end

    @testset "The SVD path allocates no stacked buffer" begin
        # The stacked solve reads its own buffers and the SVD step reads none of them: an `init`
        # of the SVD path allocates none, and one of the stacked path allocates them all.
        prob_r3 = NonlinearProblem(
            (F, x, _) -> (F .= x .^ 2 .- 4.0; nothing),
            (J, x, _) -> (J[1, 1] = 2 * x[1]; J[2, 2] = 2 * x[2]; J[1, 2] = 0.0;
                J[2, 1] = 0.0; nothing))
        for (ls, sc, stacked) in ((SVDFactorization(), :none, false),
            (SVDFactorization(), :diagonal, true), (QRFactorization(), :none, true),
            (LUFactorization(), :none, true))
            m = Newton(;
                linsolve = ls, globalization = LevenbergMarquardt(; scaling = sc))
            g = init(prob_r3, [3.0, 3.0], m).state.g
            @test (g.R₀ !== nothing) === stacked
            @test (g.R !== nothing) === stacked
            @test (g.d_diag !== nothing) === stacked
            @test (g.w !== nothing) === stacked
            @test g.Jδ !== nothing && g.xt !== nothing && g.Ft !== nothing
        end
    end

    @testset "The no-damping floor of 4 eps is bracketed" begin
        # `μ` is absolute, in the units of `Jᴴ J`: on the scale `2^-400` of `J` a `μ` above
        # `4 eps(Float64)` is far above `σ² = 2^-800` and the step stands still, while a `μ`
        # below that floor is no damping at all and the step is the truncated Newton step.
        # The two cases bracket the floor from each side.
        x_star = SVector(1.0, -2.0)
        s = ldexp(1.0, -400)
        J = @SMatrix [s 0.0; 0.0 s]
        b = J * x_star
        prob = NonlinearProblem((x, _) -> J * x - b, (_, _) -> J)
        x0 = zero(SVector{2, Float64})
        opts = Options(Float64; f_abstol = s * 1e-12, f_reltol = 1e-12)
        for (μ₀, code) in ((3 * eps(Float64), SUCCESS), (6 * eps(Float64), STALLED))
            for ls in (SVDFactorization(), QRFactorization())
                m = Newton(;
                    linsolve = ls,
                    globalization = LevenbergMarquardt(; μ₀ = μ₀, μ_min = μ₀))
                _, st = solve(prob, x0, m, nothing; options = opts)
                @test st.code == code
            end
        end
    end

    @testset "A rejected trial raises μ to the floor of 4 eps" begin
        # `μ₀ = μ_min = 1e-300` is below the floor, so the first trial is the undamped step, which
        # overshoots on `atan` from 3. The rejection lifts `μ` to `max(μ_min, 4 eps)` at once:
        # the step needs at most one trial more than a start at that floor, and not the hundreds
        # of identical undamped trials that `μ · μ_increase` takes to climb from `1e-300`.
        evals = Ref(0)
        prob = NonlinearProblem(
            (x, _) -> (evals[] += 1; atan.(x)),
            (x, _) -> @SMatrix [1 / (1 + x[1]^2) 0.0; 0.0 1 / (1 + x[2]^2)])
        x = SVector(3.0, 3.0)
        Fx = prob.F(x, nothing)
        for ls in (SVDFactorization(), QRFactorization())
            counts = map((1e-300, 4 * eps(Float64))) do μ₀
                m = Newton(;
                    linsolve = ls,
                    globalization = LevenbergMarquardt(; μ₀ = μ₀, μ_min = μ₀))
                st = start!!(
                    init_state(m, prob, x, nothing), m, prob, x, Fx, nothing, rnorm(Fx))
                evals[] = 0
                x₊, _, _, info = step!!(st, m, prob, x, Fx, nothing)
                @test info.code == SUCCESS
                @test x₊ != x
                (info.failures, evals[])
            end
            (failures_low, evals_low), (failures_floor, _) = counts
            @test failures_floor >= 1
            @test failures_low <= failures_floor + 1
            @test evals_low == failures_low + 1
        end
    end

    @testset "The gain ratio at a positive ρ_accept" begin
        # D6's predicted decrease carries `-‖Jδ‖²`, and a `ρ_accept` above zero reads it: the
        # ratio of the true `pred` and of the one without that term straddle a `ρ_accept` between
        # them, so the same trial is accepted by the rule and rejected by the other `pred`.
        prob = NonlinearProblem((x, _) -> SVector(x[1]^2 - 2, x[2]^2 - 3))
        x0 = SVector(2.0, 2.0)
        μ₀ = 0.5
        J = @SMatrix [2 * x0[1] 0.0; 0.0 2 * x0[2]]
        Fx = prob.F(x0, nothing)
        fnorm = rnorm(Fx)
        δ = -((transpose(J) * J + μ₀ * SMatrix{2, 2, Float64}(I)) \ (transpose(J) * Fx))
        Jδ = J * δ
        pred = -2 * rdot(Fx, Jδ) - norm2(Jδ)
        pred_mut = -2 * rdot(Fx, Jδ) + norm2(Jδ)
        Ft = prob.F(x0 + δ, nothing)
        ared = (fnorm - rnorm(Ft)) * (fnorm + rnorm(Ft))
        ρ = ared / pred
        ρ_mut = ared / pred_mut
        @test 0 < pred < pred_mut
        @test 0 < ρ_mut < ρ
        @test ρ - ρ_mut > 0.1
        ρ_accept = (ρ + ρ_mut) / 2
        m = Newton(;
            linsolve = SVDFactorization(),
            globalization = LevenbergMarquardt(; μ₀ = μ₀, μ_min = μ₀, ρ_accept = ρ_accept))
        st = start!!(
            init_state(m, prob, x0, nothing), m, prob, x0, Fx, nothing, rnorm(Fx))
        _, _, _, info = step!!(st, m, prob, x0, Fx, nothing)
        @test info.code == SUCCESS
        @test info.failures == 0

        # A trial that leaves the residual where it was has `ared == 0` and `ρ == 0`, which the
        # acceptance edge `ρ > ρ_accept` rejects at `ρ_accept = 0`. `F` is constant here, so
        # every trial has it, and a rule that accepted it would step away from a residual it
        # cannot reduce; the solve can only stall.
        prob_flat = NonlinearProblem(
            (x, _) -> SVector(1.0, 1.0),
            (_, _) -> @SMatrix [0.25 0.0; 0.0 0.25])
        x_flat = SVector(0.0, 0.0)
        for ls in (SVDFactorization(), QRFactorization())
            m_flat = Newton(; linsolve = ls, globalization = LevenbergMarquardt())
            x_s, st_s = solve(prob_flat, x_flat, m_flat)
            @test st_s.code == STALLED
            @test x_s === x_flat
        end
    end

    @testset "Check 7: the Powell singular problem from a fixed start" begin
        function F_powell(x, _)
            return @SVector [x[1], 10 * x[1] / (x[1] + 0.1) + 2 * x[2]^2]
        end
        function J_powell(x, _)
            return @SMatrix [1.0 0.0;
                             1.0 / (x[1] + 0.1)^2 4 * x[2]]
        end
        prob = NonlinearProblem(F_powell, J_powell)
        opts = Options(Float64; f_abstol = 1e-10, f_reltol = 1e-10, max_iterations = 200)
        for ls in (SVDFactorization(), QRFactorization(), LUFactorization())
            x, st = solve(
                prob, SVector(3.0, 1.0),
                Newton(; linsolve = ls, globalization = LevenbergMarquardt()),
                nothing; options = opts)
            @test st.code == SUCCESS
            @test st.fnorm <= 1e-9
            @test norm(x) < 1e-3
        end
    end

    @testset "A sparse jacobian_prototype is refused at init" begin
        # No damped step reads a sparse factor: the stacked step reduces a dense copy of `J(x)`
        # and the SVD step factorises a dense matrix. An array iterate whose problem carries a
        # sparse prototype is refused at `init` with every linear method and both scalings, and
        # the message names the dense alternatives. A static iterate ignores the prototype.
        P = sparse([1, 2], [1, 2], [1.0, 1.0], 2, 2)
        prob = NonlinearProblem(
            (F, x, _) -> (F .= x .^ 2 .- 4.0; nothing); jacobian_prototype = P)
        for ls in (LUFactorization(), QRFactorization(), SVDFactorization(),
                LDLTFactorization()),
            sc in (:none, :diagonal)

            m = Newton(; linsolve = ls, globalization = LevenbergMarquardt(; scaling = sc))
            err = try
                init(prob, [3.0, 3.0], m)
                nothing
            catch e
                e
            end
            @test err isa ArgumentError
            msg = err isa ArgumentError ? err.msg : ""
            @test occursin("does not use a sparse jacobian_prototype", msg)
            @test occursin("SVDFactorization()", msg)
        end
        prob_r1 = NonlinearProblem((x, _) -> x .^ 2 .- 4.0; jacobian_prototype = P)
        m = Newton(; linsolve = LUFactorization(), globalization = LevenbergMarquardt())
        x, st = solve(prob_r1, SVector(3.0, 3.0), m)
        @test st.code == SUCCESS
        @test norm(x - SVector(2.0, 2.0)) <= sqrt(eps(Float64))
    end

    @testset "StationarityProblem on every linear method, R1 and R3" begin
        # The residual of a `StationarityProblem` is the gradient of `S` and its Jacobian the
        # Hessian, symmetric where `E == U`. The damped step reads no symmetry, so it solves the
        # stationarity equations as any other system, with the merit `‖F‖²` that the problem
        # prescribes. Both actions have their stationary point in closed form: a minimum
        # `(√1.01, √1.01 / 10)` of a double well, and the saddle `(0, -1)` of `S₂`, whose Hessian
        # `diag(1 + x₁², -1)` is indefinite there.
        S₁(x, _) = (x[1]^2 - 1)^2 / 4 + x[2]^2 / 2 - x[1] * x[2] / 10
        S₂(x, _) = x[1]^2 / 2 + x[1]^4 / 12 - x[2]^2 / 2 - x[2]
        cases = ((S₁, (0.8, 0.3), (sqrt(1.01), sqrt(1.01) / 10)),
            (S₂, (0.4, -0.7), (0.0, -1.0)))
        for (S, start, root) in cases,
            ls in (SVDFactorization(), QRFactorization(), LUFactorization(),
                LDLTFactorization()),
            sc in (:none, :diagonal),
            x₀ in (collect(start), SVector(start))
            m = Newton(; linsolve = ls, globalization = LevenbergMarquardt(; scaling = sc))
            x, st = solve(StationarityProblem(S), x₀, m)
            @test st.code == SUCCESS
            @test st.iterations >= 1
            @test norm(collect(x) .- collect(root)) <= sqrt(eps(Float64))
        end
    end

    @testset "A factor in Float32 on a Float64 iterate, and no Refinement (K57)" begin
        # The stacked step reduces `J(x)` in the working precision and reads no factor, so one
        # step with a `Float32` linear method is the `Float64` damped step to its rounding; a
        # solve in `Float32` would miss it by about `eps(Float32)`. The SVD step reads the
        # `Float32` factor for its direction. No step promotes, and `init` reserves no factor in
        # the working precision.
        A = @SMatrix [3.0 1.0; 1.0 2.0]
        b = @SVector [4.0, 3.0]
        μ0 = 1e-2
        δ_ref = damped_reference(A, b, μ0)
        opts = Options(Float64; f_abstol = 1e-30, f_reltol = 0.0, max_iterations = 1)
        prob_r1 = NonlinearProblem((x, _) -> A * x - b, (_, _) -> A)
        prob_r3 = NonlinearProblem((F, x, _) -> (F .= A * x .- b; nothing))
        lm = LevenbergMarquardt(; μ₀ = μ0, μ_min = μ0)
        for (ls, rtol) in ((LUFactorization(Float32), 100 * eps(Float64)),
                (QRFactorization(Float32), 100 * eps(Float64)),
                (LDLTFactorization(Float32), 100 * eps(Float64)),
                (SVDFactorization(Float32), 100 * eps(Float32))),
            (prob, x₀) in ((prob_r1, zero(SVector{2, Float64})), (prob_r3, zeros(2)))

            m = Newton(; linsolve = ls, globalization = lm)
            x, st = solve(prob, x₀, m, nothing; options = opts)
            @test st.iterations == 1
            @test !st.promoted
            @test isapprox(collect(x), collect(δ_ref); rtol)
            x₀ isa Vector && @test init(prob, x₀, m).state.fac_T === nothing
        end

        # A `Refinement` corrects the solve of `J d = -F`, which the damped step does not take.
        for ref in (Refinement(), true)
            @test_throws ArgumentError Newton(; globalization = LevenbergMarquardt(),
                refinement = ref)
            @test_throws ArgumentError Newton(; linsolve = LUFactorization(Float32),
                globalization = LevenbergMarquardt(), refinement = ref)
        end
        @test Newton(; globalization = LevenbergMarquardt(), refinement = false).refinement ===
              NoRefinement()
    end

    @testset "Scale-free pred and ared below √floatmin and above √floatmax" begin
        # `pred_rel` and `ared_rel` are normalised by `‖F‖²`, so a residual below `√floatmin(R)`
        # (including subnormals) does not underflow `pred` to zero, and a residual above
        # `√floatmax(R)` does not overflow `ared` or `pred` to `Inf` (`Inf / Inf = NaN`).
        for T in ELTYPES
            R = real(T)
            s_sub = ldexp(floatmin(R), -4)
            s_tiny = ldexp(one(R), (3 * exponent(floatmin(R))) ÷ 4)
            s_huge = ldexp(one(R), exponent(floatmax(R)) ÷ 2 + exponent(floatmax(R)) ÷ 16)
            J = SMatrix{2, 2, T}(T(2), T(0.3), T(-0.2), T(3)) +
                (T <: Complex ? SMatrix{2, 2, T}(T(0), T(0.4im), T(-0.3im), T(0)) :
                 zero(SMatrix{2, 2, T}))
            opts_zero = Options(R; f_abstol = zero(R), x_abstol = zero(R),
                f_reltol = zero(R), x_reltol = zero(R))

            # R1 static vector across subnormal, tiny and huge scales with zero tolerances.
            for scale in (s_sub, s_tiny, s_huge),
                ls in (SVDFactorization(), QRFactorization(), LUFactorization()),
                sc in (:none, :diagonal)
                x_star = SVector{2, T}(T(1), T(-2)) .* scale
                b = J * x_star
                x0 = SVector{2, T}(T(2), T(-1)) .* scale
                prob = NonlinearProblem((x, _) -> J * x - b, (_, _) -> J)
                m = Newton(;
                    linsolve = ls,
                    globalization = LevenbergMarquardt(R; scaling = sc,
                        ρ_accept = R(0.25)))
                f0 = rnorm(prob.F(x0, nothing))
                x, st = solve(prob, x0, m, nothing; options = opts_zero)
                @test st.code == SUCCESS
                @test st.iterations >= 1
                @test st.fnorm < f0
                @test norm(x - x_star) <= 100 * eps(R) * norm(x_star)
            end

            # R1 scalar iterate at tiny and huge scales (zero absolute tolerances, plus all-zero
            # tolerances on an exact-root real system).
            Js = T(3) + (T <: Complex ? T(im) : zero(T))
            opts_abszero = Options(R; f_abstol = zero(R), x_abstol = zero(R),
                f_reltol = 16 * eps(R), x_reltol = zero(R))
            for scale in (s_tiny, s_huge),
                ls in (SVDFactorization(), QRFactorization()),
                sc in (:none, :diagonal)
                x_star = T(1) * scale
                bs = Js * x_star
                x0 = T(2) * scale
                prob = NonlinearProblem((x, _) -> Js * x - bs, (_, _) -> Js)
                m = Newton(;
                    linsolve = ls,
                    globalization = LevenbergMarquardt(R; scaling = sc))
                f0 = rnorm(prob.F(x0, nothing))
                x, st = solve(prob, x0, m, nothing; options = opts_abszero)
                @test st.code == SUCCESS
                @test st.iterations >= 1
                @test st.fnorm < f0
                @test abs(x - x_star) <= 100 * eps(R) * abs(x_star)

                # Exact-root scalar system with all four tolerances zero.
                prob_exact = NonlinearProblem((x, _) -> T(2) * x - T(2) * x_star,
                    (_, _) -> T(2))
                xe, ste = solve(prob_exact, x0, m, nothing; options = opts_zero)
                @test ste.code == SUCCESS
                @test ste.iterations >= 1
                @test abs(xe - x_star) <= 100 * eps(R) * abs(x_star)
            end

            # R3 array iterate (host `Array` and device `JLArray` under `allowscalar(false)`).
            Jd = Matrix(J)
            for scale in (s_tiny, s_huge)
                x_star = Vector(SVector{2, T}(T(1), T(-2)) .* scale)
                bd = Jd * x_star
                x0 = Vector(SVector{2, T}(T(2), T(-1)) .* scale)
                prob_r3 = NonlinearProblem(
                    (F, x, _) -> (mul!(F, Jd, x); F .-= bd; nothing),
                    (Jm, _, _) -> (copyto!(Jm, Jd); nothing))
                for (ls, sc) in ((SVDFactorization(), :none), (QRFactorization(), :none),
                    (QRFactorization(), :diagonal))
                    m = Newton(;
                        linsolve = ls,
                        globalization = LevenbergMarquardt(R; scaling = sc))
                    f0 = rnorm(Jd * x0 - bd)
                    x, st = solve(prob_r3, copy(x0), m, nothing; options = opts_zero)
                    @test st.code == SUCCESS
                    @test st.iterations >= 1
                    @test st.fnorm < f0
                    @test norm(x - x_star) <= 100 * eps(R) * norm(x_star)
                end

                # Device array (`JLArray`) with `SVDFactorization()` and `scaling = :none`.
                Jjl, bjl = JLArray(Jd), JLArray(bd)
                prob_jl = NonlinearProblem(
                    (F, x, _) -> (mul!(F, Jjl, x); F .-= bjl; nothing),
                    (Jm, _, _) -> (copyto!(Jm, Jjl); nothing))
                m_jl = Newton(;
                    linsolve = SVDFactorization(),
                    globalization = LevenbergMarquardt(R))
                x_jl, st_jl = solve(prob_jl, JLArray(copy(x0)), m_jl, nothing;
                    options = opts_zero)
                @test st_jl.code == SUCCESS
                @test st_jl.iterations >= 1
                @test norm(Array(x_jl) - x_star) <= 100 * eps(R) * norm(x_star)
            end

            # Overdetermined `LeastSquaresProblem` at tiny and huge scales.
            A = SMatrix{3, 2, T}(T(2), T(1), T(-0.5), T(0.3), T(3), T(1.2)) +
                (T <: Complex ?
                 SMatrix{3, 2, T}(T(0), T(0.2im), T(0), T(-0.1im), T(0), T(0.3im)) :
                 zero(SMatrix{3, 2, T}))
            for scale in (s_tiny, s_huge),
                (ls, sc) in ((SVDFactorization(), :none), (QRFactorization(), :none),
                    (QRFactorization(), :diagonal))

                x_star = SVector{2, T}(T(1), T(-2)) .* scale
                b = A * x_star
                x0 = SVector{2, T}(T(2), T(-1)) .* scale
                prob = LeastSquaresProblem((x, _) -> A * x - b, (_, _) -> A;
                    output_length = 3)
                m = Newton(;
                    linsolve = ls,
                    globalization = LevenbergMarquardt(R; scaling = sc))
                x, st = solve(prob, x0, m, nothing;
                    options = Options(R; f_abstol = zero(R), x_abstol = zero(R),
                        f_reltol = sqrt(eps(R)), x_reltol = zero(R)))
                @test st.code == SUCCESS
                @test st.iterations >= 1
                @test norm(x - x_star) <= 100 * sqrt(eps(R)) * norm(x_star)
            end
        end

        # Nonlinear problems starting with `‖F(x0)‖ < √floatmin` and zero tolerances converge
        # cleanly across multiple iterations with genuinely varying Jacobians.
        for R in REAL_ELTYPES
            scale = ldexp(one(R), (3 * exponent(floatmin(R))) ÷ 4)
            u_star = SVector{2, R}(R(1.5), R(-0.7))
            c1 = u_star[1] + u_star[1]^2
            c2 = u_star[2] - R(0.5) * u_star[1] * u_star[2]
            opts = Options(R; f_abstol = zero(R), x_abstol = zero(R),
                f_reltol = zero(R), x_reltol = zero(R))

            # Scaled-coordinate nonlinear problem: `‖x‖`, `‖F(x)‖ < √floatmin` while `u = x / scale`
            # keeps the quadratic terms and Jacobian variation active at `O(1)`.
            x_star = u_star * scale
            x0 = SVector{2, R}(R(3.0), R(1.0)) * scale
            F_nl(x, _) = begin
                u = x / scale
                SVector(
                    (u[1] + u[1]^2 - c1) * scale,
                    (u[2] - R(0.5) * u[1] * u[2] - c2) * scale)
            end
            prob = NonlinearProblem(F_nl)
            @test rnorm(F_nl(x0, nothing)) < sqrt(floatmin(R))
            for ls in (SVDFactorization(), QRFactorization())
                x, st = solve(prob, x0,
                    Newton(; linsolve = ls, globalization = LevenbergMarquardt(R)),
                    nothing; options = opts)
                @test st.code == SUCCESS
                @test st.iterations > 1
                @test norm(x - x_star) <= 100 * eps(R) * norm(x_star)
            end

            # Residual-scaled nonlinear problem at `x = O(1)` with `scaling = :diagonal`:
            # both `‖F‖` and `‖J‖` start below `√floatmin`.
            F_res(x, _) = scale .* SVector(
                x[1] + x[1]^2 - c1,
                x[2] - R(0.5) * x[1] * x[2] - c2)
            prob_res = NonlinearProblem(F_res)
            x0_res = SVector{2, R}(R(3.0), R(1.0))
            @test rnorm(F_res(x0_res, nothing)) < sqrt(floatmin(R))
            x_res, st_res = solve(prob_res, x0_res,
                Newton(; linsolve = QRFactorization(),
                    globalization = LevenbergMarquardt(R; scaling = :diagonal)),
                nothing; options = opts)
            @test st_res.code == SUCCESS
            @test st_res.iterations > 1
            @test norm(x_res - u_star) <= 100 * eps(R) * norm(u_star)
        end

        # Direct unit checks on `lm_pred_rel` and `lm_norm_diff_rel` edge cases.
        for R in REAL_ELTYPES
            s_tiny = ldexp(one(R), (3 * exponent(floatmin(R))) ÷ 4)
            s_huge = ldexp(one(R), exponent(floatmax(R)) ÷ 2 + exponent(floatmax(R)) ÷ 16)
            for s in (s_tiny, s_huge)
                Fx = SVector{2, R}(s, R(0.5) * s)
                fnorm = rnorm(Fx)
                @test isapprox(lm_pred_rel(Fx, -Fx, fnorm, nothing), one(R);
                    rtol = 8 * eps(R))
                @test lm_pred_rel(Fx, zero(Fx), fnorm, nothing) === zero(R)
                @test lm_pred_rel(Fx, Fx, fnorm, nothing) < zero(R)
                @test isnan(lm_pred_rel(Fx, SVector{2, R}(R(Inf), zero(R)), fnorm, nothing))
                @test isnan(lm_pred_rel(Fx, SVector{2, R}(R(NaN), zero(R)), fnorm, nothing))
                @test isapprox(lm_norm_diff_rel(fnorm, fnorm / 2), R(0.75);
                    rtol = 8 * eps(R))
                @test lm_norm_diff_rel(fnorm, zero(R)) === one(R)
                @test lm_norm_diff_rel(fnorm, fnorm) === zero(R)
            end
            # Non-finite or non-positive `fnorm` returns `NaN` without throwing on `exponent`.
            @test isnan(lm_pred_rel(SVector{2, R}(R(Inf), zero(R)),
                SVector{2, R}(-one(R), zero(R)), R(Inf), nothing))
            @test isnan(lm_pred_rel(SVector{2, R}(zero(R), zero(R)),
                SVector{2, R}(-one(R), zero(R)), zero(R), nothing))
            # Huge `‖Jδ‖ / ‖F‖` is rejected (never positive).
            Fx_lo = SVector{2, R}(s_tiny, zero(R))
            Jδ_hi = SVector{2, R}(-s_huge, zero(R))
            p_bad = lm_pred_rel(Fx_lo, Jδ_hi, rnorm(Fx_lo), nothing)
            @test !(p_bad > zero(R))
            # Tiny step `‖Jδ‖ ≪ ‖F‖` at tiny `‖F‖` keeps full relative `pred_rel`.
            Jδ_small = -ldexp.(Fx_lo, -30)
            p_small = lm_pred_rel(Fx_lo, Jδ_small, rnorm(Fx_lo), nothing)
            @test isapprox(p_small, ldexp(one(R), -29) - ldexp(one(R), -60);
                rtol = 8 * eps(R))
            # Extreme scale separation where `2^Δ` underflows to zero still preserves a positive
            # prediction (both on the scaled path and on the fast path), while orthogonal and
            # opposing steps stay non-positive.
            @test lm_pred_rel(s_huge, -s_tiny, s_huge, nothing) === nextfloat(zero(R))
            s_fast = ldexp(one(R), (2 * exponent(floatmax(R))) ÷ 5)
            j_fast = ldexp(one(R), (7 * exponent(floatmin(R))) ÷ 8)
            @test lm_pred_rel(s_fast, -j_fast, s_fast, nothing) === nextfloat(zero(R))
            @test !(lm_pred_rel(
                SVector{2, R}(s_huge, zero(R)), SVector{2, R}(zero(R), s_tiny),
                s_huge, nothing) > zero(R))
            @test !(lm_pred_rel(s_huge, s_tiny, s_huge, nothing) > zero(R))
        end

        # Scalar QR solve with extreme scale separation (`Fx = 2^500`, `Jδ = -2^-880`) accepts
        # the residual-reducing trial step instead of rejecting an underflowed `pred_rel`.
        let s = ldexp(1.0, 500), j = ldexp(1.0, -700), h = ldexp(1.0, -180)
            prob_sep = NonlinearProblem(
                (x, _) -> s * (1 - (x / h)^2) + j * x,
                (x, _) -> -2 * s * (x / h) / h + j)
            m_sep = Newton(; linsolve = QRFactorization(),
                globalization = LevenbergMarquardt(; μ₀ = ldexp(1.0, -20)))
            x_sep, st_sep = solve(prob_sep, 0.0, m_sep)
            @test st_sep.code == SUCCESS
            @test st_sep.iterations >= 1
            @test st_sep.fnorm < s
            @test isapprox(x_sep, -h; rtol = 8 * eps(Float64))
        end
        @test lm_pred_rel(
            Float16(32768), -ldexp(Float16(1), -15), Float16(32768), nothing) ===
              nextfloat(zero(Float16))

        # Long `Float16` vector exercises widened `scaled_rdot` inside `lm_pred_rel` without
        # subnormal precision loss.
        Fx16 = fill(Float16(1.3), 10^6)
        fn16 = rnorm(Fx16)
        buf16 = similar(Fx16)
        @test isapprox(lm_pred_rel(Fx16, -Fx16, fn16, buf16), Float16(1);
            rtol = 4 * eps(Float16))
        @test isapprox(
            lm_pred_rel(Fx16, -Float16(0.5) .* Fx16, fn16, buf16), Float16(0.75);
            rtol = 4 * eps(Float16))

        # Zero allocations on R1 (`Number`, `SVector`) and R3 (`Vector`) on the scaled path.
        if Base.JLOptions().check_bounds != 1
            @test min_allocated(collect, [1.0, 2.0]) > 0
            for T in ELTYPES
                R = real(T)
                s_tiny = ldexp(one(R), (3 * exponent(floatmin(R))) ÷ 4)
                s_huge = ldexp(one(R),
                    exponent(floatmax(R)) ÷ 2 + exponent(floatmax(R)) ÷ 16)
                J = SMatrix{2, 2, T}(T(2), T(0.3), T(-0.2), T(3))
                Jd = Matrix(J)
                Js = T(3)
                for scale in (s_tiny, s_huge),
                    (ls, sc) in ((SVDFactorization(), :none), (QRFactorization(), :none),
                        (QRFactorization(), :diagonal))

                    m = Newton(;
                        linsolve = ls,
                        globalization = LevenbergMarquardt(R; scaling = sc))
                    # R1 SVector
                    x_star = SVector{2, T}(T(1), T(-2)) .* scale
                    b = J * x_star
                    x0 = SVector{2, T}(T(2), T(-1)) .* scale
                    prob1 = NonlinearProblem((x, _) -> J * x - b, (_, _) -> J)
                    Fx1 = prob1.F(x0, nothing)
                    st1 = start!!(init_state(m, prob1, x0, nothing), m, prob1, x0, Fx1,
                        nothing, rnorm(Fx1))
                    @test min_allocated(step!!, st1, m, prob1, x0, Fx1, nothing) == 0

                    # R1 scalar
                    xs = T(1) * scale
                    bs = Js * xs
                    x0s = T(2) * scale
                    probs = NonlinearProblem((x, _) -> Js * x - bs, (_, _) -> Js)
                    Fxs = probs.F(x0s, nothing)
                    sts = start!!(init_state(m, probs, x0s, nothing), m, probs, x0s, Fxs,
                        nothing, rnorm(Fxs))
                    @test min_allocated(step!!, sts, m, probs, x0s, Fxs, nothing) == 0

                    # R3 Vector
                    bd = Vector(b)
                    x0d = Vector(x0)
                    prob3 = NonlinearProblem(
                        (F, x, _) -> (mul!(F, Jd, x); F .-= bd; nothing),
                        (Jm, _, _) -> (copyto!(Jm, Jd); nothing))
                    solver = init(prob3, copy(x0d), m)
                    @test min_allocated(solver, prob3, x0d) do s, pr, x0_
                        copyto!(s.x, x0_)
                        pr.F(s.state.Fx, s.x, nothing)
                        st = start!!(s.state, s.method, pr, s.x, s.state.Fx, nothing,
                            rnorm(s.state.Fx))
                        return step!!(st, s.method, pr, s.x, s.state.Fx, nothing)
                    end == 0
                end
            end
        end
    end

    @testset "Non-finite Dual Jacobian and mid-solve residuals return NONFINITE ($R)" for R in REAL_ELTYPES
        # ForwardDiff.Dual-only NaN / Inf in r! (non-finite primal value with zero partials)
        # returns NONFINITE across QR stacked, SVD and diagonal-scaled LevenbergMarquardt.
        for bad in (R(NaN), R(Inf)),
            (ls, sc) in ((QRFactorization(), :none), (SVDFactorization(), :none),
                (QRFactorization(), :diagonal))

            prob_dual = LeastSquaresProblem(
                (res, x, _) -> begin
                    if eltype(x) <: ForwardDiff.Dual
                        fill!(res, bad)
                    else
                        res[1] = x[1] - one(R)
                        res[2] = x[2] - R(2)
                        res[3] = x[1] + x[2] - R(3)
                    end
                    return nothing
                end,
                3)
            x0 = zeros(R, 2)
            x, st = solve(prob_dual, copy(x0),
                GaussNewton(; linsolve = ls,
                    globalization = LevenbergMarquardt(R; scaling = sc)))
            @test st.code === NONFINITE
            @test x == x0
            @test isfinite(st.fnorm)
        end

        # R1 SVector Dual-only NaN (both Dual-typed and plain uncast SVector) and scalar Dual-only
        # NaN/Inf return NONFINITE.
        prob_r1_dual = LeastSquaresProblem((x, _) -> eltype(x) <: ForwardDiff.Dual ?
                                                     SVector{3, eltype(x)}(
            R(NaN), R(NaN), R(NaN)) :
                                                     SVector(x[1] - one(R), x[2] - R(2),
            x[1] + x[2] - R(3)))
        x_r1, st_r1 = solve(prob_r1_dual, zero(SVector{2, R}),
            GaussNewton(; globalization = LevenbergMarquardt(R)))
        @test st_r1.code === NONFINITE
        @test x_r1 === zero(SVector{2, R})

        for bad in (R(NaN), R(Inf))
            prob_r1_uncast_ls = LeastSquaresProblem(
                (x, _) -> eltype(x) <: ForwardDiff.Dual ?
                          SVector(bad, bad, bad) :
                          SVector(x[1] - one(R), x[2] - R(2), x[1] + x[2] - R(3)))
            x_ul, st_ul = solve(prob_r1_uncast_ls, zero(SVector{2, R}),
                GaussNewton(; globalization = LevenbergMarquardt(R)))
            @test st_ul.code === NONFINITE
            @test x_ul === zero(SVector{2, R})

            prob_r1_uncast_nl = NonlinearProblem(
                (x, _) -> eltype(x) <: ForwardDiff.Dual ?
                          SVector(bad, bad) :
                          SVector(x[1] - one(R), x[2] - R(2)))
            x_un, st_un = solve(prob_r1_uncast_nl, zero(SVector{2, R}),
                Newton(; linsolve = QRFactorization(),
                    globalization = LevenbergMarquardt(R)))
            @test st_un.code === NONFINITE
            @test x_un === zero(SVector{2, R})

            prob_scalar_dual = NonlinearProblem(
                (x, _) -> x isa ForwardDiff.Dual ? bad : x - one(R))
            x_sc, st_sc = solve(prob_scalar_dual, zero(R),
                Newton(; linsolve = QRFactorization(),
                    globalization = LevenbergMarquardt(R)))
            @test st_sc.code === NONFINITE
            @test x_sc === zero(R)
            @test isfinite(st_sc.fnorm)
        end

        # Analytic non-finite Jacobian at k = 0 returns NONFINITE.
        prob_aj = LeastSquaresProblem(
            (res, x, _) -> (res[1] = x[1] - one(R); res[2] = x[2] - R(2);
                res[3] = x[1] + x[2] - R(3); nothing),
            (J, _, _) -> (fill!(J, R(NaN)); nothing),
            3)
        _, st_aj = solve(prob_aj, zeros(R, 2),
            GaussNewton(; globalization = LevenbergMarquardt(R)))
        @test st_aj.code === NONFINITE

        # Mid-solve NaN / Inf in trial residuals (finite at x0, non-finite on all trial steps)
        # returns NONFINITE rather than STALLED when damping hits μ_max.
        for bad in (R(NaN), R(Inf)),
            (ls, sc) in ((QRFactorization(), :none), (SVDFactorization(), :none),
                (QRFactorization(), :diagonal))

            calls = Ref(0)
            prob_mid = LeastSquaresProblem(
                (res, x, _) -> begin
                    if !(eltype(x) <: ForwardDiff.Dual)
                        calls[] += 1
                        if calls[] > 1
                            fill!(res, bad)
                            return nothing
                        end
                    end
                    res[1] = x[1] - one(R)
                    res[2] = x[2] - R(2)
                    res[3] = x[1] + x[2] - R(3)
                    return nothing
                end,
                3)
            x0 = zeros(R, 2)
            x, st = solve(prob_mid, copy(x0),
                GaussNewton(; linsolve = ls,
                    globalization = LevenbergMarquardt(R; scaling = sc)))
            @test st.code === NONFINITE
            @test x == x0
            @test isfinite(st.fnorm)
        end

        # Mid-solve NaN after step 1 succeeds keeps the finite step-1 iterate and returns NONFINITE.
        calls2 = Ref(0)
        prob_step2 = LeastSquaresProblem(
            (res, x, _) -> begin
                if !(eltype(x) <: ForwardDiff.Dual)
                    calls2[] += 1
                    if calls2[] > 2
                        fill!(res, R(NaN))
                        return nothing
                    end
                end
                res[1] = x[1]^2 - R(2)
                res[2] = x[2]^2 - R(3)
                res[3] = x[1] + x[2] - R(3)
                return nothing
            end,
            3)
        x0_s2 = R[0.5, 0.5]
        x_s2, st_s2 = solve(prob_step2, copy(x0_s2),
            GaussNewton(; globalization = LevenbergMarquardt(R)))
        @test st_s2.code === NONFINITE
        @test st_s2.iterations == 2
        @test x_s2 != x0_s2
        @test all(isfinite, x_s2)
        @test isfinite(st_s2.fnorm)

        # Pure domain boundary where every moved trial lands in NaN even when large μ rounds
        # x + δ back to x (notably in Float32) still returns NONFINITE.
        prob_bnd = LeastSquaresProblem(
            (res, x, _) -> begin
                if !(eltype(x) <: ForwardDiff.Dual) && x[1] > one(R)
                    fill!(res, R(NaN))
                    return nothing
                end
                res[1] = x[1] - R(2)
                res[2] = x[2] - R(2)
                res[3] = x[1] + x[2] - R(4)
                return nothing
            end,
            3)
        x_bnd, st_bnd = solve(prob_bnd, R[1.0, 1.0],
            GaussNewton(; globalization = LevenbergMarquardt(R)))
        @test st_bnd.code === NONFINITE
        @test x_bnd == R[1.0, 1.0]

        # Direct step!! with a non-finite residual fails closed with NONFINITE.
        prob_lin = NonlinearProblem((x, _) -> SVector(x[1] - one(R), x[2] - R(2)))
        m_lin = Newton(; linsolve = QRFactorization(), globalization = LevenbergMarquardt(R))
        x0_lin = zero(SVector{2, R})
        Fx_nan = SVector(R(NaN), one(R))
        st_lin = start!!(init_state(m_lin, prob_lin, x0_lin, nothing), m_lin, prob_lin,
            x0_lin, Fx_nan, nothing, rnorm(Fx_nan))
        x_nf, Fx_nf, _, info_nf = step!!(st_lin, m_lin, prob_lin, x0_lin, Fx_nan, nothing)
        @test info_nf.code === NONFINITE
        @test x_nf === x0_lin
        @test Fx_nf === Fx_nan

        # Transient NaN trial rejected by LM damping recovers a smaller finite step and succeeds.
        for ls in (QRFactorization(), SVDFactorization())
            nan_hits = Ref(0)
            prob_rec = LeastSquaresProblem(
                (res, x, _) -> begin
                    if !(eltype(x) <: ForwardDiff.Dual) && x[1] > R(3)
                        nan_hits[] += 1
                        fill!(res, R(NaN))
                        return nothing
                    end
                    res[1] = x[1]^2 - R(4)
                    res[2] = x[2]
                    res[3] = x[1] + x[2] - R(2)
                    return nothing
                end,
                3)
            x_rec, st_rec = solve(prob_rec, R[0.1, 0.0],
                GaussNewton(; linsolve = ls,
                    globalization = LevenbergMarquardt(R; μ₀ = R(1e-2))))
            @test st_rec.code === SUCCESS
            @test nan_hits[] >= 1
            @test st_rec.step_failures >= 1
            @test isapprox(x_rec, R[2.0, 0.0]; rtol = sqrt(eps(R)))
        end

        # Transient NaN overshoot followed by finite non-decreasing moved trials at a local
        # minimum still reports STALLED, not NONFINITE (both R1 SVector and R3 Vector).
        r1_nan_hits = Ref(0)
        prob_lmb = NonlinearProblem(
            (x, _) -> begin
                if abs(x[1]) > R(5)
                    r1_nan_hits[] += 1
                    return SVector{2, eltype(x)}(R(NaN), R(NaN))
                end
                return SVector(x[1]^2 + one(R), x[2])
            end,
            (x, _) -> SMatrix{2, 2, R}(2 * x[1] + R(0.01), zero(R), zero(R), one(R)))
        x_lmb, st_lmb = solve(prob_lmb, zero(SVector{2, R}),
            Newton(; linsolve = QRFactorization(), globalization = LevenbergMarquardt(R)))
        @test r1_nan_hits[] >= 1
        @test st_lmb.code === STALLED
        @test x_lmb === zero(SVector{2, R})

        r3_nan_hits = Ref(0)
        prob_lmb_r3 = NonlinearProblem(
            (res, x, _) -> begin
                if abs(x[1]) > R(5)
                    r3_nan_hits[] += 1
                    fill!(res, R(NaN))
                else
                    res[1] = x[1]^2 + one(R)
                    res[2] = x[2]
                end
                return nothing
            end,
            (J, x, _) -> begin
                J[1, 1] = 2 * x[1] + R(0.01)
                J[1, 2] = zero(R)
                J[2, 1] = zero(R)
                J[2, 2] = one(R)
                return nothing
            end)
        x_lmb_r3, st_lmb_r3 = solve(prob_lmb_r3, zeros(R, 2),
            Newton(; linsolve = QRFactorization(), globalization = LevenbergMarquardt(R)))
        @test r3_nan_hits[] >= 1
        @test st_lmb_r3.code === STALLED
        @test x_lmb_r3 == zeros(R, 2)
    end
end

# The options `update`, `residual_power` and `geodesic`: one step in closed form, recomputed in
# `BigFloat`, the order of the tail at a rank-deficient root, a curved valley, the edges, the two
# solves for the second-order correction, and the regimes.

# The residual and the started state of `m` at `x₀`, and one step from there. A `Vector` iterate is
# copied, so the caller keeps its start.
function lm_start(m, prob, x₀)
    Fx = prob.F(x₀, nothing)
    st = start!!(init_state(m, prob, x₀, nothing), m, prob, x₀, Fx, nothing, rnorm(Fx))
    return st, Fx
end
function lm_step(m, prob, x₀)
    st, Fx = lm_start(m, prob, x₀)
    x, F₊, st₊, info = step!!(st, m, prob, x₀, Fx, nothing)
    return x, st₊, info, Fx, F₊
end

# `Newton` with the stacked step and with the SVD step of one `LevenbergMarquardt`.
function lm_methods(lm)
    return (Newton(; linsolve = QRFactorization(), globalization = lm),
        Newton(; linsolve = SVDFactorization(), globalization = lm))
end

# Each combination of the three options.
function lm_option_grid(::Type{R}; kw...) where {R}
    return [LevenbergMarquardt(R; update, residual_power, geodesic, kw...)
            for (update, residual_power, geodesic) in Iterators.product(
        (:multiplicative, :nielsen), (nothing, 1.5), (false, true))]
end

# Each option alone, and the three together.
function lm_single_options(::Type{R}; kw...) where {R}
    return (LevenbergMarquardt(R; update = :nielsen, kw...),
        LevenbergMarquardt(R; residual_power = 1.5, kw...),
        LevenbergMarquardt(R; geodesic = true, kw...),
        LevenbergMarquardt(
            R; update = :nielsen, residual_power = 1.5, geodesic = true, kw...))
end

# The factor of Nielsen's update at the gain ratio `ρ`, in `BigFloat`.
nielsen_factor(ρ) = max(big(1) / 3, 1 - (2ρ - 1)^3)

# The gain ratio of the step `δ` from the residual `F` with the Jacobian `J` to `F₊`, in `BigFloat`.
function big_gain_ratio(F, J, δ, F₊)
    n2(v) = sum(abs2, big.(v))
    return (n2(F) - n2(F₊)) / (n2(F) - n2(big.(F) .+ big.(J) * big.(δ)))
end

# The residual `(x₁² + x₂² - 1)(1, 2) s`, zero on the unit circle, with a Jacobian of rank 1.
function circle_problem(s::R) where {R}
    F(x, _) = (c = x[1]^2 + x[2]^2 - 1; SVector{2, R}(s * c, 2 * s * c))
    function J(x, _)
        return SMatrix{2, 2, R}(2 * s * x[1], 4 * s * x[1], 2 * s * x[2], 4 * s * x[2])
    end
    return NonlinearProblem(F, J)
end

# The residual `(s, s (1 + x₁ - x₂))`, `s = x₁ + x₂`, zero on a line.
function line_problem(::Type{R}) where {R}
    F(x, _) = (s = x[1] + x[2]; SVector{2, R}(s, s * (1 + x[1] - x[2])))
    function J(x, _)
        s, q = x[1] + x[2], 1 + x[1] - x[2]
        return SMatrix{2, 2, R}(one(R), q + s, one(R), q - s)
    end
    return NonlinearProblem(F, J)
end

# The residual norms of the steps of `m` from `x`, until one is at most `tol`, and the last iterate.
function lm_norms(m, prob, x, tol; maxsteps = 400)
    st, Fx = lm_start(m, prob, x)
    norms = [rnorm(Fx)]
    for _ in 1:maxsteps
        x, Fx, st, info = step!!(st, m, prob, x, Fx, nothing)
        info.code == SUCCESS || break
        push!(norms, info.fnorm)
        info.fnorm <= tol && break
    end
    return norms, x
end

# Whether `‖F₊‖ ≤ ‖F‖² / 2` holds at each step that starts below a tenth of the first norm and
# ends above the round-off, and how many such steps there are.
function quadratic_tail(norms::Vector{R}) where {R}
    steps = [k
             for k in 1:(length(norms) - 1)
             if norms[k] <= norms[1] / 10 && norms[k + 1] > 64 * eps(R) * norms[1]]
    return all(k -> norms[k + 1] <= norms[k]^2 / 2, steps), length(steps)
end

# The scalar problem `f` with the derivative `df`, and the points at which `f` is evaluated.
function recorded_problem(f, df, ::Type{R}) where {R}
    points = R[]
    return NonlinearProblem((x, _) -> (push!(points, x); f(x)), (x, _) -> df(x)), points
end

# The valley `(c (x₂ - x₁²), 1 - x₁)`, in the out-of-place form.
function valley_problem(c::R) where {R}
    return NonlinearProblem((x, _) -> SVector{2, R}(c * (x[2] - x[1]^2), 1 - x[1]),
        (x, _) -> SMatrix{2, 2, R}(-2 * c * x[1], -one(R), c, zero(R)))
end

# A well-conditioned square system with the root `(1, 1)`, shifted by `p`, in both call forms.
well_residual(x) = (3 * x[1] + x[2] + x[1]^2 / 2, x[1] + 2 * x[2] + x[2]^2 / 2)
function well_problem(root::SVector{2, T}) where {T}
    b = SVector{2, T}(well_residual(root))
    return NonlinearProblem((x, _) -> SVector{2, T}(well_residual(x)) - b,
        (x, _) -> SMatrix{2, 2, T}(3 + x[1], 1, 1, 2 + x[2]))
end
function well_problem!(root::SVector{2, T}, AT) where {T}
    b = AT(Vector(SVector{2, T}(well_residual(root))))
    A, E = AT(T[3 1; 1 2]), AT(T[1 0; 0 1])
    F!(F, x, _) = (mul!(F, A, x); F .+= x .^ 2 ./ 2 .- b; nothing)
    J!(J, x, _) = (J .= A .+ x .* E; nothing)
    return NonlinearProblem(F!, J!)
end

# The fit of `exp(-x₁ t) + exp(-x₂ t)` at 12 points of `[0, 3]` to its values at `(1, 2.5)`, in both
# call forms. The residual is zero at the root and at its exchange.
function fit_problem(::Type{R}) where {R}
    t = SVector{12, R}(range(0, 3; length = 12))
    d = exp.(-t) .+ exp.(-R(2.5) .* t)
    F(x, _) = exp.(-x[1] .* t) .+ exp.(-x[2] .* t) .- d
    J(x, _) = hcat(-t .* exp.(-x[1] .* t), -t .* exp.(-x[2] .* t))
    return LeastSquaresProblem(F, J, 12)
end
function fit_problem!(::Type{R}, AT) where {R}
    t = AT(Vector{R}(range(0, 3; length = 12)))
    d = exp.(-t) .+ exp.(-R(2.5) .* t)
    function F!(F, x, _)
        @views F .= exp.(.-x[1:1] .* t) .+ exp.(.-x[2:2] .* t) .- d
        return nothing
    end
    J!(J, x, _) = (J .= .-t .* exp.(.-t .* transpose(x)); nothing)
    return LeastSquaresProblem(F!, J!, 12)
end

# The largest distance of an entry of `x` to that of `root`, up to an exchange of the entries.
root_distance(x, root) = maximum(abs, sort(vec(collect(x))) .- sort(vec(collect(root))))

# A random `5 × 3` matrix of the condition `κ`, with its columns multiplied by `columns`, rounded
# to `T`. The draws are in double precision.
function random_rect(rng, ::Type{T}, κ, columns) where {T}
    C = T <: Complex ? ComplexF64 : Float64
    U = Matrix(qr(randn(rng, C, 5, 5)).Q)[:, 1:3]
    V = Matrix(qr(randn(rng, C, 3, 3)).Q)
    return T.(U * Diagonal([1, 1 / sqrt(κ), 1 / κ]) * V' * Diagonal(columns))
end

# The relative error of the solve `a = -(Jᴴ J + μ D²)⁻¹ Jᴴ w` of each path, static and dense,
# against the same solve in `BigFloat`, and the element types of the solutions.
function acceleration_errors(J::Matrix{T}, w::Vector{T}, μ, scaling) where {T}
    R = real(T)
    B = Complex{BigFloat}
    Js, ws = SMatrix{5, 3, T}(J), SVector{5, T}(w)
    d = lm_damping_diagonal(Js, Val(scaling))
    Jb = B.(J)
    a_ref = -((Jb' * Jb + Diagonal(big(μ) .* big.(Vector(d)) .^ 2)) \ (Jb' * B.(w)))
    types = Set{DataType}()
    function err(a)
        push!(types, eltype(a))
        return Float64(norm(B.(Array(a)) - a_ref) / norm(a_ref))
    end

    errors = Float64[]
    F = ones(T, 5)
    linsolve = QRFactorization()
    p = lm_qr_prepare(linsolve, nothing, nothing, Js, SVector{5, T}(F), Val(scaling))
    _, ok, Rμ = lm_trial_factor(p, μ)
    push!(errors, ok ? err(lm_acceleration(nothing, p, Rμ, Js, ws, μ)) : Inf)
    g = init_globalization(
        LevenbergMarquardt(R; scaling, geodesic = true), linsolve, zeros(T, 3), F)
    p = lm_qr_prepare(linsolve, zeros(T, 3), g, copy(J), F, Val(scaling))
    _, ok, Rμ = lm_trial_factor(p, μ)
    push!(errors, ok ? err(lm_acceleration(g.a, p, Rμ, J, copy(w), μ)) : Inf)
    scaling === :none || return errors, types

    p = LMSvd(factorize!!(nothing, SVDFactorization(), Js), nothing, ws)
    push!(errors, err(lm_acceleration(nothing, p, nothing, Js, ws, μ)))
    prob = LeastSquaresProblem((F, x, _) -> mul!(F, J, x), 5)
    for AT in ARRAY_BACKENDS
        a = AT(zeros(T, 3))
        fac = dense_factor(SVDFactorization(), prob, a, nothing)
        fac = factorize!!(fac, SVDFactorization(), AT(copy(J)))
        push!(errors,
            err(lm_acceleration(a, LMSvd(fac, a, AT(w)), nothing, AT(J), AT(w), μ)))
    end
    return errors, types
end

# One step from the start of a solve, for an allocation reading that begins at the same point.
function lm_reset_step!(s, prob, x₀)
    copyto!(s.x, x₀)
    prob.F(s.state.Fx, s.x, nothing)
    st = start!!(s.state, s.method, prob, s.x, s.state.Fx, nothing, rnorm(s.state.Fx))
    return step!!(st, s.method, prob, s.x, s.state.Fx, nothing)
end

# A solve from `x₀`, for an allocation reading that begins at the same point. `x₀` is not written.
lm_reset_solve!(s, x₀) = (copyto!(s.x, x₀); solve!(s))

# Constructors with the constant and the run-time arguments whose result type is inferred.
function lm_const_options(::Type{R}) where {R}
    LevenbergMarquardt(R; update = :nielsen, geodesic = true)
end
function lm_runtime_options(::Type{R}, update, residual_power, geodesic, α_geo) where {R}
    return LevenbergMarquardt(R; update, residual_power, geodesic, α_geo)
end

@testset "Options of LevenbergMarquardt" begin
    @testset "Construction, validation and adaptation, $R" for R in REAL_ELTYPES
        lm = LevenbergMarquardt(R)
        reals = (lm.μ₀, lm.μ_min, lm.μ_max, lm.μ_decrease, lm.μ_increase, lm.ρ_accept)
        @test LevenbergMarquardt(reals..., Val(:none)) === lm
        @test LevenbergMarquardt{R, Val{:none}}(reals..., Val(:none)) === lm
        @test LevenbergMarquardt{R, Val{:none}}(Float64.(reals)..., Val(:none)) === lm
        @test (lm.update, lm.residual_power, lm.geodesic, lm.α_geo) ===
              (Val(:multiplicative), nothing, Val(false), R(0.75))
        @test LevenbergMarquardt(R; update = :multiplicative, residual_power = nothing,
            geodesic = false, α_geo = 0.75) === lm

        for bad in (0, 0.5, 2.5, -1, NaN, Inf)
            @test_throws r"^ArgumentError: LevenbergMarquardt requires 1 ≤ residual_power ≤ 2" LevenbergMarquardt(
                R; residual_power = bad)
        end
        for bad in (0, -1, NaN, Inf)
            @test_throws r"^ArgumentError: LevenbergMarquardt requires a finite α_geo > 0" LevenbergMarquardt(
                R; α_geo = bad)
        end
        for bad in (:bad, Val(:bad))
            @test_throws r"^ArgumentError: LevenbergMarquardt requires update ∈" LevenbergMarquardt(
                R; update = bad)
        end
        @test_throws r"^ArgumentError: LevenbergMarquardt requires geodesic" LevenbergMarquardt(
            R; geodesic = Val(:bad))
        for δ in (1, 2)
            @test LevenbergMarquardt(R; residual_power = δ).residual_power === R(δ)
        end

        # constant choices, `Val` choices and run-time reals infer the type
        lm_c = @inferred lm_const_options(R)
        @test (lm_c.update, lm_c.geodesic) === (Val(:nielsen), Val(true))
        for δ in (1.5, R(1.5), 2), α in (0.5, R(0.5))

            lm_v = @inferred lm_runtime_options(R, Val(:nielsen), δ, Val(true), α)
            @test (lm_v.update, lm_v.residual_power, lm_v.geodesic, lm_v.α_geo) ===
                  (Val(:nielsen), R(δ), Val(true), R(α))
            @test lm_runtime_options(R, :nielsen, δ, true, α) === lm_v
        end
        @test lm_runtime_options(R, :multiplicative, nothing, false, 0.75) === lm
        for lm_i in lm_option_grid(R)
            @test isbits(lm_i)
            lm32 = Adapt.adapt(GeometricSolvers.ToReal{Float32}(), lm_i)
            @test isbits(lm32)
            @test lm32 isa LevenbergMarquardt{Float32, Val{:none}}
            @test lm32.update === lm_i.update
            @test lm32.geodesic === lm_i.geodesic
            @test lm32.α_geo === 0.75f0
            @test lm32.residual_power ===
                  (lm_i.residual_power === nothing ? nothing : 1.5f0)
        end
    end

    @testset "Nielsen update in closed form, $R" for R in REAL_ELTYPES
        f(x) = x^2 - 8
        df(x) = 2 * x
        # the steps of the trials at `μ`, from `x = 1` with `F = -7` and `J = 2`
        trial_step(μ) = big(14) / (4 + big(μ))
        F₊(μ) = (1 + trial_step(μ))^2 - 8
        ρ(μ) = (49 - F₊(μ)^2) / (49 - (2 * trial_step(μ) - 7)^2)
        # both trials are below `ρ_accept = 0.99`, and the next one is above it
        @test ρ(1) ≈ 0.16 atol=1e-12
        @test 0.90 < ρ(2) < 0.91 && ρ(8) > 1
        for kw in ((;), (; μ_decrease = 0.9, μ_increase = 100))
            for m in lm_methods(LevenbergMarquardt(R; μ₀ = 1, update = :nielsen, kw...))
                prob, _ = recorded_problem(f, df, R)
                _, st, info = lm_step(m, prob, one(R))
                @test info.code == SUCCESS && info.failures == 0
                @test typeof(st.rule.μ) === R
                @test isapprox(st.rule.μ, nielsen_factor(ρ(1)); rtol = 1e2 * eps(R))
            end
            lm = LevenbergMarquardt(R; μ₀ = 1, update = :nielsen, ρ_accept = 0.99, kw...)
            for m in lm_methods(lm)
                prob, points = recorded_problem(f, df, R)
                x, st, info = lm_step(m, prob, one(R))
                @test info.code == SUCCESS && info.failures == 2 && info.limited
                @test length(points) == 4
                @test points[2:4] ≈ [1 + trial_step(μ) for μ in (1, 2, 8)] rtol=1e2 * eps(R)
                @test x == points[4]
                @test isapprox(st.rule.μ, 8 * nielsen_factor(ρ(8)); rtol = 1e2 * eps(R))
            end
        end
        for m in lm_methods(LevenbergMarquardt(R; μ₀ = 1, μ_max = 1, update = :nielsen))
            _, st, info = lm_step(m, recorded_problem(f, df, R)[1], one(R))
            @test info.code == SUCCESS
            @test st.rule.μ === one(R)
        end
        # a step with `ρ = 1` at the lower bound keeps `μ` there
        for m in lm_methods(LevenbergMarquardt(R; μ₀ = 1e-3, μ_min = 1e-3, update = :nielsen))
            _, st, info = lm_step(m, recorded_problem(x -> x - 1, one, R)[1], zero(R))
            @test info.code == SUCCESS
            @test st.rule.μ === R(1e-3)
        end
    end

    @testset "An accepted step that starts above μ_max, $R" for R in REAL_ELTYPES
        # The trial at `μ₀ = μ_max = 1` has `ρ = 0.16`, so the first step stalls with the raised `μ`.
        # The second step accepts its trial there. `μ_max` bounds the next `μ` only with
        # `residual_power` or `update = :nielsen`.
        function second_step(m)
            prob, _ = recorded_problem(x -> x^2 - 8, x -> 2 * x, R)
            x₀ = one(R)
            st, Fx = lm_start(m, prob, x₀)
            x, Fx, st, info = step!!(st, m, prob, x₀, Fx, nothing)
            @test info.code == STALLED && x === x₀
            μ = st.rule.μ
            x, _, st, info = step!!(st, m, prob, x, Fx, nothing)
            @test info.code == SUCCESS && info.failures == 0
            @test x isa R && x > x₀
            return μ, st.rule.μ
        end
        kw = (; μ₀ = 1, μ_max = 1, ρ_accept = 0.5)
        for (μ_increase, μ_decrease) in ((4, 1 / 3), (1000, 0.9)), geodesic in (false, true)

            lm = LevenbergMarquardt(R; kw..., μ_increase, μ_decrease, geodesic)
            for m in lm_methods(lm)
                μ, μ₊ = second_step(m)
                @test μ === R(μ_increase)
                @test μ₊ === μ * R(μ_decrease)
                @test μ₊ > lm.μ_max
            end
        end
        # the lower bound `μ_min` holds there too
        for m in lm_methods(LevenbergMarquardt(R; kw..., μ_min = 1, μ_decrease = 0.1))
            @test second_step(m) === (R(4), one(R))
        end
        # `μ g ‖F₊‖ / ‖F‖` is about 900, above the bound
        lm = LevenbergMarquardt(
            R; kw..., μ_increase = 1000, μ_decrease = 0.9, residual_power = 1)
        for m in lm_methods(lm)
            @test second_step(m) === (R(1000), one(R))
        end
    end

    @testset "Residual-power damping after one step, $R" for R in REAL_ELTYPES
        x₀ = SVector{2, R}(1.2, 0.5)
        for s in (R(3e-8), one(R), R(3e8)), δ in (1, 1.5, 2),
            update in (:multiplicative, :nielsen)
            # the formula stays between the bounds at the two larger scales
            lm = LevenbergMarquardt(R; μ₀ = s^2, μ_min = s^2 / 10^4, μ_max = 10 * s^2,
                μ_decrease = 0.25, update, residual_power = δ)
            prob = circle_problem(s)
            # in `Float32`, `μ₀` is below `4 eps(R)` at the smallest scale, where only the SVD step
            # is defined
            for m in (lm.μ₀ < 4 * eps(R) ? lm_methods(lm)[2:2] : lm_methods(lm))
                x, st, info, F, F₊ = lm_step(m, prob, x₀)
                @test info.code == SUCCESS && info.failures == 0
                ρ = big_gain_ratio(F, prob.J(x₀, nothing), x - x₀, F₊)
                g = update === :nielsen ? nielsen_factor(ρ) : big(0.25)
                n2(v) = sqrt(sum(abs2, big.(v)))
                μ = big(lm.μ₀) * g * (n2(F₊) / n2(F))^δ
                μ_low = max(lm.μ_min, 4 * eps(R))
                @test s < 1 || μ_low < μ < lm.μ_max
                @test isapprox(st.rule.μ, max(μ, μ_low); rtol = 1e2 * eps(R))
            end
        end
        # a gain ratio of 0.16, where Nielsen's factor is above 1
        for δ in (1, 2),
            m in lm_methods(LevenbergMarquardt(
                R; μ₀ = 1, update = :nielsen, residual_power = δ))

            _, st, _ = lm_step(m, recorded_problem(x -> x^2 - 8, x -> 2 * x, R)[1], one(R))
            @test isapprox(st.rule.μ, nielsen_factor(big"0.16") * big"0.92"^δ;
                rtol = 1e2 * eps(R))
        end
        # an exact root gives the lower bound, which is `μ_min` or `4 eps`
        plateau(x) = abs(x - 1) < one(R) / 100 ? zero(x) : x - 1
        for μ_min in (1e-5, 1e-20), update in (:multiplicative, :nielsen), δ in (1, 2)
            lm = LevenbergMarquardt(R; μ₀ = 1e-3, μ_min, update, residual_power = δ)
            for m in lm_methods(lm)
                _, st, info = lm_step(m, recorded_problem(plateau, one, R)[1], zero(R))
                @test info.code == SUCCESS && info.fnorm == 0
                @test st.rule.μ === max(R(μ_min), 4 * eps(R))
            end
        end
        # a `μ_max` below `4 eps` leaves the lower bound, with and without the options
        for lm in lm_option_grid(R; μ₀ = 1e-20, μ_min = 1e-20, μ_max = 1e-19),
            m in lm_methods(lm)

            _, st, info = lm_step(m, recorded_problem(x -> x - 1, one, R)[1], zero(R))
            @test info.code == SUCCESS
            @test st.rule.μ === 4 * eps(R)
        end
        # combining the gain factor and residual-ratio power before multiplying `μ` avoids
        # intermediate overflow (and `Inf * 0 = NaN`) when `μ` is near `floatmax(R)`
        for δ in (one(R), R(2))
            lm_hi = LevenbergMarquardt(
                R; μ₀ = one(R), μ_max = floatmax(R), update = :nielsen, residual_power = δ)
            μ_low = 4 * eps(R)
            ρ_lo = R(0.1)
            r_ratio = R(0.25)
            expected = R(big(floatmax(R)) * nielsen_factor(big(ρ_lo)) * big(r_ratio)^big(δ))
            μ_next = lm_accepted_damping(lm_hi, floatmax(R), ρ_lo, r_ratio, one(R), μ_low)
            @test isfinite(μ_next)
            @test μ_next < floatmax(R)
            @test isapprox(μ_next, expected; rtol = 8 * eps(R))
            @test lm_accepted_damping(
                lm_hi, floatmax(R), ρ_lo, zero(R), one(R), μ_low) === μ_low
        end
        # a rejected trial raises `μ` as without the option
        for kw in ((;), (; update = :nielsen))
            lm = LevenbergMarquardt(R; μ₀ = 1, ρ_accept = 0.99, residual_power = 2, kw...)
            lm₀ = LevenbergMarquardt(R; μ₀ = 1, ρ_accept = 0.99, kw...)
            prob, points = recorded_problem(x -> x^2 - 8, x -> 2 * x, R)
            prob₀, points₀ = recorded_problem(x -> x^2 - 8, x -> 2 * x, R)
            _, _, info = lm_step(lm_methods(lm)[1], prob, one(R))
            lm_step(lm_methods(lm₀)[1], prob₀, one(R))
            @test info.failures >= 1
            @test points == points₀
        end
    end

    @testset "Quadratic tail at a rank-deficient root, $R" for R in REAL_ELTYPES
        cases = ((circle_problem(one(R)), SVector{2, R}(1.2, 0.5), (1, 2)),
            (line_problem(R), SVector{2, R}(1, 0.5), (2,)))
        for (prob, x₀, δs) in cases
            tol = 64 * eps(R) * rnorm(prob.F(x₀, nothing))
            for δ in δs,
                m in lm_methods(LevenbergMarquardt(R; μ₀ = 100, residual_power = δ))

                norms, x = lm_norms(m, prob, x₀, tol)
                @test x isa SVector{2, R}
                @test last(norms) <= tol
                holds, nsteps = quadratic_tail(norms)
                @test holds && nsteps >= 1
            end
            for m in lm_methods(LevenbergMarquardt(R; μ₀ = 100))
                @test !first(quadratic_tail(first(lm_norms(m, prob, x₀, tol))))
            end
        end
    end

    @testset "Order of the tail in 400 bits" begin
        setprecision(BigFloat, 400) do
            prob = circle_problem(one(BigFloat))
            x₀ = SVector(big"1.2", big"0.5")
            # the last three values of `log ‖F₊‖ / log ‖F‖`
            function orders(residual_power)
                lm = LevenbergMarquardt(BigFloat; μ₀ = 100, μ_min = big"1e-100", residual_power)
                m = Newton(; linsolve = QRFactorization(), globalization = lm)
                norms, x = lm_norms(m, prob, x₀, big"1e-60")
                @test x isa SVector{2, BigFloat}
                @test last(norms) <= big"1e-60"
                l = log.(norms[(end - 3):end])
                return l[2:end] ./ l[1:(end - 1)]
            end
            for δ in (1, 2)
                @test all(>=(1.9), orders(δ))
            end
            @test all(<(1.5), orders(nothing))
        end
    end

    @testset "Branches of the geodesic step, $R" for R in REAL_ELTYPES
        lm = LevenbergMarquardt(R; μ₀ = 1e-6, geodesic = true)
        # `v = -J F / (J² + μ₀)` of each residual, and the test of its step
        cases = (
            (x -> x^2 - 3, x -> 2 * x, one(R), 4 / (4 + big"1e-6"), nothing),
            (x -> -1 + x + x^2 / 2 - x^3 / 2, x -> 1 + x - 3 * x^2 / 2, zero(R),
                1 / (1 + big"1e-6"), (1, 1e-5)),
            (x -> -1 + x + x^2 / 8, x -> 1 + x / 4, zero(R), 1 / (1 + big"1e-6"),
                (0.875, 1e-4)))
        for (f, df, x₀, v, result) in cases, m in lm_methods(lm)

            prob, points = recorded_problem(f, df, R)
            x, _, info = lm_step(m, prob, x₀)
            @test x isa R
            @test info.code == SUCCESS
            # the residual at `x₀`, and two evaluations per trial, the first at `x₀ + v / 10`
            @test length(points) == 1 + 2 * (info.failures + 1)
            @test isapprox(points[2], x₀ + v / 10; rtol = 1e2 * eps(R))
            if result === nothing
                @test info.failures >= 1
            else
                x_ref, atol = result
                @test info.failures == 0
                @test isapprox(x, x_ref; atol)
                @test info.stepnorm ≈ abs(x - x₀) rtol=1e2 * eps(R)
            end
            # each trial of the rejected steps probes a tenth of its own damped step
            for k in 0:Int(info.failures)
                μ = big"1e-6" * 4^k
                J, F = big(df(x₀)), big(f(x₀))
                @test isapprox(points[2k + 2], x₀ - J * F / (J^2 + μ) / 10;
                    rtol = 1e2 * eps(R))
            end
        end
        # `ρ_accept` above 9/10 holds for the step `v` too: `v` of `-1 + x + 9x²/20 - 9x³/20 - x²/50`
        # has the ratio above 3/4 and `ρ = 0.9996`
        g(x) = -1 + x + 9 * x^2 / 20 - 9 * x^3 / 20 - x^2 / 50
        dg(x) = 1 + 9 * x / 10 - 27 * x^2 / 20 - x / 25
        for (ρ_accept, rejected) in ((0, false), (0.9999, true))
            lm_ρ = LevenbergMarquardt(R; μ₀ = 1e-6, geodesic = true, α_geo = 0.5, ρ_accept)
            for m in lm_methods(lm_ρ)
                _, _, info = lm_step(m, recorded_problem(g, dg, R)[1], zero(R))
                @test info.code == SUCCESS
                @test (info.failures >= 1) === rejected
            end
        end
        # the bound 9/10 of the step `v`, which a small `α_geo` selects: `-1 + x + c x²` has
        # `v = 1` and `ρ = 1 - c²`
        for (c, rejected) in ((R(0.35), true), (R(0.28), false)),
            m in lm_methods(LevenbergMarquardt(R; μ₀ = 1e-6, geodesic = true, α_geo = 1e-3))

            prob, _ = recorded_problem(x -> -1 + x + c * x^2, x -> 1 + 2 * c * x, R)
            _, _, info = lm_step(m, prob, zero(R))
            @test info.code == SUCCESS
            @test (info.failures >= 1) === rejected
        end
        # the ratio test holds at equality: `v = 1` without damping, and `a = -f` from the value of
        # `F` at the probe point
        h = one(R) / 10
        probe = R(-0.8975)
        a = -(inv(h * h) * (probe + 1) - inv(h))
        @test a ≈ -0.25 atol=1e-4
        prob_tie(x) = abs(x - h) < 1e-3 ? probe : x - 1
        for (α_geo, step) in ((-2 * a, 1 + a), (prevfloat(-2 * a), one(R)))
            lm_tie = LevenbergMarquardt(
                R; μ₀ = 1e-20, μ_min = 1e-20, geodesic = true, α_geo)
            for m in lm_methods(lm_tie)
                x, _, info = lm_step(m, recorded_problem(prob_tie, one, R)[1], zero(R))
                @test info.code == SUCCESS && info.failures == 0
                @test x == step
            end
        end
        # the reduction of the step taken, `v + a`, and the prediction of `v` drive Nielsen's update
        for m in lm_methods(LevenbergMarquardt(
            R; μ₀ = 1e-2, update = :nielsen, geodesic = true))
            f(x) = -1 + x + 3 * x^2 / 10 - 3 * x^3 / 5
            df(x) = 1 + 3 * x / 5 - 9 * x^2 / 5
            x, st, info, _, F₊ = lm_step(m, recorded_problem(f, df, R)[1], zero(R))
            @test info.failures == 0 && x < 0.8
            v = 1 / big"1.01"
            ρ = (1 - big(F₊)^2) / (1 - (v - 1)^2)
            @test ρ < 0.93  # above it the factor is its bound 1/3
            @test isapprox(st.rule.μ, big"1e-2" * nielsen_factor(ρ); rtol = 1e3 * eps(R))
        end
        # with `geodesic = false` a trial evaluates `F` once
        prob, points = recorded_problem(x -> x^2 - 3, x -> 2 * x, R)
        _, _, info = lm_step(lm_methods(LevenbergMarquardt(R))[1], prob, one(R))
        @test length(points) == 1 + Int(info.failures) + 1
    end

    @testset "The geodesic step leaves the regularization out of the curvature, $R" for R in REAL_ELTYPES
        # `F = x - 1` has no curvature, so `a = 0` and the trial takes `v = 1 / 1.5` of
        # `J + 1/2` at `ρ > ρ_accept`, although its gain ratio is 8/9
        prob_s = NonlinearProblem((x, _) -> x - 1, (x, _) -> one(x))
        prob_v = NonlinearProblem((x, _) -> x .- 1, (x, _) -> SMatrix{2, 2, R}(1, 0, 0, 1))
        for ls in (QRFactorization(), SVDFactorization()),
            (prob, x₀) in ((prob_s, zero(R)), (prob_v, zero(SVector{2, R})))

            m = Newton(; linsolve = ls, regularization = R(0.5),
                globalization = LevenbergMarquardt(R; geodesic = true))
            x, _, info = lm_step(m, prob, x₀)
            @test info.code == SUCCESS && info.failures == 0
            @test typeof(x) === typeof(x₀)
            @test all(xᵢ -> isapprox(xᵢ, 2 / 3; atol = 1e-4), x)
        end
        prob_d = NonlinearProblem((F, x, _) -> (F .= x .- 1; nothing),
            (J, _, _) -> (J .= 0; J[1, 1] =  J[2, 2] = 1 ; nothing))
        solver = init(prob_d, zeros(R, 2),
            Newton(; linsolve = QRFactorization(), regularization = R(0.5),
                globalization = LevenbergMarquardt(R; geodesic = true)))
        x, _, _, info = lm_reset_step!(solver, prob_d, zeros(R, 2))
        @test info.code == SUCCESS && info.failures == 0
        @test all(xᵢ -> isapprox(xᵢ, 2 / 3; atol = 1e-4), x)
    end

    @testset "A curved valley, $R" for R in REAL_ELTYPES
        c = R(1000)
        prob = valley_problem(c)
        opts = Options(R; f_abstol = 64 * eps(R) * c, f_reltol = 0, max_iterations = 1000)
        x₀ = SVector{2, R}(-1.2, 1)
        for (geodesic, holds) in ((true, <=(60)), (false, >(100))),
            m in lm_methods(LevenbergMarquardt(R; μ₀ = 1e-2, geodesic))

            x, st = solve(prob, x₀, m; options = opts)
            @test x isa SVector{2, R}
            @test holds(st.iterations)
            geodesic || continue
            @test st.code == SUCCESS
            @test norm(x - ones(SVector{2, R})) <= 1e3 * eps(R) * c
        end
    end

    @testset "Round-off near the root, $R" for R in REAL_ELTYPES
        prob = NonlinearProblem(
            (x, _) -> SVector(exp(x[1]) + exp(x[2]) - 2, exp(2 * x[1]) - exp(x[2])),
            (x, _) -> SMatrix{2, 2, R}(
                exp(x[1]), 2 * exp(2 * x[1]), exp(x[2]), -exp(x[2])))
        opts = Options(R; f_abstol = 4 * eps(R), f_reltol = 0)
        for start in ((1, 1), (-1, 0.5), (0.5, -1), (2, -1), (0.3, 0.2))
            x₀ = SVector{2, R}(start)
            plain = lm_methods(LevenbergMarquardt(R))
            geo = lm_methods(LevenbergMarquardt(R; geodesic = true))
            for (m, m₀) in zip(geo, plain)
                x, st = solve(prob, x₀, m; options = opts)
                @test x isa SVector{2, R}
                _, st₀ = solve(prob, x₀, m₀; options = opts)
                @test st.code == SUCCESS || st.code == st₀.code
            end
        end
    end

    @testset "Edges of the geodesic step, $R" for R in REAL_ELTYPES
        # a residual that is not finite at the probe point gives the step `v`
        for hole in (R(NaN), R(Inf)),
            m in lm_methods(LevenbergMarquardt(R; μ₀ = 1e-6, geodesic = true))

            f(x) = abs(x - one(R) / 10) < 1e-3 ? hole : -1 + x + x^2 / 8
            x, _, info = lm_step(m, recorded_problem(f, x -> 1 + x / 4, R)[1], zero(R))
            @test info.code == SUCCESS && info.failures == 0
            @test isapprox(x, 1; atol = 1e-5)
        end
        # an infinite correction fails the ratio test also where `α_geo ‖v‖` overflows
        lm_α = LevenbergMarquardt(R; μ₀ = 1e-6, geodesic = true, α_geo = floatmax(R))
        for m in lm_methods(lm_α)
            f(x) = abs(x - one(R) / 5) < 1e-3 ? R(Inf) : x - 2
            x, _, info = lm_step(m, recorded_problem(f, one, R)[1], zero(R))
            @test info.code == SUCCESS && info.failures == 0
            @test isapprox(x, 2; atol = 1e-5)
        end
        # a residual that is not finite at the trial point, and finite at the probe point, rejects
        # the trial, and the solve of the step goes on
        for m in lm_methods(LevenbergMarquardt(R; μ₀ = 1e-2, geodesic = true))
            f(x) = x > 5 ? R(NaN) : x^2 - 4
            x, _, info = lm_step(m, recorded_problem(f, x -> 2 * x, R)[1], R(0.1))
            @test info.code == SUCCESS && info.failures >= 1
            @test isfinite(x) && info.fnorm < R(3.99)
        end
        # a damped step that is not finite is rejected with no evaluation
        fm = floatmax(R) / 4
        Jd = SMatrix{2, 2, R}(1, 0, 0, sqrt(eps(R)) * 4)
        points = SVector{2, R}[]
        prob = NonlinearProblem(
            (x, _) -> (push!(points, x); Jd * x .+ fm), (_, _) -> Jd)
        for ls in (QRFactorization(), SVDFactorization())
            m = Newton(; linsolve = ls,
                globalization = LevenbergMarquardt(
                    R; μ₀ = 1e-30, μ_min = 1e-30, geodesic = true))
            st, Fx = lm_start(m, prob, zero(SVector{2, R}))
            empty!(points)
            _, _, _, info = step!!(st, m, prob, zero(SVector{2, R}), Fx, nothing)
            @test info.code == SUCCESS
            @test all(x -> all(isfinite, x), points)
            @test iseven(length(points)) && length(points) < 2 * (info.failures + 1)
        end
        # on an array iterate, an overflowing damping diagonal fails the trial cleanly with no
        # trial or geodesic evaluation and zeroes the step buffer
        s_ov = ldexp(one(R), exponent(floatmax(R)) ÷ 2 + 4)
        μ_ov = floatmax(R) / 4
        for geodesic in (false, true)
            lm_ov = LevenbergMarquardt(R; μ₀ = μ_ov, μ_max = floatmax(R),
                scaling = :diagonal, geodesic)
            ls_ov = QRFactorization()
            J_ov = R[s_ov 0; 0 1]
            F_ov = R[-s_ov, -1]
            g_ov = init_globalization(lm_ov, ls_ov, ones(R, 2), F_ov)
            δ_ov = ones(R, 2)
            p_ov = lm_qr_prepare(ls_ov, δ_ov, g_ov, copy(J_ov), F_ov, Val(:diagonal))
            δ_out, ok_ov, R_out = lm_trial_factor(p_ov, μ_ov)
            @test !ok_ov
            @test δ_out === δ_ov && all(iszero, δ_out)
            @test R_out === p_ov.R

            evals = Ref(0)
            prob_ov = NonlinearProblem(
                (F, x, _) -> (
                    evals[] += 1; F[1] = s_ov * (x[1] - 1); F[2] = x[2] - 1; nothing),
                (J, _, _) -> (J .= J_ov; nothing))
            m_ov = Newton(; linsolve = ls_ov, globalization = lm_ov)
            solver_ov = init(prob_ov, zeros(R, 2), m_ov)
            x_ov, _, st_ov, info_ov = lm_reset_step!(solver_ov, prob_ov, zeros(R, 2))
            @test info_ov.code == STALLED
            @test evals[] == 1
            @test all(iszero, x_ov)
            @test isfinite(st_ov.rule.μ)
        end

        # the codes of the step are those without the options
        J₁ = SMatrix{2, 2, R}(1, 0, 0, 1)
        x₀ = SVector{2, R}(0, 2)
        edge_problems = (
            (NonlinearProblem((x, _) -> zero(x), (_, _) -> J₁ * R(NaN)), SUCCESS),
            (NonlinearProblem((x, _) -> SVector{2, R}(x[1], NaN), (_, _) -> J₁), NONFINITE),
            (NonlinearProblem((x, _) -> SVector{2, R}(x[1], Inf), (_, _) -> J₁), NONFINITE),
            (NonlinearProblem((x, _) -> x .+ 1, (_, _) -> J₁ * R(NaN)), NONFINITE))
        for lm in lm_option_grid(R), m in lm_methods(lm)

            for (prob, code) in edge_problems
                x, _, info = lm_step(m, prob, x₀)
                @test info.code == code
                @test info.stepnorm == 0
                @test x === x₀
            end
            prob_s = NonlinearProblem((x, _) -> x^2 + 1, (x, _) -> 2 * x)
            x, _, info = lm_step(m, prob_s, zero(R))
            @test info.code == STALLED && x === zero(R)
            # a state without `start!!`
            x, _, _, info = step!!(
                init_state(m, prob_s, one(R), nothing), m, prob_s, one(R), R(2), nothing)
            @test info.code == NONFINITE && x === one(R)
        end
    end

    @testset "Accuracy of the second solve, $T" for T in ELTYPES
        R = real(T)
        rng = Xoshiro(11)
        for (κ, columns, scaling, bound) in (
            (1e1, (1, 1, 1), :none, 1e3), (1e3, (1, 1, 1), :none, 1e5),
            (1e1, (1e4, 1, 1e-4), :diagonal, 1e4), (1e3, (1e4, 1, 1e-4), :diagonal, 1e5))
            worst = zeros(5)
            types = Set{DataType}()
            for _ in 1:200
                J = random_rect(rng, T, κ, collect(columns))
                w = T.(randn(rng, T <: Complex ? ComplexF64 : Float64, 5))
                μ = scaling === :diagonal ? R(1e-3) :
                    R(opnorm(J)^2 * 10.0^(-6 + 4 * rand(rng)))
                errors, types_a = acceleration_errors(J, w, μ, scaling)
                worst[1:length(errors)] .= max.(worst[1:length(errors)], errors)
                union!(types, types_a)
            end
            @test only(types) === T
            @test all(<=(bound * eps(R)), worst)
        end
    end

    @testset "The second solve of a scalar iterate, $T" for T in ELTYPES
        R = real(T)
        J, w, F = T <: Real ? (T(-3), T(2), T(1)) : (T(-3 + 2im), T(2 - im), T(1 + im))
        for (μ, scaling, d) in ((R(0.5), :none, 1), (R(0.5), :diagonal, abs(big(J))))
            a_ref = -conj(big(J)) * big(w) / (abs2(big(J)) + big(μ) * big(d)^2)
            p = lm_qr_prepare(QRFactorization(), nothing, nothing, J, F, Val(scaling))
            _, ok, Rμ = lm_trial_factor(p, μ)
            @test ok
            a = lm_acceleration(nothing, p, Rμ, J, w, μ)
            @test typeof(a) === T
            @test a ≈ a_ref rtol=1e2 * eps(R)
            scaling === :none || continue
            fac = factorize!!(nothing, SVDFactorization(), SMatrix{1, 1, T}(J))
            a = lm_acceleration(nothing, LMSvd(fac, nothing, F), nothing, J, w, μ)
            @test typeof(a) === T
            @test a ≈ a_ref rtol=1e2 * eps(R)
        end
    end

    @testset "Regimes in R1 and R2, $R" for R in REAL_ELTYPES
        prob_s = NonlinearProblem(
            (x, _) -> x + x^3 / 4 - oftype(x, 1.25), (x, _) -> 1 + 3 * x^2 / 4)
        prob_w = well_problem(SVector{2, R}(1, 1))
        prob_S = StationarityProblem((x, _) -> (x[1]^2 - 1)^2 / 4 + x[2]^2 / 2 -
                                               x[1] * x[2] / 10)
        root_S = sqrt(R(1.01)) .* (1, R(0.1))
        x_w, x_S = SVector{2, R}(0.5, -0.5), SVector{2, R}(0.8, 0.3)
        x_f = SVector{2, R}(0.2, 6)
        cases = ((prob_s, R(2), (1,)), (prob_w, x_w, (1, 1)), (prob_S, x_S, root_S),
            (fit_problem(R), x_f, (1, 2.5)))
        # `‖F‖` at the end is at most `√eps` of its start, and the condition of each problem at its
        # root is below 20
        tol = 1e2 * sqrt(eps(R))
        for lm in lm_single_options(R), m in lm_methods(lm), (prob, x₀, root) in cases
            x, st = solve(prob, x₀, m)
            @test st.code == SUCCESS
            @test eltype(x) === R
            @test root_distance(x, root) <= tol
            @inferred solve(prob, x₀, m)
            if Base.JLOptions().check_bounds != 1
                @test allocations(solve, prob, x₀, m) == 0
            end
            # the solve of a `StationarityProblem` wraps the state that `step!!` takes
            if !(prob isa StationarityProblem)
                st₁, F₁ = lm_start(m, prob, x₀)
                @inferred step!!(st₁, m, prob, x₀, F₁, nothing)
                @jet @test_opt step!!(st₁, m, prob, x₀, F₁, nothing)
            end

            # `solve_batch!` has no method for a `LeastSquaresProblem`
            prob isa LeastSquaresProblem && continue
            X = [x₀ for _ in 1:3]
            S = Vector{SolverStatus{R}}(undef, 3)
            solve_batch!(X, S, prob, m)
            @test all(s -> s.code == SUCCESS, S)
            @test all(xᵢ -> root_distance(xᵢ, root) <= tol, X)
        end

        # a complex system, whose correction needs the adjoint of `J`
        T = Complex{R}
        root = SVector{2, T}(1 + im, 1 - im / 2)
        for lm in lm_single_options(R), m in lm_methods(lm)

            x, st = solve(well_problem(root), SVector{2, T}(0.5, -0.5), m)
            @test st.code == SUCCESS
            @test eltype(x) === T
            @test norm(x - root) <= tol
        end
    end

    @testset "Regimes in R3, $AT, $R" for AT in ARRAY_BACKENDS, R in REAL_ELTYPES

        # one sum without a temporary array, so that the solve is the only source of allocations
        S(x, _) = sum(xᵢ -> xᵢ^4 / 12 + xᵢ^2 / 2 - xᵢ, x)
        # the real root of `x³ / 3 + x = 1`
        root_S = R(0.8177316738868235)
        cases = (
            (well_problem!(SVector{2, R}(1, 1), AT), R[0.5, -0.5], (1, 1)),
            (fit_problem!(R, AT), R[0.2, 6], (1, 2.5)),
            (StationarityProblem(S), R[0.3, 0.5], (root_S, root_S)))
        tol = 1e2 * sqrt(eps(R))
        for lm in lm_single_options(R),
            m in (AT === JLArray ? lm_methods(lm)[2:2] : lm_methods(lm)),
            (prob, x₀, root) in cases
            x, st = solve(prob, AT(x₀), m)
            @test x isa AT{R, 1}
            @test st.code == SUCCESS
            @test st.iterations > 0
            @test root_distance(x, root) <= tol
            solver = init(prob, AT(x₀), m)
            if prob isa StationarityProblem
                # its residual is no field of the problem, so the whole solve is read
                if AT === Array
                    _, st₁ = lm_reset_solve!(solver, x₀)
                    @test st₁.code == SUCCESS && st₁.iterations > 0
                    if Base.JLOptions().check_bounds != 1
                        @test min_allocated(lm_reset_solve!, solver, x₀) == 0
                    end
                end
            elseif AT === Array
                @inferred lm_reset_step!(solver, prob, x₀)
                @jet @test_opt lm_reset_step!(solver, prob, x₀)
                if Base.JLOptions().check_bounds != 1
                    @test min_allocated(lm_reset_step!, solver, prob, x₀) == 0
                end
            end
        end
    end

    @testset "The steps of R1 and R3 agree, $T" for T in ELTYPES
        R = real(T)
        root = T <: Real ? SVector{2, T}(1, 1) : SVector{2, T}(1 + im, 1 - im / 2)
        for lm in lm_single_options(R; μ₀ = 1e-2), (k, m) in enumerate(lm_methods(lm)),
            AT in (k == 1 ? (Array,) : ARRAY_BACKENDS)
            prob₁, prob₃ = well_problem(root), well_problem!(root, AT)
            x₁ = SVector{2, T}(0.5, -0.5)
            st₁, F₁ = lm_start(m, prob₁, x₁)
            solver = init(prob₃, AT(Vector(x₁)), m)
            x₃, F₃ = solver.x, solver.state.Fx
            prob₃.F(F₃, x₃, nothing)
            st₃ = start!!(solver.state, m, prob₃, x₃, F₃, nothing, rnorm(F₃))
            for _ in 1:3
                x₁, F₁, st₁, info₁ = step!!(st₁, m, prob₁, x₁, F₁, nothing)
                x₃, F₃, st₃, info₃ = step!!(st₃, m, prob₃, x₃, F₃, nothing)
                @test info₁.code == info₃.code == SUCCESS
                @test info₁.failures == info₃.failures
                @test eltype(x₁) === eltype(x₃) === T
                @test isapprox(Array(x₃), Vector(x₁); rtol = 1e3 * eps(R))
            end
        end
    end

    @testset "Only the geodesic step has a slot for the correction" begin
        for AT in ARRAY_BACKENDS, geodesic in (false, true)

            m = lm_methods(LevenbergMarquardt(; geodesic))[2]
            g = init(well_problem!(SVector(1.0, 1.0), AT), AT([0.5, -0.5]), m).state.g
            @test (g.a !== nothing) === geodesic
        end
    end
end
