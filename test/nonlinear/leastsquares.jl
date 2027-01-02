using ADTypes: AutoFiniteDiff, AutoForwardDiff
using Adapt: Adapt
using ForwardDiff: ForwardDiff
using GeometricSolvers
using GeometricSolvers: DenseQR, DenseSVD, DeviceQR, DeviceSVD, MeasuredSlope, StepInfo,
                        dense_factor, factor_diagnostics, factorize!!, isconverged, ldiv!!,
                        lm_qr_prepare, lm_svd_step, lm_trial_factor, newton_stepkind,
                        record, returncode
using GPUArraysCore: allowscalar
using JET: JET
using JLArrays: JLArray
using LinearAlgebra: Diagonal, I, mul!, norm, pinv
using Random: Xoshiro, randn
using StaticArrays: @SMatrix, SMatrix, SVector
using Test

include("../helpers/matrix.jl")
include("../helpers/jet.jl")

allowscalar(false)

# ─── Benchmark fixtures (Moré–Garbow–Hillstrom 1981) ─────────────────────────

# MGH #11: Linear function — full rank (m = 10, n = 5), min ‖F(x*)‖₂² = m - n = 5 at x* = -ones(5)
function mgh11_static(x::SVector{5, T}, _) where {T}
    s = T(2) / T(10) * sum(x)
    return SVector{10, T}(
        x[1] - s - one(T), x[2] - s - one(T), x[3] - s - one(T),
        x[4] - s - one(T), x[5] - s - one(T),
        -s - one(T), -s - one(T), -s - one(T), -s - one(T), -s - one(T))
end

function mgh11_inplace!(r, x, _)
    T = eltype(x)
    m = length(r)
    n = length(x)
    s = (T(2) / T(m)) * sum(x)
    r .= -s .- one(T)
    @views r[1:n] .+= x
    return r
end

# MGH #12: Linear function — rank 1 (m = 10, n = 5), min ‖F(x*)‖₂² = m(m-1)/(2(2m+1)) = 15/7
function mgh12_static(x::SVector{5, T}, _) where {T}
    u = x[1] + T(2) * x[2] + T(3) * x[3] + T(4) * x[4] + T(5) * x[5]
    return SVector{10, T}(ntuple(i -> T(i) * u - one(T), Val(10)))
end

function mgh12_inplace!(r, x, _)
    T = eltype(x)
    n = length(x)
    m = length(r)
    w = similar(x)
    copyto!(w, collect(T(1):T(n)))
    u = sum(w .* x)
    idx = similar(r)
    copyto!(idx, collect(T(1):T(m)))
    r .= idx .* u .- one(T)
    return r
end

# MGH #8: Bard function (m = 15, n = 3), min ‖F(x*)‖₂² ≈ 8.214877306578994e-3
const BARD_Y = (0.14, 0.18, 0.22, 0.25, 0.29, 0.32, 0.35, 0.39,
    0.37, 0.58, 0.73, 0.96, 1.34, 2.10, 4.39)

function mgh8_static(x::SVector{3, T}, _) where {T}
    return SVector{15, T}(ntuple(Val(15)) do i
        u = T(i)
        v = T(16 - i)
        w = T(min(i, 16 - i))
        T(BARD_Y[i]) - (x[1] + u / (v * x[2] + w * x[3]))
    end)
end

function mgh8_inplace!(r, x, _)
    T = eltype(x)
    x_h = Array(x)
    r_h = Vector{T}(undef, 15)
    @inbounds for i in 1:15
        u = T(i)
        v = T(16 - i)
        w = T(min(i, 16 - i))
        r_h[i] = T(BARD_Y[i]) - (x_h[1] + u / (v * x_h[2] + w * x_h[3]))
    end
    copyto!(r, r_h)
    return r
end

# MGH #6: Jennrich and Sampson function (m = 10, n = 2), min ‖F(x*)‖₂² ≈ 124.3621823556148
function mgh6_static(x::SVector{2, T}, _) where {T}
    return SVector{10, T}(ntuple(Val(10)) do i
        ti = T(i)
        T(2) + T(2) * ti - (exp(ti * x[1]) + exp(ti * x[2]))
    end)
end

function mgh6_inplace!(r, x, _)
    T = eltype(x)
    x_h = Array(x)
    r_h = Vector{T}(undef, 10)
    @inbounds for i in 1:10
        ti = T(i)
        r_h[i] = T(2) + T(2) * ti - (exp(ti * x_h[1]) + exp(ti * x_h[2]))
    end
    copyto!(r, r_h)
    return r
end

# A rectangular R1 residual whose sizes are type parameters, so that `solve` infers over it: a size
# read from a loop variable is a value, and `SVector{M}` built from it is then a run-time type.
function r1_least_squares(::Val{M}, ::Val{N}, ::Type{T}) where {M, N, T}
    f = (x, p) -> SVector{M}(ntuple(i -> i <= N ? x[i] - one(T) : T(1) / T(10) * x[1], Val(M)))
    return LeastSquaresProblem(f)
end

# ─── Constructors, Options.g_tol, SolverStatus.stationary, stopping_test ─────

@testset "LeastSquaresProblem, GaussNewton, Options.g_tol, and stopping_test, $T" for T in REAL_ELTYPES
    f_oop = (x, p) -> SVector{3}(x[1], x[2], x[1] + x[2])
    j_oop = (x, p) -> @SMatrix [one(T) zero(T); zero(T) one(T); one(T) one(T)]
    f_ip = (r, x, p) -> (r .= zero(T); r)
    j_ip = (J, x, p) -> (J .= zero(T); J)

    p1 = LeastSquaresProblem(f_oop)
    @test p1 isa LeastSquaresProblem{typeof(f_oop), Nothing, Nothing}
    p2 = LeastSquaresProblem(f_oop, j_oop)
    @test p2 isa LeastSquaresProblem{typeof(f_oop), typeof(j_oop), Nothing}
    p3 = LeastSquaresProblem(f_ip, 5)
    @test p3 isa LeastSquaresProblem{typeof(f_ip), Nothing, Int}
    @test p3.output_length == 5
    p4 = LeastSquaresProblem(f_ip, j_ip, 5)
    @test p4 isa LeastSquaresProblem{typeof(f_ip), typeof(j_ip), Int}
    @test p4.output_length == 5
    p5 = LeastSquaresProblem(f_ip, j_ip; output_length = 5)
    @test p5.output_length == 5 && p5.J === j_ip
    @test LeastSquaresProblem(f_oop).output_length === nothing

    @test_throws ArgumentError LeastSquaresProblem(f_ip, 0)
    @test_throws ArgumentError LeastSquaresProblem(f_ip, -3)
    @test_throws ArgumentError LeastSquaresProblem(f_ip, j_ip, 0)
    @test_throws ArgumentError init(p1, ones(T, 2), GaussNewton())

    gn = GaussNewton()
    @test gn isa Newton
    @test gn.linsolve isa QRFactorization
    @test gn.globalization isa Static
    @test gn.jacobian === nothing
    @test gn.refinement isa NoRefinement
    gn_svd = GaussNewton(; linsolve = SVDFactorization(), globalization = LevenbergMarquardt())
    @test gn_svd.linsolve isa SVDFactorization
    @test gn_svd.globalization isa LevenbergMarquardt

    opt = Options(T)
    @test opt.g_tol === sqrt(eps(T))
    opt2 = Options(T; g_tol = T(1e-5))
    @test opt2.g_tol === T(1e-5)
    @test Options{T}(opt.f_abstol, opt.f_reltol, opt.x_abstol, opt.x_reltol,
        opt.min_iterations, opt.max_iterations, opt.max_stalls).g_tol === sqrt(eps(T))
    @test_throws ArgumentError Options(T; g_tol = T(-1e-5))
    @test_throws ArgumentError Options(T; g_tol = T(NaN))

    @test sizeof(SolverStatus{T}) == (T === Float32 ? 44 : 72)
    st6 = SolverStatus{T}(SUCCESS, Int32(2), zero(T), zero(T), Int32(0), false)
    @test st6.stationary === false
    @test stopping_test(st6) === :residual
    st9 = SolverStatus{T}(STALLED, Int32(3), T(1e-3), zero(T), Int32(0),
        false, Int32(2), zero(T), T(1e-2))
    @test st9.stationary === false
    @test stopping_test(st9) === :none
    st10 = SolverStatus{T}(SUCCESS, Int32(4), T(1), T(1e-6), Int32(0),
        false, true, Int32(2), T(0.5), T(1e-9))
    @test st10.stationary === true
    @test stopping_test(st10) === :stationarity
    @test record(st10, StepInfo{T}(SUCCESS, T(1), T(1e-6), Int32(0), false, false)).stationary ===
          true
    st_fail = SolverStatus{T}(MAXITERS, Int32(10), T(1), T(1), Int32(0),
        false, false, Int32(2), T(0.5), T(1e-1))
    @test stopping_test(st_fail) === :none

    # LUFactorization without LevenbergMarquardt is rejected on LeastSquaresProblem
    x0_s = SVector{2, T}(1, 2)
    @test_throws ArgumentError solve(p1, x0_s, Newton(; linsolve = LUFactorization()))
    @test_throws ArgumentError init(p3, ones(T, 2), Newton(; linsolve = LUFactorization()))

    # Regularization > 0 on rectangular m > n is rejected
    @test_throws ArgumentError solve(p1, x0_s, Newton(; linsolve = QRFactorization(), regularization = 1e-6))
    @test_throws ArgumentError init(
        p3, ones(T, 2), Newton(; linsolve = QRFactorization(), regularization = 1e-6))

    # LDLTFactorization factorises no rectangular matrix and is rejected as LU is; the stacked
    # LevenbergMarquardt step reads no factor and takes it
    @test_throws ArgumentError solve(p1, x0_s, Newton(; linsolve = LDLTFactorization()))
    @test_throws ArgumentError init(p3, ones(T, 2), Newton(;
        linsolve = LDLTFactorization()))
    lm_ldlt = Newton(; linsolve = LDLTFactorization(), globalization = LevenbergMarquardt(T))
    x_ldlt, st_ldlt = solve(p1, x0_s, lm_ldlt)
    @test isconverged(st_ldlt)
    @test norm(x_ldlt) <= 10 * sqrt(eps(T))
    @test init(p3, ones(T, 2), lm_ldlt) isa NonlinearSolver

    # CholeskyFactorization is rejected and taken as LDLTFactorization is
    chol_refused = r"^ArgumentError: LeastSquaresProblem does not support CholeskyFactorization"
    @test_throws chol_refused solve(p1, x0_s, Newton(; linsolve = CholeskyFactorization()))
    @test_throws chol_refused init(p3, ones(T, 2), Newton(;
        linsolve = CholeskyFactorization()))
    lm_chol = Newton(; linsolve = CholeskyFactorization(),
        globalization = LevenbergMarquardt(T))
    x_chol, st_chol = solve(p1, x0_s, lm_chol)
    @test isconverged(st_chol)
    @test norm(x_chol) <= 10 * sqrt(eps(T))
    @test init(p3, ones(T, 2), lm_chol) isa NonlinearSolver

    # A factor in a lower precision than the iterate is rejected on m > n residuals, where the
    # Gauss–Newton fixed point of the perturbed factor is not the least-squares point; a square
    # problem and the stacked LevenbergMarquardt step, which reads no factor, take it
    TF = T === Float64 ? Float32 : Float16
    p_scalar = LeastSquaresProblem((x, p) -> SVector{2}(x - one(T), x + one(T)))
    for ls in (QRFactorization(TF), SVDFactorization(TF))
        @test_throws ArgumentError solve(p1, x0_s, GaussNewton(; linsolve = ls))
        @test_throws ArgumentError solve(p_scalar, one(T), GaussNewton(; linsolve = ls))
        @test_throws ArgumentError init(p3, ones(T, 2), GaussNewton(; linsolve = ls))
        @test_throws ArgumentError init(p3, ones(T, 2),
            GaussNewton(; linsolve = ls, globalization = Backtracking()))
    end
    @test_throws ArgumentError init(p3, ones(T, 2),
        GaussNewton(; linsolve = SVDFactorization(TF), globalization = LevenbergMarquardt(T)))
    @test init(p3, ones(T, 2),
        GaussNewton(; linsolve = QRFactorization(TF), globalization = LevenbergMarquardt(T))) isa
          NonlinearSolver
    @test init(LeastSquaresProblem(f_ip, 2), ones(T, 2),
        GaussNewton(; linsolve = QRFactorization(TF))) isa NonlinearSolver

    # A factor in a higher precision than the iterate is taken on m > n residuals, and reaches the
    # least-squares point of MGH #11 (f* = 5 at x* = -ones(5)): BigFloat for a Float64 iterate.
    # The dense SVD factorises a BLAS element type only, so a dense BigFloat factor is a QR.
    TF_hi = T === Float32 ? Float64 : BigFloat
    for ls in (QRFactorization(TF_hi), SVDFactorization(TF_hi))
        x_hi, st_hi = solve(LeastSquaresProblem(mgh11_static), ones(SVector{5, T}),
            GaussNewton(; linsolve = ls))
        @test st_hi.code === SUCCESS
        @test eltype(x_hi) === T
        @test isapprox(st_hi.fnorm^2, T(5); rtol = 64 * eps(T))
        @test isapprox(Vector(x_hi), fill(T(-1), 5); atol = sqrt(eps(T)))
        ls isa SVDFactorization{BigFloat} && continue
        x_hi_d, st_hi_d = solve(LeastSquaresProblem(mgh11_inplace!, 10), ones(T, 5),
            GaussNewton(; linsolve = ls))
        @test st_hi_d.code === SUCCESS
        @test eltype(x_hi_d) === T
        @test isapprox(st_hi_d.fnorm^2, T(5); rtol = 64 * eps(T))
        @test isapprox(x_hi_d, fill(T(-1), 5); atol = sqrt(eps(T)))
    end
    # the precision of a complex iterate is that of its real part
    @test_throws ArgumentError GeometricSolvers.check_lsq_factor_eltype(
        GaussNewton(; linsolve = QRFactorization(TF)), 3, ones(complex(T), 2))
    @test GeometricSolvers.check_lsq_factor_eltype(
        GaussNewton(; linsolve = QRFactorization(TF_hi)), 3, ones(complex(T), 2)) ===
          nothing

    # A Refinement drives J d + F to zero, which a least-squares step does not reach (K80)
    gn_ref = GaussNewton(; refinement = Refinement(T))
    @test_throws ArgumentError solve(p1, x0_s, gn_ref)
    @test_throws ArgumentError init(p3, ones(T, 2), gn_ref)

    # A combinator holds residual buffers of the iterate's length and refuses the problem
    @test_throws ArgumentError init(p3, ones(T, 2), Additive(GaussNewton(), GaussNewton()))
    @test_throws ArgumentError solve(p1, x0_s, Repeat(GaussNewton(), 2))
    @test_throws ArgumentError init(p3, ones(T, 2), Anderson(GaussNewton(), 2))
    @test_throws ArgumentError solve(p1, x0_s, Anderson(GaussNewton(), 2))

    # An analytic Jacobian is the Jacobian source, not automatic differentiation
    @test GeometricSolvers._has_analytic_jacobian(p2)
    @test !GeometricSolvers._has_analytic_jacobian(p1)

    # A least-squares problem holds no Jacobian prototype, so its factors are dense
    @test GeometricSolvers.jacobian_prototype(p3) === nothing
    @test GeometricSolvers.jacobian_pattern(p3, nothing) === nothing
    # It has no implicit differentiation: a dual `x₀` or `p` is refused before any solve runs
    d1 = ForwardDiff.Dual{:lsq}(one(T), one(T))
    d2 = ForwardDiff.Dual{:lsq}(T(2), zero(T))
    @test_throws ArgumentError solve(p1, SVector{2}(d1, d2), GaussNewton())
    @test_throws ArgumentError solve(p1, x0_s, GaussNewton(), d1)
    # A device iterate takes the SVD step of `LevenbergMarquardt` alone
    @test_throws ArgumentError init(
        p3, JLArray(ones(T, 2)), Newton(; globalization = LevenbergMarquardt()))

    # A rectangular static Jacobian takes `μ` on its leading diagonal and nowhere else
    J_rect = SMatrix{3, 2, T}(one(T), T(2), T(3), T(4), T(5), T(6))
    @test GeometricSolvers.regularize!!(J_rect, T(10)) ==
          SMatrix{3, 2, T}(T(11), T(2), T(3), T(4), T(15), T(6))
    @test GeometricSolvers.regularize!!(J_rect, zero(T)) === J_rect
    # and so does a rectangular dense `Matrix`, tall or wide, with no write past its last entry:
    # the matrix wraps the head of a buffer whose tail must stay zero
    for (rows, cols) in ((3, 2), (2, 3))
        len = rows * cols
        buf = zeros(T, len + 8)
        buf[1:len] .= T.(1:len)
        J_shifted = reshape(copy(buf[1:len]), rows, cols)
        for i in 1:min(rows, cols)
            J_shifted[i, i] += T(10)
        end
        GC.@preserve buf begin
            J_dense = unsafe_wrap(Array, pointer(buf), (rows, cols))
            @test GeometricSolvers.regularize!!(J_dense, T(10)) == J_shifted
        end
        @test all(iszero, @view buf[(len + 1):end])
    end

    # Underdetermined m < n throws DimensionMismatch
    p_under_s = LeastSquaresProblem((x, p) -> SVector{2}(x[1], x[2]))
    @test_throws DimensionMismatch solve(p_under_s, SVector{3, T}(1, 2, 3), GaussNewton())
    p_under_d = LeastSquaresProblem(f_ip, 2)
    @test_throws DimensionMismatch init(p_under_d, ones(T, 3), GaussNewton())
end

# `r(x) = (x₁ - 1, x₂ - 2, x₁ + x₂)` has its least-squares point at `x* = (0, 1)`, with
# `‖F(x*)‖² = 3`. There `‖F + J d‖ ≈ ‖F‖`, a relative linear residual that reads as a stall on a
# square problem; a factor in a higher precision on `m > n` residuals takes no stall promotion.
@testset "a higher-precision factor on m > n residuals does not promote" begin
    r_lsq_s = (x, p) -> SVector{3}(x[1] - 1, x[2] - 2, x[1] + x[2])
    r_lsq_d! = (r, x, p) -> (r[1] = x[1] - 1; r[2] = x[2] - 2; r[3] = x[1] + x[2]; r)
    for glob in (Static(), Backtracking()),
        (prob, x₀) in ((LeastSquaresProblem(r_lsq_s), SVector{2, Float32}(0, 0)),
            (LeastSquaresProblem(r_lsq_d!, 3), Float32[0, 0]))

        x, st = solve(prob, x₀, GaussNewton(; linsolve = QRFactorization(Float64),
            globalization = glob))
        @test st.code === SUCCESS
        @test st.promoted === false
        @test st.step_failures == 0
        @test eltype(x) === Float32
        @test isapprox(st.fnorm^2, 3.0f0; rtol = 64 * eps(Float32))
        @test isapprox(Vector(x), Float32[0, 1]; atol = sqrt(eps(Float32)))
    end
end

# ─── D1: a `Number` iterate, solved on the one-entry vector path ─────────────

# `r(x) = (x - 1, x - 2, 2x)` has its least-squares minimum at `x* = 1/2`, and a line search over a
# measured slope stops where `g_tol = √eps` allows rather than at that minimum, `6e-9` short of it
# in `Float64`. The one-variable problem `r(x) = x² + x - 2` joins it, with a residual and a
# hand-written derivative that are both `Number`s. The assertion is therefore not an approximation
# of `x*` but the same problem written by hand on `SVector{1}`: code, iteration count and iterate
# agree bit for bit, whichever Jacobian source and method run, and the method's own operator takes
# the `Number` the caller's problem is written for.

@testset "Number iterate: the same solve as the hand-written SVector{1} problem, $T" for T in REAL_ELTYPES
    f_num(x, p) = SVector(x - one(T), x - T(2), T(2) * x)
    j_vec(x, p) = SVector(one(T), one(T), T(2))
    j_mat(x, p) = SMatrix{3, 1, T, 3}(one(T), one(T), T(2))
    f_one(x, p) = SVector(x[1] - one(T), x[1] - T(2), T(2) * x[1])
    j_one(x, p) = SMatrix{3, 1, T, 3}(one(T), one(T), T(2))
    # A `Number` residual (`m = 1`) with the derivative as a `Number` too: `x² + x - 2` has the
    # nonzero derivative `1` at the start, so the lifted `1 × 1` Jacobian is that value.
    f_sc(x, p) = x^2 + x - T(2)
    j_sc(x, p) = T(2) * x + one(T)
    f_sc_one(x, p) = SVector(x[1]^2 + x[1] - T(2))
    j_sc_one(x, p) = SMatrix{1, 1, typeof(x[1]), 1}((T(2) * x[1] + one(T),))
    x0_num = zero(T)
    x0_one = SVector{1, T}(zero(T))

    # The Jacobian sources: the problem's `J` or the method's operator, each written as the column
    # `(1, 1, 2)` or as the `3 × 1` matrix, and the two automatic-differentiation sources. The
    # hand-written problem of a source written as a column carries the matrix, which is that
    # source's lifted form. The one-variable sources write the residual as a `Number` and, where the
    # source is hand-written, the derivative too, so their lifted problems are the `1 × 1` ones.
    sources = [
        ("AD", LeastSquaresProblem(f_num), LeastSquaresProblem(f_one), (;), (;)),
        ("Number residual, AD", LeastSquaresProblem(f_sc), LeastSquaresProblem(f_sc_one),
            (;), (;)),
        ("Number residual, problem J", LeastSquaresProblem(f_sc, j_sc),
            LeastSquaresProblem(f_sc_one, j_sc_one), (;), (;)),
        ("Number residual, method jacobian", LeastSquaresProblem(f_sc),
            LeastSquaresProblem(f_sc_one), (; jacobian = j_sc), (; jacobian = j_sc_one)),
        ("problem J as a vector", LeastSquaresProblem(f_num, j_vec),
            LeastSquaresProblem(f_one, j_one), (;), (;)),
        ("problem J as a matrix", LeastSquaresProblem(f_num, j_mat),
            LeastSquaresProblem(f_one, j_one), (;), (;)),
        ("method jacobian as a vector", LeastSquaresProblem(f_num),
            LeastSquaresProblem(f_one), (; jacobian = j_vec), (; jacobian = j_one)),
        ("method jacobian as a matrix", LeastSquaresProblem(f_num),
            LeastSquaresProblem(f_one), (; jacobian = j_mat), (; jacobian = j_one)),
        ("AutoForwardDiff", LeastSquaresProblem(f_num), LeastSquaresProblem(f_one),
            (; jacobian = AutoForwardDiff()), (; jacobian = AutoForwardDiff()))
    ]

    # Every Gauss–Newton globalization with both factorisations and, where the method takes it, a
    # factor reuse of two steps, then Levenberg–Marquardt, which takes no reuse.
    methods = [("GaussNewton Static $lname",
                   (; globalization = Static(), linsolve = ls), true)
               for (lname, ls) in (("QR", QRFactorization()), ("SVD", SVDFactorization()))]
    append!(methods,
        [("GaussNewton $gname $lname", (; globalization = g, linsolve = ls), reuse_ok)
         for (gname, g, reuse_ok) in (
            ("Backtracking", Backtracking(), true), ("Bisection", Bisection(), true),
            ("StrongWolfe", StrongWolfe(), true), ("DogLeg", DogLeg(), false)),
        (lname, ls) in (("QR", QRFactorization()), ("SVD", SVDFactorization()))])
    append!(methods,
        [("LevenbergMarquardt $lname",
             (; globalization = LevenbergMarquardt(), linsolve = ls), false)
         for (lname, ls) in (("QR", QRFactorization()), ("SVD", SVDFactorization()))])

    for (label, prob_num, prob_one, kw_num, kw_one) in sources,
        (mname, mkw, reuse_ok) in methods,
        reuse in (reuse_ok ? (nothing, 2) : (nothing,))
        rkw = reuse === nothing ? mkw : (; mkw..., reuse)
        @testset "$label, $mname, reuse = $(reuse === nothing ? "none" : reuse)" begin
            x_num, st_num = solve(prob_num, x0_num, GaussNewton(; rkw..., kw_num...))
            x_one, st_one = solve(prob_one, x0_one, GaussNewton(; rkw..., kw_one...))
            @test x_num isa T
            @test isconverged(st_num)
            @test st_num.code === st_one.code
            @test st_num.iterations == st_one.iterations
            @test x_num === x_one[1]
        end
    end

    # The inferred, allocation-free calls of the `Number` path, through a barrier of concrete types
    # whose warm-up call runs before the measurement.
    number_solve(prob, x0, m) = @inferred solve(prob, x0, m)
    prob_num = LeastSquaresProblem(f_num)
    for m in (GaussNewton(), GaussNewton(; linsolve = SVDFactorization()),
        Newton(; globalization = LevenbergMarquardt()))
        @test number_solve(prob_num, x0_num, m) isa Tuple{T, SolverStatus{T}}
        # skipped where a run forces --check-bounds=yes
        if Base.JLOptions().check_bounds != 1
            @test allocations(solve, prob_num, x0_num, m) == 0
        end
    end
    # the control: `allocations` sees an allocation where there is one
    @test allocations(collect, SVector{3, T}(1, 2, 3)) > 0
end

# ─── Dense and device rectangular QR and SVD ─────────────────────────────────

# `factorize!!` of a mutable matrix writes its factors into that matrix, so a measured call needs
# the matrix restored first: the warm-up and each measured call do the same work.
function factorize_fresh!!(fac, method, A, A_src)
    copyto!(A, A_src)
    return factorize!!(fac, method, A)
end

# A measured `solve!(solver)` runs from the initial iterate every time, so the barrier restores it
# into the solver before the call: the warm-up and each measured call do the same work.
function solve_from_start!(solver, x0)
    copyto!(solver.x, x0)
    return solve!(solver)
end

@testset "Dense and device rectangular QR and SVD, $T" for T in REAL_ELTYPES
    m, n = 6, 3
    rng = Xoshiro(700 + sizeof(T))
    A_h = randn(rng, T, m, n) .+ [i == j ? T(3) : zero(T) for i in 1:m, j in 1:n]
    b_h = randn(rng, T, m)
    x_ref = (A_h' * A_h) \ (A_h' * b_h)
    prob = LeastSquaresProblem((r, x, p) -> r, m)

    # DenseQR and DenseSVD on Array
    for method in (QRFactorization(), SVDFactorization())
        d = zeros(T, n)
        fac = dense_factor(method, prob, d, nothing)
        @test size(fac.factors) == (m, n)
        @test length(fac.rhs) == m
        fac = factorize!!(fac, method, copy(A_h))
        @test returncode(fac) === SUCCESS
        ldiv!!(d, fac, b_h)
        @test isapprox(d, x_ref; rtol = 16 * sqrt(eps(T)))
        rk, nn = factor_diagnostics(fac, b_h)
        @test rk == Int32(n)
        @test nn === zero(T)

        A_work = copy(A_h)
        fac = factorize!!(fac, method, A_work)
        ldiv!!(d, fac, b_h)
        @test allocations(factorize_fresh!!, fac, method, A_work, A_h) == 0
        @test allocations(ldiv!!, d, fac, b_h) == 0
        # the control: `allocations` sees an allocation where there is one
        @test allocations(copy, b_h) > 0
    end

    # Rank-deficient rectangular DenseSVD and DeviceSVD
    c1 = T[1, 2, -1, 3, 0, 2]
    c2 = T[-2, 1, 3, 0, 2, -1]
    A_def_h = hcat(c1, c2, c1 .+ c2)
    x_pinv = pinv(A_def_h) * b_h

    d_svd = zeros(T, n)
    fac_svd = dense_factor(SVDFactorization(), prob, d_svd, nothing)
    fac_svd = factorize!!(fac_svd, SVDFactorization(), copy(A_def_h))
    @test fac_svd.rank[] == Int32(2)
    ldiv!!(d_svd, fac_svd, b_h)
    @test isapprox(d_svd, x_pinv; rtol = 32 * sqrt(eps(T)))
    rk_d, nn_d = factor_diagnostics(fac_svd, b_h)
    @test rk_d == Int32(2)
    @test nn_d > zero(T)

    # DeviceQR and DeviceSVD on JLArray
    A_d = JLArray(A_h)
    b_d = JLArray(b_h)
    for method in (QRFactorization(), SVDFactorization())
        d_dev = JLArray(zeros(T, n))
        fac_dev = dense_factor(method, prob, d_dev, nothing)
        @test size(fac_dev.factors) == (m, n)
        @test length(fac_dev.rhs) == m
        fac_dev = factorize!!(fac_dev, method, copy(A_d))
        @test returncode(fac_dev) === SUCCESS
        ldiv!!(d_dev, fac_dev, b_d)
        @test isapprox(Array(d_dev), x_ref; rtol = 32 * sqrt(eps(T)))
        rk_dev, nn_dev = factor_diagnostics(fac_dev, b_d)
        @test rk_dev == Int32(n)
        @test nn_dev === zero(T)
    end

    d_dev_svd = JLArray(zeros(T, n))
    fac_dev_svd = dense_factor(SVDFactorization(), prob, d_dev_svd, nothing)
    fac_dev_svd = factorize!!(fac_dev_svd, SVDFactorization(), JLArray(A_def_h))
    @test fac_dev_svd.rank[] == Int32(2)
    ldiv!!(d_dev_svd, fac_dev_svd, b_d)
    @test isapprox(Array(d_dev_svd), x_pinv; rtol = 64 * sqrt(eps(T)))

    # A rank-5 32 × 6 matrix: rounding leaves `σ̂₆/σ̂₁` above the cutoff of the 6 columns and below
    # that of the 32 rows, so the rank is read from the rows, and the truncated direction stays out
    # of the solve. The seed differs by precision so that the case sits inside that window.
    seed32 = T === Float32 ? 3 : 34
    rng32 = Xoshiro(seed32)
    A32 = randn(rng32, 32, 5) * randn(rng32, 5, 6)
    b32 = randn(rng32, 32)
    A_def32 = T.(A32)
    b_def32 = T.(b32)
    x32_ref = pinv(Float64.(A_def32); rtol = 10 * sqrt(6) * eps(T)) * Float64.(b_def32)
    prob32 = LeastSquaresProblem((r, x, p) -> r, 32)
    for AT in ARRAY_BACKENDS
        d32 = AT(zeros(T, 6))
        fac32 = factorize!!(
            dense_factor(SVDFactorization(), prob32, d32, nothing), SVDFactorization(),
            AT(copy(A_def32)))
        @test fac32.rank[] == Int32(5)
        ldiv!!(d32, fac32, AT(b_def32))
        # 256 eps against a measured 6.6e-7 (Float32) and 2.0e-15 (Float64); with the cutoff of the
        # columns the sixth direction stays in the solve, and the relative error is 6.2e6 and 4.0e15
        @test norm(Float64.(Array(d32)) - x32_ref) <= 256 * eps(T) * norm(x32_ref)
    end

    # Direct LM SVD step vs stacked QR step on rectangular LeastSquaresProblem
    J_lm = copy(A_h)
    Fx_lm = copy(b_h)
    μ = T(0.7)
    # `LevenbergMarquardt`'s `μ` is absolute, in the units of `Jᴴ J`, so with `scaling = :none`
    # the damped system is `(Jᴴ J + μ I) δ = -Jᴴ F`.
    d_ref = -((J_lm' * J_lm + μ * I) \ (J_lm' * Fx_lm))
    # R1: the stacked QR trial, whose reduction eliminates the rows past `n` into the `n × n`
    # factor, and the SVD step of the rectangular factor
    J_s = SMatrix{m, n, T}(A_h)
    Fx_s = SVector{m, T}(b_h)
    d_qr_s, ok_qr_s = lm_trial_factor(
        lm_qr_prepare(QRFactorization(), nothing, nothing, J_s, Fx_s, Val(:none)), μ)
    d_svd_s = lm_svd_step(nothing, factorize!!(nothing, SVDFactorization(), J_s), Fx_s, μ)
    @test ok_qr_s
    @test isapprox(Vector(d_qr_s), d_ref; rtol = 32 * sqrt(eps(T)))
    @test isapprox(Vector(d_svd_s), d_ref; rtol = 32 * sqrt(eps(T)))
    # R3: the stacked QR trial on an Array, and the SVD step on an Array and a JLArray; a device
    # iterate takes the SVD step alone, because the stacked solve indexes scalars
    glob_qr = GeometricSolvers.init_globalization(
        LevenbergMarquardt(), QRFactorization(), zeros(T, n), Fx_lm)
    d_r3_qr = zeros(T, n)
    _, ok_r3_qr = lm_trial_factor(
        lm_qr_prepare(QRFactorization(), d_r3_qr, glob_qr, copy(J_lm), Fx_lm, Val(:none)), μ)
    @test ok_r3_qr
    @test isapprox(d_r3_qr, d_ref; rtol = 32 * sqrt(eps(T)))
    for AT in ARRAY_BACKENDS
        d_r3_svd = AT(zeros(T, n))
        fac_r3_svd = dense_factor(SVDFactorization(), prob, d_r3_svd, nothing)
        fac_r3_svd = factorize!!(fac_r3_svd, SVDFactorization(), AT(copy(J_lm)))
        lm_svd_step(d_r3_svd, fac_r3_svd, AT(Fx_lm), μ)
        @test isapprox(Array(d_r3_svd), d_ref; rtol = 64 * sqrt(eps(T)))
    end

    # `scaling = :diagonal`: `D = diag(dᵢ)`, `dᵢ = max(‖J[:, i]‖, √eps(R) maxⱼ ‖J[:, j]‖)`, the
    # column norms over all `m` rows. A near-zero column exercises the floor.
    A_floor = copy(A_h)
    A_floor[:, n] .= T(1e-9)
    colnorm = [norm(A_floor[:, i]) for i in 1:n]
    dfloor = iszero(maximum(colnorm)) ? one(T) : sqrt(eps(T)) * maximum(colnorm)
    D2 = Diagonal(collect(max(d, dfloor)^2 for d in colnorm))
    d_ref_diag = -((A_floor' * A_floor + μ * D2) \ (A_floor' * b_h))
    d_diag_s, ok_diag_s = lm_trial_factor(
        lm_qr_prepare(QRFactorization(), nothing, nothing, SMatrix{m, n, T}(A_floor),
            SVector{m, T}(b_h), Val(:diagonal)), μ)
    glob_diag = GeometricSolvers.init_globalization(
        LevenbergMarquardt(; scaling = :diagonal), QRFactorization(), zeros(T, n), b_h)
    d_diag_ar = zeros(T, n)
    _, ok_diag_ar = lm_trial_factor(
        lm_qr_prepare(QRFactorization(), d_diag_ar, glob_diag, copy(A_floor), copy(b_h),
            Val(:diagonal)), μ)
    @test ok_diag_s && ok_diag_ar
    @test isapprox(Vector(d_diag_s), d_ref_diag; rtol = 32 * sqrt(eps(T)))
    @test isapprox(d_diag_ar, d_ref_diag; rtol = 32 * sqrt(eps(T)))
end

# ─── Moré–Garbow–Hillstrom nonzero-residual problems ─────────────────────────

@testset "MGH nonzero-residual problems, $T" for T in REAL_ELTYPES
    opt = Options(T; max_iterations = 200)
    # `‖r*‖²` is a sum of squares of the residuals the solve reached, and every method below
    # reaches the published value to a few ulp of it: measured over the runs of this testset,
    # 1.59e-6 = 13.4 eps in Float32 and 2.75e-15 = 12.4 eps in Float64. The tolerance is 64 eps
    # in both precisions, which no wrong minimum reaches and which a 5× regression in the last
    # digits fails.
    val_rtol = 64 * eps(T)

    # MGH #11: Full-rank linear (m = 10, n = 5), f* = 5, x* = -ones(5)
    x0_11 = ones(SVector{5, T})
    prob11_s = LeastSquaresProblem(mgh11_static)
    for alg in (GaussNewton(),
        GaussNewton(; linsolve = SVDFactorization()),
        GaussNewton(; globalization = Backtracking()),
        Newton(; globalization = LevenbergMarquardt()),
        Newton(; linsolve = SVDFactorization(), globalization = LevenbergMarquardt()))
        x, st = solve(prob11_s, x0_11, alg; options = opt)
        @test isconverged(st)
        @test st.stationary === true
        @test stopping_test(st) === :stationarity
        @test st.gradratio <= opt.g_tol
        @test isapprox(st.fnorm^2, T(5); rtol = val_rtol)
        @test isapprox(Vector(x), fill(T(-1), 5); atol = sqrt(eps(T)))
    end

    # a device iterate takes the SVD step of `LevenbergMarquardt` alone
    prob11_d = LeastSquaresProblem(mgh11_inplace!, 10)
    for (AT, alg) in ((Array, GaussNewton()),
        (Array, Newton(; globalization = LevenbergMarquardt())),
        (Array, GaussNewton(; globalization = DogLeg())),
        (JLArray, GaussNewton(; globalization = DogLeg())),
        (JLArray, GaussNewton()),
        (JLArray,
        Newton(; linsolve = SVDFactorization(), globalization = LevenbergMarquardt())))
        x0_d = AT(ones(T, 5))
        solver = init(prob11_d, x0_d, alg; options = opt)
        x, st = solve!(solver)
        @test isconverged(st)
        @test st.stationary === true
        @test stopping_test(st) === :stationarity
        @test st.gradratio <= opt.g_tol
        @test isapprox(st.fnorm^2, T(5); rtol = val_rtol)
        @test isapprox(Array(x), fill(T(-1), 5); atol = sqrt(eps(T)))
    end

    # MGH #12: Rank-1 linear (m = 10, n = 5), f* = 15/7, rank = 1
    x0_12 = zeros(SVector{5, T})
    prob12_s = LeastSquaresProblem(mgh12_static)
    for alg in (GaussNewton(; linsolve = SVDFactorization()),
        Newton(; globalization = LevenbergMarquardt()),
        Newton(; linsolve = SVDFactorization(), globalization = LevenbergMarquardt()))
        x, st = solve(prob12_s, x0_12, alg; options = opt)
        @test isconverged(st)
        @test st.stationary === true
        @test stopping_test(st) === :stationarity
        @test st.gradratio <= opt.g_tol
        @test isapprox(st.fnorm^2, T(15) / T(7); rtol = val_rtol)
        if alg.linsolve isa SVDFactorization && alg.globalization isa Static
            @test st.rank == Int32(1)
            x_minnorm = [T(j) / T(385) for j in 1:5]
            @test isapprox(Vector(x), x_minnorm; atol = 10 * sqrt(eps(T)))
        end
    end

    prob12_d = LeastSquaresProblem(mgh12_inplace!, 10)
    for alg in (GaussNewton(; linsolve = SVDFactorization()),
        Newton(; globalization = LevenbergMarquardt()),
        Newton(; linsolve = SVDFactorization(), globalization = LevenbergMarquardt()))
        solver = init(prob12_d, zeros(T, 5), alg; options = opt)
        _, st = solve!(solver)
        @test isconverged(st)
        @test st.stationary === true
        @test stopping_test(st) === :stationarity
        @test isapprox(st.fnorm^2, T(15) / T(7); rtol = val_rtol)
    end

    # MGH #8: Bard function (m = 15, n = 3), f* ≈ 8.214877306578994e-3
    x0_8 = ones(SVector{3, T})
    prob8_s = LeastSquaresProblem(mgh8_static)
    bard_min = T(8.214877306578994e-3)
    for alg in (GaussNewton(),
        GaussNewton(; linsolve = SVDFactorization()),
        GaussNewton(; globalization = Backtracking()),
        Newton(; globalization = LevenbergMarquardt()),
        Newton(; linsolve = SVDFactorization(), globalization = LevenbergMarquardt()))
        _, st = solve(prob8_s, x0_8, alg; options = opt)
        @test isconverged(st)
        @test st.iterations >= 2
        @test st.stationary === true
        @test stopping_test(st) === :stationarity
        @test st.gradratio <= opt.g_tol
        @test isapprox(st.fnorm^2, bard_min; rtol = val_rtol)
    end

    prob8_d = LeastSquaresProblem(mgh8_inplace!, 15)
    for alg in (GaussNewton(),
        Newton(; globalization = LevenbergMarquardt()),
        Newton(; linsolve = SVDFactorization(), globalization = LevenbergMarquardt()))
        solver = init(prob8_d, ones(T, 3), alg; options = opt)
        _, st = solve!(solver)
        @test isconverged(st)
        @test st.iterations >= 2
        @test st.stationary === true
        @test stopping_test(st) === :stationarity
        @test isapprox(st.fnorm^2, bard_min; rtol = val_rtol)
    end

    # MGH #6: Jennrich–Sampson (m = 10, n = 2), f* ≈ 124.3621823556148 at x* ≈ (0.25782521, 0.25782521).
    # The Jacobian is singular at the minimum, so the undamped Gauss–Newton step is unbounded there:
    # only the damped step reaches f*. The damped runs start at the MGH standard start (0.3, 0.4) and
    # at (0.25, 0.26), nearer the minimum.
    prob6_s = LeastSquaresProblem(mgh6_static)
    js_min = T(124.3621823556148)
    for alg in (Newton(; globalization = LevenbergMarquardt()),
            Newton(; linsolve = SVDFactorization(), globalization = LevenbergMarquardt())),
        x0 in (SVector{2, T}(T(0.3), T(0.4)), SVector{2, T}(T(0.25), T(0.26)))

        _, st = solve(prob6_s, x0, alg; options = opt)
        @test isconverged(st)
        @test st.stationary === true
        @test stopping_test(st) === :stationarity
        @test isapprox(st.fnorm^2, js_min; rtol = val_rtol)
    end
    # The undamped step is unbounded at a minimum with equal Jacobian columns and a nonzero
    # residual, which is why no `GaussNewton()` run of this problem is asserted here.

    prob6_d = LeastSquaresProblem(mgh6_inplace!, 10)
    for (x0_js, alg) in ((T[0.3, 0.4], Newton(; globalization = LevenbergMarquardt())),
        (T[0.25, 0.26], Newton(; globalization = LevenbergMarquardt())))
        solver = init(prob6_d, x0_js, alg; options = opt)
        _, st = solve!(solver)
        @test isconverged(st)
        @test st.stationary === true
        @test stopping_test(st) === :stationarity
        @test isapprox(st.fnorm^2, js_min; rtol = val_rtol)
    end
end

# ─── Zero-residual problem and stationarity guards ───────────────────────────

@testset "Zero-residual and stationarity guards, $T" for T in REAL_ELTYPES
    # Check 3: a consistent overdetermined system, m = 6 > n = 3, with r(x*) = 0 at x* = (1, 2, -1)
    f_zero_s = (x, p) -> SVector{6}(
        x[1] - one(T),
        x[2] - T(2),
        x[3] + one(T),
        x[1] + x[2] - T(3),
        x[1] * x[3] + one(T),
        x[2] * x[3] + T(2))
    prob_zero_s = LeastSquaresProblem(f_zero_s)
    x0_z = SVector{3, T}(T(2), T(3), zero(T))
    for alg in (GaussNewton(), Newton(; globalization = LevenbergMarquardt()))
        x, st = solve(prob_zero_s, x0_z, alg)
        @test isconverged(st)
        @test st.code === SUCCESS
        @test st.stationary === false
        @test stopping_test(st) === :residual
        @test isapprox(Vector(x), T[1, 2, -1]; atol = 10 * sqrt(eps(T)))
    end

    f_zero_d! = (r, x, p) -> begin
        r[1] = x[1] - one(T)
        r[2] = x[2] - T(2)
        r[3] = x[3] + one(T)
        r[4] = x[1] + x[2] - T(3)
        r[5] = x[1] * x[3] + one(T)
        r[6] = x[2] * x[3] + T(2)
        return r
    end
    prob_zero_d = LeastSquaresProblem(f_zero_d!, 6)
    for alg in (GaussNewton(), Newton(; globalization = LevenbergMarquardt()))
        solver = init(prob_zero_d, T[2, 3, 0], alg)
        x, st = solve!(solver)
        @test isconverged(st)
        @test st.code === SUCCESS
        @test st.stationary === false
        @test stopping_test(st) === :residual
        @test isapprox(x, T[1, 2, -1]; atol = 10 * sqrt(eps(T)))
    end

    # The residual test is tested before the stationarity test. The first step of
    # MGH #11 leaves both holding — ‖r‖ = √5 < f_abstol = 2.3, and the ratio 0.4 < g_tol = 0.5 —
    # and the status must name the residual test.
    opt_both = Options(T; f_abstol = T(2.3), g_tol = T(0.5))
    _, st_both = solve(LeastSquaresProblem(mgh11_static), ones(SVector{5, T}),
        GaussNewton(); options = opt_both)
    @test st_both.gradratio <= opt_both.g_tol
    @test st_both.code === SUCCESS
    @test stopping_test(st_both) === :residual

    # NonlinearProblem must NEVER pass the stationarity stopping test
    prob_nl_s = NonlinearProblem((x, p) -> SVector{2}(x[1]^2 + one(T), x[2]^2 + one(T)))
    _, st_nl_s = solve(prob_nl_s, SVector{2, T}(T(1e-4), T(1e-4)),
        Newton(; globalization = LevenbergMarquardt()); options = Options(T; max_iterations = 25))
    @test !isconverged(st_nl_s)
    @test st_nl_s.stationary === false
    @test stopping_test(st_nl_s) === :none

    prob_nl_d = NonlinearProblem((r, x, p) -> (
        r[1] = x[1]^2 + one(T); r[2] = x[2]^2 + one(T); r))
    solver_nl_d = init(prob_nl_d, T[1e-4, 1e-4],
        Newton(; globalization = LevenbergMarquardt()); options = Options(T; max_iterations = 25))
    _, st_nl_d = solve!(solver_nl_d)
    @test !isconverged(st_nl_d)
    @test st_nl_d.stationary === false
    @test stopping_test(st_nl_d) === :none

    # A LeastSquaresProblem with ‖J(x₀)‖_F == 0 at nonzero residual must NOT pass stationarity
    prob_zj_s = LeastSquaresProblem((x, p) -> SVector{3}(
        x[1]^2 + one(T), x[2]^2 + one(T), x[1]^2 + x[2]^2 + one(T)))
    for alg in (GaussNewton(; linsolve = SVDFactorization()),
        Newton(; globalization = LevenbergMarquardt()))
        _, st_zj = solve(prob_zj_s, zero(SVector{2, T}), alg; options = Options(T; max_iterations = 10))
        @test !isconverged(st_zj)
        @test st_zj.stationary === false
        @test stopping_test(st_zj) === :none
    end

    prob_zj_d = LeastSquaresProblem((r, x, p) -> begin
            r[1] = x[1]^2 + one(T)
            r[2] = x[2]^2 + one(T)
            r[3] = x[1]^2 + x[2]^2 + one(T)
            return r
        end, 3)
    for alg in (GaussNewton(; linsolve = SVDFactorization()),
        Newton(; globalization = LevenbergMarquardt()))
        solver_zj = init(prob_zj_d, zeros(T, 2), alg; options = Options(T; max_iterations = 10))
        _, st_zj = solve!(solver_zj)
        @test !isconverged(st_zj)
        @test st_zj.stationary === false
        @test stopping_test(st_zj) === :none
    end

    # `newton_stepkind` on a LeastSquaresProblem is MeasuredSlope(), so Backtracking() uses the
    # measured slope φ′(0) = -2‖J d‖₂² of the merit φ = ‖F‖₂², not the exact-step slope -2 φ(0).
    # With the orthogonal residual C = 100 below, φ(0) = (x₁ - 1)² + (x₂ - 2)² + C² >>
    # ‖J d‖₂² = (x₁ - 1)² + (x₂ - 2)², so ExactStep() would reject even α = 1.
    @test newton_stepkind(prob_zj_s, GaussNewton(), T, true) === MeasuredSlope()
    @test newton_stepkind(prob_zj_d, GaussNewton(), T, true) === MeasuredSlope()
    f_big_orth = (x, p) -> SVector{3}(x[1] - one(T), x[2] - T(2), T(100))
    prob_big_orth = LeastSquaresProblem(f_big_orth)
    x_bo, st_bo = solve(prob_big_orth, zero(SVector{2, T}),
        GaussNewton(; globalization = Backtracking()))
    @test isconverged(st_bo)
    @test st_bo.stationary === true
    @test isapprox(Vector(x_bo), T[1, 2]; atol = 10 * sqrt(eps(T)))

    # The stationarity test respects `min_iterations`: from the minimum of this problem every step
    # is zero, and the solve takes the minimum number of steps before it names the test (D5).
    for alg in (GaussNewton(), GaussNewton(; linsolve = SVDFactorization()))
        x_min, st_min = solve(prob_big_orth, SVector{2, T}(one(T), T(2)), alg;
            options = Options(T; min_iterations = 3))
        @test st_min.iterations >= 3
        @test st_min.code === SUCCESS
        @test stopping_test(st_min) === :stationarity
        @test isapprox(Vector(x_min), T[1, 2]; atol = 10 * sqrt(eps(T)))
    end
end

# ─── The iterate a `:stationarity` status names, and factor reuse ────────────

@testset "the iterate a :stationarity status returns is stationary, $T" for T in REAL_ELTYPES
    # `f` starts at 1e-9 with a slope of 1e-12 and grows quadratically, so the start is stationary
    # to `g_tol` and the undamped step is `-f / f′ = -1000`, where the ratio is 1. A status that
    # named the test on the reading at the start of the step would return that point.
    fs(t) = T(1e-9) + T(1e-12) * t + T(1e-3) * t^2
    r_st(x, p) = SVector(fs(x[1]), one(T))
    J_st(x, p) = SMatrix{2, 1, T, 2}(T(1e-12) + T(2e-3) * x[1], zero(T))
    function ratio_st(x)
        rv = r_st(x, nothing)
        Jm = J_st(x, nothing)
        return norm(Jm' * rv) / (norm(Jm) * norm(rv))
    end
    prob_st = LeastSquaresProblem(r_st, J_st)
    for alg in (GaussNewton(), GaussNewton(; linsolve = SVDFactorization()))
        @test ratio_st(SVector{1, T}(zero(T))) <= Options(T).g_tol
        x, st = solve(prob_st, SVector{1, T}(zero(T)), alg)
        @test st.code === SUCCESS
        @test stopping_test(st) === :stationarity
        @test ratio_st(x) <= Options(T).g_tol
        @test st.gradratio <= Options(T).g_tol
        # still at the start's residual, not at the 1000 of the step's end
        @test isapprox(st.fnorm, one(T); rtol = sqrt(eps(T)))
    end
end

@testset "factor reuse names the stationarity test at the minimum, $T" for T in REAL_ELTYPES
    # The diagnostics of a reused factor belong to the iterate before the step that reused it.
    # MGH #11 is linear, so the first step reaches the minimum and the second, on the reused factor,
    # is zero: the solve names the stationarity test there instead of stalling.
    for alg in (
        GaussNewton(; reuse = 2),
        GaussNewton(; linsolve = SVDFactorization(), reuse = 2))
        _, st = solve(LeastSquaresProblem(mgh11_static), ones(SVector{5, T}), alg)
        @test st.code === SUCCESS
        @test stopping_test(st) === :stationarity
        @test isapprox(st.fnorm^2, T(5); rtol = 64 * eps(T))
        for AT in ARRAY_BACKENDS
            solver = init(LeastSquaresProblem(mgh11_inplace!, 10), AT(ones(T, 5)), alg)
            _, sta = solve!(solver)
            @test sta.code === SUCCESS
            @test stopping_test(sta) === :stationarity
            @test isapprox(sta.fnorm^2, T(5); rtol = 64 * eps(T))
        end
    end
end

# ─── Check 5 under factor reuse, after a stationarity refresh that fails ─────

# r(t) = (1e-9 + 1e-12 t + 1e-3 t², 1) from t = 0: the start reads stationary, the first step goes
# to t = -1000, where the refreshed reading is not, so the solve goes on, and its next step reuses
# the factor. The refresh under reuse stores the factor it factorised, so R1 — whose factor is a
# value that no storage holds — and R3 — whose `factorize!!` writes into the factor's storage —
# continue from the factor of the same iterate and take the same steps.
@testset "R1 and R3 agree under reuse after a refresh, $T" for T in REAL_ELTYPES
    for reuse in (2, 3)
        fs(t) = T(1e-9) + T(1e-12) * t + T(1e-3) * t^2
        dfs(t) = T(1e-12) + T(2e-3) * t
        r_s(x, p) = SVector(fs(x[1]), one(T))
        J_s(x, p) = SMatrix{2, 1, T, 2}(dfs(x[1]), zero(T))
        function r_d!(r, x, p)
            view(r, 1:1) .= T(1e-9) .+ T(1e-12) .* x .+ T(1e-3) .* x .^ 2
            view(r, 2:2) .= one(T)
            return r
        end
        function J_d!(J, x, p)
            view(J, 1:1, 1:1) .= T(1e-12) .+ T(2e-3) .* reshape(x, 1, 1)
            view(J, 2:2, 1:1) .= zero(T)
            return J
        end
        for alg in (GaussNewton(; reuse), GaussNewton(; linsolve = SVDFactorization(), reuse))
            x1, st1 = solve(LeastSquaresProblem(r_s, J_s), SVector{1, T}(zero(T)), alg)
            for AT in ARRAY_BACKENDS
                @testset "reuse = $reuse, $(nameof(typeof(alg.linsolve))), $AT" begin
                    solver = init(LeastSquaresProblem(r_d!, J_d!, 2), AT(zeros(T, 1)), alg)
                    x3, st3 = solve!(solver)
                    @test st3.code === st1.code
                    @test st3.iterations == st1.iterations
                    @test isapprox(Array(x3)[1], x1[1]; rtol = 8 * eps(T), atol = 8 *
                                                                                  eps(T))
                end
            end
        end
    end
end

# The iterate that two steps of `m` from `x0` return, its residual, and the state that a
# [`refresh_diagnostics!!`](@ref) there leaves. The steps are the solve's own, so the state carries
# the factor the second step reused and the age that the step after the refresh reads.
function refreshed_state(prob, x0, m, p)
    state = GeometricSolvers.init_state(m, prob, x0, p)
    Fx = GeometricSolvers.residual!!(GeometricSolvers.residual_buffer(state), prob, x0, p)
    state = GeometricSolvers.start!!(state, m, prob, x0, Fx, p, GeometricSolvers.rnorm(Fx))
    for _ in 1:2
        x0, Fx, state, _ = GeometricSolvers.step!!(state, m, prob, x0, Fx, p)
    end
    return x0, Fx, GeometricSolvers.refresh_diagnostics!!(state, m, prob, x0, Fx, p)
end

# A factorisation of the Jacobian at the iterate, in the storage the regime's factors live in: R1's
# factor is a value, and R3 factorises into a dense buffer.
fresh_factor(ls, prob, ::SVector, J) = factorize!!(nothing, ls, J)

function fresh_factor(ls, prob, x::AbstractVector, J)
    return factorize!!(dense_factor(ls, prob, x, nothing), ls, J)
end

# The step of `fac` at the right-hand side `Fx`, in the storage of the regime: R1's `ldiv!!` returns
# the step, and R3's writes it into a buffer.
step_of(fac, ::SVector, Fx) = ldiv!!(nothing, fac, Fx)
step_of(fac, x::AbstractVector, Fx) = ldiv!!(similar(x), fac, Fx)

@testset "refresh_diagnostics!! stores the factor it factorises under reuse, $T" for T in REAL_ELTYPES

    # r(x) = (x² - 2, x - 1) from x = 3: two Gauss–Newton steps, the second on the reused factor,
    # leave an iterate whose reading is not stationary — the reading that a refresh makes before a
    # solve goes on. The refresh leaves the factor of that iterate and the age of a fresh
    # factorisation, or the reused step after it reads the factor of the earlier iterate.
    f_s(x, p) = SVector(x[1]^2 - T(2), x[1] - one(T))
    j_s(x, p) = SMatrix{2, 1, T, 2}(T(2) * x[1], one(T))
    function f_d!(r, x, p)
        view(r, 1:1) .= x .^ 2 .- T(2)
        view(r, 2:2) .= x .- one(T)
        return r
    end
    function j_d!(J, x, p)
        view(J, 1:1, 1:1) .= T(2) .* reshape(x, 1, 1)
        view(J, 2:2, 1:1) .= one(T)
        return J
    end
    alg = GaussNewton(; reuse = 3)
    prob_s = LeastSquaresProblem(f_s, j_s)
    prob_d = LeastSquaresProblem(f_d!, j_d!, 2)

    for (regime, prob, x0) in (("R1", prob_s, SVector{1, T}(T(3))),
        ("Array", prob_d, Array{T}([3])), ("JLArray", prob_d, JLArray(T[3])))
        x, Fx, state = refreshed_state(prob, x0, alg, nothing)
        @testset "$regime" begin
            # the refreshed reading fails, so a solve would go on from this iterate
            @test GeometricSolvers.state_gradratio(state) > Options(T).g_tol
            # the age of a factor that a step has just factorised, no stall, and the second step,
            # which stepped along the reused factor
            @test state.rule == GeometricSolvers.FactorAge(Int32(1), false, true)
            # the step of the factor the state kept is the step of a fresh factor at this iterate
            δ_stored = step_of(state.fac, x, Fx)
            J = GeometricSolvers.jacobian!!(state.J, state.jacprep, prob, x, nothing)
            fac = fresh_factor(alg.linsolve, prob, x, J)
            @test δ_stored == step_of(fac, x, Fx)
        end
        # a period of one step reuses no factor, so the refreshed factor is due at once
        for (reuse, age) in ((1, Int32(0)), (2, Int32(1)), (3, Int32(1)))
            m = GaussNewton(; reuse)
            _, _, state_k = refreshed_state(prob, x0, m, nothing)
            # the second step reuses the factor of the first unless the period is one step
            @test state_k.rule == GeometricSolvers.FactorAge(age, false, reuse > 1)
        end
    end
end

# ─── A stationary start point that the next step leaves ──────────────────────

# The stationarity ratio ‖Jᵀ r‖ / (‖J‖_F ‖r‖) at `x`, from the residual and Jacobian in `T`.
function lsq_ratio(r, J, x)
    rv = r(x, nothing)
    Jm = J(x, nothing)
    return norm(Jm' * rv) / (norm(Jm) * norm(rv))
end

@testset "a step that leaves a stationary start point returns the start point, $T" for T in REAL_ELTYPES
    g_tol = Options(T).g_tol

    # (a) r(t) = (c exp(L(t)), 1) with L(t) = t + A (3t² − 2t³) and its analytic Jacobian. Here
    # L′(t) = 1 + 6A t (1 − t) is 1 at t = 1 and at t = 0, so the Gauss–Newton step
    # −r₁ / r₁′ = −1 / L′ is −1 at both, and the solve from t = 1 visits t = 0 and t = −1. The
    # ratio is r₁ / ‖r‖, and r₁ is about e⁷ c at t = 1, c at t = 0 and e²⁹ c ≫ 1 at t = −1, so with
    # c = g_tol / 10 only t = 0 passes the stationarity test.
    A = T(6)
    c = g_tol / 10
    L(t) = t + A * (3 * t^2 - 2 * t^3)
    dL(t) = 1 + 6 * A * t * (1 - t)
    r1(t) = c * exp(L(t))
    r_s(x, p) = SVector(r1(x[1]), one(T))
    J_s(x, p) = SMatrix{2, 1, T, 2}(r1(x[1]) * dL(x[1]), zero(T))
    function r_d!(r, x, p)
        view(r, 1:1) .= r1.(x)
        view(r, 2:2) .= one(T)
        return r
    end
    function J_d!(J, x, p)
        view(J, 1:1, 1) .= r1.(x) .* dL.(x)
        view(J, 2:2, 1) .= zero(T)
        return J
    end
    ratio_a(t) = lsq_ratio(r_s, J_s, SVector{1, T}(t))
    @test ratio_a(one(T)) > g_tol
    @test ratio_a(zero(T)) <= g_tol
    @test ratio_a(-one(T)) > g_tol
    prob_s = LeastSquaresProblem(r_s, J_s)
    prob_d = LeastSquaresProblem(r_d!, J_d!, 2)
    # the same problem on a `Number` iterate, with its Jacobian as a column
    prob_n = LeastSquaresProblem((x, p) -> SVector(r1(x), one(T)),
        (x, p) -> SVector(r1(x) * dL(x), zero(T)))
    for alg in (GaussNewton(), GaussNewton(; linsolve = SVDFactorization()))
        # from t = 1 the first step reaches t = 0, whose fresh factorisation, at the start of the
        # second step, reads stationary; that step goes to t = −1, which does not, so the solve
        # returns t = 0 and its status after the one step that reached it
        x, st = solve(prob_s, SVector{1, T}(one(T)), alg)
        @test st.code === SUCCESS
        @test st.stationary === true
        @test stopping_test(st) === :stationarity
        @test abs(x[1]) <= 8 * eps(T)
        @test st.iterations == 1
        @test isapprox(st.fnorm, norm(r_s(x, nothing)); rtol = 8 * eps(T))
        @test isapprox(st.stepnorm, one(T); rtol = 8 * eps(T))
        @test ratio_a(x[1]) <= g_tol
        @test isapprox(st.gradratio, ratio_a(x[1]); rtol = sqrt(eps(T)))
        # a `Number` iterate keeps the start point by value
        xn, stn = solve(prob_n, one(T), alg)
        @test xn isa T
        @test stn.code === SUCCESS
        @test stn.stationary === true
        @test stn.iterations == 1
        @test abs(xn) <= 8 * eps(T)
        # the budget ends on the discarded step: the solve returns t = 0, which passed the test,
        # with `SUCCESS` and the one step that reached it, not `MAXITERS` at t = −1
        x2, st2 = solve(prob_s, SVector{1, T}(one(T)), alg;
            options = Options(T; max_iterations = 2))
        @test st2.code === SUCCESS
        @test st2.stationary === true
        @test st2.iterations == 1
        @test abs(x2[1]) <= 8 * eps(T)
        for AT in ARRAY_BACKENDS
            @testset "(a) $(nameof(typeof(alg.linsolve))), $AT" begin
                solver = init(prob_d, AT(ones(T, 1)), alg)
                xa, sta = solve!(solver)
                @test xa === solver.x
                @test sta.code === SUCCESS
                @test sta.stationary === true
                @test sta.iterations == 1
                @test abs(Array(xa)[1]) <= 8 * eps(T)
                @test isapprox(sta.fnorm, st.fnorm; rtol = 8 * eps(T))
                @test isapprox(sta.stepnorm, one(T); rtol = 8 * eps(T))
                @test isapprox(sta.gradratio, st.gradratio; rtol = sqrt(eps(T)))
                # the residual slot of the state holds the residual of the returned iterate
                @test isapprox(Array(GeometricSolvers.residual_buffer(solver.state)),
                    Array(r_s(SVector{1, T}(Array(xa)[1]), nothing)); rtol = 8 * eps(T))
            end
        end
        # skipped where a run forces --check-bounds=yes
        if Base.JLOptions().check_bounds != 1
            @test allocations(solve, prob_s, SVector{1, T}(one(T)), alg) == 0
            solver = init(prob_d, ones(T, 1), alg)
            @test allocations(solve_from_start!, solver, ones(T, 1)) == 0
            @test abs(solver.x[1]) <= 8 * eps(T)
        end
    end
    # the control: `allocations` sees an allocation where there is one
    @test allocations(copy, ones(T, 1)) > 0

    # Only a LeastSquaresProblem returns the start point: the same stationary diagnostics, those
    # that the solve above returned with t = 0, and the same status after one step leave every
    # other problem type to the loop as it is. The step start is returned only where the step
    # does not lower ‖F‖: an equal norm or a higher one, not a norm one ulp lower.
    solver_a = init(prob_d, ones(T, 1), GaussNewton())
    solve!(solver_a)
    status_1 = GeometricSolvers.SolverStatus{T}(
        SUCCESS, Int32(1), one(T), one(T), Int32(0), false, false)
    status_after(fnorm) = GeometricSolvers.SolverStatus{T}(
        SUCCESS, Int32(2), fnorm, one(T), Int32(0), false, false)
    for (fnorm₊, keeps) in ((one(T), true), (nextfloat(one(T)), true), (T(2), true),
        (prevfloat(one(T)), false), (one(T) / 2, false))
        @test GeometricSolvers.keeps_step_start(
            prob_d, Options(T), solver_a.state, status_1, status_after(fnorm₊)) === keeps
    end
    @test !GeometricSolvers.keeps_step_start(
        NonlinearProblem(r_d!), Options(T), solver_a.state, status_1, status_after(T(2)))

    # The status of the returned start point: the iterations, `fnorm` and `stepnorm` of the start
    # point, and the step-rule failures and the promotion of the discarded step too.
    status_k = GeometricSolvers.SolverStatus{T}(
        SUCCESS, Int32(1), T(2), T(3), Int32(0), false, false)
    status_2 = GeometricSolvers.SolverStatus{T}(
        LINESEARCH_FAILED, Int32(2), T(5), T(7), Int32(2), true, false)
    st_d = GeometricSolvers.discarded_step_status(status_k, status_2)
    @test st_d.code === SUCCESS
    @test st_d.stationary === true
    @test st_d.iterations == 1
    @test st_d.fnorm == status_k.fnorm
    @test st_d.stepnorm == status_k.stepnorm
    @test st_d.step_failures == 2
    @test st_d.promoted === true

    # The rule never applies to the first step: from t = 0, which reads stationary, the step to
    # t = −1 is kept and the solve goes on.
    for alg in (GaussNewton(), GaussNewton(; linsolve = SVDFactorization()))
        x0_st = SVector{1, T}(zero(T))
        x, st = solve(prob_s, x0_st, alg)
        @test st.iterations >= 2
        @test x != x0_st
        # the start point t = 0 of the second step from t = 1 is one step from the start, below
        # `min_iterations = 2`, so the rule does not return it
        _, st_min = solve(prob_s, SVector{1, T}(one(T)), alg;
            options = Options(T; min_iterations = 2))
        @test st_min.iterations >= 2
    end

    # Under reuse = 2 the second step, from t = 0, reuses the factor of t = 1 and moves by
    # −e⁻⁷; its diagnostics are those of t = 1 and fail. The third step factorises afresh at that
    # iterate, which reads stationary, and goes to t ≈ −1, so the solve returns the iterate of the
    # second step.
    alg_r = GaussNewton(; reuse = 2)
    x2_expected = -exp(-L(one(T)))
    x_r, st_r = solve(prob_s, SVector{1, T}(one(T)), alg_r)
    @test st_r.code === SUCCESS
    @test st_r.stationary === true
    @test st_r.iterations == 2
    @test isapprox(x_r[1], x2_expected; rtol = sqrt(eps(T)))
    @test ratio_a(x_r[1]) <= g_tol
    @test isapprox(st_r.gradratio, ratio_a(x_r[1]); rtol = sqrt(eps(T)))
    for AT in ARRAY_BACKENDS
        solver = init(prob_d, AT(ones(T, 1)), alg_r)
        xa, sta = solve!(solver)
        @test sta.code === SUCCESS
        @test sta.stationary === true
        @test sta.iterations == 2
        @test isapprox(Array(xa)[1], x2_expected; rtol = sqrt(eps(T)))
    end

    # (b) r(u, v) = (u − 1, c_b v, −(v − d₁)(v + d₂)). With d₁ = d₂ = 1 the problem is symmetric
    # under v ↦ −v, and on v = 0 it has the saddle (1, 0) with residual (0, 0, 1): along v the
    # merit has the curvature c_b² − 2 < 0, while the Gauss–Newton model sees c_b² > 0, so the
    # Gauss–Newton iteration multiplies the distance in v from the saddle by m = 2 / c_b² per step.
    # The minima are near v = ±1. Data d₁ ≠ d₂ a few ULPs apart move the saddle to
    # v ≈ (d₁ − d₂) / 2, so the first step from the symmetric start (0, 0) reaches
    # (1, m (d₂ − d₁) / 2), whose ratio is about m |d₂ − d₁|, and the Gauss–Newton step from
    # there multiplies that by m. With m = 1e5 in Float64 and m = 200 in Float32, the first
    # iterate passes the test and the end of that step fails it. That step lowers ‖r‖, which
    # shows that the first iterate is no minimum, so the solve does not return it and goes on
    # from the end of the step. `LevenbergMarquardt` damps the steps, so u reaches 1 over several
    # steps while the distance in v from the saddle grows by at most m per step; with m = 1e3 in
    # Float64 and m = 200 in Float32 an iterate near the saddle passes the test, and the next
    # step fails it and lowers ‖r‖. The default `GaussNewton()`, `StrongWolfe()` and
    # `LevenbergMarquardt` reach a minimum near v = ±1 on every solve, at |v| = √(1 − 1/m) for
    # d₁ = d₂ = 1, which the perturbations move by a few ULPs. A ratio of at most g_tol bounds
    # the gradient of ‖r‖²/2 by g_tol ‖J‖_F ‖r‖, at most about 0.22 g_tol, and the curvature in
    # v there is about 4, so |v| is within g_tol of √(1 − 1/m). With `DogLeg` the model
    # reduction of the step from the first iterate is at the rounding level of ‖r‖, so rounding
    # decides whether it rejects the step, and the zero step ends the solve at the first iterate,
    # or accepts it and goes on to a minimum. With `StrongWolfe(; maxiter = 1)` and
    # `Bisection(; maxiter = 1)` the perturbation decides whether the solve ends on a failed line
    # search or at a minimum. Each solve of these three asserts that its status holds for the
    # point it returns, and a `SUCCESS` of the two capped line searches is a minimum.
    perturbations = ((one(T), nextfloat(one(T))), (nextfloat(one(T)), one(T)),
        (prevfloat(one(T)), one(T)), (one(T), nextfloat(one(T), 2)),
        (prevfloat(one(T)), nextfloat(one(T))), (nextfloat(one(T), 3), prevfloat(one(T))))
    m_dogleg = T === Float64 ? T(1e5) : T(200)
    # a device array takes `LevenbergMarquardt` with an SVD factorisation only
    lm = GaussNewton(; globalization = LevenbergMarquardt(), linsolve = SVDFactorization())
    strongwolfe_1 = GaussNewton(; globalization = StrongWolfe(; maxiter = 1))
    bisection_1 = GaussNewton(; globalization = Bisection(; maxiter = 1))
    # the method, m, whether every solve reaches a minimum, and whether every `SUCCESS` is one;
    # `DogLeg` can return `SUCCESS` at the saddle (K126)
    for (alg_b, m_b, reaches_minimum, success_at_minimum) in (
            (GaussNewton(), m_dogleg, true, true),
            (GaussNewton(; globalization = StrongWolfe()), m_dogleg, true, true),
            (lm, T === Float64 ? T(1e3) : T(200), true, true),
            (GaussNewton(; globalization = DogLeg()), m_dogleg, false, false),
            (strongwolfe_1, m_dogleg, false, true),
            (bisection_1, m_dogleg, false, true)),
        (d₁, d₂) in perturbations

        c_b = sqrt(2 / m_b)
        rb_s(x, p) = SVector(x[1] - one(T), c_b * x[2], -((x[2] - d₁) * (x[2] + d₂)))
        Jb_s(x, p) = SMatrix{3, 2, T, 6}(
            one(T), zero(T), zero(T), zero(T), c_b, -((x[2] + d₂) + (x[2] - d₁)))
        function rb_d!(r, x, p)
            u = view(x, 1:1)
            v = view(x, 2:2)
            view(r, 1:1) .= u .- one(T)
            view(r, 2:2) .= c_b .* v
            view(r, 3:3) .= .-((v .- d₁) .* (v .+ d₂))
            return r
        end
        function Jb_d!(J, x, p)
            v = view(x, 2:2)
            view(J, 1:1, 1) .= one(T)
            view(J, 2:3, 1) .= zero(T)
            view(J, 1:1, 2) .= zero(T)
            view(J, 2:2, 2) .= c_b
            view(J, 3:3, 2) .= .-((v .+ d₂) .+ (v .- d₁))
            return J
        end
        x0_b = zero(SVector{2, T})
        results = Any[solve(LeastSquaresProblem(rb_s, Jb_s), x0_b, alg_b)]
        for AT in ARRAY_BACKENDS
            push!(results, solve!(init(
                LeastSquaresProblem(rb_d!, Jb_d!, 3), AT(zeros(T, 2)),
                alg_b)))
        end
        gname = nameof(typeof(alg_b.globalization))
        for (x, st) in results
            @testset "(b) $gname, a minimum = $reaches_minimum, d₁ = $d₁, d₂ = $d₂, $(typeof(x))" begin
                xb = SVector{2, T}(Array(x))
                ratio_b = lsq_ratio(rb_s, Jb_s, xb)
                # the status holds for the point the solve returns
                @test st.stationary === (ratio_b <= g_tol)
                @test !st.stationary || st.code === SUCCESS
                @test isapprox(st.fnorm, norm(rb_s(xb, nothing)); rtol = 8 * eps(T))
                if reaches_minimum
                    # a minimum near v = ±1, not the saddle at v ≈ 0
                    @test st.code === SUCCESS
                    @test st.stationary === true
                    @test abs(xb[1] - one(T)) <= sqrt(eps(T))
                    @test abs(abs(xb[2]) - sqrt(1 - 1 / m_b)) <= g_tol
                    @test abs(xb[2]) >= one(T) / 2
                    @test ratio_b <= g_tol
                elseif success_at_minimum && st.code === SUCCESS
                    # a `SUCCESS` is a minimum near v = ±1, not the saddle at v ≈ 0
                    @test abs(xb[1] - one(T)) <= sqrt(eps(T))
                    @test abs(xb[2]) >= one(T) / 2
                end
            end
        end
    end

    # (c) r(t) = (c exp(L(t)), exp(M(t))) with the L and c of (a) and M(t) = −6t⁴ + 5t⁵, so
    # M(0) = 0, M′(0) = M″(0) = M‴(0) = 0, M(1) = −1 and M′(1) = 1. The Gauss–Newton step from
    # t = 1 is −1, because both entries of r have the logarithmic derivative 1 there, and the step
    # from t = 0 is −1 / L′(0) = −1, because M′ vanishes to third order at 0. So the solve from
    # t = 1 visits t = 0 and t = −1, as in (a): t = 0 reads stationary, the step from it raises
    # ‖r‖ from about 1 to about c e²⁹, and the solve returns t = 0. The start t = 1 has the lower
    # ‖r‖ ≈ e⁻¹ and the ratio 1, so the step from it is kept. With `best = true` the record holds
    # that start, and the return of t = 0 has the code `SUCCESS`, so the record is not restored
    # over it. The return of a step start needs a step that does not lower ‖r‖, and a start of
    # lower ‖r‖ than the step start needs a step that raises it: the full steps of `Static`, the
    # globalization of `GaussNewton()`, do both here.
    M(t) = -6 * t^4 + 5 * t^5
    dM(t) = -24 * t^3 + 25 * t^4
    rc_s(x, p) = SVector(r1(x[1]), exp(M(x[1])))
    Jc_s(x, p) = SMatrix{2, 1, T, 2}(r1(x[1]) * dL(x[1]), exp(M(x[1])) * dM(x[1]))
    function rc_d!(r, x, p)
        view(r, 1:1) .= r1.(x)
        view(r, 2:2) .= exp.(M.(x))
        return r
    end
    function Jc_d!(J, x, p)
        view(J, 1:1, 1) .= r1.(x) .* dL.(x)
        view(J, 2:2, 1) .= exp.(M.(x)) .* dM.(x)
        return J
    end
    fnorm_c(t) = norm(rc_s(SVector{1, T}(t), nothing))
    ratio_c(t) = lsq_ratio(rc_s, Jc_s, SVector{1, T}(t))
    @test ratio_c(one(T)) > g_tol
    @test ratio_c(zero(T)) <= g_tol
    @test ratio_c(-one(T)) > g_tol
    @test fnorm_c(one(T)) < fnorm_c(zero(T)) < fnorm_c(-one(T))
    for best in (false, true)
        alg_c = GaussNewton(; best)
        solvers = Any[init(LeastSquaresProblem(rc_s, Jc_s), SVector{1, T}(one(T)), alg_c)]
        for AT in ARRAY_BACKENDS
            push!(solvers, init(LeastSquaresProblem(rc_d!, Jc_d!, 2), AT(ones(T, 1)), alg_c))
        end
        for solver in solvers
            @testset "(c) best = $best, $(typeof(solver.x))" begin
                x, st = solve!(solver)
                xc = Array(x)[1]
                @test st.code === SUCCESS
                @test st.stationary === true
                @test st.iterations == 1
                @test abs(xc) <= 8 * eps(T)
                @test isapprox(st.fnorm, fnorm_c(xc); rtol = 8 * eps(T))
                if best
                    # the record holds the start t = 1, of lower ‖r‖ than the returned t = 0
                    fnorm_best = solver.state.best.fnorm
                    @test isapprox(fnorm_best, fnorm_c(one(T)); rtol = 8 * eps(T))
                    @test fnorm_best < st.fnorm
                end
            end
        end
    end
end

# ─── 8-unit tanh network fit of sin(πx) on 101 points ────────────────────────

@testset "tanh network fit of sin(πx), $T" for T in REAL_ELTYPES
    m = 101
    K = 8
    n = 3 * K # 8 weights w_k, 8 biases b_k and 8 output weights c_k, and no output bias
    ts = range(T(-1), T(1); length = m)
    ys = sin.(T(π) .* collect(ts))

    function tanh_residual!(r, θ, _)
        @inbounds for i in 1:m
            ti = ts[i]
            pred = zero(T)
            for k in 1:K
                wk = θ[k]
                bk = θ[K + k]
                ck = θ[2 * K + k]
                pred += ck * tanh(wk * ti + bk)
            end
            r[i] = pred - ys[i]
        end
        return r
    end

    function tanh_jacobian!(J, θ, _)
        @inbounds for i in 1:m
            ti = ts[i]
            for k in 1:K
                wk = θ[k]
                bk = θ[K + k]
                ck = θ[2 * K + k]
                z = wk * ti + bk
                th = tanh(z)
                sech2 = one(eltype(θ)) - th * th
                J[i, k] = ck * sech2 * ti
                J[i, K + k] = ck * sech2
                J[i, 2 * K + k] = th
            end
        end
        return J
    end

    # The start is fixed and seeded: each hidden unit's weight starts at 2 and its bias at
    # -1.4 + 0.4 (k - 1), both jittered by `Xoshiro(1)` so that the eight units break symmetry from
    # the first step, and the output weights alternate ±0.5. The fit reaches 1.7e-5 of the start's
    # residual in Float32 and 1.6e-5 in Float64, inside the 1e-4 below.
    rng_tanh = Xoshiro(1)
    θ0 = Vector{T}(undef, n)
    for k in 1:K
        θ0[k] = T(2) * (one(T) + T(0.1) * T(randn(rng_tanh)))
        θ0[K + k] = T(-1.4) + T(0.4) * T(k - 1) + T(0.1) * T(randn(rng_tanh))
        θ0[2 * K + k] = isodd(k) ? T(0.5) : T(-0.5)
    end

    prob_tanh = LeastSquaresProblem(tanh_residual!, tanh_jacobian!, m)
    opt_tanh = Options(T; max_iterations = 200, f_abstol = T(1e-12),
        f_reltol = T(1e-6), g_tol = T(1e-10))
    solver = init(prob_tanh, copy(θ0), Newton(; globalization = LevenbergMarquardt()); options = opt_tanh)
    θ_sol, _ = solve!(solver)
    # The relative residual of the problem is measured against the start's residual; `‖r(θ₀)‖`
    # exceeds `‖y‖` by the factor `‖r(θ₀)‖ / ‖y‖`.
    r0 = tanh_residual!(zeros(T, m), θ0, nothing)
    r_sol = tanh_residual!(zeros(T, m), θ_sol, nothing)
    @test θ_sol != θ0
    @test norm(r_sol) / norm(r0) <= T(1e-4)
end

# ─── R1 inference/zero-alloc/JET and R3 Array/JLArray/AD ─────────────────────

@testset "R1 inference, zero allocation, and JET" begin
    @testset "$T, M = $M" for T in REAL_ELTYPES, (M, N) in ((4, 2), (10, 5), (32, 4))

        prob = r1_least_squares(Val(M), Val(N), T)
        x0 = zeros(SVector{N, T})
        for alg in (GaussNewton(),
            GaussNewton(; linsolve = SVDFactorization()),
            Newton(; globalization = LevenbergMarquardt()),
            Newton(; linsolve = SVDFactorization(), globalization = LevenbergMarquardt()))
            res = @inferred solve(prob, x0, alg)
            @test isconverged(res[2])
            # skipped where a run forces --check-bounds=yes
            if Base.JLOptions().check_bounds != 1
                @test allocations(solve, prob, x0, alg) == 0
            end
        end
        # the control: `allocations` sees an allocation where there is one
        @test allocations(collect, x0) > 0
    end

    @testset "JET: solve on R1 LeastSquaresProblem is optimisable" begin
        @jet begin
            for T in REAL_ELTYPES
                f_jet = (x, p) -> SVector{4}(x[1] - one(T), x[2] - T(2), x[1] + x[2] - T(3), T(0.5))
                prob = LeastSquaresProblem(f_jet)
                x0 = zero(SVector{2, T})
                gn = GaussNewton()
                JET.test_opt(solve, (typeof(prob), typeof(x0), typeof(gn)))
            end
        end
    end
end

@testset "R3 Array and JLArray zero allocation and AD backends, $T" for T in REAL_ELTYPES
    # AD backends on R1 and R3 rectangular LeastSquaresProblem. R1 differentiates with ForwardDiff
    # alone; the back-end comparison for the others is `test/ad/jacobian.jl`.
    prob_r1 = LeastSquaresProblem(mgh8_static)
    x0_r1 = ones(SVector{3, T})
    let ad = AutoForwardDiff()
        _, st = solve(prob_r1, x0_r1, GaussNewton(; jacobian = ad))
        @test isconverged(st)
        @test st.stationary === true
        @test isapprox(st.fnorm^2, T(8.214877306578994e-3); rtol = T === Float64 ? 1e-6 :
                                                                   1e-3)
    end

    # The finite-difference backend has no in-place path through DifferentiationInterface in this
    # version, so R3 is exercised with the chunked ForwardDiff backend; `test/ad/jacobian.jl` holds
    # the back-end comparison itself.
    prob_r3 = LeastSquaresProblem(mgh8_inplace!, 15)
    let ad = AutoForwardDiff()
        solver = init(prob_r3, ones(T, 3), GaussNewton(; jacobian = ad))
        _, st = solve!(solver)
        @test isconverged(st)
        @test st.stationary === true
        @test isapprox(st.fnorm^2, T(8.214877306578994e-3); rtol = T === Float64 ? 1e-6 :
                                                                   1e-3)
    end

    # Zero allocation of solve!(solver) in R3 on Array with analytic Jacobian
    f_lin! = (r, x, _) -> begin
        r[1] = x[1] - one(T)
        r[2] = x[2] - T(2)
        r[3] = x[1] + x[2] - T(3)
        r[4] = T(0.5)
        return r
    end
    j_lin! = (J, x, _) -> begin
        fill!(J, zero(T))
        J[1, 1] = one(T)
        J[2, 2] = one(T)
        J[3, 1] = one(T)
        J[3, 2] = one(T)
        return J
    end
    prob_alloc = LeastSquaresProblem(f_lin!, j_lin!, 4)
    for alg in (GaussNewton(),
        GaussNewton(; linsolve = SVDFactorization()),
        Newton(; globalization = LevenbergMarquardt()),
        Newton(; linsolve = SVDFactorization(), globalization = LevenbergMarquardt()))
        x0_a = zeros(T, 2)
        solver = init(prob_alloc, copy(x0_a), alg)
        solve!(solver)
        @test allocations(solve_from_start!, solver, x0_a) == 0
    end
    # the control: `allocations` sees an allocation where there is one
    @test allocations(copy, zeros(T, 2)) > 0

    # JLArray R3 under allowscalar(false) for GaussNewton (QR and SVD) and LM, whose device step is
    # the SVD one
    prob11_d = LeastSquaresProblem(mgh11_inplace!, 10)
    for alg in (GaussNewton(),
        GaussNewton(; linsolve = SVDFactorization()),
        Newton(; linsolve = SVDFactorization(), globalization = LevenbergMarquardt()))
        x0_jl = JLArray(ones(T, 5))
        solver_jl = init(prob11_d, x0_jl, alg)
        x_jl, st_jl = solve!(solver_jl)
        @test isconverged(st_jl)
        @test st_jl.stationary === true
        @test stopping_test(st_jl) === :stationarity
        @test isapprox(Array(x_jl), fill(T(-1), 5); atol = 10 * sqrt(eps(T)))
    end
end

@testset "GaussNewton(; best) accepts Val and infers concretely" begin
    gn_best(b) = GaussNewton(; best = b)
    gn_reg(μ) = GaussNewton(; regularization = μ)
    gn_reuse(k) = GaussNewton(; reuse = k)

    for b in (false, true)
        m = @inferred gn_best(Val(b))
        @test m isa Newton
        @test m.best === Val(b)
        @test m === GaussNewton(; best = b)
        @test gn_best(b) === m
    end

    @test (@inferred gn_reg(0.25)).best === Val(false)
    @test (@inferred gn_reuse(3)).best === Val(false)
    @test_throws r"^TypeError: non-boolean \(Int64\) used in boolean context$" GaussNewton(;
        best = 1)
    @test_throws r"^TypeError: non-boolean \(Int64\) used in boolean context$" GaussNewton(;
        best = Val(1))
end
