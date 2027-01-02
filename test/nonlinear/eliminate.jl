using ADTypes: AutoFiniteDiff
using Adapt: Adapt
using FiniteDiff: FiniteDiff
using ForwardDiff: ForwardDiff
using GPUArraysCore: allowscalar
using JET: JET
using JLArrays: JLArray
using LinearAlgebra: I, cond, norm
using Random: Xoshiro
using StaticArrays: SMatrix, SVector
using Test

using GeometricSolvers
using GeometricSolvers: AbstractNonlinearProblem, AutoForwardDiff, BlockEliminated,
                        GaussNewton,
                        LeastSquaresProblem, LevenbergMarquardt, NONFINITE, Newton,
                        NonlinearProblem, NonlinearSolver, Options, QRFactorization,
                        SUCCESS,
                        SVDFactorization, SolverStatus, StationarityProblem, ToReal,
                        VariableProjection, finish!!, init, init_state, jacobian!!, jvp!!,
                        prepare_ad, residual!!, rnorm, solve, solve!, solve!!, start!!,
                        step!!

const GS = GeometricSolvers

include("../helpers/matrix.jl")
include("../helpers/jet.jl")

allowscalar(false)

# --- Test fixtures ---

# 4-unknown system parameterised by `p`:
# - `p === nothing` or `p isa Real`: cubic coefficient `c = p === nothing ? 0 : p` on (x1, x2).
#   With `c = 0`, both E_y = (1, 2) and E_y = (2, 3) are linear in y = (x1, x2); with `c = 1/5`,
#   both are genuinely nonlinear and strictly invertible in y = (x1, x2).
function f_elim(x, p)
    T = eltype(x)
    c = p === nothing ? zero(T) : T(p)
    return SVector{4, T}(
        2 * x[1] + c * x[1]^3 + T(1 // 2) * x[2] + sin(x[3]) - one(T),
        T(1 // 2) * x[1] + 3 * x[2] + c * x[2]^3 - cos(x[4]) - 2 * one(T),
        x[3]^3 + 2 * x[3] + x[1] - x[2] - T(1 // 2),
        x[4]^3 + 2 * x[4] + x[2] - T(3 // 2)
    )
end

function j_elim(x, p)
    T = eltype(x)
    c = p === nothing ? zero(T) : T(p)
    Z = zero(T)
    O = one(T)
    return SMatrix{4, 4, T, 16}(
        2 * O + 3 * c * x[1]^2, T(1 // 2), O, Z,
        T(1 // 2), 3 * O + 3 * c * x[2]^2, -O, O,
        cos(x[3]), Z, 3 * x[3]^2 + 2 * O, Z,
        Z, sin(x[4]), Z, 3 * x[4]^2 + 2 * O
    )
end

function f_elim!(F::Array, x::Array, p)
    T = eltype(x)
    c = p === nothing ? zero(T) : T(p)
    @inbounds begin
        F[1] = 2 * x[1] + c * x[1]^3 + T(1 // 2) * x[2] + sin(x[3]) - one(T)
        F[2] = T(1 // 2) * x[1] + 3 * x[2] + c * x[2]^3 - cos(x[4]) - 2 * one(T)
        F[3] = x[3]^3 + 2 * x[3] + x[1] - x[2] - T(1 // 2)
        F[4] = x[4]^3 + 2 * x[4] + x[2] - T(3 // 2)
    end
    return F
end

function f_elim!(F, x, p)
    T = eltype(x)
    c = p === nothing ? zero(T) : T(p)
    e1 = JLArray(T[1, 0, 0, 0])
    e2 = JLArray(T[0, 1, 0, 0])
    e3 = JLArray(T[0, 0, 1, 0])
    e4 = JLArray(T[0, 0, 0, 1])
    x1 = sum(x .* e1)
    x2 = sum(x .* e2)
    x3 = sum(x .* e3)
    x4 = sum(x .* e4)
    f1 = 2 * x1 + c * x1^3 + T(1 // 2) * x2 + sin(x3) - one(T)
    f2 = T(1 // 2) * x1 + 3 * x2 + c * x2^3 - cos(x4) - 2 * one(T)
    f3 = x3^3 + 2 * x3 + x1 - x2 - T(1 // 2)
    f4 = x4^3 + 2 * x4 + x2 - T(3 // 2)
    F .= f1 .* e1 .+ f2 .* e2 .+ f3 .* e3 .+ f4 .* e4
    return F
end

# Convex-with-quartic action for StationarityProblem block elimination.
function action_elim(x, p)
    T = eltype(x)
    return (x[1] - T(1 // 2) * x[3] - one(T))^2 +
           T(3 // 2) * (x[2] + T(1 // 3) * x[3] - T(1 // 2))^2 +
           (x[3] - T(3 // 4))^2 + T(1 // 4) * (x[3] - T(3 // 4))^4
end

function action_elim_r3(x::Array, p)
    T = eltype(x)
    @inbounds begin
        x1, x2, x3 = x[1], x[2], x[3]
        return (x1 - T(1 // 2) * x3 - one(T))^2 +
               T(3 // 2) * (x2 + T(1 // 3) * x3 - T(1 // 2))^2 +
               (x3 - T(3 // 4))^2 + T(1 // 4) * (x3 - T(3 // 4))^4
    end
end

# Separable exponential fit fixture for Check 1:
# r_i(y, z) = y_1 + y_2 exp(-z_1 t_i) + y_3 exp(-z_2 t_i) - d_i, m = 21 on [0, 2].
const T_VARPRO_21 = SVector{21, Float64}(range(0.0, 2.0; length = 21))
const X_VARPRO_TRUE = SVector{5, Float64}(0.5, 1.5, -1.0, 1.0, 2.0)
const D_VARPRO_21 = SVector{21, Float64}(
    ntuple(i -> 0.5 + 1.5 * exp(-1.0 * T_VARPRO_21[i]) - 1.0 * exp(-2.0 * T_VARPRO_21[i]),
    Val(21))
)

function r_exp5(x, p)
    T = eltype(x)
    y1, y2, y3, z1, z2 = x[1], x[2], x[3], x[4], x[5]
    return SVector{21, T}(ntuple(Val(21)) do i
        ti = T(T_VARPRO_21[i])
        di = T(D_VARPRO_21[i])
        y1 + y2 * exp(-z1 * ti) + y3 * exp(-z2 * ti) - di
    end)
end

# Compact 6-residual separable least-squares fixture (m = 6, n = 3: y = (x1, x2), z = (x3)).
# `p === :noisy` selects noisy target data (nonzero optimal residual); otherwise exact target data.
const T_LS6 = SVector{6, Float64}(0.0, 0.4, 0.8, 1.2, 1.6, 2.0)
const D_LS6_EXACT = SVector{6, Float64}(ntuple(i -> 1.2 + 0.8 * exp(-1.5 * T_LS6[i]), Val(6)))
const D_LS6_NOISY = D_LS6_EXACT + SVector{6, Float64}(0.15, -0.10, 0.08, -0.12, 0.05, -0.06)

function r_ls6(x, p)
    T = eltype(x)
    d = p === :noisy ? D_LS6_NOISY : D_LS6_EXACT
    return SVector{6, T}(ntuple(i -> x[1] + x[2] * exp(-x[3] * T(T_LS6[i])) - T(d[i]), Val(6)))
end

function r_ls6!(r::Array, x::Array, p)
    T = eltype(x)
    d = p === :noisy ? D_LS6_NOISY : D_LS6_EXACT
    @inbounds for i in 1:6
        r[i] = x[1] + x[2] * exp(-x[3] * T(T_LS6[i])) - T(d[i])
    end
    return r
end

# Singular inner block fixtures for Check 4:
# `p === :dup` gives duplicate columns in J_yy (x1 + x2 = x3); otherwise a zero second column in J_yy.
function f_singular_inner(x, p)
    T = eltype(x)
    if p === :dup
        return SVector{3, T}(
            x[1] + x[2] - x[3],
            2 * (x[1] + x[2] - x[3]),
            x[3] + x[1] - 3 * one(T)
        )
    else
        return SVector{3, T}(
            2 * x[1] - x[3],
            zero(T) * x[2],
            x[3] + x[1] - 3 * one(T)
        )
    end
end

function f_singular_inner!(F::Array, x::Array, p)
    T = eltype(x)
    F[1] = 2 * x[1] - x[3]
    F[2] = zero(T)
    F[3] = x[3] + x[1] - 3 * one(T)
    return F
end

function r_vp_dead(x, p)
    T = eltype(x)
    return SVector{4, T}(
        x[1] + zero(T) * x[2] + x[3] - 3 * one(T),
        2 * x[1] + zero(T) * x[2] - x[3],
        x[1] + zero(T) * x[2] + 2 * x[3] - 5 * one(T),
        3 * x[1] + zero(T) * x[2] + x[3] - 5 * one(T)
    )
end

function r_vp_dead!(r::Array, x::Array, p)
    T = eltype(x)
    @inbounds begin
        r[1] = x[1] + zero(T) * x[2] + x[3] - 3 * one(T)
        r[2] = 2 * x[1] + zero(T) * x[2] - x[3]
        r[3] = x[1] + zero(T) * x[2] + 2 * x[3] - 5 * one(T)
        r[4] = 3 * x[1] + zero(T) * x[2] + x[3] - 5 * one(T)
    end
    return r
end

const T_VP_NL4 = SVector{4, Float64}(0.0, 0.5, 1.0, 1.5)
const Y_VP_NL4 = SVector{4, Float64}(ntuple(i -> 1.5^3 * exp(-0.8 * T_VP_NL4[i]), Val(4)))

function r_vp_nl(x, p)
    T = eltype(x)
    return SVector{4, T}(
        ntuple(i -> x[1]^3 * exp(-x[2] * T(T_VP_NL4[i])) - T(Y_VP_NL4[i]), Val(4))
    )
end

function r_vp_nl!(r::Array, x::Array, p)
    T = eltype(x)
    @inbounds for i in 1:4
        r[i] = x[1]^3 * exp(-x[2] * T(T_VP_NL4[i])) - T(Y_VP_NL4[i])
    end
    return r
end

# Zero-residual fit `r_i = y + 0.3 y³ + z t_i - d_i` with root (y, z) = (1.5, 0.7): nonlinear in y,
# with ∂r/∂y = 1 at y = 0, so one linear solve from y = 0 misses y*(z) without a rank-deficient Φ.
const T_VP_CUB5 = SVector{5, Float64}(0.0, 0.5, 1.0, 1.5, 2.0)
const D_VP_CUB5 = SVector{5, Float64}(ntuple(i -> 1.5 + 0.3 * 1.5^3 + 0.7 * T_VP_CUB5[i], Val(5)))

function r_vp_cub(x, p)
    T = eltype(x)
    return SVector{5, T}(ntuple(
        i -> x[1] + T(3 // 10) * x[1]^3 + x[2] * T(T_VP_CUB5[i]) - T(D_VP_CUB5[i]), Val(5)))
end

function r_vp_cub!(r::Array, x::Array, p)
    T = eltype(x)
    @inbounds for i in 1:5
        r[i] = x[1] + T(3 // 10) * x[1]^3 + x[2] * T(T_VP_CUB5[i]) - T(D_VP_CUB5[i])
    end
    return r
end

# Holomorphic complex fixture
function f_cplx_elim(x, p)
    T = eltype(x)
    return SVector{3, T}(
        T(2 + im) * x[1] + T(1 // 2) * x[2] - x[3]^2 - T(1 + im),
        T(1 // 3) * x[1] + T(3 - im) * x[2] + x[3] - T(2 - im),
        x[3]^2 + x[1] + x[2] - T(3 + 2im)
    )
end

function j_cplx_elim(x, p)
    T = eltype(x)
    return SMatrix{3, 3, T, 9}(
        T(2 + im), T(1 // 3), one(T),
        T(1 // 2), T(3 - im), one(T),
        -2 * x[3], one(T), 2 * x[3]
    )
end

@testset "BlockEliminated and VariableProjection construction, validation, and Adapt" begin
    @test Base.isexported(GS, :BlockEliminated)
    @test Base.isexported(GS, :VariableProjection)
    @test BlockEliminated <: AbstractNonlinearProblem
    @test VariableProjection <: AbstractNonlinearProblem

    prob_nl = NonlinearProblem(f_elim)
    elim_nl = BlockEliminated(prob_nl, (1, 2))
    @test elim_nl.prob === prob_nl
    @test elim_nl.inner == (1, 2)
    @test elim_nl.outer === nothing
    @test elim_nl.inner_eqs == (1, 2)
    @test elim_nl.outer_eqs === nothing
    @test elim_nl.inner_method isa Newton
    @test elim_nl.inner_method.linsolve isa SVDFactorization
    @test elim_nl.linear_inner === false
    @test elim_nl.inner_options === nothing
    @test propertynames(elim_nl) == (
        :prob, :inner, :outer, :inner_eqs, :outer_eqs,
        :inner_method, :linear_inner, :inner_options)
    @test isbits(elim_nl)

    elim_explicit = BlockEliminated(
        prob_nl, (1, 2);
        outer = (3, 4),
        inner_eqs = (2, 3),
        outer_eqs = (1, 4),
        linear_inner = true,
        inner_options = Options(Float64; f_abstol = 1e-10)
    )
    @test elim_explicit.outer == (3, 4)
    @test elim_explicit.inner_eqs == (2, 3)
    @test elim_explicit.outer_eqs == (1, 4)
    @test elim_explicit.linear_inner === true
    @test elim_explicit.inner_options isa Options{Float64}
    @test isbits(elim_explicit)

    prob_stat = StationarityProblem(action_elim)
    elim_stat = BlockEliminated(prob_stat, (1, 2); outer = (3,))
    @test elim_stat.prob === prob_stat
    @test isbits(elim_stat)

    prob_ls = LeastSquaresProblem(r_ls6, 6)
    vp = VariableProjection(prob_ls, (1, 2))
    @test vp.prob === prob_ls
    @test vp.inner == (1, 2)
    @test vp.outer === nothing
    @test vp.linsolve isa SVDFactorization
    @test vp.jacobian_mode === :kaufman
    @test vp.linear_inner === true
    @test vp.inner_method isa Newton
    @test vp.inner_options === nothing
    @test propertynames(vp) == (
        :prob, :inner, :outer, :linsolve, :jacobian_mode,
        :linear_inner, :inner_method, :inner_options, :inner_regularization)
    @test isbits(vp)

    # BlockEliminated on LeastSquaresProblem forwards to VariableProjection
    vp_fwd = BlockEliminated(prob_ls, (1, 2); outer = (3,), jacobian_mode = :golub_pereyra)
    @test vp_fwd isa VariableProjection
    @test vp_fwd.outer == (3,)
    @test vp_fwd.jacobian_mode === :golub_pereyra
    @test isbits(vp_fwd)

    # Partition and option validation at construction time
    @test_throws ArgumentError BlockEliminated(prob_nl, ())
    @test_throws ArgumentError BlockEliminated(prob_nl, Int[])
    @test_throws ArgumentError BlockEliminated(prob_nl, 1:0)
    @test_throws ArgumentError BlockEliminated(prob_nl, (0, 1))
    @test_throws ArgumentError BlockEliminated(prob_nl, (-1, 2))
    @test_throws ArgumentError BlockEliminated(prob_nl, (1, 1))
    @test_throws ArgumentError BlockEliminated(prob_nl, (1, 2); outer = ())
    @test_throws ArgumentError BlockEliminated(prob_nl, (1, 2); outer = (3, 3))
    @test_throws ArgumentError BlockEliminated(prob_nl, (1, 2); outer = (2, 3))
    @test_throws ArgumentError BlockEliminated(prob_nl, (1, 2); outer = (4, 5))
    @test_throws ArgumentError BlockEliminated(prob_nl, (1, 2); inner_eqs = (1,))
    @test_throws ArgumentError BlockEliminated(prob_nl, (1, 2); inner_eqs = (1, 1))
    @test_throws ArgumentError BlockEliminated(
        prob_nl, (1, 2); outer = (3, 4), inner_eqs = (1, 2), outer_eqs = (2, 3))
    @test_throws ArgumentError BlockEliminated(
        prob_nl, (1, 2); outer = (3, 4), inner_eqs = (1, 2), outer_eqs = (3,))
    @test_throws ArgumentError BlockEliminated(
        prob_nl, (1, 2); outer = (3, 4), inner_eqs = (1, 5))
    @test_throws ArgumentError BlockEliminated(prob_nl, (1, 2); inner_options = :invalid)

    @test_throws ArgumentError VariableProjection(prob_ls, ())
    @test_throws ArgumentError VariableProjection(prob_ls, (1, 1))
    @test_throws ArgumentError VariableProjection(prob_ls, (1, 2); outer = (2, 3))
    @test_throws ArgumentError VariableProjection(prob_ls, (1, 2); outer = (4,))
    @test_throws ArgumentError VariableProjection(prob_ls, (1, 2); jacobian_mode = :invalid)
    @test_throws ArgumentError VariableProjection(prob_ls, (1, 2); inner_options = :invalid)

    # Solve-time validation when x₀ length is incompatible with partition or non-vector
    @test_throws ArgumentError solve(elim_nl, SVector(1.0, 2.0), Newton())
    @test_throws ArgumentError solve(elim_explicit, SVector(1.0, 2.0, 3.0), Newton())
    @test_throws ArgumentError solve(
        BlockEliminated(prob_nl, (1, 5)), SVector(1.0, 2.0, 3.0, 4.0), Newton())
    @test_throws ArgumentError solve(elim_nl, 1.0, Newton())
    @test_throws ArgumentError solve(elim_nl, zeros(2, 2), Newton())
    @test_throws ArgumentError prepare_ad(AutoForwardDiff(), elim_nl, nothing, 1.0, 0.2)
    @test_throws ArgumentError prepare_ad(
        AutoForwardDiff(), elim_nl, zeros(2), zeros(2, 2), 0.2)
    @test_throws ArgumentError prepare_ad(AutoForwardDiff(), vp, nothing, 1.0, :noisy)
    @test_throws ArgumentError prepare_ad(
        AutoForwardDiff(), vp, zeros(6), zeros(2, 2), :noisy)

    # Dual-type rejection in init, solve, and solve!
    d1 = ForwardDiff.Dual{Nothing}(1.0, 1.0)
    x0_dual4 = SVector(d1, d1, d1, d1)
    x0_dual3 = SVector(d1, d1, d1)
    @test_throws ArgumentError init(elim_nl, x0_dual4, Newton(), 0.2)
    @test_throws ArgumentError init(elim_nl, SVector(0.2, 0.4, 0.5, 0.6), Newton(), d1)
    @test_throws ArgumentError init(vp, x0_dual3, GaussNewton())
    @test_throws ArgumentError init(vp, SVector(1.0, 0.5, 1.2), GaussNewton(), d1)

    elim_stat_v = BlockEliminated(prob_stat, (1, 2); outer = (3,))
    @test_throws ArgumentError init(
        elim_stat_v, SVector(0.2, 0.8, 0.25), Newton(); b = x0_dual3)
    @test_throws ArgumentError solve(
        elim_stat_v, SVector(0.2, 0.8, 0.25), Newton(); b = x0_dual3)
    solver_stat_v = init(elim_stat_v, SVector(0.2, 0.8, 0.25), Newton())
    @test_throws ArgumentError solve!(solver_stat_v; b = x0_dual3)

    # StationarityProblem E/U index validation and datum b length validation in R1 and R3
    prob_stat_bad_r1 = StationarityProblem(action_elim; U = (1, 2), E = (1, 4))
    elim_stat_bad_r1 = BlockEliminated(prob_stat_bad_r1, (1,); outer = (2,))
    @test_throws ArgumentError init(elim_stat_bad_r1, SVector(0.2, 0.8, 0.25), Newton())
    @test_throws ArgumentError solve(elim_stat_bad_r1, SVector(0.2, 0.8, 0.25), Newton())

    prob_stat_bad_r3 = StationarityProblem(action_elim; U = [1, 2], E = [1, 4])
    elim_stat_bad_r3 = BlockEliminated(prob_stat_bad_r3, [1]; outer = [2])
    @test_throws ArgumentError init(elim_stat_bad_r3, [0.2, 0.8, 0.25], Newton())
    @test_throws ArgumentError solve(elim_stat_bad_r3, [0.2, 0.8, 0.25], Newton())

    elim_stat_r3 = BlockEliminated(prob_stat, [1, 2]; outer = [3])
    @test_throws ArgumentError init(
        elim_stat_v, SVector(0.2, 0.8, 0.25), Newton(); b = [1.0, 2.0])
    @test_throws ArgumentError solve(
        elim_stat_v, SVector(0.2, 0.8, 0.25), Newton(); b = [1.0, 2.0])
    @test_throws ArgumentError init(
        elim_stat_r3, [0.2, 0.8, 0.25], Newton(); b = [1.0, 2.0])
    @test_throws ArgumentError solve(
        elim_stat_r3, [0.2, 0.8, 0.25], Newton(); b = [1.0, 2.0])

    # Adapt to Float32
    shift = 2.0
    prob_cap = NonlinearProblem((x, p) -> SVector(x[1] - shift, x[2] - shift))
    elim_cap = BlockEliminated(
        prob_cap, (1,); outer = (2,), inner_options = Options(Float64; f_abstol = 1e-5))
    elim_f32 = Adapt.adapt(ToReal{Float32}(), elim_cap)
    @test elim_f32 isa BlockEliminated
    @test elim_f32.inner_options isa Options{Float32}
    @test eltype(elim_f32.prob.F(SVector(1.0f0, 2.0f0), nothing)) === Float32

    ls_cap = LeastSquaresProblem((x, p) -> SVector(x[1] - shift, x[2] - shift, x[1] + x[2]), 3)
    vp_cap = VariableProjection(
        ls_cap, (1,); outer = (2,), inner_options = Options(Float64; f_abstol = 1e-5))
    vp_f32 = Adapt.adapt(ToReal{Float32}(), vp_cap)
    @test vp_f32 isa VariableProjection
    @test vp_f32.inner_options isa Options{Float32}
    @test eltype(vp_f32.prob.F(SVector(1.0f0, 2.0f0), nothing)) === Float32
end

# Constructors called from a runtime context: `@inferred` on a literal keyword value would see a
# constant, so the indices, the inner method and each choice reach the constructor as arguments
# of a function. `be_true` passes the constant `linear_inner = true` beside runtime indices.
be_default(prob, inner, outer, m) = BlockEliminated(prob, inner; outer, inner_method = m)
be_linear(prob, inner, outer, li) = BlockEliminated(prob, inner; outer, linear_inner = li)
be_true(prob, inner, outer) = BlockEliminated(prob, inner; outer, linear_inner = true)
vp_default(prob, inner, outer, m) = VariableProjection(prob, inner; outer, inner_method = m)
function vp_choice(prob, inner, outer, jm, li)
    return VariableProjection(prob, inner; outer, jacobian_mode = jm, linear_inner = li)
end
function be_ls_choice(prob, inner, outer, jm, li)
    return BlockEliminated(prob, inner; outer, jacobian_mode = jm, linear_inner = li)
end

@testset "The constructors infer a concrete type from runtime arguments" begin
    prob_nl = NonlinearProblem(f_elim)
    prob_ls = LeastSquaresProblem(r_ls6, 6)
    newton_qr = Newton(; linsolve = QRFactorization())

    # The defaults, with runtime index tuples or vectors and a runtime inner method.
    for m in (Newton(; linsolve = SVDFactorization()), newton_qr), vec in (false, true)

        idx(t) = vec ? collect(t) : t
        be = @inferred be_default(prob_nl, idx((1, 2)), idx((3, 4)), m)
        @test be.linear_inner === false
        @test be.inner_method === m
        @test typeof(be) ===
              typeof(BlockEliminated(prob_nl, idx((1, 2)); outer = idx((3, 4)),
            inner_method = m, linear_inner = false))
        ref = VariableProjection(prob_ls, idx((1, 2)); outer = idx((3,)), inner_method = m,
            jacobian_mode = :kaufman, linear_inner = true)
        for ctor in (vp_default, be_default)
            vp = @inferred ctor(prob_ls, idx((1, 2)), idx((3,)), m)
            @test vp.jacobian_mode === :kaufman
            @test vp.linear_inner === true
            @test typeof(vp) === typeof(ref)
        end
    end

    # The `Val` form of each choice gives the type of its `Bool` or `Symbol` form.
    for li in (false, true)
        be = @inferred be_linear(prob_nl, (1, 2), (3, 4), Val(li))
        @test be.linear_inner === li
        @test typeof(be) ===
              typeof(BlockEliminated(prob_nl, (1, 2); outer = (3, 4), linear_inner = li))
        @test be_linear(prob_nl, (1, 2), (3, 4), li) === be
    end
    be = @inferred be_true(prob_nl, (1, 2), (3, 4))
    @test be.linear_inner === true
    for jm in (:kaufman, :golub_pereyra), li in (false, true)

        ref = VariableProjection(prob_ls, (1, 2); outer = (3,), jacobian_mode = jm,
            linear_inner = li)
        for ctor in (vp_choice, be_ls_choice)
            vp = @inferred ctor(prob_ls, (1, 2), (3,), Val(jm), Val(li))
            @test vp.jacobian_mode === jm
            @test vp.linear_inner === li
            @test typeof(vp) === typeof(ref)
            @test ctor(prob_ls, (1, 2), (3,), jm, li) === vp
            @test ctor(prob_ls, (1, 2), (3,), Val(jm), li) === vp
            @test ctor(prob_ls, (1, 2), (3,), jm, Val(li)) === vp
        end
    end

    # An invalid choice raises the same error as a `Symbol` and as a `Val`.
    # A value of another type raises a `TypeError`, from the keyword or from the `Val`.
    msg = "VariableProjection requires jacobian_mode ∈ (:kaufman, :golub_pereyra), got :foo"
    kw_bool = r"^TypeError: in keyword argument linear_inner, expected Union\{Bool, Val\}"
    kw_symbol = r"^TypeError: in keyword argument jacobian_mode, expected Union\{Symbol, Val\}"
    for ctor in (VariableProjection, BlockEliminated)
        @test_throws ArgumentError(msg) ctor(prob_ls, (1, 2); jacobian_mode = :foo)
        @test_throws ArgumentError(msg) ctor(prob_ls, (1, 2); jacobian_mode = Val(:foo))
        @test_throws r"^TypeError: in typeassert, expected Symbol" ctor(
            prob_ls, (1, 2); jacobian_mode = Val(1))
        @test_throws kw_symbol ctor(prob_ls, (1, 2); jacobian_mode = "kaufman")
        @test_throws r"^TypeError: " ctor(
            prob_ls, (1, 2); linear_inner = Val(1))
        @test_throws kw_bool ctor(prob_ls, (1, 2); linear_inner = 1)
    end
    @test_throws r"^TypeError: " BlockEliminated(
        prob_nl, (1, 2); linear_inner = Val(:yes))
    @test_throws kw_bool BlockEliminated(prob_nl, (1, 2); linear_inner = 1)
end

# The inner options keep their stopping norm wherever the package rebuilds them.
@testset "the inner options keep their norm" begin
    shift = 2.0
    prob_cap = NonlinearProblem((x, p) -> SVector(x[1] - shift, x[2] - shift))
    max_opt = Options(Float64; f_abstol = 1e-5, g_tol = 1e-3, norm = MaxNorm())
    elim = BlockEliminated(prob_cap, (1,); outer = (2,), inner_options = max_opt)
    elim_f32 = Adapt.adapt(ToReal{Float32}(), elim)
    @test elim_f32.inner_options isa Options{Float32}
    @test elim_f32.inner_options.norm === MaxNorm()
    @test elim_f32.inner_options.f_abstol === 1.0f-5
    @test elim_f32.inner_options.g_tol === 1.0f-3
    ls_cap = LeastSquaresProblem((x, p) -> SVector(x[1] - shift, x[2] - shift, x[1] + x[2]), 3)
    vp = VariableProjection(ls_cap, (1,); outer = (2,), inner_options = max_opt)
    @test Adapt.adapt(ToReal{Float32}(), vp).inner_options.norm === MaxNorm()
    @test Adapt.adapt(ToReal{Float32}(),
        BlockEliminated(prob_cap, (1,); outer = (2,),
            inner_options = Options(Float64))).inner_options.norm === L2Norm()

    inner = NonlinearProblem((y, c) -> y .- c)
    moments() = DepositedMoments(zeros(2), zeros(2), zeros(2), zeros(2))
    bb = BatchEliminated((F, x, m, s) -> F, inner, [SVector(0.0) for _ in 1:3],
        (m, Y, s, ps) -> m, moments();
        inner_options = Options(Float64; max_iterations = 7, g_tol = 1e-3, norm = MaxNorm()))
    options = GS._batch_inner_options(bb, 1e-6)
    @test options.norm === MaxNorm()
    @test options.f_abstol == 1e-6 && options.f_reltol == 0
    @test options.max_iterations == 7
    # the batch's inner options take the default `g_tol`, not the template's
    @test options.g_tol === sqrt(eps(Float64))
    b2 = BatchEliminated((F, x, m, s) -> F, inner, [SVector(0.0) for _ in 1:3],
        (m, Y, s, ps) -> m, moments())
    @test GS._batch_inner_options(b2, 1e-6).norm === L2Norm()
end

# The outer solve of an eliminated problem discards the iterate that the outer `finish!!` returns,
# so an outer `Newton(; best = true)` is refused, with a message that names `best`.
elim_best_f(x, p) = SVector(x[1] - x[3], x[2] - 2 * x[3], x[3] * x[3] - 4)
elim_best_f!(y, x, p) = (y .= (x[1] - x[3], x[2] - 2 * x[3], x[3] * x[3] - 4); y)
elim_best_r(x, p) = SVector(x[1] - x[3], x[2] - 2 * x[3], x[3] * x[3] - 4, x[1] * x[3] - 4)
function elim_best_r!(y, x, p)
    y .= (x[1] - x[3], x[2] - 2 * x[3], x[3] * x[3] - 4, x[1] * x[3] - 4)
    return y
end

const elim_refusal = r"^ArgumentError: BlockEliminated and VariableProjection take no outer Newton with best = true"
const batch_refusal = r"^ArgumentError: a BatchEliminated problem takes no outer Newton with best = true"

@testset "an outer Newton with best = true is refused, $route" for route in (:SVector, :Vector)
    static = route === :SVector
    x0 = static ? SVector(0.5, 0.5, 1.5) : [0.5, 0.5, 1.5]
    be = BlockEliminated(NonlinearProblem(static ? elim_best_f : elim_best_f!), (1, 2))
    m = Newton(; linsolve = SVDFactorization(), best = true)
    @test_throws elim_refusal solve(be, x0, m)
    @test_throws elim_refusal init(be, x0, m)
    vp = VariableProjection(LeastSquaresProblem(static ? elim_best_r : elim_best_r!, 4), (
        1, 2))
    @test_throws elim_refusal solve(vp, x0, GaussNewton(; linsolve = SVDFactorization(),
        best = true))
    x, st = solve(be, x0, Newton(; linsolve = SVDFactorization()))
    @test st.code == SUCCESS
    @test all(abs.(collect(x) .- [2.0, 4.0, 2.0]) .<= 1e-8)
end

@testset "a BatchEliminated outer Newton with best = true is refused" begin
    prob, E0 = GS.make_pic_elimination_problem(Float64, Float64; N_x = 8, N_p = 16)
    m = Newton(; linsolve = GMRES(; maxiter = 16), best = true)
    @test_throws batch_refusal init(prob, E0, m)
    @test_throws batch_refusal solve(prob, E0, m)
    @test init(prob, E0, Newton(; linsolve = GMRES(; maxiter = 16))) isa GS.NonlinearSolver
end

@testset "Check 1: Separable exponential fit over 100 seeded starts" begin
    prob_exp5 = LeastSquaresProblem(r_exp5, 21)
    vp_kaufman = VariableProjection(prob_exp5, 1:3; outer = 4:5, jacobian_mode = :kaufman)
    vp_gp = VariableProjection(prob_exp5, 1:3; outer = 4:5, jacobian_mode = :golub_pereyra)
    m_lm = Newton(; linsolve = SVDFactorization(), globalization = LevenbergMarquardt())
    opt = Options(
        Float64; max_iterations = 100, f_abstol = 1e-10, f_reltol = 1e-10, g_tol = 1e-10)

    rng = Xoshiro(42)
    starts = [SVector{5, Float64}(
                  10.0 * rand(rng) - 5.0,
                  10.0 * rand(rng) - 5.0,
                  10.0 * rand(rng) - 5.0,
                  0.2 + 3.3 * rand(rng),
                  0.2 + 3.3 * rand(rng)
              ) for _ in 1:100]

    n_joint = 0
    n_vp_kaufman = 0
    n_vp_gp = 0

    for x0 in starts
        x_j, st_j = solve(prob_exp5, x0, m_lm; options = opt)
        if st_j.code == SUCCESS && norm(r_exp5(x_j, nothing)) <= 1e-8
            n_joint += 1
        end

        x_vk, st_vk = solve(vp_kaufman, x0, m_lm; options = opt)
        if st_vk.code == SUCCESS && norm(r_exp5(x_vk, nothing)) <= 1e-8
            n_vp_kaufman += 1
            # Verify y*(z*) was written into x_vk[1:3] (catches MU1, MU4)
            @test norm(x_vk[SVector(1, 2, 3)] - x0[SVector(1, 2, 3)]) > 1e-3
        end

        x_vg, st_vg = solve(vp_gp, x0, m_lm; options = opt)
        if st_vg.code == SUCCESS && norm(r_exp5(x_vg, nothing)) <= 1e-8
            n_vp_gp += 1
            @test norm(x_vg[SVector(1, 2, 3)] - x0[SVector(1, 2, 3)]) > 1e-3
        end
    end

    @test n_vp_kaufman > n_joint
    @test n_vp_gp > n_joint
    @test n_vp_kaufman >= 85
    @test n_vp_gp >= 85
end

@testset "Check 2: Schur complement and reduced Jacobian vs central differences" begin
    allowscalar(false)
    x_test = SVector(0.3, -0.2, 0.6, -0.4)
    h_fd = 1e-6
    e1_2 = SVector(1.0, 0.0)
    e2_2 = SVector(0.0, 1.0)

    # 1. BlockEliminated on NonlinearProblem (linear_inner = true & false, E_y = Y & E_y != Y)
    for (prob_f, p_val, inner_eqs, outer_eqs, lin_in) in (
        (NonlinearProblem(f_elim), 0.0, (1, 2), (3, 4), true),
        (NonlinearProblem(f_elim), 0.0, (1, 2), (3, 4), false),
        (NonlinearProblem(f_elim, j_elim), 0.2, (1, 2), (3, 4), false),
        (NonlinearProblem(f_elim), 0.2, (1, 2), (3, 4), false),
        (NonlinearProblem(f_elim), 0.2, (2, 3), (1, 4), false)
    )
        elim = BlockEliminated(
            prob_f, (1, 2);
            outer = (3, 4),
            inner_eqs = inner_eqs,
            outer_eqs = outer_eqs,
            linear_inner = lin_in
        )
        S_analytic = jacobian!!(nothing, AutoForwardDiff(), elim, x_test, p_val)

        # Central difference of reduced residual wrt z = x[3:4]
        f_red_z(z) = residual!!(
            nothing, elim, SVector(x_test[1], x_test[2], z[1], z[2]), p_val)
        z0 = SVector(x_test[3], x_test[4])
        col1 = (f_red_z(z0 + h_fd * e1_2) - f_red_z(z0 - h_fd * e1_2)) / (2 * h_fd)
        col2 = (f_red_z(z0 + h_fd * e2_2) - f_red_z(z0 - h_fd * e2_2)) / (2 * h_fd)
        S_fd = hcat(col1, col2)

        @test norm(S_analytic - S_fd) <= 1e-6 * max(1.0, norm(S_fd))

        # The reduced Jacobian differs from the unreduced J_zz by O(1) (catches MU2); the
        # comparison with S_fd above fixes the sign of the J_zy J_yy^+ J_yz term
        J_full = jacobian!!(nothing, AutoForwardDiff(), prob_f, x_test, p_val)
        J_zz_raw = J_full[SVector{2, Int}(outer_eqs), SVector(3, 4)]
        @test norm(S_analytic - J_zz_raw) > 1e-2

        # jvp!! accepts both reduced-length and full-length tangent vectors v
        v_red = SVector(0.7, -0.3)
        v_full = SVector(9.0, -5.0, 0.7, -0.3)
        @test isapprox(jvp!!(nothing, AutoForwardDiff(), elim, x_test, v_red, p_val),
            S_analytic * v_red; rtol = 1e-12)
        @test isapprox(jvp!!(nothing, AutoForwardDiff(), elim, x_test, v_full, p_val),
            S_analytic * v_red; rtol = 1e-12)
    end

    # R3 Schur complement on Array (default and permuted equations) + jvp!!
    prob_r3 = NonlinearProblem(f_elim!)
    for (inner_eqs, outer_eqs) in (([1, 2], [3, 4]), ([2, 3], [1, 4]))
        elim_r3 = BlockEliminated(
            prob_r3, [1, 2];
            outer = [3, 4],
            inner_eqs = inner_eqs,
            outer_eqs = outer_eqs
        )
        x_a = Vector(x_test)
        Fz_a = zeros(2)
        Sz_a = zeros(2, 2)
        prep = prepare_ad(AutoForwardDiff(), elim_r3, Fz_a, x_a, 0.2)
        residual!!(Fz_a, prep, elim_r3, x_a, 0.2)
        jacobian!!(Sz_a, prep, elim_r3, x_a, 0.2)

        elim_r1 = BlockEliminated(
            NonlinearProblem(f_elim),
            (1, 2);
            outer = (3, 4),
            inner_eqs = Tuple(inner_eqs),
            outer_eqs = Tuple(outer_eqs)
        )
        Fz_r1 = residual!!(nothing, elim_r1, x_test, 0.2)
        Sz_r1 = jacobian!!(nothing, AutoForwardDiff(), elim_r1, x_test, 0.2)

        @test norm(Fz_a - Vector(Fz_r1)) <= 1e-10
        @test norm(Sz_a - Matrix(Sz_r1)) <= 1e-10

        Jv_a = zeros(2)
        jvp!!(Jv_a, prep, elim_r3, x_a, [0.7, -0.3], 0.2)
        @test isapprox(Jv_a, Sz_a * [0.7, -0.3]; rtol = 1e-10)
        jvp!!(Jv_a, prep, elim_r3, x_a, [9.0, -5.0, 0.7, -0.3], 0.2)
        @test isapprox(Jv_a, Sz_a * [0.7, -0.3]; rtol = 1e-10)
    end

    # Schur residual correction when F_y != 0 and R3 z_prev predictor buffer isolation
    f_schur_pred(x, _) = SVector(x[1] + x[2] - 3.0, 2.0 * x[1] + 3.0 * x[2] - 8.0)
    function f_schur_pred!(F, x, _)
        F[1] = x[1] + x[2] - 3.0
        F[2] = 2.0 * x[1] + 3.0 * x[2] - 8.0
        return F
    end
    in_opt_loose = Options(Float64; max_iterations = 1, f_abstol = 10.0, f_reltol = 10.0)
    out_opt_1step = Options(Float64; max_iterations = 1, f_abstol = 1e-12)
    elim_sp_r1 = BlockEliminated(
        NonlinearProblem(f_schur_pred), (1,);
        outer = (2,), linear_inner = false, inner_options = in_opt_loose
    )
    x_sp_r1, _ = solve(elim_sp_r1, SVector(0.0, 0.0), Newton(); options = out_opt_1step)
    @test isapprox(x_sp_r1[2], 2.0; atol = 1e-12)

    elim_sp_r3 = BlockEliminated(
        NonlinearProblem(f_schur_pred!), [1];
        outer = [2], linear_inner = false, inner_options = in_opt_loose
    )
    x_sp_r3, _ = solve(elim_sp_r3, [0.0, 0.0], Newton(); options = out_opt_1step)
    @test isapprox(x_sp_r3[2], 2.0; atol = 1e-12)

    st_sp_r3 = init_state(Newton(), elim_sp_r3, [0.0, 0.0], nothing)
    st_sp_r3 = start!!(st_sp_r3, Newton(), elim_sp_r3, [0.0, 0.0], [0.0], nothing, 1.0)
    copyto!(st_sp_r3.ws.z_prev, st_sp_r3.ws.z_curr)
    Jv_sp = zeros(1)
    jvp!!(Jv_sp, st_sp_r3.ws, elim_sp_r3, [0.0, 0.0], [0.5], nothing)
    @test st_sp_r3.ws.z_prev == st_sp_r3.ws.z_curr

    # 2. VariableProjection reduced Jacobian vs central differences (catches MU3)
    x_ls_test = SVector(1.0, 0.5, 1.2)
    z_ls0 = SVector(x_ls_test[3])
    e1_1 = SVector(1.0)

    # At zero residual (evaluating at the exact root z = 1.5 of r_ls6 with :exact), both :kaufman
    # and :golub_pereyra equal the exact derivative dr_red/dz
    prob_ls = LeastSquaresProblem(r_ls6, 6)
    x_ls_exact_z = SVector(0.0, 0.0, 1.5)
    for mode in (:kaufman, :golub_pereyra)
        vp_ex = VariableProjection(prob_ls, (1, 2); outer = (3,), jacobian_mode = mode)
        J_vp = jacobian!!(nothing, AutoForwardDiff(), vp_ex, x_ls_exact_z, :exact)
        r_red_ex(z) = residual!!(nothing, vp_ex, SVector(0.0, 0.0, z[1]), :exact)
        J_fd_ex = hcat((r_red_ex(SVector(1.5 + h_fd)) - r_red_ex(SVector(1.5 - h_fd))) /
                       (2 * h_fd))
        @test norm(J_vp - J_fd_ex) <= 1e-6 * max(1.0, norm(J_fd_ex))

        # Unprojected D(z) = J[:, Z] differs by O(1) (catches MU3a)
        x_full_ex = SVector(1.2, 0.8, 1.5)
        J_full_ex = jacobian!!(nothing, AutoForwardDiff(), prob_ls, x_full_ex, :exact)
        D_raw = J_full_ex[:, SVector(3)]
        @test norm(J_vp - D_raw) > 0.1

        # jvp!! on VariableProjection with reduced and full-length tangent vector v
        @test isapprox(
            jvp!!(nothing, AutoForwardDiff(), vp_ex, x_ls_exact_z, SVector(0.5), :exact),
            J_vp * SVector(0.5); rtol = 1e-12)
        @test isapprox(
            jvp!!(nothing, AutoForwardDiff(), vp_ex, x_ls_exact_z,
                SVector(2.0, -1.0, 0.5), :exact),
            J_vp * SVector(0.5); rtol = 1e-12)
    end

    # At nonzero residual (r_ls6 with :noisy at z = 1.2): :golub_pereyra matches central difference
    # to <= 1e-6 relative, while :kaufman omits the second-derivative term and differs by > 1e-2 (catches MU3b)
    vp_gp_n = VariableProjection(prob_ls, (1, 2); outer = (3,), jacobian_mode = :golub_pereyra)
    vp_kf_n = VariableProjection(prob_ls, (1, 2); outer = (3,), jacobian_mode = :kaufman)

    r_red_n(z) = residual!!(nothing, vp_gp_n, SVector(x_ls_test[1], x_ls_test[2], z[1]), :noisy)
    J_fd_n = hcat((r_red_n(z_ls0 + h_fd * e1_1) - r_red_n(z_ls0 - h_fd * e1_1)) /
                  (2 * h_fd))
    J_gp_n = jacobian!!(nothing, AutoForwardDiff(), vp_gp_n, x_ls_test, :noisy)
    J_kf_n = jacobian!!(nothing, AutoForwardDiff(), vp_kf_n, x_ls_test, :noisy)

    @test norm(J_gp_n - J_fd_n) <= 1e-6 * max(1.0, norm(J_fd_n))
    @test norm(J_kf_n - J_fd_n) > 1e-2

    # R3 VariableProjection reduced Jacobian on Array in both modes
    prob_ls_r3 = LeastSquaresProblem(r_ls6!, 6)
    for mode in (:kaufman, :golub_pereyra)
        vp_r3 = VariableProjection(prob_ls_r3, [1, 2]; outer = [3], jacobian_mode = mode)
        x_a = Vector(x_ls_test)
        r_a = zeros(6)
        J_a = zeros(6, 1)
        prep = prepare_ad(AutoForwardDiff(), vp_r3, r_a, x_a, :noisy)
        residual!!(r_a, prep, vp_r3, x_a, :noisy)
        jacobian!!(J_a, prep, vp_r3, x_a, :noisy)

        J_ref = mode === :golub_pereyra ? J_gp_n : J_kf_n
        @test norm(r_a - Vector(r_red_n(z_ls0))) <= 1e-12
        @test norm(J_a - Matrix(J_ref)) <= 1e-7 * max(1.0, norm(J_ref))

        Jv_vp = zeros(6)
        jvp!!(Jv_vp, prep, vp_r3, x_a, [0.5], :noisy)
        @test isapprox(Jv_vp, J_a * [0.5]; rtol = 1e-10)
        jvp!!(Jv_vp, prep, vp_r3, x_a, [2.0, -1.0, 0.5], :noisy)
        @test isapprox(Jv_vp, J_a * [0.5]; rtol = 1e-10)
    end
end

@testset "Check 3: Root equivalence in R1 and R3 ($T)" for T in REAL_ELTYPES
    allowscalar(false)
    tol = T === Float64 ? 1e-10 : 1e-4
    opt_t = Options(
        T; f_abstol = 16 * eps(T), f_reltol = 8 * eps(T),
        x_abstol = 16 * eps(T), x_reltol = 8 * eps(T)
    )
    x0 = SVector{4, T}(T(1 // 5), T(2 // 5), T(1 // 2), T(3 // 5))
    prob_j = NonlinearProblem(f_elim)
    prob_r3 = NonlinearProblem(f_elim!)

    # 1. BlockEliminated on NonlinearProblem (linear & nonlinear inner, default & permuted E_y)
    elim_cases = T === Float64 ?
                 (
        (zero(T), (1, 2), (3, 4), (false, true)),
        (T(1 // 5), (1, 2), (3, 4), (false,)),
        (T(1 // 5), (2, 3), (1, 4), (false,))
    ) : (
        (T(1 // 5), (1, 2), (3, 4), (false,)),
    )
    for (p_val, inner_eqs, outer_eqs, lin_modes) in elim_cases
        x_joint, st_joint = solve(prob_j, x0, Newton(), p_val; options = opt_t)
        @test st_joint.code == SUCCESS

        for lin_in in lin_modes
            elim = BlockEliminated(
                prob_j, (1, 2);
                outer = (3, 4),
                inner_eqs = inner_eqs,
                outer_eqs = outer_eqs,
                linear_inner = lin_in
            )
            x_elim, st_elim = solve(elim, x0, Newton(), p_val; options = opt_t)
            @test st_elim.code == SUCCESS
            @test norm(x_elim - x_joint) <= tol * max(one(T), norm(x_joint))
            @test norm(x_elim[SVector(1, 2)] - x0[SVector(1, 2)]) > T(1 // 20)

            if T === Float64
                # init and solve!
                solver = init(elim, x0, Newton(), p_val; options = opt_t)
                @test solver isa NonlinearSolver
                x_s1, st_s1 = solve!(solver)
                @test st_s1.code == SUCCESS
                @test norm(x_s1 - x_joint) <= tol * max(one(T), norm(x_joint))

                # Second solve!(solver) from converged root takes 0 outer iterations
                x_s2, st_s2 = solve!(solver)
                @test st_s2.code == SUCCESS
                @test st_s2.iterations == Int32(0)
                @test x_s2 == x_s1

                # 0-outer-iteration solve from z₀ = z* with un-eliminated y₀ != y*(z*) (catches MU4a in finish!!)
                x0_z_exact = SVector{4, T}(x0[1], x0[2], x_joint[3], x_joint[4])
                x_z0, st_z0 = solve(elim, x0_z_exact, Newton(), p_val; options = opt_t)
                @test st_z0.code == SUCCESS
                @test st_z0.iterations == Int32(0)
                @test norm(x_z0 - x_joint) <= tol * max(one(T), norm(x_joint))
                @test norm(x_z0[SVector(1, 2)] - x0_z_exact[SVector(1, 2)]) > T(1 // 20)

                # solve!! directly
                state0 = init_state(Newton(), elim, x0, p_val)
                x_s3, st_s3, _ = solve!!(state0, elim, x0, Newton(), p_val, opt_t)
                @test st_s3.code == SUCCESS
                @test norm(x_s3 - x_joint) <= tol * max(one(T), norm(x_joint))
            end

            # R3 on Array and JLArray
            elim_r3 = BlockEliminated(
                prob_r3, [1, 2];
                outer = [3, 4],
                inner_eqs = collect(inner_eqs),
                outer_eqs = collect(outer_eqs),
                linear_inner = lin_in
            )
            backends = (inner_eqs == (1, 2) && !lin_in && T === Float64) ? ARRAY_BACKENDS :
                       (Array,)
            for Arr in backends
                x0_r3 = Arr(Vector(x0))
                x_r3, st_r3 = solve(elim_r3, x0_r3, Newton(), p_val; options = opt_t)
                @test st_r3.code == SUCCESS
                @test Array(x0_r3) == Vector(x0)
                @test norm(Array(x_r3) - Vector(x_joint)) <=
                      tol * max(one(T), norm(x_joint))

                if Arr === Array && T === Float64
                    solver_r3 = init(elim_r3, x0_r3, Newton(), p_val; options = opt_t)
                    x_r3_i, st_r3_i = solve!(solver_r3)
                    @test st_r3_i.code == SUCCESS
                    @test x_r3_i === solver_r3.x
                    @test norm(Array(x_r3_i) - Vector(x_joint)) <=
                          tol * max(one(T), norm(x_joint))
                end
            end
        end
    end

    if T === Float64
        # 2. BlockEliminated on StationarityProblem (with and without datum b, plus solve!(solver; b = ...))
        prob_stat = StationarityProblem(action_elim)
        x0_stat = SVector{3, T}(T(1 // 5), T(4 // 5), T(1 // 4))
        b_vec = SVector{3, T}(T(1 // 10), -T(1 // 5), T(3 // 10))
        elim_stat = BlockEliminated(prob_stat, (1, 2); outer = (3,))
        elim_stat_r3 = BlockEliminated(prob_stat, [1, 2]; outer = [3])
        solver_stat = init(elim_stat, x0_stat, Newton(); options = opt_t)
        solver_stat_r3 = init(elim_stat_r3, Vector(x0_stat), Newton(); options = opt_t)

        for b_val in (nothing, b_vec)
            x_st_joint, st_st_joint = solve(
                prob_stat, x0_stat, Newton(); b = b_val, options = opt_t)
            @test st_st_joint.code == SUCCESS
            x_st_elim, st_st_elim = solve(
                elim_stat, x0_stat, Newton(); b = b_val, options = opt_t)
            @test st_st_elim.code == SUCCESS
            @test norm(x_st_elim - x_st_joint) <= tol * max(one(T), norm(x_st_joint))

            x_st_s, st_st_s = solve!(solver_stat, x0_stat, nothing; b = b_val)
            @test st_st_s.code == SUCCESS
            @test norm(x_st_s - x_st_joint) <= tol * max(one(T), norm(x_st_joint))

            b_r3 = b_val === nothing ? nothing : Vector(b_vec)
            x_st_r3, st_st_r3 = solve!(solver_stat_r3, Vector(x0_stat), nothing; b = b_r3)
            @test st_st_r3.code == SUCCESS
            @test norm(x_st_r3 - Vector(x_st_joint)) <= tol * max(one(T), norm(x_st_joint))
        end

        # Implicit differentiation through solve on BlockEliminated (R1 and R3)
        elim_imp_r1 = BlockEliminated(prob_j, (1, 2); outer = (3, 4))
        elim_imp_r3 = BlockEliminated(prob_r3, [1, 2]; outer = [3, 4])
        dx_dp_joint = ForwardDiff.derivative(
            p -> solve(prob_j, x0, Newton(), p; options = opt_t)[1], 0.2)
        dx_dp_r1 = ForwardDiff.derivative(
            p -> solve(elim_imp_r1, x0, Newton(), p; options = opt_t)[1], 0.2)
        dx_dp_r3 = ForwardDiff.derivative(
            p -> solve(elim_imp_r3, Vector(x0), Newton(), p; options = opt_t)[1], 0.2)
        @test isapprox(dx_dp_r1, dx_dp_joint; rtol = 1e-8)
        @test isapprox(dx_dp_r3, Vector(dx_dp_joint); rtol = 1e-8)
    end

    # 3. VariableProjection on LeastSquaresProblem (exact zero-residual and noisy nonzero-residual)
    x0_ls = SVector{3, T}(T(1 // 2), T(1 // 2), T(6 // 5))
    m_ls = Newton(; linsolve = SVDFactorization(), globalization = LevenbergMarquardt())
    prob_ls = LeastSquaresProblem(r_ls6, 6)
    prob_ls_r3 = LeastSquaresProblem(r_ls6!, 6)
    ls_tags = T === Float64 ? (:exact, :noisy) : (:exact,)
    for tag in ls_tags
        x_ls_joint, st_ls_joint = solve(prob_ls, x0_ls, m_ls, tag; options = opt_t)
        @test st_ls_joint.code == SUCCESS

        lin_modes_vp = (T === Float64 && tag === :noisy) ? (true, false) : (true,)
        vp_modes = T === Float64 ? (:kaufman, :golub_pereyra) : (:kaufman,)
        for mode in vp_modes, lin_in in lin_modes_vp

            vp = VariableProjection(
                prob_ls, (1, 2); outer = (3,), jacobian_mode = mode, linear_inner = lin_in)
            x_vp, st_vp = solve(vp, x0_ls, m_ls, tag; options = opt_t)
            @test st_vp.code == SUCCESS
            tol_ls = tag === :noisy ? (T === Float64 ? T(1e-7) : T(5e-3)) : tol
            @test norm(x_vp - x_ls_joint) <= tol_ls * max(one(T), norm(x_ls_joint))
        end

        if T === Float64
            for mode in (:kaufman, :golub_pereyra)
                vp_r3 = VariableProjection(
                    prob_ls_r3, [1, 2]; outer = [3], jacobian_mode = mode)
                if tag === :exact
                    x_vp_r3, st_vp_r3 = solve(
                        vp_r3, Vector(x0_ls), m_ls, tag; options = opt_t)
                    @test st_vp_r3.code == SUCCESS
                    @test st_vp_r3.step_failures == 0
                    @test norm(x_vp_r3 - Vector(x_ls_joint)) <=
                          tol * max(one(T), norm(x_ls_joint))
                else
                    # at a nonzero residual the stationarity test sits at the noise floor of the
                    # reduced residual, so a start may end `STALLED`: assert a rate over 40 seeded
                    # starts within 1e-3 relative of `x0_ls`, and the distance of each `SUCCESS`
                    rng = Xoshiro(71)
                    n_success = 0
                    for _ in 1:40
                        x0_k = Vector(x0_ls) .* (1 .+ 1e-3 .* (2 .* rand(rng, 3) .- 1))
                        x_k, st_k = solve(vp_r3, x0_k, m_ls, tag; options = opt_t)
                        st_k.code == SUCCESS || continue
                        n_success += 1
                        @test norm(x_k - Vector(x_ls_joint)) <=
                              T(1e-7) * max(one(T), norm(x_ls_joint))
                    end
                    @test n_success >= 30
                end
            end
        end
    end
end

@testset "Holomorphic Complex root equivalence and Schur complement" begin
    T = ComplexF64
    R = real(T)
    tol = R(1e-10)
    opt_c = Options(T; f_abstol = 16 * eps(R), f_reltol = 8 * eps(R), g_tol = 16 * eps(R))
    prob_c = NonlinearProblem(f_cplx_elim, j_cplx_elim)
    x0_c = SVector{3, T}(T(0.5 + 0.2im), T(0.6 - 0.1im), T(1.2 + 0.4im))
    x_jc, st_jc = solve(prob_c, x0_c, Newton(); options = opt_c)
    @test st_jc.code == SUCCESS

    for lin_in in (true, false)
        elim_c = BlockEliminated(prob_c, (1, 2); outer = (3,), linear_inner = lin_in)
        x_ec, st_ec = solve(elim_c, x0_c, Newton(); options = opt_c)
        @test st_ec.code == SUCCESS
        @test norm(x_ec - x_jc) <= tol * max(one(R), norm(x_jc))
    end
end

@testset "Inner/outer contract: adaptive tolerance, 0-step warm start, and un-started step!!" begin
    # 1. Un-started step!! returns NONFINITE because init_state sets fnorm_z_prev = NaN (catches MU7)
    prob_nl = NonlinearProblem(f_elim)
    elim_nl = BlockEliminated(prob_nl, (1, 2); outer = (3, 4))
    x0 = SVector(0.2, 0.4, 0.5, 0.6)
    Fx0 = residual!!(nothing, elim_nl, x0, 0.2)

    st_r1 = init_state(Newton(), elim_nl, x0, 0.2)
    @test isnan(st_r1.fnorm_z_prev)
    @test all(isnan, st_r1.y_warm)
    x_un, Fx_un, _, info_un = step!!(st_r1, Newton(), elim_nl, x0, Fx0, 0.2)
    @test info_un.code == NONFINITE
    @test x_un == x0
    @test Fx_un == Fx0

    # After finish!!, fnorm_z_prev is reset to NaN so a subsequent step!! also returns NONFINITE
    st_started = start!!(st_r1, Newton(), elim_nl, x0, Fx0, 0.2, rnorm(Fx0))
    @test isfinite(st_started.fnorm_z_prev)
    @test all(isfinite, st_started.y_warm)
    _, _, st_finished = finish!!(
        st_started, Newton(), elim_nl, x0, Fx0,
        SolverStatus{Float64}(SUCCESS, Int32(1), 0.0, 0.0, Int32(0), false, false)
    )
    @test isnan(st_finished.fnorm_z_prev)
    _, _, _, info_after = step!!(st_finished, Newton(), elim_nl, x0, Fx0, 0.2)
    @test info_after.code == NONFINITE

    # Same un-started and post-finish!! check in R3
    prob_r3 = NonlinearProblem(f_elim!)
    elim_r3 = BlockEliminated(prob_r3, [1, 2]; outer = [3, 4])
    x0_r3 = Vector(x0)
    Fx0_r3 = zeros(2)
    st_r3 = init_state(Newton(), elim_r3, x0_r3, 0.2)
    @test isnan(st_r3.ws.fnorm_z_prev)
    @test all(isnan, st_r3.ws.y_warm)
    _, _, _, info_un_r3 = step!!(st_r3, Newton(), elim_r3, copy(x0_r3), copy(Fx0_r3), 0.2)
    @test info_un_r3.code == NONFINITE

    # 2. Adaptive inner tolerance scales as 0.5 * g2_prev^2 when inner_options === nothing at O(1) outer residual (catches MU4a)
    τ_at_o1, _ = GS._inner_tol_r1(nothing, Float64, 1.0, 0.8)
    @test isapprox(τ_at_o1, 0.5 * 0.8^2; rtol = 1e-12)
    τ_at_start, _ = GS._inner_tol_r1(nothing, Float64, 1.0, NaN)
    @test isapprox(τ_at_start, 10 * eps(Float64); rtol = 1e-12)

    _, _, _, _, iters_first_step = GS._eliminate_r1(
        elim_nl, st_r1.inner_state, SVector(0.2, 0.4), SVector(0.5, 0.6),
        0.2, 0.8, SVector(1, 2), SVector(3, 4), SVector(1, 2), SVector(3, 4)
    )
    _, _, _, _, iters_tight = GS._eliminate_r1(
        elim_nl, st_r1.inner_state, SVector(0.2, 0.4), SVector(0.5, 0.6),
        0.2, 1e-8, SVector(1, 2), SVector(3, 4), SVector(1, 2), SVector(3, 4)
    )
    @test iters_first_step <= 2
    @test iters_first_step < iters_tight

    # 3. Adaptive inner tolerance tightens as 0.5 * g2_prev^2 even when inner_options has a loose cap (catches MU4b)
    elim_loose = BlockEliminated(
        prob_nl, (1, 2);
        outer = (3, 4),
        linear_inner = false,
        inner_options = Options(Float64; f_abstol = 1e-1, f_reltol = 1e-1)
    )
    x_joint, _ = solve(prob_nl, x0, Newton(), 0.2)
    x_loose, st_loose = solve(elim_loose, x0, Newton(), 0.2)
    @test st_loose.code == SUCCESS
    @test norm(x_loose - x_joint) <= 1e-11
    @test norm(f_elim(x_loose, 0.2)) <= 1e-11

    elim_loose_r3 = BlockEliminated(
        prob_r3, [1, 2];
        outer = [3, 4],
        linear_inner = false,
        inner_options = Options(Float64; f_abstol = 1e-1, f_reltol = 1e-1)
    )
    x_loose_r3, st_loose_r3 = solve(elim_loose_r3, Vector(x0), Newton(), 0.2)
    @test st_loose_r3.code == SUCCESS
    @test norm(x_loose_r3 - Vector(x_joint)) <= 1e-11

    # 4. VariableProjection with linear_inner = false: adaptive tolerance, step_failures on non-convergence, and inner_method
    prob_vp_nl_r1 = LeastSquaresProblem(r_vp_nl, 4)
    prob_vp_nl_r3 = LeastSquaresProblem(r_vp_nl!, 4)
    m_gn_svd = GaussNewton(; linsolve = SVDFactorization())

    vp_fail_r1 = VariableProjection(
        prob_vp_nl_r1, (1,);
        outer = (2,),
        linear_inner = false,
        inner_method = Newton(; linsolve = QRFactorization()),
        inner_options = Options(
            Float64; max_iterations = 1, f_abstol = 1e-15, f_reltol = 1e-15)
    )
    _, st_vpf_r1 = solve(vp_fail_r1, SVector(10.0, 0.5), m_gn_svd; max_iterations = 2)
    @test st_vpf_r1.step_failures >= 1

    vp_fail_r3 = VariableProjection(
        prob_vp_nl_r3, [1];
        outer = [2],
        linear_inner = false,
        inner_method = Newton(; linsolve = QRFactorization()),
        inner_options = Options(
            Float64; max_iterations = 1, f_abstol = 1e-15, f_reltol = 1e-15)
    )
    _, st_vpf_r3 = solve(vp_fail_r3, [10.0, 0.5], m_gn_svd; max_iterations = 2)
    @test st_vpf_r3.step_failures >= 1

    vp_loose_r1 = VariableProjection(
        prob_vp_nl_r1, (1,);
        outer = (2,),
        linear_inner = false,
        inner_method = Newton(; linsolve = QRFactorization()),
        inner_options = Options(Float64; f_abstol = 1e-1, f_reltol = 1e-1)
    )
    x_vpl_r1, st_vpl_r1 = solve(vp_loose_r1, SVector(2.0, 0.5), m_gn_svd)
    @test st_vpl_r1.code == SUCCESS
    @test norm(x_vpl_r1 - SVector(1.5, 0.8)) <= 1e-8

    vp_loose_r3 = VariableProjection(
        prob_vp_nl_r3, [1];
        outer = [2],
        linear_inner = false,
        inner_method = Newton(; linsolve = QRFactorization()),
        inner_options = Options(Float64; f_abstol = 1e-1, f_reltol = 1e-1)
    )
    x_vpl_r3, st_vpl_r3 = solve(vp_loose_r3, [2.0, 0.5], m_gn_svd)
    @test st_vpl_r3.code == SUCCESS
    @test norm(x_vpl_r3 - [1.5, 0.8]) <= 1e-8

    # 5. 0-step warm start on repeat evaluation at the same z, and warm-start tracking (catches MU6)
    st_r3_warm = init_state(Newton(), elim_r3, copy(x0_r3), 0.2)
    st_r3_warm = start!!(st_r3_warm, Newton(), elim_r3, copy(x0_r3), copy(Fx0_r3), 0.2, 1.0)
    @test st_r3_warm.ws.last_inner_iters >= 1
    # Re-evaluating at the same z0 with y_warm == y*(z0) takes 0 inner steps:
    GS._eliminate_r3!(st_r3_warm.ws, elim_r3, st_r3_warm.ws.z_curr, 0.2)
    @test st_r3_warm.ws.last_inner_iters == 0

    # In R1, a repeat call to _eliminate_r1 from y_warm = y*(z0) at z0 also takes 0 inner steps:
    _, _, _, _, iters_r1_repeat = GS._eliminate_r1(
        elim_nl, st_started.inner_state, st_started.y_warm, st_started.z_curr,
        0.2, st_started.fnorm_z_prev, st_started.Y, st_started.Z,
        st_started.E_y, st_started.E_z
    )
    @test iters_r1_repeat == 0

    # 6. VariableProjection delegates Dual solve_implicit to LeastSquaresProblem ArgumentError
    d_tag = ForwardDiff.Dual{Nothing}(0.2, 1.0)
    @test_throws ArgumentError solve(vp_loose_r1, SVector(2.0, 0.5), m_gn_svd, d_tag)
    @test_throws ArgumentError solve(vp_loose_r3, [2.0, 0.5], m_gn_svd, d_tag)
    v_full = SVector(0.1, 0.2, 0.3, 0.4)
    @test jvp!!(nothing, nothing, elim_nl, x0, v_full, 0.2) ≈
          jvp!!(nothing, AutoForwardDiff(), elim_nl, x0, v_full[SVector(3, 4)], 0.2)
end

@testset "A step that lowers the outer residual far solves the inner equation again" begin
    # `F_y = x₁ + x₁³/4 - x₂²` and `F_z = x₂³ + x₁ - 2`. An exact line search lands near `F_z = 0`
    # in one step, where the elimination with the tolerance `½‖F_z‖²` of the step before leaves
    # `F_y` of order one.
    far(x, p) = SVector(x[1] + x[1]^3 / 4 - x[2]^2, x[2]^3 + x[1] - 2)
    far!(F, x, p) = (F[1] = x[1] + x[1]^3 / 4 - x[2]^2; F[2] = x[2]^3 + x[1] - 2; F)
    elim_s = BlockEliminated(NonlinearProblem(far), (1,))
    elim_v = BlockEliminated(NonlinearProblem(far!), [1])
    newton(g) = Newton(; globalization = g)

    # A solve that returns `SUCCESS` solves both equations.
    for T in (Float32, Float64)
        x0 = SVector{2, T}(1, 2)
        x, st = @inferred solve(elim_s, x0, newton(Bisection()))
        @test x isa SVector{2, T}
        @test st.code == SUCCESS
        @test st.step_failures == 0
        @test norm(far(x, nothing)) <= sqrt(eps(T)) * norm(far(x0, nothing))
    end
    rng = Xoshiro(1)
    for _ in 1:200
        x0 = SVector(4randn(rng), 4randn(rng))
        for (elim, x₀, gs) in (
            (elim_s, x0, (Static(), Backtracking(), StrongWolfe(), Bisection(), DogLeg())),
            (elim_v, Vector(x0), (Static(), Backtracking(), DogLeg())))
            for g in gs
                x, st = solve(elim, x₀, newton(g))
                st.code == SUCCESS || continue
                F_y, F_z = far(x, nothing)
                @test abs(F_y) <= max(2 * abs(F_z), 1e-12)
            end
        end
    end

    # After each step, `|F_y|` is at most `|F_z|` or the tolerance that `F_z` sets.
    function inner_solved(elim, x, g, nsteps)
        m = newton(g)
        st = init_state(m, elim, x, nothing)
        Fx = residual!!(x isa SVector ? nothing : zeros(1), elim, x, nothing)
        st = start!!(st, m, elim, x, Fx, nothing, rnorm(Fx))
        for _ in 1:nsteps
            x, Fx, st, info = step!!(st, m, elim, x, Fx, nothing)
            info.code == NONFINITE && break
            F_y, F_z = abs.(far(x, nothing))
            F_y <= max(1.5 * F_z, F_z^2, 1e-12) || return false
        end
        return true
    end
    @test inner_solved(elim_s, SVector(-0.28233255581559163, 2.125907015132785), Bisection(), 5)
    @test inner_solved(elim_s, SVector(0.9753946940954094, 0.08098373557276742), StrongWolfe(), 5)
    @test inner_solved(elim_s, SVector(1.9227656581799188, -0.01023272221723039), Backtracking(), 5)
    # At step 5, the elimination alone leaves `F_y = 1.8e-4` at `F_z = -9.0e-5`.
    @test inner_solved(elim_v, [4.502641641827255, -5.327495658747978], Backtracking(), 8)

    # `F_y = x₁² + 1e-3` has no root. The elimination at the start fails. The one outer step meets
    # its tolerance `½`, and the second elimination of that step fails: two step failures.
    flat(x, p) = SVector(x[1]^2 + 1e-3, x[2] - 2)
    flat!(F, x, p) = (F[1] = x[1]^2 + 1e-3; F[2] = x[2] - 2; F)
    for (elim, x0) in (
        (BlockEliminated(NonlinearProblem(flat), (1,)), SVector(0.5, 3.0)),
        (BlockEliminated(NonlinearProblem(flat!), [1]), [0.5, 3.0]))
        _, st = solve(elim, x0, Newton())
        @test st.iterations == 1
        @test st.step_failures == 2
    end
end

@testset "An inner step that does not lower the inner residual ends the inner iteration" begin
    # The inner equation `y² + 1 = 0` has no root, and its residual has the floor 1 at `y = 0`.
    # From `y = 0.3` the full Newton step `(y² + 1) / 2y` overshoots: step 1 is taken at
    # `α = 1/4` (y = -0.154), step 2 at `α = 1/16` (y = 0.053), step 3 at `α = 1/128`
    # (y = -0.020), and step 4 needs `α < 0.0016`, below the last halving `1/256`. So the
    # iteration ends at its fourth step, not at the cap of 50, and keeps `y` of step 3.
    stall(x, p) = SVector(x[1]^2 + 1, x[2] - 2)
    stall!(F, x, p) = (F[1] = x[1]^2 + 1; F[2] = x[2] - 2; F)
    y₃ = -0.0201

    e1 = BlockEliminated(NonlinearProblem(stall), (1,); outer = (2,))
    st1 = init_state(Newton(), e1, SVector(0.3, 2.0), nothing)
    _, _, _, failed1, iters1 = GS._eliminate_r1(e1, st1.inner_state, SVector(0.3),
        SVector(2.0), nothing, 1.0, SVector(1), SVector(2), SVector(1), SVector(2))
    @test iters1 == 4
    @test failed1

    e3 = BlockEliminated(NonlinearProblem(stall!), [1]; outer = [2])
    ws3 = init_state(Newton(), e3, [0.3, 2.0], nothing).ws
    ws3.y_warm .= 0.3
    ws3.fnorm_z_prev = 1.0
    GS._eliminate_r3!(ws3, e3, [2.0], nothing)
    @test ws3.last_inner_iters == 4
    @test ws3.inner_failures == 1

    v1 = VariableProjection(LeastSquaresProblem(stall, 2), (1,); outer = (2,),
        linear_inner = false)
    yv1, rv1, _, failedv1, itersv1 = GS._eliminate_vp_r1(v1, SVector(0.3), SVector(2.0),
        nothing, 1.0, SVector(1), SVector(2))
    @test itersv1 == 4
    @test failedv1
    @test isapprox(yv1[1], y₃; atol = 1e-4)
    @test rv1 == stall(SVector(yv1[1], 2.0), nothing)

    v3 = VariableProjection(LeastSquaresProblem(stall!, 2), [1]; outer = [2],
        linear_inner = false)
    wsv3 = init_state(GaussNewton(), v3, [0.3, 2.0], nothing).ws
    wsv3.y_warm .= 0.3
    wsv3.fnorm_z_prev = 1.0
    rv3 = GS._eliminate_vp_r3!(wsv3, v3, [2.0], nothing)
    @test wsv3.last_inner_iters == 4
    @test wsv3.inner_failures == 1
    @test isapprox(wsv3.y_warm[1], y₃; atol = 1e-4)
    @test rv3 == stall!(zeros(2), [wsv3.y_warm[1], 2.0], nothing)
    @test wsv3.x_buf == [wsv3.y_warm[1], 2.0]

    # Both families take the same steps on this residual. After a step it does not take,
    # `BlockEliminated` applies no Newton correction: it returns the iterate that
    # `VariableProjection` keeps, with the reduced residual evaluated there. The correction would
    # give `y₃ - (y₃² + 1) / 2y₃ ≈ 24.9`. The outer equation `z - 2 + y` makes the reduced
    # residual equal to `y`.
    y = yv1[1]
    stallz(x, p) = SVector(x[1]^2 + 1, x[2] - 2 + x[1])
    stallz!(F, x, p) = (F[1] = x[1]^2 + 1; F[2] = x[2] - 2 + x[1]; F)
    ez1 = BlockEliminated(NonlinearProblem(stallz), (1,); outer = (2,))
    stz1 = init_state(Newton(), ez1, SVector(0.3, 2.0), nothing)
    yz1, Fzz1, xz1, failedz1, _ = GS._eliminate_r1(ez1, stz1.inner_state, SVector(0.3),
        SVector(2.0), nothing, 1.0, SVector(1), SVector(2), SVector(1), SVector(2))
    @test failedz1
    @test isapprox(yz1[1], y; rtol = 8eps())
    @test xz1 == SVector(yz1[1], 2.0)
    @test isapprox(Fzz1[1], y; rtol = 8eps())

    ez3 = BlockEliminated(NonlinearProblem(stallz!), [1]; outer = [2])
    wsz3 = init_state(Newton(), ez3, [0.3, 2.0], nothing).ws
    wsz3.y_warm .= 0.3
    wsz3.fnorm_z_prev = 1.0
    Fzz3 = GS._eliminate_r3!(wsz3, ez3, [2.0], nothing)
    @test wsz3.inner_failures == 1
    @test isapprox(wsz3.y_warm[1], y; rtol = 8eps())
    @test wsz3.x_buf == [wsz3.y_warm[1], 2.0]
    @test isapprox(Fzz3[1], y; rtol = 8eps())
end

@testset "An inner step after a rank-deficient projection is taken, $route" for route in (
    :SVector, :Vector)
    # `J_yy` of the inner block `(y₁ + y₂² - z, y₁ + y₂² - z)` has rank 1, so each inner step
    # first projects `y ← J_yy⁺ J_yy y`, which changes the residual at `y`. The step starts from
    # the projected iterate and its residual, and the solve reaches `y₁ + y₂² = z = 1`. A step
    # from the residual before the projection, compared with that residual, ends the iteration
    # early and leaves `‖F‖ ≈ 0.64` for `BlockEliminated`, `‖F‖ ≈ 0.08` for `VariableProjection`
    # on the `SVector` route, and `‖r‖ ≈ 0.35` for its inner iteration alone.
    rd(x, p) = SVector(x[1] + x[2]^2 - x[3], x[1] + x[2]^2 - x[3], x[3] - 1)
    rd!(F, x, p) = (F[1] = x[1] + x[2]^2 - x[3]; F[2] = F[1]; F[3] = x[3] - 1; F)
    sv = route === :SVector
    Yi, Zi = sv ? ((1, 2), (3,)) : ([1, 2], [3])
    sol, st = solve(BlockEliminated(NonlinearProblem(sv ? rd : rd!), Yi; outer = Zi),
        sv ? SVector(-1.0, 1.5, 1.0) : [-1.0, 1.5, 1.0], Newton())
    @test st.code == SUCCESS
    @test norm(rd(sol, nothing)) ≤ 1e-10
    sol_vp, st_vp = solve(
        VariableProjection(LeastSquaresProblem(sv ? rd : rd!, 3), Yi; outer = Zi,
            linear_inner = false),
        sv ? SVector(-1.0, 1.5, 0.5) : [-1.0, 1.5, 0.5], GaussNewton())
    @test st_vp.code == SUCCESS
    @test norm(rd(sol_vp, nothing)) ≤ 1e-10
    # the inner iteration of `VariableProjection` alone, at `z = 1` from `y = (-1, 1.5)`
    if sv
        vp = VariableProjection(LeastSquaresProblem(rd, 3), Yi; outer = Zi,
            linear_inner = false)
        _, r_in, _, _, _ = GS._eliminate_vp_r1(
            vp, SVector(-1.0, 1.5), SVector(1.0), nothing,
            1.0, SVector(1, 2), SVector(3))
    else
        vp = VariableProjection(LeastSquaresProblem(rd!, 3), Yi; outer = Zi,
            linear_inner = false)
        ws = init_state(GaussNewton(), vp, [-1.0, 1.5, 1.0], nothing).ws
        ws.y_warm .= [-1.0, 1.5]
        ws.fnorm_z_prev = 1.0
        r_in = GS._eliminate_vp_r3!(ws, vp, [1.0], nothing)
    end
    @test norm(r_in) ≤ 1e-10
end

@testset "An inner step after a projection that does not lower the inner residual ends the inner iteration" begin
    # The inner block `(y₁² + 1, 2(y₁² + 1))` has no root, and its `J_yy = [2y₁ 0; 4y₁ 0]` has
    # rank 1 at every step, so every step first projects `y ← J_yy⁺ J_yy y`, which sets `y₂ = 0`.
    # The pseudo-inverse step in `y₁` is the Newton step `(y₁² + 1) / 2y₁` of `y₁² + 1 = 0`, and
    # the residual is `√5 (y₁² + 1)`, so from `y₁ = 0.3` the steps are those of the testset "An
    # inner step that does not lower the inner residual ends the inner iteration": the iteration
    # ends at its fourth step, not at the cap of 50, and keeps `y₁ ≈ -0.0201`.
    rk(x, p) = SVector(x[1]^2 + 1, 2 * (x[1]^2 + 1), x[3] - 2)
    rk!(F, x, p) = (F[1] = x[1]^2 + 1; F[2] = 2 * F[1]; F[3] = x[3] - 2; F)
    y₃ = -0.0201
    Y1, Z1, Ey1, Ez1 = SVector(1, 2), SVector(3), SVector(1, 2), SVector(3)

    e1 = BlockEliminated(NonlinearProblem(rk), (1, 2); outer = (3,))
    st1 = init_state(Newton(), e1, SVector(0.3, 0.7, 2.0), nothing)
    y1, Fz1, x1, failed1, iters1 = GS._eliminate_r1(e1, st1.inner_state, SVector(0.3, 0.7),
        SVector(2.0), nothing, 1.0, Y1, Z1, Ey1, Ez1)
    @test iters1 == 4
    @test failed1
    @test isapprox(y1[1], y₃; atol = 1e-4)
    @test abs(y1[2]) ≤ 8eps()
    @test x1 == SVector(y1[1], y1[2], 2.0)
    @test Fz1 == SVector(0.0)

    e3 = BlockEliminated(NonlinearProblem(rk!), [1, 2]; outer = [3])
    ws3 = init_state(Newton(), e3, [0.3, 0.7, 2.0], nothing).ws
    ws3.y_warm .= [0.3, 0.7]
    ws3.fnorm_z_prev = 1.0
    GS._eliminate_r3!(ws3, e3, [2.0], nothing)
    @test ws3.last_inner_iters == 4
    @test ws3.inner_failures == 1
    @test isapprox(ws3.y_warm[1], y₃; atol = 1e-4)
    @test abs(ws3.y_warm[2]) ≤ 8eps()
    @test ws3.x_buf == [ws3.y_warm; 2.0]

    v1 = VariableProjection(LeastSquaresProblem(rk, 3), (1, 2); outer = (3,),
        linear_inner = false)
    yv1, rv1, xv1, failedv1, itersv1 = GS._eliminate_vp_r1(v1, SVector(0.3, 0.7),
        SVector(2.0), nothing, 1.0, Y1, Z1)
    @test itersv1 == 4
    @test failedv1
    @test isapprox(yv1[1], y₃; atol = 1e-4)
    @test abs(yv1[2]) ≤ 8eps()
    @test xv1 == SVector(yv1[1], yv1[2], 2.0)
    @test rv1 == rk(xv1, nothing)

    v3 = VariableProjection(LeastSquaresProblem(rk!, 3), [1, 2]; outer = [3],
        linear_inner = false)
    wsv3 = init_state(GaussNewton(), v3, [0.3, 0.7, 2.0], nothing).ws
    wsv3.y_warm .= [0.3, 0.7]
    wsv3.fnorm_z_prev = 1.0
    rv3 = GS._eliminate_vp_r3!(wsv3, v3, [2.0], nothing)
    @test wsv3.last_inner_iters == 4
    @test wsv3.inner_failures == 1
    @test isapprox(wsv3.y_warm[1], y₃; atol = 1e-4)
    @test abs(wsv3.y_warm[2]) ≤ 8eps()
    @test wsv3.x_buf == [wsv3.y_warm; 2.0]
    @test rv3 == rk!(zeros(3), wsv3.x_buf, nothing)
end

@testset "A full inner step that keeps the inner residual is halved" begin
    # From `y = 1` the full Newton step of `y² - 5 = 0` gives `y = 3`, with the residual 4 it
    # starts from. `BlockEliminated` halves it to `y = 2` (residual 1), takes the full step to
    # `y = 9/4` (residual 1/16), and returns that iterate after one Newton correction.
    eq(x, p) = SVector(x[1]^2 - 5, x[2] - 2)
    eq!(F, x, p) = (F[1] = x[1]^2 - 5; F[2] = x[2] - 2; F)
    corrected = 9 / 4 - (1 / 16) / (9 / 2)

    e1 = BlockEliminated(NonlinearProblem(eq), (1,); outer = (2,))
    st1 = init_state(Newton(), e1, SVector(1.0, 2.0), nothing)
    y1, _, _, failed1, iters1 = GS._eliminate_r1(e1, st1.inner_state, SVector(1.0),
        SVector(2.0), nothing, 1.0, SVector(1), SVector(2), SVector(1), SVector(2))
    @test iters1 == 2
    @test !failed1
    @test isapprox(y1[1], corrected; rtol = 8eps())

    e3 = BlockEliminated(NonlinearProblem(eq!), [1]; outer = [2])
    ws3 = init_state(Newton(), e3, [1.0, 2.0], nothing).ws
    ws3.y_warm .= 1.0
    ws3.fnorm_z_prev = 1.0
    GS._eliminate_r3!(ws3, e3, [2.0], nothing)
    @test ws3.last_inner_iters == 2
    @test ws3.inner_failures == 0
    @test isapprox(ws3.y_warm[1], corrected; rtol = 8eps())
end

@testset "A Gauss–Newton inner step that keeps the residual is taken, $route" for route in (
    :SVector, :Vector)
    # `min_y (eʸ - 1)² + (eʸ - 3)²` has its minimum at `eʸ = 2` with the residual `√2`. Near it a
    # step lowers the gradient while ‖r‖ stays equal to rounding, so the inner iteration takes it
    # and reaches the gradient test: it converges to `y = log 2` from every start.
    rr(x, p) = SVector(exp(x[1]) - 1, exp(x[1]) - 3, x[2] - 2)
    rr!(F, x, p) = (F[1] = exp(x[1]) - 1; F[2] = exp(x[1]) - 3; F[3] = x[2] - 2; F)
    for y₀ in (0.0, 0.1, 0.3, 0.5, 1.0, 1.5, -0.5, 2.0)
        if route === :SVector
            vp = VariableProjection(LeastSquaresProblem(rr, 3), (1,); outer = (2,),
                linear_inner = false)
            y, _, _, failed, _ = GS._eliminate_vp_r1(
                vp, SVector(y₀), SVector(2.0), nothing,
                1.0, SVector(1), SVector(2))
            @test !failed
            @test abs(y[1] - log(2)) ≤ 8eps()
        else
            vp = VariableProjection(LeastSquaresProblem(rr!, 3), [1]; outer = [2],
                linear_inner = false)
            ws = init_state(GaussNewton(), vp, [y₀, 2.0], nothing).ws
            ws.y_warm .= y₀
            ws.fnorm_z_prev = 1.0
            GS._eliminate_vp_r3!(ws, vp, [2.0], nothing)
            @test ws.inner_failures == 0
            @test abs(ws.y_warm[1] - log(2)) ≤ 8eps()
        end
    end
    # a whole solve whose inner minimum has a nonzero residual counts no inner failure
    rz(x, p) = SVector(exp(x[1]) - x[2], exp(x[1]) - 3x[2], x[2] - 2)
    rz!(F, x, p) = (F[1] = exp(x[1]) - x[2]; F[2] = exp(x[1]) - 3x[2]; F[3] = x[2] - 2; F)
    for y₀ in (0.0, 0.5, 1.0, 2.0)
        _, st = if route === :SVector
            solve(
                VariableProjection(LeastSquaresProblem(rz, 3), (1,); outer = (2,),
                    linear_inner = false),
                SVector(y₀, 1.0),
                GaussNewton())
        else
            solve(
                VariableProjection(LeastSquaresProblem(rz!, 3), [1]; outer = [2],
                    linear_inner = false),
                [y₀, 1.0],
                GaussNewton())
        end
        @test st.code == SUCCESS
        @test st.step_failures == 0
    end
end

@testset "Check 4: Singular J_yy dead unit minimum-norm step and step_failures" begin
    allowscalar(false)

    # 1. Dead unit and duplicate columns in R1 and R3 with both linear_inner = false (default) and true (catches MU5, MU5a, MU5b)
    prob_sing = NonlinearProblem(f_singular_inner)
    prob_dead_r3 = NonlinearProblem(f_singular_inner!)
    for lin_in in (false, true)
        elim_dead = BlockEliminated(prob_sing, (1, 2); outer = (3,), linear_inner = lin_in)
        for z_init in (0.5, 2.0)
            x_dead, st_dead = solve(elim_dead, SVector(3.0, 7.0, z_init), Newton(), :dead)
            @test st_dead.code == SUCCESS
            @test isapprox(x_dead[1], 1.0; atol = 1e-10)
            @test abs(x_dead[2]) <= 1e-10
            @test isapprox(x_dead[3], 2.0; atol = 1e-10)
            @test st_dead.step_failures >= 1
        end

        # Duplicate columns in J_yy: x1 + x2 = x3, so minimum-norm solution has x1 == x2 == x3 / 2
        x_dup, st_dup = solve(elim_dead, SVector(5.0, -3.0, 0.5), Newton(), :dup)
        @test st_dup.code == SUCCESS
        @test isapprox(x_dup[1], 1.0; atol = 1e-10)
        @test isapprox(x_dup[2], 1.0; atol = 1e-10)
        @test isapprox(x_dup[3], 2.0; atol = 1e-10)
        @test st_dup.step_failures >= 1

        # R3 dead unit on Array
        elim_dead_r3 = BlockEliminated(
            prob_dead_r3, [1, 2]; outer = [3], linear_inner = lin_in)
        for z_init in (0.5, 2.0)
            x_d_h, st_d_r3 = solve(elim_dead_r3, [3.0, 7.0, z_init], Newton())
            @test st_d_r3.code == SUCCESS
            @test isapprox(x_d_h[1], 1.0; atol = 1e-10)
            @test abs(x_d_h[2]) <= 1e-10
            @test isapprox(x_d_h[3], 2.0; atol = 1e-10)
            @test st_d_r3.step_failures >= 1
        end
    end

    # 2. Dead unit in VariableProjection in R1 and R3 with linear_inner = true and false (catches MU5c)
    prob_vp_dead_r1 = LeastSquaresProblem(r_vp_dead, 4)
    prob_vp_dead_r3 = LeastSquaresProblem(r_vp_dead!, 4)
    m_gn_svd = GaussNewton(; linsolve = SVDFactorization())
    for lin_in in (true, false)
        vp_dead = VariableProjection(
            prob_vp_dead_r1, (1, 2); outer = (3,), linear_inner = lin_in)
        x_vpd, st_vpd = solve(vp_dead, SVector(4.0, 9.0, 0.5), m_gn_svd)
        @test st_vpd.code == SUCCESS
        @test isapprox(x_vpd[1], 1.0; atol = 1e-10)
        @test abs(x_vpd[2]) <= 1e-10
        @test isapprox(x_vpd[3], 2.0; atol = 1e-10)
        @test st_vpd.step_failures >= 1

        vp_dead_r3 = VariableProjection(
            prob_vp_dead_r3, [1, 2]; outer = [3], linear_inner = lin_in)
        x_vpd_r3, st_vpd_r3 = solve(vp_dead_r3, [4.0, 9.0, 0.5], m_gn_svd)
        @test st_vpd_r3.code == SUCCESS
        @test isapprox(x_vpd_r3[1], 1.0; atol = 1e-10)
        @test abs(x_vpd_r3[2]) <= 1e-10
        @test isapprox(x_vpd_r3[3], 2.0; atol = 1e-10)
        @test st_vpd_r3.step_failures >= 1
    end

    # 3. Inner nonlinear solver failure (max_iterations = 1 from a distant guess) increments step_failures
    elim_fail_in = BlockEliminated(
        NonlinearProblem(f_elim), (1, 2);
        outer = (3, 4),
        linear_inner = false,
        inner_options = Options(Float64; max_iterations = 1, f_abstol = 1e-15, f_reltol = 1e-15)
    )
    _, st_fail_in = solve(
        elim_fail_in, SVector(10.0, -10.0, 0.5, 0.6), Newton(), 0.2; max_iterations = 2)
    @test st_fail_in.step_failures >= 1

    # 4. linear_inner = true on an inner block that is nonlinear in y: the linear solve returns a
    # point that is no root, the missed inner residual increments step_failures, and the solve goes
    # on; an affine inner block, and linear_inner = false, count no failure
    x0_lin = SVector(0.2, 0.4, 0.5, 0.6)
    for (c, lin_in) in ((0.2, true), (0.2, false), (nothing, true))
        miss = c !== nothing && lin_in
        elim_lin = BlockEliminated(
            NonlinearProblem(f_elim), (1, 2); outer = (3, 4), linear_inner = lin_in)
        x_lin, st_lin = solve(elim_lin, x0_lin, Newton(), c)
        elim_lin_r3 = BlockEliminated(
            NonlinearProblem(f_elim!), [1, 2]; outer = [3, 4], linear_inner = lin_in)
        x_lin_r3, st_lin_r3 = solve(elim_lin_r3, Vector(x0_lin), Newton(), c)
        for (x_l, st_l) in ((x_lin, st_lin), (SVector{4}(x_lin_r3), st_lin_r3))
            @test st_l.code == SUCCESS
            if miss
                @test st_l.step_failures >= 1
                @test norm(f_elim(x_l, c)) > 1e-2
            else
                @test st_l.step_failures == 0
                @test norm(f_elim(x_l, c)) <= 1e-10
            end
        end
    end

    m_gn_cub = GaussNewton(; linsolve = SVDFactorization())
    for lin_in in (true, false)
        vp_cub = VariableProjection(
            LeastSquaresProblem(r_vp_cub, 5), (1,); outer = (2,), linear_inner = lin_in)
        x_cub, st_cub = solve(vp_cub, SVector(1.0, 0.5), m_gn_cub)
        vp_cub_r3 = VariableProjection(
            LeastSquaresProblem(r_vp_cub!, 5), [1]; outer = [2], linear_inner = lin_in)
        x_cub_r3, st_cub_r3 = solve(vp_cub_r3, [1.0, 0.5], m_gn_cub)
        for (x_c, st_c) in ((x_cub, st_cub), (SVector{2}(x_cub_r3), st_cub_r3))
            @test st_c.code == SUCCESS
            if lin_in
                @test st_c.step_failures >= 1
                @test norm(r_vp_cub(x_c, nothing)) > 1
            else
                @test st_c.step_failures == 0
                @test norm(r_vp_cub(x_c, nothing)) <= 1e-10
            end
        end
    end
end

@testset "Inference, isbits, and zero allocations" begin
    x0 = SVector(0.2, 0.4, 0.5, 0.6)
    prob_nl = NonlinearProblem(f_elim)
    elim_lin = BlockEliminated(prob_nl, (1, 2); outer = (3, 4), linear_inner = true)
    elim_nl = BlockEliminated(prob_nl, (1, 2); outer = (3, 4), linear_inner = false)
    elim_def = BlockEliminated(prob_nl, (1, 2); linear_inner = true)

    prob_ls = LeastSquaresProblem(r_ls6, 6)
    x0_ls = SVector(1.0, 0.5, 1.2)
    vp_kf = VariableProjection(prob_ls, (1, 2); outer = (3,), jacobian_mode = :kaufman)
    vp_gp = VariableProjection(prob_ls, (1, 2); outer = (3,), jacobian_mode = :golub_pereyra)
    m_gn = GaussNewton(; linsolve = SVDFactorization())

    @test isbits(elim_lin)
    @test isbits(elim_nl)
    @test isbits(vp_kf)
    @test isbits(vp_gp)
    @test isbits(init_state(Newton(), elim_lin, x0, 0.0))
    @test isbits(init_state(Newton(), elim_nl, x0, 0.2))
    @test isbits(init_state(m_gn, vp_kf, x0_ls, :noisy))
    @test isbits(init_state(m_gn, vp_gp, x0_ls, :noisy))

    @test (@inferred solve(elim_lin, x0, Newton(), 0.0))[2].code == SUCCESS
    @test (@inferred solve(elim_nl, x0, Newton(), 0.2))[2].code == SUCCESS
    @test (@inferred solve(elim_def, x0, Newton(), 0.0))[2].code == SUCCESS
    @test (@inferred solve(vp_kf, x0_ls, m_gn, :noisy))[2].code == SUCCESS
    @test (@inferred solve(vp_gp, x0_ls, m_gn, :noisy))[2].code == SUCCESS

    elim_r3_opt = BlockEliminated(
        NonlinearProblem(f_elim!), [1, 2]; outer = [3, 4], linear_inner = false)
    vp_r3_opt = VariableProjection(
        LeastSquaresProblem(r_ls6!, 6), [1, 2]; outer = [3], jacobian_mode = :kaufman)
    solver_r3_opt = init(elim_r3_opt, [0.2, 0.4, 0.5, 0.6], Newton(), 0.2)
    solver_vp_r3_opt = init(vp_r3_opt, [1.0, 0.5, 1.2], m_gn, :exact)
    @jet begin
        JET.@test_opt target_modules = (GeometricSolvers,) solve(elim_lin, x0, Newton(), 0.0)
        JET.@test_opt target_modules = (GeometricSolvers,) solve(elim_nl, x0, Newton(), 0.2)
        JET.@test_opt target_modules = (GeometricSolvers,) solve(vp_kf, x0_ls, m_gn, :noisy)
        JET.@test_opt target_modules = (GeometricSolvers,) solve(vp_gp, x0_ls, m_gn, :noisy)
        JET.@test_opt target_modules = (GeometricSolvers,) solve!(
            solver_r3_opt, [0.2, 0.4, 0.5, 0.6], 0.2)
        JET.@test_opt target_modules = (GeometricSolvers,) solve!(
            solver_vp_r3_opt, [1.0, 0.5, 1.2], :exact)
    end

    if Base.JLOptions().check_bounds != 1
        # skipped where a run forces `--check-bounds=yes`
        @test allocations(collect, x0) > 0
        @test allocations(a -> solve(elim_lin, a, Newton(), 0.0), x0) == 0
        @test allocations(a -> solve(elim_nl, a, Newton(), 0.2), x0) == 0
        @test allocations(a -> solve(elim_def, a, Newton(), 0.0), x0) == 0
        @test allocations(a -> solve(vp_kf, a, m_gn, :noisy), x0_ls) == 0
        @test allocations(a -> solve(vp_gp, a, m_gn, :noisy), x0_ls) == 0

        for (lin_in, p_val) in ((true, 0.0), (false, 0.2))
            prob_r3_wrap = BlockEliminated(
                NonlinearProblem(f_elim!), [1, 2]; outer = [3, 4], linear_inner = lin_in)
            x0_r3 = [0.2, 0.4, 0.5, 0.6]
            solver_r3 = init(prob_r3_wrap, copy(x0_r3), Newton(), p_val)
            x_in = copy(x0_r3)
            solve!(solver_r3, copyto!(x_in, x0_r3), p_val)
            @test allocations(a -> solve!(solver_r3, copyto!(a, x0_r3), p_val), x_in) == 0
        end

        for mode in (:kaufman, :golub_pereyra)
            vp_r3 = VariableProjection(
                LeastSquaresProblem(r_ls6!, 6), [1, 2]; outer = [3], jacobian_mode = mode)
            x0_ls_r3 = [1.0, 0.5, 1.2]
            solver_vp_r3 = init(vp_r3, copy(x0_ls_r3), m_gn, :exact)
            x_in_ls = copy(x0_ls_r3)
            solve!(solver_vp_r3, copyto!(x_in_ls, x0_ls_r3), :exact)
            @test allocations(
                a -> solve!(solver_vp_r3, copyto!(a, x0_ls_r3), :exact), x_in_ls) == 0
        end
    end
end

# ─── The inner Jacobian: AD passes per elimination ─────────────────────────────────────────────

# A recorder of the residual evaluations on a dual iterate. A Z-seeded pass carries a nonzero
# partial on some outer entry (it is part of a Jacobian in all unknowns); a Y-only pass carries
# partials on inner entries alone. Plain-valued calls are not counted. `J_CALLS` counts the calls of
# a problem's own Jacobian.
const PASS_Y = Ref([1, 2])
const PASS_Z = Ref([3, 4])
const Z_SEEDED = Ref(0)
const Y_ONLY = Ref(0)
const J_CALLS = Ref(0)

function reset_passes!(Y = [1, 2], Z = [3, 4])
    PASS_Y[] = Y
    PASS_Z[] = Z
    Z_SEEDED[] = 0
    Y_ONLY[] = 0
    J_CALLS[] = 0
    return nothing
end

seeded(d::ForwardDiff.Dual) = any(!iszero, ForwardDiff.partials(d))
seeded(d::Complex{<:ForwardDiff.Dual}) = seeded(real(d)) || seeded(imag(d))

function record_pass!(x)
    eltype(x) <: Union{ForwardDiff.Dual, Complex{<:ForwardDiff.Dual}} || return nothing
    xh = x isa JLArray ? Array(x) : x
    if any(i -> seeded(xh[i]), PASS_Z[])
        Z_SEEDED[] += 1
    elseif any(i -> seeded(xh[i]), PASS_Y[])
        Y_ONLY[] += 1
    end
    return nothing
end

# The same recorder for the action of a `StationarityProblem`, whose Hessian passes see a dual of
# duals: one level carries the seeds of the Hessian's columns and one those of the gradient. An
# entry seeded at both levels takes part in that pass of the Hessian; a pass with an
# outer entry so seeded is Z-seeded, and one with only inner entries so seeded is Y-only.
function seeded_twice(d)
    d isa ForwardDiff.Dual && ForwardDiff.value(d) isa ForwardDiff.Dual || return false
    return seeded(ForwardDiff.value(d)) &&
           any(q -> !iszero(ForwardDiff.value(q)), ForwardDiff.partials(d))
end

function record_hessian_pass!(x)
    eltype(x) <: ForwardDiff.Dual{<:Any, <:ForwardDiff.Dual} || return nothing
    if any(i -> seeded_twice(x[i]), PASS_Z[])
        Z_SEEDED[] += 1
    elseif any(i -> seeded_twice(x[i]), PASS_Y[])
        Y_ONLY[] += 1
    end
    return nothing
end

action_rec(x, p) = (record_hessian_pass!(x); action_elim(x, p))

# A residual that differentiates itself: its own forward-mode derivative nests inside the inner
# AD, whose block must still match that of a plain `ForwardDiff.jacobian`.
function f_nested(x, p)
    T = eltype(x)
    return SVector{3, T}(
        x[1]^2 + ForwardDiff.derivative(t -> sin(t * x[2]), x[1]) - x[3],
        x[2] - x[1] * x[3],
        x[3]^2 - T(1 // 2) + x[1]
    )
end
function f_nested!(F, x, p)
    F .= f_nested(SVector{3}(x), p)
    return F
end

f_elim_rec(x, p) = (record_pass!(x); f_elim(x, p))
f_elim_rec!(F, x, p) = (record_pass!(x); f_elim!(F, x, p))
j_elim_counting(x, p) = (J_CALLS[] += 1; j_elim(x, p))
function j_elim_counting!(J, x, p)
    J_CALLS[] += 1
    J .= j_elim(SVector{4}(x), p)
    return J
end

# A residual whose block of rows `E_y = (3, 2)` and columns `Y = (4, 1)` is the non-symmetric
# `[0 1; sin(x₄) 1/2]`, so that seeding by `1:|Y|`, reading rows `Y` or transposing the block each
# give another matrix.
function f_perm(x, p)
    T = eltype(x)
    return SVector{4, T}(
        x[1]^2 + x[2] + x[3] * x[4],
        -cos(x[4]) + x[1] / 2 + x[2]^2 + x[3],
        x[1] + x[2] * x[3] + x[3]^2,
        x[4] + x[2]^3 - x[3]
    )
end
function f_perm!(F, x, p)
    F .= f_perm(SVector{4}(x), p)
    return F
end
j_perm_yy(x) = [0 1; sin(x[4]) 1/2]

# A residual typed for `Float64` alone: a dual iterate is a `MethodError`.
f_elim_f64!(F::Vector{Float64}, x::Vector{Float64}, p) = f_elim!(F, x, p)

function r1_elimination(elim, x, p)
    GS._eliminate_r1(
        elim, nothing, x[SVector(1, 2)], x[SVector(3, 4)], p, real(eltype(x))(NaN),
        SVector(1, 2), SVector(3, 4), SVector(1, 2), SVector(3, 4))
end

function r3_prep(elim, x, p; backend = AutoForwardDiff())
    prepare_ad(
        backend, elim, similar(x, length(elim.outer)), x, p)
end

@testset "The inner iteration differentiates in Y alone, $T" for T in REAL_ELTYPES
    x0 = SVector{4, T}(0.2, 0.4, 0.5, 0.6)
    # the inner residual falls 1.5 → 9e-2 → 4e-4 → below 1e-6: a cap of 1e-3 stops the iteration
    # after two steps, above the floor 10 eps max(1, ‖F_y⁰‖) of Float32 and Float64 alike
    opt_c = Options(; f_abstol = 1e-3, f_reltol = 0)
    prob_rec = NonlinearProblem(f_elim_rec)
    prob_rec! = NonlinearProblem(f_elim_rec!)

    @testset "R1" begin
        elim = BlockEliminated(prob_rec, (1, 2); outer = (3, 4), linear_inner = false)
        reset_passes!()
        residual!!(nothing, elim, x0, 0.2)
        @test Z_SEEDED[] == 0
        @test Y_ONLY[] >= 2

        # the loop stops above the floor, so the residual correction runs
        elim_c = BlockEliminated(prob_rec, (1, 2); outer = (3, 4), inner_options = opt_c)
        reset_passes!()
        _, _, x_c, _, iters = r1_elimination(elim_c, x0, 0.2)
        @test Z_SEEDED[] == 0
        @test iters >= 1
        @test Y_ONLY[] == iters + 1

        # a start at y*(z) takes the first-call rank check
        reset_passes!()
        residual!!(nothing, elim_c, x_c, 0.2)
        @test Z_SEEDED[] == 0
        @test Y_ONLY[] >= 1

        # the Schur Jacobian forms the whole Jacobian once, and no inner pass beside the
        # elimination's own
        reset_passes!()
        residual!!(nothing, elim, x0, 0.2)
        y_only_elim = Y_ONLY[]
        reset_passes!()
        jacobian!!(nothing, AutoForwardDiff(), elim, x0, 0.2)
        @test Z_SEEDED[] == 1
        @test Y_ONLY[] == y_only_elim
    end

    @testset "R3 on a host array" begin
        elim = BlockEliminated(prob_rec!, [1, 2]; outer = [3, 4], linear_inner = false)
        x = Vector(x0)
        ws = r3_prep(elim, x, 0.2)
        reset_passes!()
        residual!!(similar(x, 2), ws, elim, x, 0.2)
        @test Z_SEEDED[] == 0
        @test Y_ONLY[] >= 2

        elim_c = BlockEliminated(prob_rec!, [1, 2]; outer = [3, 4], inner_options = opt_c)
        ws_c = r3_prep(elim_c, x, 0.2)
        reset_passes!()
        residual!!(similar(x, 2), ws_c, elim_c, x, 0.2)
        @test Z_SEEDED[] == 0
        @test ws_c.last_inner_iters >= 1
        @test Y_ONLY[] == ws_c.last_inner_iters + 1

        x_c = copy(ws_c.x_buf)
        ws_s = r3_prep(elim_c, x_c, 0.2)
        reset_passes!()
        residual!!(similar(x, 2), ws_s, elim_c, x_c, 0.2)
        @test ws_s.last_inner_iters == 0
        @test Z_SEEDED[] == 0
        @test Y_ONLY[] >= 1

        ws_r = r3_prep(elim, x, 0.2)
        reset_passes!()
        residual!!(similar(x, 2), ws_r, elim, x, 0.2)
        y_only_elim = Y_ONLY[]
        ws_j = r3_prep(elim, x, 0.2)
        reset_passes!()
        jacobian!!(similar(x, 2, 2), ws_j, elim, x, 0.2)
        @test Z_SEEDED[] == 1
        @test Y_ONLY[] == y_only_elim
    end

    @testset "a problem with J keeps calling J" begin
        elim = BlockEliminated(NonlinearProblem(f_elim_rec, j_elim_counting), (1, 2);
            outer = (3, 4))
        reset_passes!()
        residual!!(nothing, elim, x0, 0.2)
        @test J_CALLS[] >= 1
        @test Y_ONLY[] == 0
        @test Z_SEEDED[] == 0

        elim3 = BlockEliminated(NonlinearProblem(f_elim_rec!, j_elim_counting!), [1, 2];
            outer = [3, 4])
        x = Vector(x0)
        ws = r3_prep(elim3, x, 0.2)
        reset_passes!()
        residual!!(similar(x, 2), ws, elim3, x, 0.2)
        @test J_CALLS[] >= 1
        @test Y_ONLY[] == 0
        @test Z_SEEDED[] == 0
    end

    @testset "linear_inner = true keeps the whole Jacobian" begin
        elim = BlockEliminated(prob_rec, (1, 2); outer = (3, 4), linear_inner = true)
        reset_passes!()
        residual!!(nothing, elim, x0, 0.0)
        @test Z_SEEDED[] >= 1
        @test Y_ONLY[] == 0

        elim3 = BlockEliminated(prob_rec!, [1, 2]; outer = [3, 4], linear_inner = true)
        x = Vector(x0)
        ws = r3_prep(elim3, x, 0.0)
        reset_passes!()
        residual!!(similar(x, 2), ws, elim3, x, 0.0)
        @test Z_SEEDED[] >= 1
        @test Y_ONLY[] == 0
    end
end

@testset "A StationarityProblem keeps the whole Hessian, $T" for T in REAL_ELTYPES
    prob = StationarityProblem(action_rec)
    x0 = SVector{3, T}(T(1 // 5), T(4 // 5), T(1 // 4))

    elim = BlockEliminated(prob, (1, 2); outer = (3,), linear_inner = false)
    reset_passes!([1, 2], [3])
    residual!!(nothing, elim, x0, nothing)
    @test Z_SEEDED[] >= 1
    @test Y_ONLY[] == 0

    elim3 = BlockEliminated(prob, [1, 2]; outer = [3], linear_inner = false)
    x = Vector(x0)
    ws = r3_prep(elim3, x, nothing)
    reset_passes!([1, 2], [3])
    residual!!(similar(x, 1), ws, elim3, x, nothing)
    @test Z_SEEDED[] >= 1
    @test Y_ONLY[] == 0
end

@testset "The device route keeps the whole Jacobian" begin
    elim = BlockEliminated(NonlinearProblem(f_elim_rec!), [1, 2]; outer = [3, 4])
    x = JLArray([0.2, 0.4, 0.5, 0.6])
    ws = r3_prep(elim, x, 0.2)
    reset_passes!()
    residual!!(similar(x, 2), ws, elim, x, 0.2)
    @test Z_SEEDED[] >= 1
end

@testset "Another AD back end keeps its own Jacobian" begin
    elim = BlockEliminated(NonlinearProblem(f_elim_f64!), [1, 2]; outer = [3, 4])
    _, status = solve(elim, [0.2, 0.4, 0.5, 0.6], Newton(; jacobian = AutoFiniteDiff()), 0.2)
    @test status.code == SUCCESS
end

@testset "The inner Jacobian is J[E_y, Y], $T" for T in ELTYPES
    x = SVector{4, T}(0.3, -0.7, 1.1, 0.9)
    tol = 8 * eps(real(T))
    J_ref = T.(j_perm_yy(x))
    Y = SVector(4, 1)
    E_y = SVector(3, 2)

    J1 = GS._inner_jac_yy_r1(
        AutoForwardDiff(), NonlinearProblem(f_perm), x, nothing, Y, E_y)
    @test eltype(J1) === T
    @test norm(J1 - J_ref) <= tol * norm(J_ref)

    elim = BlockEliminated(NonlinearProblem(f_perm!), [4, 1]; outer = [2, 3],
        inner_eqs = [3, 2], outer_eqs = [1, 4])
    for N in (1, 2)
        ws = r3_prep(elim, Vector(x), nothing; backend = AutoForwardDiff(; chunksize = N))
        copyto!(ws.x_buf, Vector(x))
        J3 = GS._inner_jac_yy_r3!(ws, elim.prob, nothing)
        @test J3 === ws.J_yy
        @test eltype(J3) === T
        @test norm(J3 - J_ref) <= tol * norm(J_ref)
    end
end

@testset "The inner Jacobian of a residual that differentiates itself, $T" for T in REAL_ELTYPES
    x = SVector{3, T}(T(3 // 10), T(7 // 10), T(9 // 10))
    Y = SVector(1, 2)
    J_ref = ForwardDiff.jacobian(x -> f_nested(x, nothing), x)[Y, Y]
    tol = 8 * eps(T)

    J1 = GS._inner_jac_yy_r1(
        AutoForwardDiff(), NonlinearProblem(f_nested), x, nothing, Y, Y)
    @test norm(J1 - J_ref) <= tol * norm(J_ref)

    elim = BlockEliminated(NonlinearProblem(f_nested!), [1, 2]; outer = [3])
    ws = r3_prep(elim, Vector(x), nothing)
    copyto!(ws.x_buf, Vector(x))
    J3 = GS._inner_jac_yy_r3!(ws, elim.prob, nothing)
    @test norm(J3 - J_ref) <= tol * norm(J_ref)
end

@testset "A partial last chunk of the inner Jacobian, $T" for T in REAL_ELTYPES
    x = T[0.2, 0.4, 0.5, 0.6]
    elim = BlockEliminated(NonlinearProblem(f_elim_rec!), [1, 2, 3]; outer = [4])
    ws = r3_prep(elim, x, 0.2; backend = AutoForwardDiff(; chunksize = 2))
    copyto!(ws.x_buf, x)
    reset_passes!([1, 2, 3], [4])
    J3 = GS._inner_jac_yy_r3!(ws, elim.prob, 0.2)
    @test Z_SEEDED[] == 0
    @test Y_ONLY[] == cld(3, 2)
    J_ref = j_elim(SVector{4}(x), 0.2)[1:3, 1:3]
    @test norm(J3 - J_ref) <= 8 * eps(T) * norm(J_ref)
end

# ─── Reduced-space elimination: an R2 batch inside the outer residual ───────────────────────────

# One matrix-free outer Newton on a one-dimensional implicit PIC field, the method every check of
# this section solves with.
R5() = Newton(; linsolve = GMRES(; maxiter = 16), globalization = Backtracking())

# The batch of `Check 2`: `y[1]^2 = c[1]`, `y[2]^2 = c[2]`, so the parameter `(-1, 3)` of system 7
# has no real root and its inner solve cannot converge.
function failing_batch(::Type{T}, n = 16) where {T}
    prob = NonlinearProblem((y, c) -> SVector(y[1]^2 - c[1], y[2]^2 - c[2]))
    Y = [SVector{2, T}(T(12 // 10), T(18 // 10)) for _ in 1:n]
    ps = [i == 7 ? SVector{2, T}(T(-1), T(3)) : SVector{2, T}(T(2), T(3)) for i in 1:n]
    return prob, Y, ps
end

@testset "Batch reduction: BatchSummary, batch_summary, and BatchParams" begin
    ok_status(its) = SolverStatus{Float64}(SUCCESS, Int32(its), 0.0, 0.0, Int32(0), false)

    @testset "The reduction of a status vector" begin
        S = [ok_status(i) for i in 1:4]
        S[1] = SolverStatus{Float64}(SUCCESS, Int32(1), 3.0, 0.0, Int32(0), false)
        S[2] = SolverStatus{Float64}(SUCCESS, Int32(2), 4.0, 0.0, Int32(0), false)
        s = batch_summary(S)
        @test s isa BatchSummary{Float64}
        # the global norm is the 2-norm of the per-system norms, not their sum or their maximum
        @test s.fnorm == 5.0
        @test s.all_converged
        @test s.failure_count == 0
        @test s.max_iterations == Int32(4)
        @test s.total_iterations == 1 + 2 + 3 + 4
        empty_summary = batch_summary(SolverStatus{Float64}[])
        @test empty_summary.all_converged && empty_summary.fnorm == 0.0
        @test empty_summary.max_iterations == Int32(0) &&
              empty_summary.total_iterations == 0

        F = copy(S)
        F[3] = SolverStatus{Float64}(STALLED, Int32(8), 1.0, 0.0, Int32(0), false)
        f = batch_summary(F)
        @test !f.all_converged && f.failure_count == 1
        @test f.max_iterations == Int32(8)
        @test f.fnorm == sqrt(3.0^2 + 4.0^2 + 1.0^2 + 0.0^2)

        for B in ARRAY_BACKENDS
            @testset "backend $B" begin
                @test batch_summary(B(S)).fnorm == 5.0
                @test batch_summary(B(F)).failure_count == 1
            end
        end
    end

    @testset "BatchParams passes the shared value and the per-system value" begin
        shared = SVector(1.5, 2.5)
        per_system = [SVector(i, -i) for i in 1:4]
        p = BatchParams(shared, per_system)
        @test GS.parameters(p, 3) === (shared, per_system[3])
        @test GS.parameters(shared, 3) === shared
        @test Adapt.adapt(Array, p).per_system == per_system

        # a system sees both halves: `y = a + b` with `a` shared and `b` per system
        prob = NonlinearProblem((y, c) -> y .- (c[1] .+ c[2]))
        for B in ARRAY_BACKENDS
            @testset "backend $B" begin
                X = [zero(SVector{2, Float64}) for _ in 1:4]
                X = B(X)
                S = B(similar(X, SolverStatus{Float64}))
                solve_batch!(X, S, prob, Newton(), BatchParams(shared, B(per_system)))
                @test all(st -> st.code == SUCCESS, Array(S))
                @test Array(X)[3] == shared .+ per_system[3]
            end
        end
        @test_throws DimensionMismatch solve_batch!(
            [zero(SVector{2, Float64}) for _ in 1:4], similar(
                [zero(SVector{2, Float64}) for _ in 1:4], SolverStatus{Float64}),
            prob, Newton(), BatchParams(shared, per_system[1:2]))
        @test_throws ArgumentError solve_batch!(
            [zero(SVector{2, Float64}) for _ in 1:4], similar(
                [zero(SVector{2, Float64}) for _ in 1:4], SolverStatus{Float64}),
            prob, Newton(), BatchParams(shared, per_system); workgroupsize = 0)
        # the positional form of the options, which the checks call
        X = [zero(SVector{2, Float64}) for _ in 1:4]
        counts = solve_batch!(
            X, prob, Newton(), BatchParams(shared, per_system),
            Options(Float64; max_iterations = 4))
        @test counts.SUCCESS == 4
    end
end

@testset "Check 2: one failing particle of the batch" begin
    for T in REAL_ELTYPES, B in ARRAY_BACKENDS

        @testset "$T, backend $B" begin
            inner, Y_batch, params_vec = failing_batch(T)
            Y_batch = B(Y_batch)
            S = B(similar(Y_batch, SolverStatus{T}))
            solve_batch!(Y_batch, S, inner, Newton(), PerSystem(B(params_vec)),
                Options(T; max_iterations = 8))
            summary = batch_summary(S)
            host = reduce(vcat, [Vector(inner.F(Array(Y_batch)[i], params_vec[i]))
                                 for i in 1:length(Y_batch)])
            @test !summary.all_converged
            @test summary.failure_count == 1
            @test isapprox(summary.fnorm, norm(host); rtol = (2 * length(Y_batch)) * eps(T))
        end
    end
end

@testset "PIC1D: gather, deposit, and the outer residual, $T_in in Float64" for T_in in REAL_ELTYPES
    T_out = Float64
    prob, E0 = GS.make_pic_elimination_problem(T_in, T_out; N_x = 16, N_p = 64)
    @test length(E0) == 16 && length(prob.Y) == 64
    @test eltype(prob.Y) == SVector{2, T_in}
    @test eliminated_indices(prob) == Tuple(17:144)     # 64 particles of two unknowns each
    @test length(prob.statuses) == 64
    @test_throws ArgumentError GS.make_pic_elimination_problem(T_in, T_out; N_x = 2)
    # the batch's time step is finite in the batch's own type: `Δt = Inf` passes `> 0`, and a
    # `Float64` step that overflows `T_in` is `Inf` once converted
    @test_throws ArgumentError GS.make_pic_elimination_problem(T_in, T_out; Δt = Inf)
    @test_throws ArgumentError GS.make_pic_elimination_problem(T_in, T_out; Δt = NaN)
    @test_throws ArgumentError GS.make_pic_elimination_problem(T_in, T_out; Δt = -1)
    if T_in === Float32
        # a `Float64` step that overflows the batch's type is `Inf32` there
        @test_throws ArgumentError GS.make_pic_elimination_problem(T_in, T_out; Δt = 1e300)
    end

    # the gather reproduces a constant field, and its derivative is continuous across a cell edge
    Δx = T_in(2) * T_in(π) / T_in(16)
    E = fill(T_in(1 // 4), 16)
    for ξ in range(zero(T_in), Δx * T_in(15); length = 33)
        value, _ = GS.pic_gather(E, ξ, Δx, 16)
        @test value ≈ 1 // 4
    end
    edge = T_in === Float32 ? 8 * eps(T_in) : T_in(1e-9)
    _, slope_lo = GS.pic_gather(E, Δx - edge, Δx, 16)
    _, slope_hi = GS.pic_gather(E, Δx + edge, Δx, 16)
    @test slope_lo ≈ slope_hi atol = 1e-5

    # the deposit fills all four moments, and each is non-zero on this distribution
    reset_batch!(prob)
    F = similar(E0)
    residual!!(F, prob, E0, nothing)
    m = deposited_moments(prob)
    @test m === prob.moments
    @test all(!all(iszero, v) for v in (m.current, m.density, m.flux, m.temperature))
    # the S₂ weights sum to one, so a deposit of the whole batch reproduces `N_p` up to the
    # accumulated round-off of the batch's own type
    @test sum(m.density) ≈ 64 rtol = T_in === Float32 ? 2e-4 : 1e-12
    @test length(m.temperature) == 16

    # the analytic inner Jacobian matches the central difference of the inner residual
    h = T_in(1 // 10)
    grid = fill(T_in(3 // 10), 16)
    ps = GS.PIC1DParams(T_in(11 // 10), T_in(4 // 10), T_in(2 // 10))
    c = (grid, ps)
    y = SVector(T_in(115 // 100), T_in(45 // 100))
    J = GS.pic_inner_jacobian(y, c, h, Δx, 16)
    δ = sqrt(eps(T_in))
    for j in 1:2
        e = SVector(j == 1 ? δ : zero(δ), j == 2 ? δ : zero(δ))
        fd = (GS.pic_inner_residual(y + e, c, h, Δx, 16) .-
              GS.pic_inner_residual(y - e, c, h, Δx, 16)) ./ (2δ)
        @test J[:, j] ≈ fd rtol = T_in === Float32 ? 2e-3 : 1e-6
    end

    # one particle on a node deposits the S₂ weights on that node and its two neighbours, in the
    # canonical order; every other node stays empty, and an empty node's temperature is zero
    m = DepositedMoments(
        zeros(T_out, 16), zeros(T_out, 16), zeros(T_out, 16), zeros(T_out, 16))
    x_node = T_in(4) * Δx                 # node 5, whose position is `4 Δx`
    single = [SVector(x_node, T_in(2))]
    single_ps = [GS.PIC1DParams(x_node, T_in(2), zero(T_in))]
    GS.deposit_pic_moments!(m, single, zeros(T_in, 16), single_ps, h, Δx, 16)
    @test m.density[5] ≈ 3 / 4
    @test m.density[4] ≈ 1 / 8
    @test m.density[6] ≈ 1 / 8
    @test isapprox(sum(m.density), 1.0; atol = T_in === Float32 ? 2e-7 : 1e-15)
    @test m.current[5] ≈ 3 / 4 * 2.0
    @test m.flux[5] ≈ 3 / 4 * 4.0
    @test m.temperature[5] == 0            # one particle has no velocity spread
    for j in (1, 2, 3, 7, 16)
        @test m.density[j] == 0
        @test m.temperature[j] == 0
    end
    @test all(isfinite, m.temperature)

    # a position no cell holds — non-finite, or a cell count beyond the `Int` range — is a
    # non-finite moment, and not an `InexactError` from inside the gather or the deposit, which
    # no outer solve can report
    for ξ in (T_in(NaN), T_in(Inf), -T_in(Inf), T_in(1e20) * Δx)
        j, t = GS._pic_node(ξ, Δx, 16)
        @test 1 <= j <= 16
        @test isnan(t)
        value, slope = GS.pic_gather(E, ξ, Δx, 16)
        @test isnan(value) && isnan(slope)
    end
    hostile = DepositedMoments(
        zeros(T_out, 16), zeros(T_out, 16), zeros(T_out, 16), zeros(T_out, 16))
    GS.deposit_pic_moments!(
        hostile, [SVector(T_in(NaN), T_in(1))], zeros(T_in, 16), nothing, h, Δx, 16)
    @test !all(isfinite, hostile.density)
    @test !all(isfinite, hostile.current)
    @test !all(isfinite, hostile.flux)

    # the deposit accumulates in the canonical order of the batch, so the association of these
    # three velocities at one node is the batch's index order: the pairwise cancellation leaves the
    # third velocity's contribution, and any other order loses it
    mo = DepositedMoments(
        zeros(T_out, 16), zeros(T_out, 16), zeros(T_out, 16), zeros(T_out, 16))
    cancel = [SVector(x_node, T_in(1e16)), SVector(x_node, -T_in(1e16)),
        SVector(x_node, one(T_in))]
    cancel_ps = [GS.PIC1DParams(x_node, zero(T_in), zero(T_in)) for _ in 1:3]
    GS.deposit_pic_moments!(mo, cancel, zeros(T_in, 16), cancel_ps, h, Δx, 16)
    @test mo.current[5] == 3 / 4          # (3/4·1e16 − 3/4·1e16) + 3/4·1, and not 1.0
    @test mo.density[5] == 3 * 3 / 4

    # the inner options of a batch are absolute only, so a repeat evaluation stops at 0 iterations
    options = GS._batch_inner_options(prob, T_in(1e-6))
    @test options.f_abstol == T_in(1e-6)
    @test options.f_reltol == 0

    # the default eliminated set is the batch's own index block
    inner = NonlinearProblem((y, c) -> y .- c)
    blocks = BatchEliminated((F, x, m, s) -> F, inner, [SVector(0.0) for _ in 1:3],
        (m, Y, s, ps) -> m, DepositedMoments(zeros(2), zeros(2), zeros(2), zeros(2)))
    @test eliminated_indices(blocks) == (1, 2, 3)
    # one index per unknown: a system of two unknowns takes two, and a set of another length is
    # refused
    pairs = BatchEliminated((F, x, m, s) -> F, inner, [SVector(0.0, 0.0) for _ in 1:3],
        (m, Y, s, ps) -> m, DepositedMoments(zeros(2), zeros(2), zeros(2), zeros(2)))
    @test eliminated_indices(pairs) == Tuple(1:6)
    @test_throws DimensionMismatch BatchEliminated(
        (F, x, m, s) -> F, inner, [SVector(0.0, 0.0) for _ in 1:3], (m, Y, s, ps) -> m,
        DepositedMoments(zeros(2), zeros(2), zeros(2), zeros(2)); eliminated_indices = 1:3)
end

@testset "Check 3: the deposit is deterministic, $T_in in Float64" for T_in in REAL_ELTYPES
    prob, E0 = GS.make_pic_elimination_problem(T_in, Float64; N_x = 16, N_p = 64)
    F = similar(E0)
    reset_batch!(prob)
    residual!!(F, prob, E0, nothing)
    m0 = deposited_moments(prob)
    reference = (copy(m0.current), copy(m0.density), copy(m0.flux), copy(m0.temperature))
    for _ in 1:100
        reset_batch!(prob)
        residual!!(F, prob, E0, nothing)
        mk = deposited_moments(prob)
        @test mk.current == reference[1]
        @test mk.density == reference[2]
        @test mk.flux == reference[3]
        @test mk.temperature == reference[4]
    end
    # a deposit that writes fewer than four moments, or in another order, changes these: the four
    # are the moments of the same batch state
    @test reference[1] != reference[2] && reference[3] != reference[4]
end

@testset "Check 4: the warm start reports 0 inner iterations on a repeat" begin
    T_out = Float64
    for T_in in REAL_ELTYPES
        @testset "$T_in in $T_out" begin
            prob, E0 = GS.make_pic_elimination_problem(T_in, T_out; N_x = 16, N_p = 64)
            F = similar(E0)
            reset_batch!(prob)
            # the tolerance of an evaluation is the schedule's, not the cap: at `E0` the cap is
            # sixteen times the schedule, so a repeat at the cap reports 0 iterations as well
            first_tol = GS._batch_inner_tolerance(prob)
            @test first_tol < prob.inner_atol_cap
            residual!!(F, prob, E0, nothing)
            @test batch_summary(prob).total_iterations > 0
            @test prob.last_inner_tol == first_tol
            # one evaluation on, the schedule is narrower still, and the repeat re-uses it
            scheduled = GS._batch_inner_tolerance(prob)
            @test scheduled < prob.inner_atol_cap
            residual!!(F, prob, E0, nothing)
            @test prob.last_inner_tol == scheduled
            first_F = copy(F)
            residual!!(F, prob, E0, nothing; repeat_same_tol = true)
            summary = batch_summary(prob)
            @test prob.last_inner_tol == scheduled     # identical across the two calls
            @test summary.max_iterations == 0
            @test summary.total_iterations == 0
            @test all(st -> st.iterations == 0, prob.statuses)
            @test F == first_F

            # a product does not disturb the warm start: after one it reports 0 iterations too
            prep = GS.prepare_jvp(AutoForwardDiff(), prob, F, E0, nothing)
            jv = similar(F)
            GS.jvp!!(jv, prep, prob, E0, one.(E0), nothing)
            residual!!(F, prob, E0, nothing; repeat_same_tol = true)
            @test batch_summary(prob).total_iterations == 0
        end
    end
end

@testset "Check 1: the adaptive quadratic inner tolerance, $T_in in Float64" for T_in in REAL_ELTYPES
    prob, E0 = GS.make_pic_elimination_problem(T_in, Float64; N_x = 16, N_p = 64)
    # the schedule: the floor `2 eps(R_in)` of the batch's own precision, and the quadratic term
    # `min(cap, g2^2)/2/sqrt(N_p)` of the outer residual above it
    exact = T_in === Float32 ? 1e-5 : 1e-12
    batch_floor = 2 * eps(T_in)
    cap_tol = 0.5 * prob.inner_atol_cap / sqrt(64)
    prob.g₂_prev = 0.05
    t_half = GS._batch_inner_tolerance(prob)
    prob.g₂_prev = 0.025
    t_quarter = GS._batch_inner_tolerance(prob)
    @test t_half > batch_floor
    @test t_quarter ≈ t_half / 4 rtol = exact        # quadratic in the outer residual
    @test t_quarter ≈ 0.5 * 0.025^2 / sqrt(64) rtol = exact
    prob.g₂_prev = 0.5
    @test GS._batch_inner_tolerance(prob) ≈ cap_tol rtol = exact
    prob.g₂_prev = 1e-12
    @test GS._batch_inner_tolerance(prob) == batch_floor   # floored at the batch's own round-off
    prob.g₂_prev = Inf
    @test GS._batch_inner_tolerance(prob) ≈ cap_tol rtol = exact
    prob.g₂_prev = NaN                  # an evaluation with no residual narrows nothing
    @test GS._batch_inner_tolerance(prob) ≈ cap_tol rtol = exact

    # and through a solve: `‖g₁‖ < ‖g₂(prev)‖²` strictly at every recorded evaluation where the
    # floor does not bind, and under the coarse ceiling where it does
    reset_batch!(prob)
    tol = T_in === Float32 ? 2e-4 : 1e-8
    _, status = solve(prob, copy(E0), R5(); f_abstol = tol, f_reltol = 0.0)
    @test status.code == SUCCESS
    @test status.f_calls > 0
    @test status.jvp_calls > 0
    @test length(prob.g₁_history) == length(prob.g₂_prev_history) ==
          length(prob.eliminated_index_log)
    @test length(prob.g₁_history) >= 2
    @test prob.g₂_prev_history[1] == Inf
    loose = collect(zip(prob.g₁_history, prob.g₂_prev_history))
    # The ceiling branch runs only on a record where `g₂² ≤ 4 eps(R_in) √N_p`, and the converging
    # solve has no such record: all of its evaluations sit above the floor. The solve Check 6 makes
    # at `1e-10` does reach the floored region (52 of 55 records at `Float32`, one of six at
    # `Float64`), so the testset solves at that tolerance too, and counts the records in the region
    # before it bounds one of them.
    reset_batch!(prob)
    solve(prob, copy(E0), R5(); f_abstol = 1e-10, f_reltol = 0.0, max_iterations = 25)
    tight = collect(zip(prob.g₁_history, prob.g₂_prev_history))
    @test length(tight) >= 2
    # the floor binds where `min(cap, g₂²)/2/√N_p` is below `2 eps(R_in)`, below `g₂² = 4 eps √N_p`
    n_p = length(prob.Y)
    bound = 4 * eps(T_in) * sqrt(n_p)
    ceiling = 32 * eps(T_in) * sqrt(n_p)
    @test count(p -> !(p[2]^2 > bound), tight) > 0
    for pairs in (loose, tight)
        for (g1, g2) in pairs
            if g2^2 > bound
                @test g1 < g2^2
            else
                @test g1 <= ceiling
            end
        end
        # and where the floor does not bind, the recorded inner residual is under the schedule
        for k in 2:length(pairs)
            g2 = pairs[k][2]
            if g2^2 > bound
                @test pairs[k][1] <= 0.5 * min(prob.inner_atol_cap, g2^2) * (1 + 1e-6)
            end
        end
    end
end

@testset "The ceiling of a failed batch: NaN above it, the deposit below it" begin
    # A batch that did not converge has no outer residual when its norm is above
    # `32 eps(R_in) √N_p`, and `NaN` is what the evaluation writes; at or below the ceiling the batch
    # stopped at the floor of its own arithmetic and its deposit is the residual to that accuracy.
    # The inner residual here is the constant `tiny`, which no step can change: every system fails
    # with the same norm, the batch's is `√N_p · tiny`, and the two cases sit at 2.1 times the
    # ceiling and at 0.56 of it.
    ceiling = 32 * eps(Float64) * sqrt(8)
    for (tiny, nan_expected) in ((1.5e-14, true), (4e-15, false))
        inner = NonlinearProblem((y, c) -> SVector(tiny, zero(tiny)))
        p = BatchEliminated(
            (F, x, m, s) -> (F .= x), inner, [SVector(0.5, 0.5) for _ in 1:8],
            (m, Y, s, ps) -> fill!(m.current, 1.0),
            DepositedMoments(zeros(4), zeros(4), zeros(4), zeros(4));
            inner_atol_cap = 1e-16)
        reset_batch!(p)
        F = zeros(4)
        residual!!(F, p, ones(4), nothing)
        summary = batch_summary(p)
        @test !summary.all_converged
        @test summary.failure_count == 8
        ratio = summary.fnorm / ceiling
        # the crossing case is above the ceiling and below three times it: a ceiling three times
        # as loose reports the failed batch as one stopped at its floor, and keeps its deposit
        @test nan_expected ? 1 < ratio < 3 : ratio < 1
        @test nan_expected ? all(isnan, F) : all(isfinite, F)
    end
end

@testset "Check 5: the eliminated index set is fixed over a solve, $T_in in Float64" for T_in in REAL_ELTYPES
    prob, E0 = GS.make_pic_elimination_problem(T_in, Float64; N_x = 16, N_p = 64)
    fixed = eliminated_indices(prob)
    @test fixed == Tuple(17:144)
    reset_batch!(prob)
    @test isempty(prob.eliminated_index_log)
    solve(prob, copy(E0), R5(); f_abstol = T_in === Float32 ? 2e-4 : 1e-8, f_reltol = 0.0)
    @test !isempty(prob.eliminated_index_log)
    @test all(==(fixed), prob.eliminated_index_log)
    @test eliminated_indices(prob) == fixed
end

@testset "Check 6: a Float32 batch inside a Float64 outer Newton" begin
    prob, E0 = GS.make_pic_elimination_problem(Float32, Float64; N_x = 16, N_p = 64)
    reset_batch!(prob)
    _, status = solve(prob, copy(E0), R5(); f_abstol = 2e-4, f_reltol = 0.0)
    @test status.code == SUCCESS
    @test status.fnorm <= 2e-4
    reset_batch!(prob)
    _, stalled = solve(prob, copy(E0), R5(); f_abstol = 1e-10, f_reltol = 0.0,
        max_iterations = 25)
    @test stalled.code == STALLED
    @test stalled.code != SINGULAR
    @test stalled.fnorm > 1e-10

    # the product's step is the batch's own: `√eps(Float32)`, not `√eps(Float64)`, which the
    # plateau of a `Float32` residual swallows
    F = similar(E0)
    reset_batch!(prob)
    residual!!(F, prob, E0, nothing)
    # the whole residual is evaluated in the batch's precision, its linear term and its sum too,
    # so every value it writes is a `Float32` value whatever the outer iterate's type
    @test all(v -> Float32(v) == v, F)
    prep = GS.prepare_jvp(AutoForwardDiff(), prob, F, E0, nothing)
    @test prep.ε ≈ sqrt(eps(Float32))
    @test prep.tol == 2 * eps(Float32)
    jv = similar(F)
    v = copy(E0) ./ norm(E0)
    GS.jvp!!(jv, prep, prob, E0, v, nothing)
    @test !iszero(norm(jv))
    # against a central difference at a step the plateau cannot swallow, both evaluations at the
    # batch's floor so that the difference is the field's response and not the tolerance's
    far = 1e-2
    prob.last_inner_tol = 2 * eps(Float32)
    GS.residual!!(F, prob, E0 .+ far .* v, nothing; repeat_same_tol = true)
    Fp = copy(F)
    GS.residual!!(F, prob, E0 .- far .* v, nothing; repeat_same_tol = true)
    central = (Fp .- F) ./ (2 * far)
    @test isapprox(jv, central; rtol = 1e-2, atol = 1e-6 * norm(central))
end

@testset "Reduced-space elimination: construction, records, and hostile input" begin
    prob, E0 = GS.make_pic_elimination_problem(Float64, Float64; N_x = 8, N_p = 16)
    @test prob.workgroupsize == 64
    @test prob.inner_atol_cap == 0.01
    @test prob.g₂_prev == Inf
    @test isempty(prob.g₁_history) && isempty(prob.g₂_prev_history)
    @test prob.Y !== prob.Y_init && prob.Y_init == prob.Y_anchor
    # the initial guess is not mutated by the constructor or by a solve
    Y₀ = copy(prob.Y)
    reset_batch!(prob)
    @test prob.Y == Y₀
    residual!!(similar(E0), prob, E0, nothing)
    @test prob.outer_evaluations == 1
    reset_batch!(prob)
    @test prob.outer_evaluations == 0 && prob.g₂_prev == Inf
    @test all(st -> st.iterations == 0, prob.statuses)

    # a batch is solved by a matrix-free outer Newton only
    @test_throws ArgumentError solve(prob, copy(E0), Newton())
    # whose product is the batch's own difference: another AD back end is refused by name, not
    # left to the DifferentiationInterface preparation, which reads a field the batch does not have
    @test_throws ArgumentError solve(prob, copy(E0),
        Newton(; jacobian = GS.AutoFiniteDiff(), linsolve = GMRES(; maxiter = 16)))
    # in the precision the difference sets, which a `jvp_eltype` would replace
    @test_throws ArgumentError solve(prob, copy(E0),
        Newton(; linsolve = GMRES(; maxiter = 16, jvp_eltype = Float32)))
    # a wrong inner options precision, an empty batch, a bad cap, a bad index set
    moments = DepositedMoments(zeros(2), zeros(2), zeros(2), zeros(2))
    inner = NonlinearProblem((y, c) -> y .- c)
    @test_throws ArgumentError BatchEliminated(
        (F, x, m, s) -> F, inner, [SVector(0.0)], (m, Y, s, ps) -> m, moments;
        inner_options = Options(Float32))
    @test_throws ArgumentError BatchEliminated(
        (F, x, m, s) -> F, inner, SVector{0, SVector{1, Float64}}(), (m, Y, s, ps) -> m,
        moments)
    @test_throws ArgumentError BatchEliminated(
        (F, x, m, s) -> F, inner, [SVector(0.0)], (m, Y, s, ps) -> m, moments;
        inner_atol_cap = -1.0)
    @test_throws ArgumentError BatchEliminated(
        (F, x, m, s) -> F, inner, [SVector(0.0)], (m, Y, s, ps) -> m, moments;
        eliminated_indices = (1, 1))
    @test_throws DimensionMismatch BatchEliminated(
        (F, x, m, s) -> F, inner, [SVector(0.0), SVector(1.0)], (m, Y, s, ps) -> m, moments;
        per_system = [1.0])
    @test_throws ArgumentError BatchEliminated(
        (F, x, m, s) -> F, inner, [SVector(0.0)], (m, Y, s, ps) -> m, moments;
        workgroupsize = 0)
    # the cap is finite: `Inf` and `NaN` are not a tolerance
    for bad_cap in (Inf, NaN)
        @test_throws ArgumentError BatchEliminated(
            (F, x, m, s) -> F, inner, [SVector(0.0)], (m, Y, s, ps) -> m, moments;
            inner_atol_cap = bad_cap)
    end

    # the workgroup size reaches the launch: the CPU device refuses one above its 4096
    # work-items, which a launch that dropped the keyword accepts
    @test GS._validate_workgroupsize(5000) == 5000
    @test_throws ArgumentError solve_batch!(
        [zero(SVector{2, Float64}) for _ in 1:4],
        similar([zero(SVector{2, Float64}) for _ in 1:4], SolverStatus{Float64}),
        NonlinearProblem((y, c) -> y .- c), Newton(),
        PerSystem([SVector(1.0, 2.0) for _ in 1:4]); workgroupsize = 5000)
    # every `solve_batch!` form takes it: each refuses a zero, which the backend would accept, and
    # the reparametrized and stationarity forms run a launch at a real size. The stationarity
    # objective is a scalar function of the pair `(x, p)`, whose gradient is the residual that the
    # batch of `SVector` roots solves: the residual evaluates it at a `Dual` field with a second
    # argument, so a one-argument `x -> ...` has no stationarity state for the kernel to compile.
    stat = GS.StationarityProblem((x, p) -> sum(abs2, x) / 2 - sum(x))
    Xs = [zero(SVector{2, Float64}) for _ in 1:4]
    Ss = similar(Xs, SolverStatus{Float64})
    rep = GS.Reparametrized(NonlinearProblem((x, p) -> x .- 1.0), (y, p) -> 2 * y, nothing)
    @test solve_batch!(Xs, rep, Newton(); workgroupsize = 2).SUCCESS == 4
    @test all(st -> st.code == SUCCESS,
        solve_batch!(Xs, Ss, rep, Newton(); workgroupsize = 2))
    @test solve_batch!(Xs, stat, Newton(); workgroupsize = 2).SUCCESS == 4
    @test all(st -> st.code == SUCCESS,
        solve_batch!(Xs, Ss, stat, Newton(); workgroupsize = 2))
    for f in (X -> solve_batch!(X, stat, Newton(); workgroupsize = 0),
        X -> solve_batch!(X, Ss, stat, Newton(); workgroupsize = 0),
        X -> solve_batch!(X, rep, Newton(); workgroupsize = 0),
        X -> solve_batch!(X, Ss, rep, Newton(); workgroupsize = 0))
        @test_throws ArgumentError f(Xs)
    end
    # the refusal comes before the return of an empty batch, as it does in the plain forms
    X_empty = eltype(Xs)[]
    S_empty = similar(X_empty, SolverStatus{Float64})
    for f in (() -> solve_batch!(X_empty, stat, Newton(); workgroupsize = 0),
        () -> solve_batch!(X_empty, S_empty, stat, Newton(); workgroupsize = 0),
        () -> solve_batch!(X_empty, rep, Newton(); workgroupsize = 0),
        () -> solve_batch!(X_empty, S_empty, rep, Newton(); workgroupsize = 0))
        @test_throws ArgumentError f()
    end
    # and the size it validated reaches the launch on every form: a launch that dropped the keyword
    # accepts 5000, which the CPU device refuses
    @test_throws ArgumentError solve_batch!(Xs, rep, Newton(); workgroupsize = 5000)
    @test_throws ArgumentError solve_batch!(
        copy(Xs), Ss, rep, Newton(); workgroupsize = 5000)
    @test_throws ArgumentError solve_batch!(Xs, stat, Newton(); workgroupsize = 5000)
    @test_throws ArgumentError solve_batch!(
        copy(Xs), Ss, stat, Newton(); workgroupsize = 5000)

    # an outer iterate of another length is refused, not resized into an `@inbounds` read past
    # the deposited moments and the shared field
    for n in (7, 9)
        reset_batch!(prob)
        x_bad = n < 8 ? E0[1:n] : vcat(E0, zeros(n - 8))
        @test_throws DimensionMismatch residual!!(zeros(n), prob, x_bad, nothing)
        @test_throws DimensionMismatch solve(prob, x_bad, R5())
    end
    @test isempty(prob.g₁_history)        # a refused evaluation records nothing

    # a Jacobian–vector product solves into a status slot of its own, so it leaves the statuses
    # of the anchor evaluation as they were
    reset_batch!(prob)
    Fr = similar(E0)
    residual!!(Fr, prob, E0, nothing)
    anchor_statuses = copy(prob.statuses)
    anchor_summary = batch_summary(prob)
    prep = GS.prepare_jvp(AutoForwardDiff(), prob, Fr, E0, nothing)
    GS.jvp!!(similar(Fr), prep, prob, E0, one.(E0), nothing)
    @test prob.statuses == anchor_statuses
    @test batch_summary(prob) == anchor_summary
    # a zero direction has a zero product, and no step to divide by
    Jz = fill(NaN, length(E0))
    GS.jvp!!(Jz, prep, prob, E0, zero(E0), nothing)
    @test all(iszero, Jz)

    # the step scales with the iterate: on a field of order 1e3, an unscaled `√eps(Float32)` step
    # is below the batch's resolution and the product loses its `I/Δt` term. The `Float64` batch,
    # whose resolution that step clears, is the reference
    function batch_jvp(T_in, shift)
        pb, Eb = GS.make_pic_elimination_problem(T_in, Float64)
        xb = Eb .+ shift
        Fb = similar(xb)
        reset_batch!(pb)
        residual!!(Fb, pb, xb, nothing)
        pp = GS.prepare_jvp(AutoForwardDiff(), pb, Fb, xb, nothing)
        Jb = similar(Fb)
        GS.jvp!!(Jb, pp, pb, xb, fill(1 / sqrt(length(xb)), length(xb)), nothing)
        return Jb
    end
    J32 = batch_jvp(Float32, 1e3)
    J64 = batch_jvp(Float64, 1e3)
    @test norm(J32 - J64) / norm(J64) < 1e-2

    # an inner batch that fails leaves no outer residual: the deposit of a batch that did not
    # converge is not the value of the reduced residual. Its seventh system has no real root, and
    # the analytic Jacobian keeps the derivative out of the batch kernel; `c[2]` is the system's
    # parameter, the second half of what `BatchParams` passes
    inner_fail = NonlinearProblem(
        (y, c) -> SVector(y[1]^2 - c[2][1], y[2]^2 - c[2][2]),
        (y, c) -> SMatrix{2, 2}(2 * y[1], zero(y[1]), zero(y[1]), 2 * y[2]))
    Y_fail = [SVector(1.2, 1.8) for _ in 1:8]
    ps_fail = [i == 7 ? SVector(-1.0, 3.0) : SVector(2.0, 3.0) for i in 1:8]
    fail = BatchEliminated(
        (F, x, m, s) -> (F .= x), inner_fail, Y_fail,
        (m, Y, s, ps) -> fill!(m.current, 1.0),
        DepositedMoments(zeros(4), zeros(4), zeros(4), zeros(4));
        per_system = ps_fail, inner_atol_cap = 1e-6)
    reset_batch!(fail)
    Ffail = zeros(4)
    residual!!(Ffail, fail, ones(4), nothing)
    @test !batch_summary(fail).all_converged
    @test !all(isfinite, Ffail)
    @test !isfinite(fail.g₂_prev)
    _, fail_status = solve(fail, ones(4), R5())
    @test fail_status.code == NONFINITE

    # a particle at a position no cell holds is a non-finite residual and a status, not an
    # `InexactError` from inside the kernel
    nan_prob, nan_E0 = GS.make_pic_elimination_problem(Float64, Float64; N_x = 8, N_p = 16)
    nan_prob.Y[1] = SVector(NaN, 0.4)
    nan_prob.Y_init[1] = SVector(NaN, 0.4)
    reset_batch!(nan_prob)
    Fnan = similar(nan_E0)
    residual!!(Fnan, nan_prob, nan_E0, nothing)
    @test !all(isfinite, Fnan)
    @test !batch_summary(nan_prob).all_converged
    _, nan_status = solve(nan_prob, copy(nan_E0), R5())
    @test nan_status.code == NONFINITE

    # a counted residual adds to the `f_calls` of the workspace, so the trial points of a line
    # search reach the status: both of the residual's call forms count
    ws = GS.init_gmres_workspace(GMRES(; maxiter = 16), E0)
    ws.f_calls = Int32(0)
    counted = GS.counting_problem(prob, ws).F
    Fc = similar(E0)
    counted(Fc, E0, nothing)
    @test ws.f_calls == Int32(1)
    counted(E0, nothing)
    @test ws.f_calls == Int32(2)
end

@testset "Reduced-space elimination: inference, allocations, and JET" begin
    prob, E0 = GS.make_pic_elimination_problem(Float64, Float64; N_x = 8, N_p = 16)
    F = similar(E0)
    reset_batch!(prob)
    residual!!(F, prob, E0, nothing)
    S = prob.statuses
    h = 0.1
    Δx = 2π / 8
    grid = fill(0.3, 8)
    ps = GS.PIC1DParams(1.1, 0.4, 0.2)
    c = (grid, ps)
    y = SVector(1.15, 0.45)
    @test (@inferred GS.pic_inner_residual(y, c, h, Δx, 8)) isa SVector{2, Float64}
    @test (@inferred GS.pic_inner_jacobian(y, c, h, Δx, 8)) isa SMatrix{2, 2, Float64, 4}
    @test (@inferred batch_summary(S)) isa BatchSummary{Float64}
    @test (@inferred GS._batch_inner_tolerance(prob)) isa Float64
    @jet begin
        JET.@test_opt target_modules = (GeometricSolvers,) GS.pic_inner_residual(
            y, c, h, Δx, 8)
        JET.@test_opt target_modules = (GeometricSolvers,) batch_summary(S)
        JET.@test_opt target_modules = (GeometricSolvers,) GS._batch_inner_tolerance(prob)
    end
    # the barrier's argument has a concrete type and the call is `SMatrix` arithmetic, so these
    # hold under `--check-bounds=yes` as well
    @test allocations(collect, y) > 0
    inner_at(yy) = GS.pic_inner_residual(yy, c, h, Δx, 8)
    @test allocations(inner_at, y) == 0
    gather(ξ) = GS.pic_gather(grid, ξ, Δx, 8)
    @test allocations(gather, 1.1) == 0
end

# `(Φ⁺)ᴴ w` from the static SVD of `Φ = 2^k A₀`, at an exponent `e` of the factor's scale above 0,
# in the normal range below 0, and below `-exponent(floatmax)`, where the static SVD of a matrix of
# subnormal entries takes its exponent: `2^-e` is not representable there, and the scale must be
# applied to each coefficient by `ldexp2`. The bound has a second term because `w` is not scaled up:
# at a subnormal `k` the products `Vᴴ w` run on subnormal numbers and keep only
# `k - exponent(nextfloat(zero(R)))` bits, a relative error of up to
# `2^(exponent(nextfloat(zero(R))) - k)` (issue #250).
@testset "(Φ⁺)ᴴ w from a static SVD at every scale exponent, $T" for T in ELTYPES
    R = real(T)
    A₀ = [4.0 1.0 0.5; 1.0 5.0 0.25; 0.5 0.25 3.0]
    B₀ = A₀[:, 1:2]
    w₀ = [1.0, -2.0, 0.5]
    lift(A) = T <: Complex ? A .+ im .* A ./ 2 : A
    emax = exponent(floatmax(R))
    ks = (emax - 23, -emax + 23, -emax - 3, exponent(nextfloat(zero(R))) + 14)
    @testset "$(size(A, 1)) × $(size(A, 2)), k = $k" for A in (A₀, B₀), k in ks

        m, n = size(A)
        # exact: `2^k` is representable, and each entry has a mantissa of at most 3 bits
        Φ = SMatrix{m, n, T}(T.(lift(A)) .* ldexp(one(R), k))
        w = SVector{n, T}(T.(w₀[1:n]) .* ldexp(one(R), k))
        out = GS._pinv_adj_mul_r1(GS.factorize!!(nothing, SVDFactorization(), Φ), Φ, w)
        # `(Φ⁺)ᴴ w` in `BigFloat`: `Φᴴ \ w` for the square `Φ`, `Φ (Φᴴ Φ)⁻¹ w` for the 3 × 2 one
        Φb = big.(Matrix(Φ))
        ref = m == n ? Φb' \ big.(Vector(w)) : Φb * ((Φb' * Φb) \ big.(Vector(w)))
        relerr = norm(big.(Vector(out)) - ref) / norm(ref)
        @test all(isfinite, out)
        @test relerr ≤
              8 * (eps(R) * cond(A) + ldexp(one(R), exponent(nextfloat(zero(R))) - k))
    end
end

# A `Float32` factor of a `Float64` matrix at `2^-130`: the factor's exponent `e` is below
# `-exponent(floatmax(Float32))`, so the scale `2^-e` is not representable in `Float32` either. `w`
# is a normal `Float64` vector, so the bound is the `Float32` one.
@testset "(Φ⁺)ᴴ w from a Float32 static SVD of a $T matrix at 2^-130" for T in filter(
    T -> real(T) === Float64, ELTYPES)
    A₀ = [4.0 1.0 0.5; 1.0 5.0 0.25; 0.5 0.25 3.0]
    lift(A) = T <: Complex ? A .+ im .* A ./ 2 : A
    @testset "$(size(A, 1)) × $(size(A, 2))" for A in (A₀, A₀[:, 1:2])
        m, n = size(A)
        Φ = SMatrix{m, n, T}(T.(lift(A)) .* ldexp(1.0, -130))
        w = SVector{n, T}(T[1.0, -2.0, 0.5][1:n] .* ldexp(1.0, -130))
        out = GS._pinv_adj_mul_r1(GS.factorize!!(nothing, SVDFactorization(Float32), Φ), Φ, w)
        Φb = big.(Matrix(Φ))
        ref = m == n ? Φb' \ big.(Vector(w)) : Φb * ((Φb' * Φb) \ big.(Vector(w)))
        @test all(isfinite, out)
        @test norm(big.(Vector(out)) - ref) / norm(ref) ≤ 8 * eps(Float32) * cond(A)
    end
end

# A `Float64` factor of a `Float32` matrix whose largest entry has the exponent `e = -2`: the
# coefficient `vₖᴴ w` of `w = 2^126 w₀` times `2^-e` is `2^128` and leaves the `Float32` range,
# while the coefficient over the scaled singular value, `2^128 / 1.5` and `2^128 / 1.8`, and the
# result are finite. The scale is applied in the wider type of the factor, before the division.
# A complex `T` takes `w₀ = 1 + i`, whose parts each reach `2^128`.
@testset "(Φ⁺)ᴴ w from a Float64 static SVD of a $T matrix, a coefficient above floatmax(Float32)" for T in filter(
    T -> real(T) === Float32, ELTYPES)
    w₀ = T <: Complex ? T(1 + im) : one(T)
    @testset "$(size(A, 1)) × $(size(A, 2))" for A in ([0.375;;], [0.375; 0.25;;])
        m, n = size(A)
        Φ = SMatrix{m, n, T}(T.(A))
        w = SVector{n, T}(fill(w₀ * ldexp(1.0f0, 126), n))
        fac = GS.factorize!!(nothing, SVDFactorization(Float64), Φ)
        @test fac.scale_exponent == -2
        out = GS._pinv_adj_mul_r1(fac, Φ, w)
        Φb = big.(Matrix(Φ))
        ref = m == n ? Φb' \ big.(Vector(w)) : Φb * ((Φb' * Φb) \ big.(Vector(w)))
        @test all(isfinite, out)
        @test norm(big.(Vector(out)) - ref) / norm(ref) ≤ 8 * eps(Float32) * cond(A)
    end
end

@testset "VariableProjection Tikhonov inner_regularization" begin
    # Non-trivial separable residual r(y, z) = r₀(z) + Φ(z) y with m = 5, n_y = 2, n_z = 2
    # (plus a m = 2 square case to exercise StaticSVD alongside StaticRectSVD).
    # Parameter `p` switches between full-rank (`:full`) and rank-deficient (`:rank1`) Φ(z).
    t_grid = (0.15, 0.45, 0.85, 1.35, 1.9)
    y_target = (0.7, -1.1, 0.4, 1.3, -0.6)

    function r_tikh_r1(x, p)
        T = eltype(x)
        y1, y2, z1, z2 = x[1], x[2], x[3], x[4]
        return SVector{5, T}(ntuple(5) do i
            t = T(t_grid[i])
            φ1 = exp(-z1 * t)
            φ2 = p === :rank1 ? T(2.5) * φ1 : cos(z2 * t + T(0.3) * z1)
            r0 = T(0.25) * sin(z1 * t + z2) - T(y_target[i])
            r0 + φ1 * y1 + φ2 * y2
        end)
    end

    function r_tikh_sq_r1(x, p)
        T = eltype(x)
        y1, y2, z1, z2 = x[1], x[2], x[3], x[4]
        return SVector{2, T}(
            T(0.25) * sin(z1 + z2) - T(0.7) + exp(-z1 * T(0.3)) * y1 +
            (p === :rank1 ? T(2.5) * exp(-z1 * T(0.3)) : cos(z2 * T(0.3) + T(0.3) * z1)) *
            y2,
            T(0.25) * sin(T(1.2) * z1 + z2) + T(1.1) + exp(-z1 * T(1.2)) * y1 +
            (p === :rank1 ? T(2.5) * exp(-z1 * T(1.2)) : cos(z2 * T(1.2) + T(0.3) * z1)) *
            y2
        )
    end

    # Array and JLArray compatible in-place residual (no scalar indexing on GPU arrays)
    const_t_host = collect(t_grid)
    const_yt_host = collect(y_target)
    function r_tikh_r3!(r, x, p)
        T = eltype(x)
        # Extract scalars only for CPU Arrays; for JLArray use broadcasted array ops via p
        if r isa Array
            y1, y2, z1, z2 = x[1], x[2], x[3], x[4]
            @inbounds for i in 1:5
                t = T(t_grid[i])
                φ1 = exp(-z1 * t)
                φ2 = p === :rank1 ? T(2.5) * φ1 : cos(z2 * t + T(0.3) * z1)
                r0 = T(0.25) * sin(z1 * t + z2) - T(y_target[i])
                r[i] = r0 + φ1 * y1 + φ2 * y2
            end
        else
            # p = (t_dev, yt_dev, rank1_flag, e_y1, e_y2, e_z1, e_z2)
            t_d, yt_d, is_r1, ey1, ey2, ez1, ez2 = p
            y1 = sum(x .* ey1)
            y2 = sum(x .* ey2)
            z1 = sum(x .* ez1)
            z2 = sum(x .* ez2)
            φ1 = exp.(-z1 .* t_d)
            φ2 = is_r1 ? (T(2.5) .* φ1) : cos.(z2 .* t_d .+ T(0.3) .* z1)
            r0 = T(0.25) .* sin.(z1 .* t_d .+ z2) .- yt_d
            r .= r0 .+ φ1 .* y1 .+ φ2 .* y2
        end
        return r
    end

    function ref_tikh(z, p, λ::Real)
        T = eltype(z)
        R = real(T)
        m = 5
        Φ = Matrix{T}(undef, m, 2)
        r0 = Vector{T}(undef, m)
        z1, z2 = z[1], z[2]
        for i in 1:m
            t = T(t_grid[i])
            φ1 = exp(-z1 * t)
            φ2 = p === :rank1 ? T(2.5) * φ1 : cos(z2 * t + T(0.3) * z1)
            Φ[i, 1] = φ1
            Φ[i, 2] = φ2
            r0[i] = T(0.25) * sin(z1 * t + z2) - T(y_target[i])
        end
        y_star = -(Φ' * Φ + R(λ) * I) \ (Φ' * r0)
        r_star = r0 + Φ * y_star
        # Analytic D = ∂_z r(y*, z)
        D = Matrix{T}(undef, m, 2)
        for i in 1:m
            t = T(t_grid[i])
            φ1 = Φ[i, 1]
            dφ1_dz1 = -t * φ1
            if p === :rank1
                dφ2_dz1 = T(2.5) * dφ1_dz1
                dφ2_dz2 = zero(T)
            else
                s = sin(z2 * t + T(0.3) * z1)
                dφ2_dz1 = -T(0.3) * s
                dφ2_dz2 = -t * s
            end
            dr0_dz1 = T(0.25) * t * cos(z1 * t + z2)
            dr0_dz2 = T(0.25) * cos(z1 * t + z2)
            D[i, 1] = dr0_dz1 + dφ1_dz1 * y_star[1] + dφ2_dz1 * y_star[2]
            D[i, 2] = dr0_dz2 + dφ2_dz2 * y_star[2]
        end
        P_kauf = I - Φ * ((Φ' * Φ + R(λ) * I) \ Φ')
        J_kauf = P_kauf * D
        return y_star, r_star, J_kauf
    end

    @testset "Constructor validation, properties, forwarding, and Adapt" begin
        prob_t = LeastSquaresProblem(r_tikh_r1, 5)
        vp_def = VariableProjection(prob_t, (1, 2); outer = (3, 4))
        @test vp_def.inner_regularization === nothing
        @test :inner_regularization in propertynames(vp_def)

        # λ = 0.0 is accepted regardless of linear_inner / linsolve
        vp_z1 = VariableProjection(
            prob_t, (1, 2); outer = (3, 4), linear_inner = false,
            inner_regularization = 0.0)
        @test vp_z1.inner_regularization == 0.0
        vp_z2 = VariableProjection(
            prob_t, (1, 2); outer = (3, 4), linsolve = QRFactorization(),
            inner_regularization = 0.0)
        @test vp_z2.inner_regularization == 0.0

        for bad in (-1e-4, -1, NaN, Inf, -Inf, "bad", 1.0 + 0.0im, true, false)
            @test_throws r"^ArgumentError: inner_regularization must be" VariableProjection(
                prob_t, (1, 2); outer = (3, 4), inner_regularization = bad)
        end
        @test_throws r"^ArgumentError: VariableProjection inner_regularization > 0 requires linear_inner = true$" VariableProjection(
            prob_t, (1, 2); outer = (3, 4), linear_inner = false,
            inner_regularization = 1e-3)
        @test_throws r"^ArgumentError: VariableProjection inner_regularization > 0 requires SVDFactorization" VariableProjection(
            prob_t, (1, 2); outer = (3, 4), linsolve = QRFactorization(),
            inner_regularization = 1e-3)

        # BlockEliminated forwarding and Adapt.adapt precision conversion
        vp_fwd = BlockEliminated(
            prob_t, (1, 2); outer = (3, 4), inner_regularization = 0.25)
        @test vp_fwd isa VariableProjection
        @test vp_fwd.inner_regularization == 0.25
        vp_f32 = Adapt.adapt(ToReal{Float32}(), vp_fwd)
        @test vp_f32.inner_regularization === 0.25f0
    end

    @testset "R1 inner solve, Kaufman and Golub-Pereyra Jacobians, $T" for T in ELTYPES
        R = real(T)
        prob_t = LeastSquaresProblem(r_tikh_r1, 5)
        z0 = T <: Complex ? SVector{2, T}(T(0.6 + 0.15im), T(0.9 - 0.1im)) :
             SVector{2, T}(T(0.6), T(0.9))
        y_init = zero(SVector{2, T})
        Y = SVector(1, 2)
        Z = SVector(3, 4)

        for tag in (:full, :rank1), λ in (0.35, 2.7)

            y_ref, r_ref, Jk_ref = ref_tikh(z0, tag, λ)
            vp_k = VariableProjection(
                prob_t, (1, 2); outer = (3, 4), jacobian_mode = :kaufman,
                inner_regularization = R(λ))
            vp_gp = VariableProjection(
                prob_t, (1, 2); outer = (3, 4), jacobian_mode = :golub_pereyra,
                inner_regularization = R(λ))

            y_got, r_got, x_got, failed, _ = GS._eliminate_vp_r1(
                vp_k, y_init, z0, tag, R(1), Y, Z)
            @test !failed
            tol_v = R === Float32 ? R(5e-5) : R(1e-12)
            @test isapprox(Vector(y_got), y_ref; rtol = tol_v, atol = tol_v)
            @test isapprox(Vector(r_got), r_ref; rtol = tol_v, atol = tol_v)

            Jk_got, _, _, jk_failed = GS._varpro_kaufman_r1(vp_k, x_got, tag, Y, Z, Val(5))
            @test !jk_failed
            @test isapprox(Matrix(Jk_got), Jk_ref; rtol = tol_v, atol = tol_v)

            Jgp_got, jgp_failed = GS._varpro_jacobian_r1(vp_gp, x_got, r_got, tag, Y, Z)
            @test !jgp_failed
            # Independent reference: ForwardDiff for real T, central finite differences for Complex
            if T <: Real
                Jgp_ref = ForwardDiff.jacobian(
                    z -> begin
                        _, r_z, _ = ref_tikh(z, tag, λ)
                        r_z
                    end,
                    Vector(z0))
                tol_j = R === Float32 ? R(1e-4) : R(1e-11)
            else
                δ = R === Float32 ? R(1e-3) : R(1e-6)
                Jgp_ref = Matrix{T}(undef, 5, 2)
                for j in 1:2
                    dz = SVector{2, T}(j == 1 ? T(δ) : zero(T), j == 2 ? T(δ) : zero(T))
                    _, rp, _ = ref_tikh(z0 + dz, tag, λ)
                    _, rm, _ = ref_tikh(z0 - dz, tag, λ)
                    Jgp_ref[:, j] = (rp - rm) / (2 * δ)
                end
                tol_j = R === Float32 ? R(5e-3) : R(1e-8)
            end
            @test isapprox(Matrix(Jgp_got), Jgp_ref; rtol = tol_j, atol = tol_j)
            # Nonzero residual: Golub-Pereyra second term must be active (not collapsed to Kaufman)
            @test norm(Matrix(Jgp_got) - Matrix(Jk_got)) > R(1e-3)
        end

        # Square m == n_y case exercises StaticSVD (in addition to StaticRectSVD above)
        prob_sq = LeastSquaresProblem(r_tikh_sq_r1, 2)
        vp_sq = VariableProjection(
            prob_sq, (1, 2); outer = (3, 4), jacobian_mode = :golub_pereyra,
            inner_regularization = R(0.4))
        y_sq, r_sq, x_sq, failed_sq, _ = GS._eliminate_vp_r1(
            vp_sq, y_init, z0, :rank1, R(1), Y, Z)
        @test !failed_sq
        @test all(isfinite, y_sq) && all(isfinite, r_sq)
        if T <: Real
            Jgp_sq, jsq_failed = GS._varpro_jacobian_r1(vp_sq, x_sq, r_sq, :rank1, Y, Z)
            @test !jsq_failed
            function ref_sq_res(z)
                Tz = eltype(z)
                z1, z2 = z[1], z[2]
                φ1 = SVector{2, Tz}(exp(-z1 * Tz(0.3)), exp(-z1 * Tz(1.2)))
                Φ = hcat(φ1, Tz(2.5) * φ1)
                r0 = SVector{2, Tz}(
                    Tz(0.25) * sin(z1 + z2) - Tz(0.7),
                    Tz(0.25) * sin(Tz(1.2) * z1 + z2) + Tz(1.1))
                y = -(Φ' * Φ + R(0.4) * I) \ (Φ' * r0)
                return r0 + Φ * y
            end
            Jfd_sq = ForwardDiff.jacobian(ref_sq_res, Vector(z0))
            tol_sq = T === Float32 ? R(2e-4) : R(1e-11)
            @test isapprox(Matrix(Jgp_sq), Jfd_sq; rtol = tol_sq, atol = tol_sq)
        end

        # λ = 0.0 agrees with inner_regularization = nothing
        vp_none = VariableProjection(
            prob_t, (1, 2); outer = (3, 4), jacobian_mode = :golub_pereyra)
        vp_zero = VariableProjection(
            prob_t, (1, 2); outer = (3, 4), jacobian_mode = :golub_pereyra,
            inner_regularization = zero(R))
        y_n, r_n, x_n, fn, _ = GS._eliminate_vp_r1(vp_none, y_init, z0, :full, R(1), Y, Z)
        y_z, r_z, x_z, fz, _ = GS._eliminate_vp_r1(vp_zero, y_init, z0, :full, R(1), Y, Z)
        @test !fn && !fz
        @test isapprox(y_n, y_z; rtol = 8 * eps(R))
        @test isapprox(r_n, r_z; rtol = 8 * eps(R))
        Jn, _ = GS._varpro_jacobian_r1(vp_none, x_n, r_n, :full, Y, Z)
        Jz, _ = GS._varpro_jacobian_r1(vp_zero, x_z, r_z, :full, Y, Z)
        @test isapprox(Jn, Jz; rtol = 8 * eps(R))
    end

    @testset "R3 CPU and JLArray (GPU, allowscalar=false) inner solve and Jacobians" begin
        prob_r3 = LeastSquaresProblem(r_tikh_r3!, 5)

        for T in ELTYPES
            R = real(T)
            z0 = T <: Complex ? T[0.6 + 0.15im, 0.9 - 0.1im] : T[0.6, 0.9]
            x0 = vcat(zeros(T, 2), z0)
            m_out = Newton(; linsolve = SVDFactorization(), globalization = LevenbergMarquardt())

            for tag in (:full, :rank1), λ in (0.35, 2.7)

                y_ref, r_ref, Jk_ref = ref_tikh(z0, tag, λ)
                vp_k = VariableProjection(
                    prob_r3, [1, 2]; outer = [3, 4], jacobian_mode = :kaufman,
                    inner_regularization = R(λ))
                vp_gp = VariableProjection(
                    prob_r3, [1, 2]; outer = [3, 4], jacobian_mode = :golub_pereyra,
                    inner_regularization = R(λ))

                st_k = init_state(m_out, vp_k, copy(x0), tag)
                GS._eliminate_vp_r3!(st_k.ws, vp_k, z0, tag)
                @test st_k.ws.inner_failures == 0
                tol_v = R === Float32 ? R(5e-5) : R(1e-12)
                @test isapprox(st_k.ws.y_warm, y_ref; rtol = tol_v, atol = tol_v)
                @test isapprox(st_k.ws.Fz_buf, r_ref; rtol = tol_v, atol = tol_v)

                Jk_r3 = Matrix{T}(undef, 5, 2)
                GS._varpro_kaufman_r3!(Jk_r3, st_k.ws, vp_k, tag)
                @test isapprox(Jk_r3, Jk_ref; rtol = tol_v, atol = tol_v)

                st_gp = init_state(m_out, vp_gp, copy(x0), tag)
                GS._eliminate_vp_r3!(st_gp.ws, vp_gp, z0, tag)
                @test st_gp.ws.inner_failures == 0
                Jgp_r3 = Matrix{T}(undef, 5, 2)
                GS._varpro_jacobian_r3!(Jgp_r3, st_gp.ws, vp_gp, tag)
                if T <: Real
                    Jgp_ref = ForwardDiff.jacobian(
                        z -> ref_tikh(z, tag, λ)[2], z0)
                    tol_j = R === Float32 ? R(1e-4) : R(1e-11)
                else
                    δ = R === Float32 ? R(1e-3) : R(1e-6)
                    Jgp_ref = Matrix{T}(undef, 5, 2)
                    for j in 1:2
                        dz = zeros(T, 2)
                        dz[j] = T(δ)
                        Jgp_ref[:, j] = (ref_tikh(z0 + dz, tag, λ)[2] -
                                         ref_tikh(z0 - dz, tag, λ)[2]) / (2 * δ)
                    end
                    tol_j = R === Float32 ? R(5e-3) : R(1e-8)
                end
                @test isapprox(Jgp_r3, Jgp_ref; rtol = tol_j, atol = tol_j)
                @test norm(Jgp_r3 - Jk_r3) > R(1e-3)
            end
        end

        # JLArray GPU path (DeviceSVD + KernelAbstractions _svd_tikhonov_scale_kernel!)
        for T in REAL_ELTYPES
            z0_h = T[0.6, 0.9]
            x0_d = JLArray(T[0, 0, 0.6, 0.9])
            z0_d = JLArray(z0_h)
            t_d = JLArray(T.(const_t_host))
            yt_d = JLArray(T.(const_yt_host))
            ey1 = JLArray(T[1, 0, 0, 0])
            ey2 = JLArray(T[0, 1, 0, 0])
            ez1 = JLArray(T[0, 0, 1, 0])
            ez2 = JLArray(T[0, 0, 0, 1])
            m_out = Newton(; linsolve = SVDFactorization(), globalization = LevenbergMarquardt())

            for is_r1 in (false, true)
                tag_h = is_r1 ? :rank1 : :full
                p_dev = (t_d, yt_d, is_r1, ey1, ey2, ez1, ez2)
                λ = T(0.35)
                y_ref, r_ref, Jk_ref = ref_tikh(z0_h, tag_h, λ)
                Jgp_ref = ForwardDiff.jacobian(z -> ref_tikh(z, tag_h, λ)[2], z0_h)

                vp_k = VariableProjection(
                    prob_r3, [1, 2]; outer = [3, 4], jacobian_mode = :kaufman,
                    inner_regularization = λ)
                vp_gp = VariableProjection(
                    prob_r3, [1, 2]; outer = [3, 4], jacobian_mode = :golub_pereyra,
                    inner_regularization = λ)

                st_k = init_state(m_out, vp_k, copy(x0_d), p_dev)
                GS._eliminate_vp_r3!(st_k.ws, vp_k, z0_d, p_dev)
                @test st_k.ws.inner_failures == 0
                tol_v = T === Float32 ? T(5e-5) : T(1e-11)
                @test isapprox(Array(st_k.ws.y_warm), y_ref; rtol = tol_v, atol = tol_v)
                @test isapprox(Array(st_k.ws.Fz_buf), r_ref; rtol = tol_v, atol = tol_v)

                Jk_d = JLArray(zeros(T, 5, 2))
                GS._varpro_kaufman_r3!(Jk_d, st_k.ws, vp_k, p_dev)
                @test isapprox(Array(Jk_d), Jk_ref; rtol = tol_v, atol = tol_v)

                st_gp = init_state(m_out, vp_gp, copy(x0_d), p_dev)
                GS._eliminate_vp_r3!(st_gp.ws, vp_gp, z0_d, p_dev)
                @test st_gp.ws.inner_failures == 0
                Jgp_d = JLArray(zeros(T, 5, 2))
                GS._varpro_jacobian_r3!(Jgp_d, st_gp.ws, vp_gp, p_dev)
                tol_j = T === Float32 ? T(2e-4) : T(1e-10)
                @test isapprox(Array(Jgp_d), Jgp_ref; rtol = tol_j, atol = tol_j)
            end
        end
    end

    @testset "Mixed-precision SVDFactorization with Tikhonov regularisation" begin
        prob_r1 = LeastSquaresProblem(r_tikh_r1, 5)
        prob_r3 = LeastSquaresProblem(r_tikh_r3!, 5)
        Y = SVector(1, 2)
        Z = SVector(3, 4)
        λ = 0.35

        for T in REAL_ELTYPES, TF in REAL_ELTYPES

            T === TF && continue
            z0_s = SVector{2, T}(T(0.6), T(0.9))
            y_ref, r_ref, _ = ref_tikh(Vector(z0_s), :full, λ)
            Jgp_ref = ForwardDiff.jacobian(z -> ref_tikh(z, :full, λ)[2], Vector(z0_s))
            tol_mp = (T === Float32 || TF === Float32) ? 2e-4 : 1e-11

            # R1 mixed precision
            vp1 = VariableProjection(
                prob_r1, (1, 2); outer = (3, 4), linsolve = SVDFactorization(TF),
                jacobian_mode = :golub_pereyra, inner_regularization = T(λ))
            y1, r1, x1, f1, _ = GS._eliminate_vp_r1(
                vp1, zero(SVector{2, T}), z0_s, :full, one(T), Y, Z)
            @test !f1
            @test isapprox(Vector(y1), y_ref; rtol = tol_mp, atol = tol_mp)
            @test isapprox(Vector(r1), r_ref; rtol = tol_mp, atol = tol_mp)
            J1, _ = GS._varpro_jacobian_r1(vp1, x1, r1, :full, Y, Z)
            @test isapprox(Matrix(J1), Jgp_ref; rtol = tol_mp, atol = tol_mp)

            # R3 mixed precision
            vp3 = VariableProjection(
                prob_r3, [1, 2]; outer = [3, 4], linsolve = SVDFactorization(TF),
                jacobian_mode = :golub_pereyra, inner_regularization = T(λ))
            m_out = Newton(; linsolve = SVDFactorization(), globalization = LevenbergMarquardt())
            st3 = init_state(m_out, vp3, vcat(zeros(T, 2), Vector(z0_s)), :full)
            GS._eliminate_vp_r3!(st3.ws, vp3, Vector(z0_s), :full)
            @test st3.ws.inner_failures == 0
            @test isapprox(st3.ws.y_warm, y_ref; rtol = tol_mp, atol = tol_mp)
            J3 = Matrix{T}(undef, 5, 2)
            GS._varpro_jacobian_r3!(J3, st3.ws, vp3, :full)
            @test isapprox(J3, Jgp_ref; rtol = tol_mp, atol = tol_mp)

            # R3 DeviceSVD (JLArray) mixed precision
            t_d = JLArray(T.(const_t_host))
            yt_d = JLArray(T.(const_yt_host))
            ey1 = JLArray(T[1, 0, 0, 0])
            ey2 = JLArray(T[0, 1, 0, 0])
            ez1 = JLArray(T[0, 0, 1, 0])
            ez2 = JLArray(T[0, 0, 0, 1])
            p_dev = (t_d, yt_d, false, ey1, ey2, ez1, ez2)
            x0_d = JLArray(vcat(zeros(T, 2), Vector(z0_s)))
            z0_d = JLArray(Vector(z0_s))
            st3_d = init_state(m_out, vp3, copy(x0_d), p_dev)
            GS._eliminate_vp_r3!(st3_d.ws, vp3, z0_d, p_dev)
            @test st3_d.ws.inner_failures == 0
            @test isapprox(Array(st3_d.ws.y_warm), y_ref; rtol = tol_mp, atol = tol_mp)
            J3_d = JLArray(zeros(T, 5, 2))
            GS._varpro_jacobian_r3!(J3_d, st3_d.ws, vp3, p_dev)
            @test isapprox(Array(J3_d), Jgp_ref; rtol = tol_mp, atol = tol_mp)
        end
    end

    @testset "Extreme-scale Tikhonov SVD filter avoids overflow and underflow" begin
        # Small-scale Φ (e ≈ -70 in Float32) with λ = 1: 2^{-2e} λ overflows Float32,
        # while the true filter σ / (σ² + λ) ≈ σ is normal and nonzero.
        A_small = SMatrix{3, 2, Float32}(1.0f-21, 0.0f0, 0.0f0, 0.0f0, 2.0f-21, 0.0f0)
        r_small = SVector{3, Float32}(1.0f0, 1.0f0, 0.0f0)
        w_small = SVector{2, Float32}(1.0f0, 1.0f0)
        ref_small_y = Float32[1.0f-21, 2.0f-21]
        ref_small_a = Float32[1.0f-21, 2.0f-21, 0.0f0]
        fac_r1_small = GS.factorize!!(nothing, SVDFactorization(), A_small)
        @test isapprox(Vector(GS._tikhonov_solve_r1(fac_r1_small, r_small, 1.0f0)),
            ref_small_y; rtol = 8 * eps(Float32))
        @test isapprox(Vector(GS._tikhonov_pinv_adj_mul_r1(fac_r1_small, w_small, 1.0f0)),
            ref_small_a; rtol = 8 * eps(Float32))

        A_sq_small = SMatrix{2, 2, Float32}(1.0f-21, 0.0f0, 0.0f0, 2.0f-21)
        fac_sq_small = GS.factorize!!(nothing, SVDFactorization(), A_sq_small)
        @test isapprox(Vector(GS._tikhonov_solve_r1(fac_sq_small, w_small, 1.0f0)),
            ref_small_y; rtol = 8 * eps(Float32))
        @test isapprox(Vector(GS._tikhonov_pinv_adj_mul_r1(fac_sq_small, w_small, 1.0f0)),
            ref_small_y; rtol = 8 * eps(Float32))

        fac_d_small = GS.factorize!!(
            GS.init_linear(SVDFactorization(), nothing, zeros(Float32, 2), 3),
            SVDFactorization(), Matrix(A_small))
        out_y = zeros(Float32, 2)
        out_a = zeros(Float32, 3)
        GS._tikhonov_solve_r3!(out_y, fac_d_small, Vector(r_small), 1.0f0)
        GS._tikhonov_pinv_adj_mul_r3!(out_a, fac_d_small, Vector(w_small), 1.0f0)
        @test isapprox(out_y, ref_small_y; rtol = 8 * eps(Float32))
        @test isapprox(out_a, ref_small_a; rtol = 8 * eps(Float32))

        fac_dev_small = GS.factorize!!(
            GS.init_linear(SVDFactorization(), nothing, JLArray(zeros(Float32, 2)), 3),
            SVDFactorization(), JLArray(Matrix(A_small)))
        out_y_d = JLArray(zeros(Float32, 2))
        out_a_d = JLArray(zeros(Float32, 3))
        GS._tikhonov_solve_r3!(out_y_d, fac_dev_small, JLArray(Vector(r_small)), 1.0f0)
        GS._tikhonov_pinv_adj_mul_r3!(out_a_d, fac_dev_small, JLArray(Vector(w_small)), 1.0f0)
        @test isapprox(Array(out_y_d), ref_small_y; rtol = 8 * eps(Float32))
        @test isapprox(Array(out_a_d), ref_small_a; rtol = 8 * eps(Float32))

        # Wide-range Φ (σ₁ = 1f25, σ₂ = 1f2, e = 83) with λ = 1f-5: both σ̂₂² and 2^{-2e} λ
        # underflow Float32 to zero, while the true filter σ₂ / (σ₂² + λ) = 0.01 is normal.
        A_wide = Float32[1.0f25 0.0f0; 0.0f0 1.0f2; 0.0f0 0.0f0]
        ref_wide_y = Float32[1.0f-25, 0.01f0]
        ref_wide_a = Float32[1.0f-25, 0.01f0, 0.0f0]
        fac_d_wide = GS.factorize!!(
            GS.init_linear(SVDFactorization(), nothing, zeros(Float32, 2), 3),
            SVDFactorization(), A_wide)
        GS._tikhonov_solve_r3!(out_y, fac_d_wide, Vector(r_small), 1.0f-5)
        GS._tikhonov_pinv_adj_mul_r3!(out_a, fac_d_wide, Vector(w_small), 1.0f-5)
        @test all(isfinite, out_y) && isapprox(out_y, ref_wide_y; rtol = 8 * eps(Float32))
        @test all(isfinite, out_a) && isapprox(out_a, ref_wide_a; rtol = 8 * eps(Float32))

        # Extreme exponent combination: σ̂ = 1, e = -100, y = 2^100, λ ∈ (2^52, 2^60) in Float32
        # Both scaled √λ overflow and intermediate filter underflow are avoided.
        @test isapprox(
            GS._tikhonov_svd_coord(1.0f0, -100, ldexp(1.0f0, 100), ldexp(1.0f0, 60)),
            ldexp(1.0f0, -60); rtol = 8 * eps(Float32))
        @test isapprox(
            GS._tikhonov_svd_coord(1.0f0, -100, ldexp(1.0f0, 100), ldexp(1.0f0, 52)),
            ldexp(1.0f0, -52); rtol = 8 * eps(Float32))

        # Mixed-precision R3 (Float64 iterate, Float32 factor) with tiny λ = 2^-160 and large RHS 2^140
        A_tiny = Float64[ldexp(1.0, -80); 0.0;;]
        r_tiny = Float64[-ldexp(1.0, -80), 0.0]
        fac_d_tiny = GS.factorize!!(
            GS.init_linear(SVDFactorization(Float32), nothing, zeros(Float64, 1), 2),
            SVDFactorization(Float32), A_tiny)
        y_tiny = zeros(Float64, 1)
        GS._tikhonov_solve_r3!(y_tiny, fac_d_tiny, r_tiny, ldexp(1.0, -160))
        @test isapprox(y_tiny[1], -0.5; rtol = 8 * eps(Float32))

        A_big = Float64[ldexp(1.0, 140); 0.0;;]
        r_big = Float64[-ldexp(1.0, 140), 0.0]
        fac_d_big = GS.factorize!!(
            GS.init_linear(SVDFactorization(Float32), nothing, zeros(Float64, 1), 2),
            SVDFactorization(Float32), A_big)
        y_big = zeros(Float64, 1)
        GS._tikhonov_solve_r3!(y_big, fac_d_big, r_big, 1.0)
        @test isapprox(y_big[1], -1.0; rtol = 8 * eps(Float32))

        # SVDFactorization with large rtol still retains nonzero singular directions when λ > 0
        prob_rtol_r1 = LeastSquaresProblem((x, p) -> SVector(x[1], x[2] / 4 - 1, x[3]), 3)
        vp_rtol_r1 = VariableProjection(
            prob_rtol_r1, (1, 2); outer = (3,), linsolve = SVDFactorization(; rtol = 0.5),
            inner_regularization = 1 / 16)
        y_rt1, _, _, f_rt1, _ = GS._eliminate_vp_r1(
            vp_rtol_r1, SVector(0.0, 0.0), SVector(0.0), nothing, 1.0, SVector(1, 2), SVector(3))
        @test !f_rt1
        @test isapprox(y_rt1[2], 2.0; rtol = 8 * eps(Float64))

        # The same in R3, on the host and the device factor: Φ = diag(1, 1/4) with rows padded,
        # λ = 1/16, r = (0, -1, 0) gives Φ_λ⁺ r = (0, -2) with rtol = 0.5 in `linsolve`.
        prob_rtol_r3 = LeastSquaresProblem(
            (r, x, p) -> (r[1] = x[1]; r[2] = x[2] / 4 - 1; r[3] = x[3]; nothing), 3)
        vp_rtol_r3 = VariableProjection(
            prob_rtol_r3, [1, 2]; outer = [3], linsolve = SVDFactorization(; rtol = 0.5),
            inner_regularization = 1 / 16)
        st_rt3 = init_state(
            Newton(; linsolve = SVDFactorization(), globalization = LevenbergMarquardt()),
            vp_rtol_r3, zeros(3), nothing)
        GS._eliminate_vp_r3!(st_rt3.ws, vp_rtol_r3, zeros(1), nothing)
        @test st_rt3.ws.inner_failures == 0
        @test isapprox(st_rt3.ws.y_warm, [0.0, 2.0]; rtol = 8 * eps(Float64))
        for mk in (identity, JLArray)
            ls_rt = SVDFactorization(; rtol = 0.5)
            fac_rt = GS.factorize!!(GS.init_linear(ls_rt, nothing, mk(zeros(2)), 3),
                GS._regularized_svd(ls_rt), mk([1.0 0.0; 0.0 0.25; 0.0 0.0]))
            y_rt = mk(zeros(2))
            GS._tikhonov_solve_r3!(y_rt, fac_rt, mk([0.0, -1.0, 0.0]), 1 / 16)
            @test isapprox(Array(y_rt), [0.0, -2.0]; rtol = 8 * eps(Float64))
        end

        # A coordinate near floatmax times a filter coefficient above 1: σ = 4, λ = 4, y = 3·2^126
        # in Float32 gives y σ / (σ² + λ) = y / 5, which is representable.
        @test isapprox(GS._tikhonov_svd_coord(1.0f0, 2, 3.0f0 * ldexp(1.0f0, 126), 4.0f0),
            Float32(3 * ldexp(1.0, 126) / 5); rtol = 8 * eps(Float32))

        # A complex coordinate scales its real and imaginary parts apart: σ = 1, λ = 1 halves
        # y = 2^100 + 2^-100 i to 2^99 + 2^-101 i, exactly.
        c_cx = GS._tikhonov_svd_coord(
            1.0f0, 0, ComplexF32(ldexp(1.0f0, 100), ldexp(1.0f0, -100)), 1.0f0)
        @test real(c_cx) == ldexp(1.0f0, 99)
        @test imag(c_cx) == ldexp(1.0f0, -101)

        # Products with the orthonormal factors near floatmax in Float32. Solve: Φ = (4, 4, 0)ᵀ,
        # v = (b, b, 0), b = 3·2^126, λ = 4 gives Φ_λ⁺ v = 8b / 36 = 2b/9, while Uᴴ v = √2 b
        # overflows. Adjoint: Φ = (1/4, 1/4, 0)ᵀ, w = 9·2^124, λ = 1/16 gives
        # (Φ_λ⁺)ᴴ w = (w/4, w/4, 0) / (3/16) = (3·2^126, 3·2^126, 0), while the filtered
        # coordinate √2 · 3·2^126 overflows. The vectors compare in Float64, where the norm of the
        # reference, which exceeds floatmax(Float32), is finite.
        b_ov = 3.0f0 * ldexp(1.0f0, 126)
        w_ov = 9.0f0 * ldexp(1.0f0, 124)
        Φ_sol = SMatrix{3, 1, Float32}(4, 4, 0)
        Φ_adj = SMatrix{3, 1, Float32}(0.25, 0.25, 0)
        y_ref_ov = Float32(2 * Float64(b_ov) / 9)
        a_ref_ov = [3 * ldexp(1.0, 126), 3 * ldexp(1.0, 126), 0]
        y_r1_ov = GS._tikhonov_solve_r1(
            GS.factorize!!(nothing, SVDFactorization(), Φ_sol), SVector(b_ov, b_ov, 0.0f0), 4.0f0)
        @test isapprox(y_r1_ov[1], y_ref_ov; rtol = 8 * eps(Float32))
        a_r1_ov = GS._tikhonov_pinv_adj_mul_r1(
            GS.factorize!!(nothing, SVDFactorization(), Φ_adj), SVector(w_ov), 1.0f0 / 16)
        @test isapprox(Float64.(Vector(a_r1_ov)), a_ref_ov; rtol = 8 * eps(Float32))
        for mk in (identity, JLArray)
            fac_sol = GS.factorize!!(
                GS.init_linear(SVDFactorization(), nothing, mk(zeros(Float32, 1)), 3),
                SVDFactorization(), mk(Matrix(Φ_sol)))
            y_ov = mk(zeros(Float32, 1))
            GS._tikhonov_solve_r3!(y_ov, fac_sol, mk(Float32[b_ov, b_ov, 0]), 4.0f0)
            @test isapprox(Array(y_ov)[1], y_ref_ov; rtol = 8 * eps(Float32))
            fac_adj = GS.factorize!!(
                GS.init_linear(SVDFactorization(), nothing, mk(zeros(Float32, 1)), 3),
                SVDFactorization(), mk(Matrix(Φ_adj)))
            a_ov = mk(zeros(Float32, 3))
            GS._tikhonov_pinv_adj_mul_r3!(a_ov, fac_adj, mk(Float32[w_ov]), 1.0f0 / 16)
            @test isapprox(Float64.(Array(a_ov)), a_ref_ov; rtol = 8 * eps(Float32))
        end

        # A filtered coordinate above floatmax where the result is finite: Φ = (a, a, 0)ᵀ,
        # a = 2^-30, λ = a², w = 5·2^97 gives (Φ_λ⁺)ᴴ w = (w/(3a), w/(3a), 0) ≈ 2.84e38, while
        # the coordinate √2 w/(3a) ≈ 4.0e38 is not representable; w itself needs no division.
        a_cf = ldexp(1.0f0, -30)
        w_cf = 5.0f0 * ldexp(1.0f0, 97)
        Φ_cf = SMatrix{3, 1, Float32}(a_cf, a_cf, 0)
        ref_cf = Float64(w_cf) / (3 * Float64(a_cf))
        a_r1_cf = GS._tikhonov_pinv_adj_mul_r1(
            GS.factorize!!(nothing, SVDFactorization(), Φ_cf), SVector(w_cf), a_cf^2)
        @test isapprox(Float64.(Vector(a_r1_cf)), [ref_cf, ref_cf, 0]; rtol = 8 *
                                                                              eps(Float32))
        for mk in (identity, JLArray)
            fac_cf = GS.factorize!!(
                GS.init_linear(SVDFactorization(), nothing, mk(zeros(Float32, 1)), 3),
                SVDFactorization(), mk(Matrix(Φ_cf)))
            a_cf3 = mk(zeros(Float32, 3))
            GS._tikhonov_pinv_adj_mul_r3!(a_cf3, fac_cf, mk(Float32[w_cf]), a_cf^2)
            @test isapprox(Float64.(Array(a_cf3)), [ref_cf, ref_cf, 0]; rtol = 8 *
                                                                               eps(Float32))
        end

        # A reconstruction whose partial sum overflows where its result is finite: with σ = 1/16
        # and λ = 2^-16 the filter is 16 · 256/257, so v = (a, a, a), a = 0.99 · 2^124, gives
        # coordinates near 0.99 floatmax; the row (0.6, 0.6, -0.53) sums them to 0.67 of each.
        a_ps = 0.99f0 * ldexp(1.0f0, 124)
        L_ps = SMatrix{1, 3, Float32}(0.6, 0.6, -0.53)
        f_ps = 16 * 256 / 257
        out_ps_ref = Float32(sum(Float64.(L_ps)) * f_ps * Float64(a_ps))
        out_ps = GS._tikhonov_apply_r1(
            L_ps, SMatrix{3, 3, Float32}(I), SVector(1.0f0, 1, 1),
            -4, 3, SVector(a_ps, a_ps, a_ps), ldexp(1.0f0, -16))
        @test isapprox(out_ps[1], out_ps_ref; rtol = 8 * eps(Float32))
        fac_ps = GS.factorize!!(
            GS.init_linear(SVDFactorization(), nothing, zeros(Float32, 3), 3),
            SVDFactorization(), Matrix{Float32}(I, 3, 3) / 16)
        out_ps3 = zeros(Float32, 1)
        GS._tikhonov_apply_r3!(
            out_ps3, fac_ps, transpose(fac_ps.U), Matrix(L_ps) * fac_ps.VT',
            fill(a_ps, 3), ldexp(1.0f0, -16))
        @test isapprox(out_ps3[1], out_ps_ref; rtol = 8 * eps(Float32))

        # A factor wider than the iterate (Float32 iterate, Float64 factor) filters in the factor
        # type: Φ = [1/8 1/8; 0 0; 0 0], v = (b, 0, 0), b = 3·2^125, λ = 1/32 gives
        # Φ_λ⁺ v = (2b, 2b), while the filtered coordinate 2√2 b exceeds floatmax(Float32).
        b_w = 3.0f0 * ldexp(1.0f0, 125)
        for mk in (identity, JLArray)
            fac_w = GS.factorize!!(
                GS.init_linear(SVDFactorization(Float64), nothing, mk(zeros(Float32, 2)), 3),
                SVDFactorization(Float64), mk(Float32[0.125 0.125; 0 0; 0 0]))
            y_w = mk(zeros(Float32, 2))
            GS._tikhonov_solve_r3!(y_w, fac_w, mk(Float32[b_w, 0, 0]), 1.0f0 / 32)
            @test isapprox(Float64.(Array(y_w)), fill(2 * Float64(b_w), 2); rtol = 8 *
                                                                                   eps(Float32))
        end

        # Below the default cutoff: Φ = [1 0; 0 δ; 0 0], δ = 2^-30, λ = δ², v = (0, δ, 0). The
        # dense host factor keeps σ₂ = δ in the filter and gives the ridge solution (0, 1/2);
        # the static factor discards it and gives (0, 0).
        δ_cut = ldexp(1.0f0, -30)
        Φ_cut = Float32[1 0; 0 δ_cut; 0 0]
        fac_cut = GS.factorize!!(
            GS.init_linear(SVDFactorization(), nothing, zeros(Float32, 2), 3),
            SVDFactorization(), Φ_cut)
        y_cut = zeros(Float32, 2)
        GS._tikhonov_solve_r3!(y_cut, fac_cut, Float32[0, δ_cut, 0], δ_cut^2)
        @test isapprox(y_cut, [0, 0.5f0]; rtol = 8 * eps(Float32))
        @test Vector(GS._tikhonov_solve_r1(
            GS.factorize!!(nothing, SVDFactorization(), SMatrix{3, 2, Float32}(Φ_cut)),
            SVector(0.0f0, δ_cut, 0), δ_cut^2)) == [0, 0]

        # The static and device factors zero the columns of U past the rank, and the scale of the
        # adjoint reads only the kept directions: Φ = [1 0; 0 2^-60; 0 0], λ = 2^-120,
        # w = (2^-100, 2^120) gives (Φ_λ⁺)ᴴ w = (2^-100, 0, 0) without the discarded coordinate
        # 2^179, which set a shift that rounded 2^-100 to zero.
        Φ_rk = SMatrix{3, 2, Float32}(1, 0, 0, 0, ldexp(1.0f0, -60), 0)
        w_rk = SVector(ldexp(1.0f0, -100), ldexp(1.0f0, 120))
        λ_rk = ldexp(1.0f0, -120)
        a_rk = GS._tikhonov_pinv_adj_mul_r1(
            GS.factorize!!(nothing, SVDFactorization(), Φ_rk), w_rk, λ_rk)
        @test isapprox(Vector(a_rk), [ldexp(1.0f0, -100), 0, 0]; rtol = 8 * eps(Float32))
        a_rk2 = GS._tikhonov_pinv_adj_mul_r1(
            GS.factorize!!(nothing, SVDFactorization(), SMatrix{2, 2, Float32}(Φ_rk[1:2, :])),
            w_rk, λ_rk)
        @test isapprox(Vector(a_rk2), [ldexp(1.0f0, -100), 0]; rtol = 8 * eps(Float32))
        fac_rk = GS.factorize!!(
            GS.init_linear(SVDFactorization(), nothing, JLArray(zeros(Float32, 2)), 3),
            SVDFactorization(), JLArray(Matrix(Φ_rk)))
        a_rk3 = JLArray(zeros(Float32, 3))
        GS._tikhonov_pinv_adj_mul_r3!(a_rk3, fac_rk, JLArray(Vector(w_rk)), λ_rk)
        @test isapprox(Array(a_rk3), [ldexp(1.0f0, -100), 0, 0]; rtol = 8 * eps(Float32))

        # Columns parallel to working precision: the Jacobi sweep of the static SVD leaves the
        # column of norm δ = 2^-30 unrotated, below its tolerance; the ridge solution of
        # Φ = [1 δ; 0 0; 0 0], r(0) = (-1, z, 0) is (1, δ) / (1 + 2δ²) for λ = δ², and the
        # filter of that column as an orthogonal direction would give y₂ = 2^29.
        δ_j = ldexp(1.0f0, -30)
        prob_par = LeastSquaresProblem(
            (x, p) -> SVector(x[1] + δ_j * x[2] - 1, x[3], 0 *
                                                           x[3]), 3)
        vp_par = VariableProjection(prob_par, (1, 2); outer = (3,), inner_regularization = δ_j^2)
        y_par, _, _, _, _ = GS._eliminate_vp_r1(vp_par, zero(SVector{2, Float32}),
            SVector(0.0f0), nothing, 1.0f0, SVector(1, 2), SVector(3))
        @test isapprox(Vector(y_par), Float32[1, δ_j] ./ (1 + 2δ_j^2); rtol = 8 *
                                                                              eps(Float32))

        # The affinity check of r = (y + c y³ - 2^100, z) with λ = 2^100: y* = 2^100 / (1 + 2^100)
        # rounds to 1. For c = 2^40, Φ(y*) = 1 + 3 · 2^40 and r(y*) ≈ -2^100, so Φᴴ r ≈ -3 · 2^140
        # and λ y* = 2^100 do not cancel: the gradient is the size of its terms, and the check
        # misses. So does c = 2^99. The affine residual, c = 0, passes. In Float32 the unscaled
        # gradient terms of both cubic residuals overflow; the check forms them in units of 2^100,
        # and of 2^101 for c = 2^99.
        @testset "the cubic residual, c = $c_e, $T" for T in REAL_ELTYPES,
            (c_e, miss) in ((40, true), (99, true), (nothing, false))

            c3 = c_e === nothing ? zero(T) : ldexp(one(T), c_e)
            b3 = ldexp(one(T), 100)
            prob_ov = LeastSquaresProblem((x, p) -> SVector(x[1] + c3 * x[1]^3 - b3, x[2]), 2)
            vp_ov = VariableProjection(prob_ov, (1,); outer = (2,), inner_regularization = b3)
            y_ov, _, _, f_ov, _ = GS._eliminate_vp_r1(vp_ov, zero(SVector{1, T}),
                SVector(zero(T)), nothing, one(T), SVector(1), SVector(2))
            @test isapprox(y_ov[1], one(T); rtol = 8 * eps(T))
            @test f_ov == miss
            vp_ov3 = VariableProjection(
                LeastSquaresProblem(
                    (r, x, p) -> (r[1] = x[1] + c3 * x[1]^3 - b3; r[2] = x[2]; nothing), 2),
                [1]; outer = [2], inner_regularization = b3)
            st_ov3 = init_state(
                Newton(; linsolve = SVDFactorization(), globalization = LevenbergMarquardt()),
                vp_ov3, zeros(T, 2), nothing)
            GS._eliminate_vp_r3!(st_ov3.ws, vp_ov3, zeros(T, 1), nothing)
            @test isapprox(st_ov3.ws.y_warm[1], one(T); rtol = 8 * eps(T))
            @test st_ov3.ws.inner_failures == miss
        end

        # A residual that overflows at a finite y*: r = (y + c y³ - 2^10, z) with λ = 2^-20 gives
        # y* ≈ 2^10, where c y*³ ≈ 2^30 c overflows for c = 2^(emax - 28), emax the exponent of
        # floatmax (2^99 in Float32 and 2^995 in Float64), while Φ(y*) = 1 + 3 c y*² stays
        # finite. The bound is then infinite, and the infinite gradient misses.
        @testset "an overflowing residual at a finite y*, $T" for T in REAL_ELTYPES
            c_inf = ldexp(one(T), exponent(floatmax(T)) - 28)
            b_inf = ldexp(one(T), 10)
            λ_inf = ldexp(one(T), -20)
            prob_inf = LeastSquaresProblem(
                (x, p) -> SVector(x[1] + c_inf * x[1]^3 - b_inf, x[2]), 2)
            vp_inf = VariableProjection(prob_inf, (1,); outer = (2,),
                inner_regularization = λ_inf)
            y_inf, r_inf, _, f_inf, _ = GS._eliminate_vp_r1(vp_inf, zero(SVector{1, T}),
                SVector(zero(T)), nothing, one(T), SVector(1), SVector(2))
            @test isfinite(y_inf[1]) && r_inf[1] == T(Inf)
            @test f_inf
            vp_inf3 = VariableProjection(
                LeastSquaresProblem(
                    (r, x, p) -> (
                        r[1] = x[1] + c_inf * x[1]^3 - b_inf; r[2] = x[2]; nothing),
                    2),
                [1]; outer = [2], inner_regularization = λ_inf)
            st_inf3 = init_state(
                Newton(; linsolve = SVDFactorization(), globalization = LevenbergMarquardt()),
                vp_inf3, zeros(T, 2), nothing)
            GS._eliminate_vp_r3!(st_inf3.ws, vp_inf3, zeros(T, 1), nothing)
            @test isfinite(st_inf3.ws.y_warm[1]) && st_inf3.ws.Fz_buf[1] == T(Inf)
            @test st_inf3.ws.inner_failures == 1
        end

        # An affine residual whose terms are subnormal: r = (y - j η, z), η = nextfloat(0), gives
        # y* = j η / (1 + λ) rounded to a multiple of η, so the gradient keeps a residue of order
        # η while √ε times its terms rounds to zero. The absolute term of the bound covers that
        # rounding: every case of the sweep passes in R1 and R3.
        @testset "an affine residual with subnormal terms, $T" for T in REAL_ELTYPES
            η = nextfloat(zero(T))
            misses = 0
            for j in 1:24, λ_s in T.((0.7, 1, 3))

                b_s = j * η
                prob_s = LeastSquaresProblem((x, p) -> SVector(x[1] - b_s, x[2]), 2)
                vp_s = VariableProjection(prob_s, (1,); outer = (2,), inner_regularization = λ_s)
                _, _, _, f_s, _ = GS._eliminate_vp_r1(vp_s, zero(SVector{1, T}),
                    SVector(zero(T)), nothing, one(T), SVector(1), SVector(2))
                vp_s3 = VariableProjection(
                    LeastSquaresProblem(
                        (r, x, p) -> (
                            r[1] = x[1] - b_s; r[2] = x[2]; nothing), 2),
                    [1]; outer = [2], inner_regularization = λ_s)
                st_s3 = init_state(
                    Newton(; linsolve = SVDFactorization(), globalization = LevenbergMarquardt()),
                    vp_s3, zeros(T, 2), nothing)
                GS._eliminate_vp_r3!(st_s3.ws, vp_s3, zeros(T, 1), nothing)
                misses += f_s + st_s3.ws.inner_failures
            end
            @test misses == 0
        end

        # An affine residual r = (a y - c, z) where λ sets the scale 2^e_g of the check and
        # c / 2^e_g is a few η: the residual in units of 2^e_g rounds into the subnormal range,
        # which errs by up to η ‖Φ‖ in the gradient. The absolute term covers it: every case of
        # the sweep passes in R1 and R3, while a term of η ‖Φ‖ / 2^e_g misses all of them.
        @testset "an affine residual subnormal in units of λ, $T" for T in REAL_ELTYPES
            η = nextfloat(zero(T))
            λ_e = T === Float64 ? 100 : 60
            misses = 0
            for a_e in (10, 20), λ_f in T.((0.7, 1, 3)), j in 1:24, f in T.((0.3, 0.5, 0.7))
                a_u = ldexp(one(T), a_e)
                λ_u = λ_f * ldexp(one(T), λ_e)
                c_u = ldexp(j + f, exponent(a_u + λ_u) + exponent(η))
                prob_u = LeastSquaresProblem((x, p) -> SVector(a_u * x[1] - c_u, x[2]), 2)
                vp_u = VariableProjection(prob_u, (1,); outer = (2,), inner_regularization = λ_u)
                _, _, _, f_u, _ = GS._eliminate_vp_r1(vp_u, zero(SVector{1, T}),
                    SVector(zero(T)), nothing, one(T), SVector(1), SVector(2))
                vp_u3 = VariableProjection(
                    LeastSquaresProblem(
                        (r, x, p) -> (r[1] = a_u * x[1] - c_u; r[2] = x[2]; nothing), 2),
                    [1]; outer = [2], inner_regularization = λ_u)
                st_u3 = init_state(
                    Newton(; linsolve = SVDFactorization(), globalization = LevenbergMarquardt()),
                    vp_u3, zeros(T, 2), nothing)
                GS._eliminate_vp_r3!(st_u3.ws, vp_u3, zeros(T, 1), nothing)
                misses += f_u + st_u3.ws.inner_failures
            end
            @test misses == 0
        end

        # The same cubic residual at every scale s: r = (y + y³ / s² - 1.3 s, z) with λ = 1, a
        # Float64 problem on a Float32 factor. Its terms are normal Float64 numbers down to
        # s = 2^-300, so the check misses at every scale; an absolute term from the subnormal
        # range of the factor type would let it pass at s ≤ 2^-150.
        @testset "a cubic residual on a Float32 factor, s = 2^$s_e" for s_e in (
            0, -50, -140, -150, -200, -300)
            s = ldexp(1.0, s_e)
            c_s = 1 / s^2
            b_s = 1.3 * s
            prob_s = LeastSquaresProblem((x, p) -> SVector(x[1] + c_s * x[1]^3 - b_s, x[2]), 2)
            vp_s = VariableProjection(
                prob_s, (1,); outer = (2,), inner_regularization = 1.0,
                linsolve = SVDFactorization(Float32))
            _, _, _, f_s, _ = GS._eliminate_vp_r1(vp_s, zero(SVector{1, Float64}),
                SVector(0.0), nothing, 1.0, SVector(1), SVector(2))
            @test f_s
            vp_s3 = VariableProjection(
                LeastSquaresProblem(
                    (r, x, p) -> (r[1] = x[1] + c_s * x[1]^3 - b_s; r[2] = x[2]; nothing), 2),
                [1]; outer = [2], inner_regularization = 1.0,
                linsolve = SVDFactorization(Float32))
            st_s3 = init_state(
                Newton(; linsolve = SVDFactorization(), globalization = LevenbergMarquardt()),
                vp_s3, zeros(2), nothing)
            GS._eliminate_vp_r3!(st_s3.ws, vp_s3, zeros(1), nothing)
            @test st_s3.ws.inner_failures == 1
        end

        # An affine, consistent residual r = (A y - A y₀, z) with A = 2^k Â, Â well conditioned,
        # and λ = 2^(2k - 30), far below σ_min(A)²: y* is y₀ up to a relative λ / σ_min(A)² < √ε,
        # r(y*) is small, Φᴴ r and λ y* cancel, and the check passes at every scale. A cubic term
        # c y₁³ with c = 2^k leaves a gradient of about ‖A‖ c y₁³ / 2, near a sixtieth of the
        # term ‖A‖² ‖y*‖, far above √ε of it, and misses at every scale.
        @testset "an affine consistent residual, λ ≪ ‖Φ‖², k = $k, $T" for T in REAL_ELTYPES,
            k in (-40, 0, 40)

            A = ldexp(one(T), k) * SMatrix{3, 2, T}(3, 1, -2, 1, 0.5, 7)
            y₀ = SVector{2, T}(0.7, -1.3)
            rhs = A * y₀
            λ_c = ldexp(one(T), 2k - 30)
            for (c_on, miss) in ((false, false), (true, true))
                c = c_on ? ldexp(one(T), k) : zero(T)
                prob_c = LeastSquaresProblem(
                    (x, p) -> vcat(
                        A * SVector(x[1], x[2]) - rhs + SVector(c * x[1]^3, 0, 0),
                        SVector(x[3])), 4)
                vp_c = VariableProjection(prob_c, (1, 2); outer = (3,), inner_regularization = λ_c)
                y_c, _, _, f_c, _ = GS._eliminate_vp_r1(vp_c, zero(SVector{2, T}),
                    SVector(zero(T)), nothing, one(T), SVector(1, 2), SVector(3))
                @test f_c == miss
                c_on || @test isapprox(Vector(y_c), Vector(y₀); rtol = sqrt(eps(T)))
                A_h = Matrix(A)
                rhs_h = Vector(rhs)
                vp_c3 = VariableProjection(
                    LeastSquaresProblem(
                        (r, x, p) -> (r[1:3] .= A_h * x[1:2] .- rhs_h;
                            r[1] += c * x[1]^3; r[4] = x[3]; nothing), 4),
                    [1, 2]; outer = [3], inner_regularization = λ_c)
                st_c3 = init_state(
                    Newton(; linsolve = SVDFactorization(), globalization = LevenbergMarquardt()),
                    vp_c3, zeros(T, 3), nothing)
                GS._eliminate_vp_r3!(st_c3.ws, vp_c3, zeros(T, 1), nothing)
                @test st_c3.ws.inner_failures == miss
                c_on || @test isapprox(st_c3.ws.y_warm, Vector(y₀); rtol = sqrt(eps(T)))
            end
        end

        # A term of the bound whose product of norms overflows alone. The affine r = (a y, z) with
        # λ = 1 and a = f 2^emax, emax the exponent of floatmax, gives y* = 0, a zero gradient
        # and 2^e_g = 2^emax, so ‖Φ‖² / 2^e_g = f² 2^emax overflows for f² ≥ 2 and multiplies
        # ‖y*‖ = 0. The check forms each product from significands and exponents, and passes.
        @testset "an affine residual near floatmax, f = $f, $T" for T in REAL_ELTYPES,
            f in (1.0, 1.5, 1.99)

            a_m = T(f) * ldexp(one(T), exponent(floatmax(T)))
            prob_m = LeastSquaresProblem((x, p) -> SVector(a_m * x[1], x[2]), 2)
            vp_m = VariableProjection(prob_m, (1,); outer = (2,), inner_regularization = one(T))
            y_m, _, _, f_m, _ = GS._eliminate_vp_r1(vp_m, zero(SVector{1, T}),
                SVector(zero(T)), nothing, one(T), SVector(1), SVector(2))
            @test iszero(y_m[1])
            @test !f_m
            vp_m3 = VariableProjection(
                LeastSquaresProblem((r, x, p) -> (r[1] = a_m * x[1]; r[2] = x[2]; nothing), 2),
                [1]; outer = [2], inner_regularization = one(T))
            st_m3 = init_state(
                Newton(; linsolve = SVDFactorization(), globalization = LevenbergMarquardt()),
                vp_m3, zeros(T, 2), nothing)
            GS._eliminate_vp_r3!(st_m3.ws, vp_m3, zeros(T, 1), nothing)
            @test iszero(st_m3.ws.y_warm[1])
            @test st_m3.ws.inner_failures == 0
        end

        # A bound whose term overflows before √ε scales it. r = (2^-60 y + c (2^-60 y)³ - 2, z)
        # with λ = 2^-120 gives y* = 2^60, ‖r(y*)‖ ≈ c and ‖Φ(y*)‖ ≈ 3 c 2^-60. For
        # c = 2^(emax - 1), 2^126 in Float32 and 2^1022 in Float64, ‖Φ‖² ‖y*‖ / 2^e_g ≈ 4.5 c
        # overflows, while √ε times the bracket is finite and far below the gradient ≈ 1.5 c: the
        # cubic residual misses. The affine residual, c = 0, passes.
        @testset "a cubic residual with a bound term above floatmax, $T" for T in REAL_ELTYPES,
            (cubic, miss) in ((true, true), (false, false))

            s_c = ldexp(one(T), -60)
            c_c = cubic ? ldexp(one(T), exponent(floatmax(T)) - 1) : zero(T)
            λ_c = ldexp(one(T), -120)
            prob_c = LeastSquaresProblem(
                (x, p) -> SVector(s_c * x[1] + c_c * (s_c * x[1])^3 - 2, x[2]), 2)
            vp_c = VariableProjection(prob_c, (1,); outer = (2,), inner_regularization = λ_c)
            y_c, r_c, _, f_c, _ = GS._eliminate_vp_r1(vp_c, zero(SVector{1, T}),
                SVector(zero(T)), nothing, one(T), SVector(1), SVector(2))
            @test isapprox(y_c[1], ldexp(one(T), 60); rtol = 8 * eps(T))
            @test isfinite(r_c[1])
            @test f_c == miss
            vp_c3 = VariableProjection(
                LeastSquaresProblem(
                    (r, x, p) -> (
                        r[1] = s_c * x[1] + c_c * (s_c * x[1])^3 - 2; r[2] = x[2];
                        nothing), 2),
                [1]; outer = [2], inner_regularization = λ_c)
            st_c3 = init_state(
                Newton(; linsolve = SVDFactorization(), globalization = LevenbergMarquardt()),
                vp_c3, zeros(T, 2), nothing)
            GS._eliminate_vp_r3!(st_c3.ws, vp_c3, zeros(T, 1), nothing)
            @test isapprox(st_c3.ws.y_warm[1], ldexp(one(T), 60); rtol = 8 * eps(T))
            @test st_c3.ws.inner_failures == miss
        end

        # A norm of finite entries that overflows. The affine r = (M y, M y, z) with λ = 1 and
        # M = f 2^emax gives y* = 0, r(y*) = 0 and a zero gradient, while ‖Φ‖ = √2 M overflows
        # for f = 1.5; f = 1 is the control. The norm enters as √3 M, finite, its product with
        # ‖r(y*)‖ = 0 is zero, and the check passes.
        @testset "an affine residual whose ‖Φ‖ overflows, f = $f, $T" for T in REAL_ELTYPES,
            f in (1.0, 1.5)

            M_o = T(f) * ldexp(one(T), exponent(floatmax(T)))
            prob_o = LeastSquaresProblem((x, p) -> SVector(M_o * x[1], M_o * x[1], x[2]), 3)
            vp_o = VariableProjection(prob_o, (1,); outer = (2,), inner_regularization = one(T))
            y_o, _, _, f_o, _ = GS._eliminate_vp_r1(vp_o, zero(SVector{1, T}),
                SVector(zero(T)), nothing, one(T), SVector(1), SVector(2))
            @test iszero(y_o[1])
            @test !f_o
            vp_o3 = VariableProjection(
                LeastSquaresProblem(
                    (r, x, p) -> (
                        r[1] = M_o * x[1]; r[2] = M_o * x[1]; r[3] = x[2]; nothing),
                    3),
                [1]; outer = [2], inner_regularization = one(T))
            st_o3 = init_state(
                Newton(; linsolve = SVDFactorization(), globalization = LevenbergMarquardt()),
                vp_o3, zeros(T, 2), nothing)
            GS._eliminate_vp_r3!(st_o3.ws, vp_o3, zeros(T, 1), nothing)
            @test iszero(st_o3.ws.y_warm[1])
            @test st_o3.ws.inner_failures == 0
        end

        # A gradient whose products overflow where ‖Φ‖ does (K200), with and without λ.
        # r = (M y - b + (c M y)³, M y + s b, z) with M = 1.5 2^emax, so ‖Φ‖ ≥ √2 M overflows
        # while the entries of Φ stay finite. The affine, inconsistent r (c = 0, s = 1) gives
        # y* = 0, r(y*) = (-b, b, 0) and the gradient -M b + M b = 0; for b = 4 the products M b
        # overflow unless the check forms them in units of a power of two near ‖Φ‖, and it
        # passes. b = 1/8 is the control whose products stay finite. The cubic r (s = -1) gives
        # y* ≈ b / M, r(y*) ≈ ((c b)³, 0, 0) and Φ(y*) ≈ ((1 + 3 c³ b²) M, M, 0): for b = 48 and
        # c = 1/32 the gradient ≈ 4 M overflows unscaled, for b = 4 and c = 1/8 it is ≈ 0.14 M
        # and finite. Both are far above √ε times their terms and miss, also on the path without
        # λ, whose divisor ‖Φ‖ is formed in units of the same power of two.
        @testset "Φᴴ r above floatmax, $case, b = $b, λ = $reg, $T" for T in ELTYPES,
            (case, b, c, s, miss) in (
                (:affine, 4, 0, 1, false), (:affine, 1 / 8, 0, 1, false),
                (:cubic, 48, 1 / 32, -1, true), (:cubic, 4, 1 / 8, -1, true)),
            reg in (nothing, 1)
            R = real(T)
            M_g = R(1.5) * ldexp(one(R), exponent(floatmax(R)))
            f_g(y) = M_g * y - R(b) + (R(c) * M_g * y)^3
            g_g(y) = M_g * y + s * R(b)
            prob_g = LeastSquaresProblem((x, p) -> SVector(f_g(x[1]), g_g(x[1]), x[2]), 3)
            vp_g = VariableProjection(prob_g, (1,); outer = (2,), inner_regularization = reg)
            y_g, _, _, fail_g, _ = GS._eliminate_vp_r1(vp_g, zero(SVector{1, T}),
                SVector(zero(T)), nothing, one(R), SVector(1), SVector(2))
            @test isapprox(M_g * y_g[1], case === :affine ? 0 : R(b);
                atol = 8 * eps(R) * R(b))
            @test fail_g == miss
            vp_g3 = VariableProjection(
                LeastSquaresProblem(
                    (r, x, p) -> (r[1] = f_g(x[1]); r[2] = g_g(x[1]); r[3] = x[2]; nothing), 3),
                [1]; outer = [2], inner_regularization = reg)
            st_g3 = init_state(
                Newton(; linsolve = SVDFactorization(), globalization = LevenbergMarquardt()),
                vp_g3, zeros(T, 2), nothing)
            GS._eliminate_vp_r3!(st_g3.ws, vp_g3, zeros(T, 1), nothing)
            @test isapprox(M_g * st_g3.ws.y_warm[1], case === :affine ? 0 : R(b);
                atol = 8 * eps(R) * R(b))
            @test st_g3.ws.inner_failures == miss

            # The device route of R3 (DeviceSVD), as in the device testset above for a real T:
            # the residual is formed in broadcasts, since no scalar index reaches a JLArray.
            if T <: Real
                e_d = (JLArray(T[1, 0, 0]), JLArray(T[0, 1, 0]), JLArray(T[0, 0, 1]))
                ey_d, ez_d = JLArray(T[1, 0]), JLArray(T[0, 1])
                vp_gd = VariableProjection(
                    LeastSquaresProblem(
                        (r, x, p) -> (y = sum(x .* ey_d); z = sum(x .* ez_d);
                            r .= f_g(y) .* e_d[1] .+ g_g(y) .* e_d[2] .+ z .* e_d[3];
                            nothing), 3),
                    [1]; outer = [2], inner_regularization = reg)
                st_gd = init_state(
                    Newton(; linsolve = SVDFactorization(), globalization = LevenbergMarquardt()),
                    vp_gd, JLArray(zeros(T, 2)), nothing)
                GS._eliminate_vp_r3!(st_gd.ws, vp_gd, JLArray(zeros(T, 1)), nothing)
                @test isapprox(
                    M_g * Array(st_gd.ws.y_warm)[1], case === :affine ? 0 : R(b);
                    atol = 8 * eps(R) * R(b))
                @test st_gd.ws.inner_failures == miss
            end
        end

        # A residual of finite entries whose norm overflows, ‖Φ‖ small and 2^e_g = 1, with
        # C = 0.75 floatmax and s = 2^-10; for a complex T, C = 0.75 floatmax (1 + i), whose parts
        # are finite and whose modulus overflows. The residual r = (g(y), g(y), z) with
        # g(y) = s y - 1 + C clamp(Re y / 128 - 2, 0, 1) and λ = 2^-19 gives y* = 2^9 on the
        # plateau of the clamp: r(y*) ≈ (C, C), Φ(y*) = (s, s), and the gradient 2 s C is 1 / √ε
        # times the bound √ε ‖Φ‖ ‖r‖, so the check misses. The norm enters as √3 |C|, or as
        # √6 0.75 floatmax for a complex T, finite. The affine g(y) = s y - C with λ = 2^-8 gives
        # y* ≈ C / 2 and r(y*) ≈ (-C, -C), whose gradient terms cancel, and passes.
        @testset "an overflowing ‖r(y*)‖, plateau = $plateau, $T" for T in ELTYPES,
            (plateau, miss) in ((true, true), (false, false))

            R = real(T)
            s_r = ldexp(one(R), -10)
            C_r = T(R(0.75) * floatmax(R) * (T <: Complex ? 1 + im : 1))
            λ_r = plateau ? ldexp(one(R), -19) : ldexp(one(R), -8)
            g_r = plateau ? (y -> s_r * y - 1 + C_r * clamp(real(y) / 128 - 2, 0, 1)) :
                  (y -> s_r * y - C_r)
            prob_r = LeastSquaresProblem((x, p) -> SVector(g_r(x[1]), g_r(x[1]), x[2]), 3)
            vp_r = VariableProjection(prob_r, (1,); outer = (2,), inner_regularization = λ_r)
            y_r, r_r, _, f_r, _ = GS._eliminate_vp_r1(vp_r, zero(SVector{1, T}),
                SVector(zero(T)), nothing, one(R), SVector(1), SVector(2))
            @test all(isfinite, r_r) && !isfinite(rnorm(r_r))
            plateau && @test isapprox(y_r[1], T(512); rtol = sqrt(eps(R)))
            @test f_r == miss
            vp_r3 = VariableProjection(
                LeastSquaresProblem(
                    (r, x, p) -> (r[1] = g_r(x[1]); r[2] = g_r(x[1]); r[3] = x[2]; nothing), 3),
                [1]; outer = [2], inner_regularization = λ_r)
            st_r3 = init_state(
                Newton(; linsolve = SVDFactorization(), globalization = LevenbergMarquardt()),
                vp_r3, zeros(T, 2), nothing)
            GS._eliminate_vp_r3!(st_r3.ws, vp_r3, zeros(T, 1), nothing)
            @test all(isfinite, st_r3.ws.Fz_buf) && !isfinite(rnorm(st_r3.ws.Fz_buf))
            @test st_r3.ws.inner_failures == miss
        end

        # Counts above `floatmax(Float16)` = 65504, which rounds 65520 and above to `Inf`, with a
        # factor in `Float32`. R3 only: R1 takes `SVector`s far shorter than that. The count `k = m + 1` of the subnormal term: r with
        # r₁ = y + y³ - 2, r_m = z and zeros between, and λ = 1, gives y* = 1, Φ(y*) = 4 e₁,
        # r(y*) = 0 and the gradient λ y* = 1, 1/4 in units of 2^e_g, while the bound is near
        # √ε 4: a miss for k = 65519 and for k = 65520.
        @testset "a Float16 count k = $(m + 1) of the subnormal term" for m in (65518, 65519)
            vp_k = VariableProjection(
                LeastSquaresProblem(
                    (r, x, p) -> (fill!(r, zero(eltype(r))); r[1] = x[1] + x[1]^3 - 2;
                        r[m] = x[2]; nothing),
                    m),
                [1]; outer = [2], inner_regularization = 1,
                linsolve = SVDFactorization(Float32))
            st_k = init_state(
                Newton(; linsolve = SVDFactorization(Float32),
                    globalization = LevenbergMarquardt()),
                vp_k, zeros(Float16, 2), nothing)
            GS._eliminate_vp_r3!(st_k.ws, vp_k, zeros(Float16, 1), nothing)
            @test st_k.ws.y_warm[1] == 1
            @test st_k.ws.inner_failures == 1
        end

        # The count 2m of the entries of Φ, which `_norm_factors` takes the root of: the affine
        # r = (512 y₁, …, 512 y₁, z), m entries, with λ = 1 gives y* = 0, r(y*) = 0 and a zero
        # gradient, while ‖Φ‖ = 512 √(m - 1) overflows `Float16`. Φ then enters as 512 √(2m),
        # finite, its product with ‖r(y*)‖ = 0 is zero, and the check passes for 2m = 65518 and
        # for 2m = 65520.
        @testset "a Float16 count 2m = $(2m) of the entries of Φ" for m in (32759, 32760)
            vp_d = VariableProjection(
                LeastSquaresProblem(
                    (r, x, p) -> (for i in 1:(m - 1)
                            r[i] = 512 * x[1]
                        end;
                        r[m] = x[3]; nothing),
                    m),
                [1, 2]; outer = [3], inner_regularization = 1,
                linsolve = SVDFactorization(Float32))
            st_d = init_state(
                Newton(; linsolve = SVDFactorization(Float32),
                    globalization = LevenbergMarquardt()),
                vp_d, zeros(Float16, 3), nothing)
            GS._eliminate_vp_r3!(st_d.ws, vp_d, zeros(Float16, 1), nothing)
            @test iszero(st_d.ws.y_warm)
            @test !isfinite(rnorm(st_d.ws.Φ_mat)) && iszero(rnorm(st_d.ws.w_vec))
            @test st_d.ws.inner_failures == 0
        end

        # Both gradient terms of the affinity check overflow Float32 alone: r = (2^63 y - 2^100, z)
        # with λ = 2^126 gives y* = 2^163 / (2^126 + 2^126) = 2^36, where Φᴴ r = -2^162 and
        # λ y* = 2^162 cancel; the check forms them in units of 2^126 and passes.
        prob_big = LeastSquaresProblem(
            (x, p) -> SVector(ldexp(1.0f0, 63) * x[1] - ldexp(1.0f0, 100), x[2]), 2)
        vp_big = VariableProjection(prob_big, (1,); outer = (2,),
            inner_regularization = ldexp(1.0f0, 126))
        y_big1, _, _, f_big1, _ = GS._eliminate_vp_r1(vp_big, zero(SVector{1, Float32}),
            SVector(0.0f0), nothing, 1.0f0, SVector(1), SVector(2))
        @test !f_big1
        @test isapprox(y_big1[1], ldexp(1.0f0, 36); rtol = 8 * eps(Float32))
        vp_big3 = VariableProjection(
            LeastSquaresProblem(
                (r, x, p) -> (r[1] = ldexp(1.0f0, 63) * x[1] - ldexp(1.0f0, 100);
                    r[2] = x[2]; nothing), 2),
            [1]; outer = [2], inner_regularization = ldexp(1.0f0, 126))
        st_big3 = init_state(
            Newton(; linsolve = SVDFactorization(), globalization = LevenbergMarquardt()),
            vp_big3, zeros(Float32, 2), nothing)
        GS._eliminate_vp_r3!(st_big3.ws, vp_big3, zeros(Float32, 1), nothing)
        @test st_big3.ws.inner_failures == 0
        @test isapprox(st_big3.ws.y_warm[1], ldexp(1.0f0, 36); rtol = 8 * eps(Float32))

        # Mixed precision (Float64 iterate, Float32 factor): the coordinates are formed and filtered
        # in Float64, so a right-hand side of range 2^160 and a filtered result beyond Float32
        # reach Float64; the reconstruction in Float32 is accurate to eps(Float32) ‖y‖.
        for mk in (identity, JLArray)
            A_eye = mk(Float64[1 0; 0 1; 0 0])
            fac_eye = GS.factorize!!(
                GS.init_linear(SVDFactorization(Float32), nothing, mk(zeros(2)), 3),
                SVDFactorization(Float32), A_eye)
            y_eye = mk(zeros(2))
            GS._tikhonov_solve_r3!(
                y_eye, fac_eye, mk([-ldexp(1.0, 120), -ldexp(1.0, -40), 0.0]), 1.0)
            @test isapprox(Array(y_eye), [-ldexp(1.0, 119), -ldexp(1.0, -41)];
                rtol = 8 * eps(Float32))

            A_one = mk(reshape([1.0, 0.0], 2, 1))
            fac_one = GS.factorize!!(
                GS.init_linear(SVDFactorization(Float32), nothing, mk(zeros(1)), 2),
                SVDFactorization(Float32), A_one)
            y_one = mk(zeros(1))
            GS._tikhonov_solve_r3!(y_one, fac_one, mk([-ldexp(1.0, 140), 0.0]), 1.0)
            @test isapprox(Array(y_one), [-ldexp(1.0, 139)]; rtol = 8 * eps(Float32))
            a_one = mk(zeros(2))
            GS._tikhonov_pinv_adj_mul_r3!(a_one, fac_one, mk([ldexp(1.0, 140)]), 1.0)
            @test isapprox(Array(a_one), [ldexp(1.0, 139), 0.0]; rtol = 8 * eps(Float32))
        end

        # Positive inner_regularization that underflows to zero in a narrower real type is refused
        vp_under = VariableProjection(
            prob_rtol_r1, (1, 2); outer = (3,), inner_regularization = ldexp(1.0, -160))
        @test_throws r"^ArgumentError: inner_regularization .* cannot be represented as a positive finite Float32$" Adapt.adapt(
            ToReal{Float32}(), vp_under)
        @test_throws r"^ArgumentError: inner_regularization .* cannot be represented as a positive finite Float32$" GS._vp_reg(
            ldexp(1.0, -160), Float32)
    end

    @testset "Ill-conditioned separable ridge fit: Tikhonov bounds linear weights" begin
        # 3-unit tanh ridge fit of sin(π x) on 16 nodes from nearly collinear initial weights
        xs_fit = collect(range(0.0, 1.0; length = 16))
        ys_fit = sin.(π .* xs_fit)
        function ridge_res!(r, x, p)
            @inbounds for i in eachindex(xs_fit)
                xi = xs_fit[i]
                r[i] = x[1] * tanh(x[4] * xi + x[7]) +
                       x[2] * tanh(x[5] * xi + x[8]) +
                       x[3] * tanh(x[6] * xi + x[9]) - ys_fit[i]
            end
            return r
        end
        prob_ridge = LeastSquaresProblem(ridge_res!, length(xs_fit))
        # Nearly collinear hidden units make Φ severely ill-conditioned at the start
        x0_ridge = [0.0, 0.0, 0.0, 1.0, 1.0 + 1e-6, 1.0 - 1e-6, 0.1, 0.1 + 1e-6, 0.1 - 1e-6]
        m_lm = Newton(; linsolve = SVDFactorization(), globalization = LevenbergMarquardt())

        # Unregularised inner solve produces huge cancelling linear weights at x0
        vp_unreg = VariableProjection(prob_ridge, [1, 2, 3]; outer = [4, 5, 6, 7, 8, 9])
        st_unreg = init_state(m_lm, vp_unreg, copy(x0_ridge), nothing)
        GS._eliminate_vp_r3!(st_unreg.ws, vp_unreg, x0_ridge[4:9], nothing)
        @test maximum(abs, st_unreg.ws.y_warm) > 1e4

        # With Tikhonov regularisation λ = 1e-5, :golub_pereyra has exact reduced gradient
        # and converges cleanly with bounded linear weights; :kaufman keeps weights bounded and
        # reduces the residual strongly.
        vp_gp = VariableProjection(
            prob_ridge, [1, 2, 3]; outer = [4, 5, 6, 7, 8, 9],
            jacobian_mode = :golub_pereyra, inner_regularization = 1e-5)
        x_gp, st_gp = solve(
            vp_gp, copy(x0_ridge), m_lm;
            options = Options(Float64; f_abstol = 1e-7, g_tol = 1e-6, max_iterations = 80))
        @test st_gp.code == SUCCESS
        @test norm(x_gp[4:9] - x0_ridge[4:9]) > 1e-1
        @test maximum(abs, x_gp[1:3]) < 50.0
        r_gp = similar(xs_fit)
        ridge_res!(r_gp, x_gp, nothing)
        @test norm(r_gp) < 1e-3

        vp_kf = VariableProjection(
            prob_ridge, [1, 2, 3]; outer = [4, 5, 6, 7, 8, 9],
            jacobian_mode = :kaufman, inner_regularization = 1e-5)
        x_kf, _ = solve(
            vp_kf, copy(x0_ridge), m_lm;
            options = Options(Float64; f_abstol = 1e-7, g_tol = 1e-6, max_iterations = 80))
        @test norm(x_kf[4:9] - x0_ridge[4:9]) > 1e-1
        @test maximum(abs, x_kf[1:3]) < 50.0
        r_kf = similar(xs_fit)
        ridge_res!(r_kf, x_kf, nothing)
        @test norm(r_kf) < 5e-2
    end

    @testset "Inference and JET for Tikhonov VariableProjection" begin
        prob_r1 = LeastSquaresProblem(r_tikh_r1, 5)
        vp_r1 = VariableProjection(
            prob_r1, (1, 2); outer = (3, 4), jacobian_mode = :golub_pereyra,
            inner_regularization = 0.25)
        y0 = zero(SVector{2, Float64})
        z0 = SVector(0.6, 0.9)
        Y = SVector(1, 2)
        Z = SVector(3, 4)

        _, r1, x1, _, _ = @inferred GS._eliminate_vp_r1(vp_r1, y0, z0, :full, 1.0, Y, Z)
        @test (@inferred GS._varpro_kaufman_r1(vp_r1, x1, :full, Y, Z, Val(5)))[1] isa
              SMatrix{5, 2, Float64, 10}
        @test (@inferred GS._varpro_jacobian_r1(vp_r1, x1, r1, :full, Y, Z))[1] isa
              SMatrix{5, 2, Float64, 10}
        @jet begin
            JET.@test_opt target_modules = (GeometricSolvers,) GS._eliminate_vp_r1(
                vp_r1, y0, z0, :full, 1.0, Y, Z)
            JET.@test_opt target_modules = (GeometricSolvers,) GS._varpro_kaufman_r1(
                vp_r1, x1, :full, Y, Z, Val(5))
            JET.@test_opt target_modules = (GeometricSolvers,) GS._varpro_jacobian_r1(
                vp_r1, x1, r1, :full, Y, Z)
        end

        prob_r3 = LeastSquaresProblem(r_tikh_r3!, 5)
        vp_r3 = VariableProjection(
            prob_r3, [1, 2]; outer = [3, 4], jacobian_mode = :golub_pereyra,
            inner_regularization = 0.25)
        m_out = Newton(; linsolve = SVDFactorization(), globalization = LevenbergMarquardt())
        st_r3 = init_state(m_out, vp_r3, [0.0, 0.0, 0.6, 0.9], :full)
        J_r3 = Matrix{Float64}(undef, 5, 2)
        @inferred GS._eliminate_vp_r3!(st_r3.ws, vp_r3, [0.6, 0.9], :full)
        @inferred GS._varpro_jacobian_r3!(J_r3, st_r3.ws, vp_r3, :full)
        @jet begin
            JET.@test_opt target_modules = (GeometricSolvers,) GS._eliminate_vp_r3!(
                st_r3.ws, vp_r3, [0.6, 0.9], :full)
            JET.@test_opt target_modules = (GeometricSolvers,) GS._varpro_jacobian_r3!(
                J_r3, st_r3.ws, vp_r3, :full)
        end
    end

    @testset "BigFloat VariableProjection with SVDFactorization()" begin
        ts = BigFloat.(range(0, 2; length = 10))
        c_true = BigFloat[BigFloat("1.5"), BigFloat("-0.7")]
        a_true = BigFloat[BigFloat("0.5"), BigFloat("2.0")]
        y_data = [c_true[1] * exp(-a_true[1] * t) + c_true[2] * exp(-a_true[2] * t)
                  for t in ts]
        function vp_bf_res!(r, x, p)
            c1, c2, a1, a2 = x[1], x[2], x[3], x[4]
            for i in eachindex(ts)
                r[i] = c1 * exp(-a1 * ts[i]) + c2 * exp(-a2 * ts[i]) - y_data[i]
            end
            return r
        end
        vp_bf = VariableProjection(
            LeastSquaresProblem(vp_bf_res!, length(ts)), [1, 2];
            outer = [3, 4], linsolve = SVDFactorization())
        x0_bf = BigFloat[BigFloat("1.0"), BigFloat("0.0"), BigFloat("0.6"), BigFloat("1.8")]
        m_bf = Newton(; linsolve = SVDFactorization(), globalization = LevenbergMarquardt())
        sol_bf, st_bf = solve(
            vp_bf, x0_bf, m_bf;
            options = Options(BigFloat; f_abstol = BigFloat("1e-60"),
                f_reltol = BigFloat(0), x_abstol = BigFloat("1e-60"),
                x_reltol = BigFloat(0), g_tol = BigFloat("1e-60")))
        @test st_bf.code === SUCCESS
        @test eltype(sol_bf) === BigFloat
        @test norm(sol_bf - vcat(c_true, a_true)) < BigFloat("1e-50")
    end
end
