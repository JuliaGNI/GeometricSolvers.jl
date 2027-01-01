"""
    LevenbergMarquardt{R, S, U, P, G}
    LevenbergMarquardt(::Type{R} = Float64; μ₀ = R(1e-6), μ_min = max(R(1e-15), 4 * eps(R)),
                       μ_max = R(1e12), μ_decrease = R(1) / R(3), μ_increase = R(4),
                       ρ_accept = zero(R), scaling = :none, update = :multiplicative,
                       residual_power = nothing, geodesic = false,
                       α_geo = R(0.75)) where {R <: AbstractFloat}

Adaptive Levenberg–Marquardt damping for [`Newton`](@ref), computing the trial step from the
damped linear model `(J(x)ᴴ J(x) + μ Dᵀ D) δ = -J(x)ᴴ F(x)` with damping parameter `μ > 0`
adapted from the gain ratio

```math
\\rho = \\frac{\\|F(x)\\|_2^2 - \\|F(x + \\delta)\\|_2^2}{\\|F(x)\\|_2^2 - \\|F(x) + J(x)\\,\\delta\\|_2^2}.
```

`μ` is absolute, in the units of `J(x)ᴴ J(x)`: scaling the residual by `k` scales `J(x)ᴴ J(x)`
by `k²` and leaves `μ` as it is, so a damping of `μ` on `k J(x)` acts as `μ / k²` does on
`J(x)`, and the `μ → 0` limit is the Newton step, truncated to the numerical rank as the solve of
[`SVDFactorization`](@ref) truncates it, whatever the scale. With
`scaling = :diagonal`, `D` is instead the diagonal of the column norms of `J(x)`, floored at
`√eps` of the largest of them.

With [`SVDFactorization`](@ref) and `scaling = :none`, `J(x) = U Σ Vᴴ` is factorised once per
outer step and each trial `μ` evaluates the damped pseudoinverse step from `(U, Σ, V)` without
refactoring `J(x)`. With [`QRFactorization`](@ref), [`LUFactorization`](@ref),
[`LDLTFactorization`](@ref) or [`CholeskyFactorization`](@ref) (or when `scaling = :diagonal`),
`[J(x) | -F(x)]` is reduced once per outer step to an upper-triangular `(R₀, c₀)` and each
trial `μ` copies that pair and eliminates only its own damping rows `√μ D` by Givens rotations,
without forming `J(x)ᴴ J(x)`; for a [`LeastSquaresProblem`](@ref) the rows of `J(x)` past its `n`
columns are eliminated into the same `n × n` pair. This reduction reads no symmetry, so it serves
the Hessian of a [`StationarityProblem`](@ref) as any other `J(x)`. That path indexes scalars and
runs on a host array: an `init` on a device array iterate raises an `ArgumentError` for it.
Neither path reads a sparse factor, so an `init` on a non-static array iterate whose problem
carries a sparse `jacobian_prototype` raises an `ArgumentError` too. A `μ` below `4 eps` of the
working type, which only an initial `μ₀` below the schedule's floor can be, is taken as no
damping: the truncated Newton step, the `μ → 0` limit.

A solve starts at `μ₀`. A trial is accepted when `ρ > ρ_accept`, and an accepted step sets `μ` to
`max(μ · μ_decrease, max(μ_min, 4 eps(R)))`. A rejected trial, or one whose step is not finite,
sets `μ` to `max(μ · μ_increase, max(μ_min, 4 eps(R)))` and solves again within the same step,
with no new Jacobian, until a trial is accepted or `μ > μ_max`, which returns `STALLED` with the
iterate kept, or `NONFINITE` when the Jacobian is not finite or non-finite trial residuals are not
recovered by a finite moved trial. A step accepted at
a `μ` above `μ₀` sets `limited` in its [`StepInfo`](@ref). The parameters satisfy `0 < μ_min ≤ μ₀ ≤
μ_max < Inf`, `0 < μ_decrease < 1 < μ_increase`, `0 ≤ ρ_accept < 1` and `scaling ∈ (:none,
:diagonal)`, else the constructor raises an `ArgumentError`; [`ToReal`](@ref) converts them to the
real type of the iterate. `Newton(; globalization = LevenbergMarquardt(), reuse = k)` raises an
`ArgumentError`.

`scaling` also takes `Val(:none)` or `Val(:diagonal)`, which give the type of their `Symbol`.
The scaling is the type parameter `S = Val{scaling}`, so the result type is inferred concretely
for a constant `Symbol` or a `Val`, but not for a `Symbol` known only at run time; give the `Val`
form there. `update` and `geodesic` are the type parameters `U` and `G` in the same way, and take a
`Val` too; `P` is the type of `residual_power`, which is `Nothing` or `R`.

The three options below are off by default, and the rules for `μ` and for the acceptance above are
those without them. They combine with each other, with both scalings and with every linear method
that the damped step takes.

**`update = :nielsen`** replaces the two constant factors by those of Nielsen (1999, equation
(2.5), with `β = 2`, `γ = 3` and `p = 3`). An accepted step multiplies `μ` by

```math
g = \\max\\left(\\tfrac13,\\; 1 - (2 \\rho - 1)^3\\right),
```

which varies continuously with the gain ratio, and a rejected trial multiplies `μ` by `ν`, which is
`2` at the first trial of a step and doubles at each rejection in that step. The result is clamped
to `[max(μ_min, 4 eps(R)), μ_max]` after an accepted step, and raised to the lower bound after a
rejected trial. `μ_decrease` and `μ_increase` have no effect.

**`residual_power = δ`**, with `1 ≤ δ ≤ 2`, multiplies the damping after an accepted step by a power
of the reduction of the residual,

```math
\\mu \\leftarrow \\mathrm{clamp}\\left(\\mu\\, g\\,
    \\left(\\frac{\\|F(x_+)\\|_2}{\\|F(x)\\|_2}\\right)^{\\delta},\\;
    \\max(\\mu_{\\min}, 4\\,\\mathrm{eps}),\\; \\mu_{\\max}\\right),
```

with `g = μ_decrease`, or the factor of `:nielsen`. A rejected trial raises `μ` as it does without
the option. So an accepted step with `g ≤ 1`, which for `:nielsen` is one with `ρ ≥ 1/2`, lowers `μ`
at least as fast as `‖F‖^δ`, and the tail at a root where `J` is rank-deficient is quadratic instead
of nearly linear, where a local error bound holds: near the root, `‖F(x)‖` bounds the distance of
`x` to the set of the roots, up to a constant factor. A smooth set of roots does not imply that
bound: the roots of `F(x) = (x₁², 0)` form a line, and the tail there is linear. At an isolated
singular root, such as that of `x₁² = 0`, the tail stays linear. The quadratic tail ends
where `μ` meets its lower bound. Far from a root the small `μ` can make the next step reject more
trials. Yamashita and Fukushima (2001) and Fan and Yuan (2005) prove the quadratic rate for a damping
proportional to `‖F‖^δ`, `δ = 2` and `1 ≤ δ ≤ 2`; neither theorem covers this multiplier, which only
lowers the previous `μ`.

**`geodesic = true`** adds a second-order correction to the damped step `v`, the geodesic
acceleration of Transtrum, Machta and Sethna (2011) and Transtrum and Sethna (2012). One more
evaluation of `F` per trial gives the second derivative along `v`, and one more solve with the factor
of the trial gives the correction `a`:

```math
f_{vv} = \\frac{2}{h} \\left(\\frac{F(x + h v) - F(x)}{h} - J v\\right), \\quad h = \\tfrac{1}{10},
\\qquad a = -\\tfrac12 (J^\\mathsf{H} J + \\mu D^\\mathsf{T} D)^{-1} J^\\mathsf{H} f_{vv}.
```

Where `2 ‖a‖₂ ≤ α_geo ‖v‖₂`, equation (15) of Transtrum and Sethna, the trial step is `v + a`,
accepted at `ρ > ρ_accept`. Otherwise, and where `F(x + h v)` or `a` is not finite, it is `v`,
accepted at `ρ > max(ρ_accept, 9/10)`; the paper rejects every step that fails the ratio test. The
predicted reduction in `ρ` is that of `v` in both cases, and the actual one that of the step taken.
The path of the SVD solves for `a` with its factor. The stacked path keeps no orthogonal factor and
solves the semi-normal equations `Rᴴ R a = -Jᴴ f_vv / 2` with the damped triangle `R` of the trial, so
for a condition number of `J` above about `10³` its `a` can lose more digits than `v`; the ratio test
and the residual at the trial point then decide. With `regularization > 0` in [`Newton`](@ref), the
solves take the shifted Jacobian, and `f_vv` the Jacobian without the shift.

The constructor raises an `ArgumentError` for another `update` or `geodesic`, for a `residual_power`
outside `[1, 2]`, and for an `α_geo` that is not finite and positive.

References:

- H. B. Nielsen, *Damping Parameter in Marquardt's Method*, Technical Report IMM-REP-1999-05,
  Technical University of Denmark (1999).
- N. Yamashita and M. Fukushima, *On the Rate of Convergence of the Levenberg-Marquardt Method*,
  Topics in Numerical Analysis, Computing Supplementa, 239–249 (2001),
  doi:10.1007/978-3-7091-6217-0_18.
- J. Fan and Y. Yuan, *On the Quadratic Convergence of the Levenberg-Marquardt Method without
  Nonsingularity Assumption*, Computing 74, 23–39 (2005), doi:10.1007/s00607-004-0083-1.
- M. K. Transtrum, B. B. Machta and J. P. Sethna, *Geometry of nonlinear least squares with
  applications to sloppy models and optimization*, Physical Review E 83, 036701 (2011),
  doi:10.1103/PhysRevE.83.036701.
- M. K. Transtrum and J. P. Sethna, *Improvements to the Levenberg-Marquardt algorithm for nonlinear
  least-squares minimization* (2012), arXiv:1201.5885.
"""
struct LevenbergMarquardt{R <: AbstractFloat, S, U, P, G}
    μ₀::R
    μ_min::R
    μ_max::R
    μ_decrease::R
    μ_increase::R
    ρ_accept::R
    scaling::S
    update::U
    residual_power::P
    geodesic::G
    α_geo::R
end

# The positional forms without the options `update`, `residual_power` and `geodesic` turn them off.
function LevenbergMarquardt{R, S}(
        μ₀, μ_min, μ_max, μ_decrease, μ_increase, ρ_accept,
        scaling) where {
        R <: AbstractFloat, S}
    return LevenbergMarquardt{R, S, Val{:multiplicative}, Nothing, Val{false}}(
        μ₀, μ_min, μ_max, μ_decrease, μ_increase, ρ_accept, scaling,
        Val(:multiplicative), nothing, Val(false), R(0.75))
end
function LevenbergMarquardt(
        μ₀::R, μ_min::R, μ_max::R, μ_decrease::R, μ_increase::R, ρ_accept::R,
        scaling::S) where {R <: AbstractFloat, S}
    return LevenbergMarquardt{R, S}(
        μ₀, μ_min, μ_max, μ_decrease, μ_increase, ρ_accept, scaling)
end

Adapt.@adapt_structure LevenbergMarquardt

# The value of a constructor choice that becomes a type parameter, given as a `Symbol` or `Bool`
# or as its `Val`. The `Val` form carries the value in its type, so the constructor's result type
# follows from the argument types alone. `LevenbergMarquardt`, `BlockEliminated`,
# `VariableProjection` and `Newton` read their choices through it.
@inline _unval(x::Union{Symbol, Bool}) = x
@inline _unval(::Val{x}) where {x} = x

# The type parameters come from the values of `scaling`, `update` and `geodesic`. Julia propagates a
# constant argument into a call that it does not inline only for a method marked `:aggressive`, and
# the keyword body of this constructor is too large to inline, so without the mark a runtime real
# keyword would leave the constant defaults of the three unknown and the result type abstract.
Base.@constprop :aggressive function LevenbergMarquardt(
        ::Type{R} = Float64;
        μ₀::Real = R(1e-6),
        μ_min::Real = max(R(1e-15), 4 * eps(R)),
        μ_max::Real = R(1e12),
        μ_decrease::Real = R(1) / R(3),
        μ_increase::Real = R(4),
        ρ_accept::Real = zero(R),
        scaling::Union{Symbol, Val} = :none,
        update::Union{Symbol, Val} = :multiplicative,
        residual_power::Union{Nothing, Real} = nothing,
        geodesic::Union{Bool, Val} = false,
        α_geo::Real = R(0.75)) where {R <: AbstractFloat}
    s = _unval(scaling)
    u = _unval(update)
    g = _unval(geodesic)
    δ_r = residual_power === nothing ? nothing : R(residual_power)
    α_r = R(α_geo)
    μ₀_r = R(μ₀)
    μ_min_r = R(μ_min)
    μ_max_r = R(μ_max)
    μ_dec_r = R(μ_decrease)
    μ_inc_r = R(μ_increase)
    ρ_acc_r = R(ρ_accept)
    finite_bounds = isfinite(μ₀_r) && isfinite(μ_min_r) && isfinite(μ_max_r)
    if !(finite_bounds && zero(R) < μ_min_r <= μ₀_r <= μ_max_r)
        throw(ArgumentError(
            "LevenbergMarquardt requires finite damping bounds 0 < μ_min ≤ μ₀ ≤ μ_max < Inf; got μ_min = $μ_min, μ₀ = $μ₀, μ_max = $μ_max"))
    end
    if !(isfinite(μ_dec_r) && zero(R) < μ_dec_r < one(R))
        throw(ArgumentError(
            "LevenbergMarquardt requires 0 < μ_decrease < 1; got μ_decrease = $μ_decrease"))
    end
    if !(isfinite(μ_inc_r) && μ_inc_r > one(R))
        throw(ArgumentError(
            "LevenbergMarquardt requires μ_increase > 1; got μ_increase = $μ_increase"))
    end
    if !(isfinite(ρ_acc_r) && zero(R) <= ρ_acc_r < one(R))
        throw(ArgumentError(
            "LevenbergMarquardt requires 0 ≤ ρ_accept < 1; got ρ_accept = $ρ_accept"))
    end
    if !(s === :none || s === :diagonal)
        throw(ArgumentError(
            "LevenbergMarquardt requires scaling ∈ (:none, :diagonal); got scaling = $(repr(s))"))
    end
    if !(u === :multiplicative || u === :nielsen)
        throw(ArgumentError(
            "LevenbergMarquardt requires update ∈ (:multiplicative, :nielsen); got update = $(repr(u))"))
    end
    # the argument itself is tested, because its conversion to `R` can round into the interval
    if !(residual_power === nothing || 1 <= residual_power <= 2)
        throw(ArgumentError(
            "LevenbergMarquardt requires 1 ≤ residual_power ≤ 2 or residual_power = nothing; got residual_power = $residual_power"))
    end
    if !(g === true || g === false)
        throw(ArgumentError(
            "LevenbergMarquardt requires geodesic ∈ (true, false); got geodesic = $(repr(g))"))
    end
    if !(isfinite(α_r) && α_r > zero(R))
        throw(ArgumentError(
            "LevenbergMarquardt requires a finite α_geo > 0; got α_geo = $α_geo"))
    end
    return LevenbergMarquardt{R, Val{s}, Val{u}, typeof(δ_r), Val{g}}(
        μ₀_r, μ_min_r, μ_max_r, μ_dec_r, μ_inc_r, ρ_acc_r, Val(s), Val(u), δ_r, Val(g), α_r)
end

# Whether the damped step of this method comes from the one SVD factor of `J(x)`, which every
# trial reuses, rather than from the stacked QR system that each trial damps again.
@inline lm_svd_path(::SVDFactorization, ::Val{:none}) = true
@inline lm_svd_path(::Any, ::Any) = false

# The stacked QR solve indexes the entries of its workspace one at a time, which a device array
# disallows, and only the SVD step has a device form. `init_state` refuses the combination, so
# that a device solve raises a clear error instead of a scalar-indexing error at its first trial.
# No damped step reads a sparse factor: the stacked solve reduces a dense copy of `J(x)`, and the
# SVD step factorises a dense matrix. `init_state` therefore refuses a sparse `jacobian_prototype`
# for an array iterate, which would otherwise build a sparse factor and run the dense step.
@inline function check_lm_iterate(lm::LevenbergMarquardt, linsolve, prob, x)
    if x isa AbstractGPUArray && !lm_svd_path(linsolve, lm.scaling)
        throw(ArgumentError(
            "a device array iterate takes LevenbergMarquardt() with SVDFactorization() and " *
            "scaling = :none only: the damped step of QRFactorization(), LUFactorization(), " *
            "LDLTFactorization(), CholeskyFactorization() and scaling = :diagonal is the " *
            "stacked QR solve, which indexes scalars. Solve on an Array to use that step."))
    end
    if x isa AbstractVector && !(x isa StaticArray) &&
       jacobian_prototype(prob) isa SparseArrays.AbstractSparseMatrix
        throw(ArgumentError(
            "LevenbergMarquardt() does not use a sparse jacobian_prototype: its damped step " *
            "reduces a dense n × n copy of J(x), at O(n³) cost per step, and leaves the sparse " *
            "factor unused. Solve without the jacobian_prototype, for a dense Jacobian with " *
            "LUFactorization() or QRFactorization() (the stacked step) or SVDFactorization() " *
            "(the SVD step), or keep the sparse LU solve with another globalization."))
    end
    return nothing
end

# The workspace of `LevenbergMarquardt` at an iterate `x` with residual `Fx`: the trial buffers
# that every path uses, `Jδ` and `Ft` of the residual's length, and the buffers of the stacked
# solve, which only the QR, LU, LDLᵀ and Cholesky paths and Marquardt's scaling read. The SVD step
# reads none of them, so the stacked slots are allocated only where they are used; a device iterate
# never asks for them, because `init_state` refuses the stacked step before this function runs (see
# `check_lm_iterate`). The stacked factor is `n × n` whatever the residual's length. `a` holds the
# second-order correction of the geodesic step, and is `nothing` without that step.
@inline function init_globalization(lm::LevenbergMarquardt, linsolve::LinearMethod, x, Fx = x)
    T = eltype(x)
    R = real(T)
    n = x isa Number ? 1 : length(x)
    stacked = !lm_svd_path(linsolve, lm.scaling)
    return (; Jδ = buffer(Fx), xt = buffer(x), Ft = buffer(Fx),
        R₀ = stacked ? buffer(x, T, n, n) : nothing,
        c₀ = stacked ? buffer(x, T, n) : nothing,
        R = stacked ? buffer(x, T, n, n) : nothing,
        c = stacked ? buffer(x, T, n) : nothing,
        d_diag = stacked ? buffer(x, R, n) : nothing,
        w = stacked ? buffer(x, T, n) : nothing,
        a = lm.geodesic === Val(true) ? buffer(x) : nothing)
end

@inline lm_Jδ(::Nothing) = nothing
@inline lm_Jδ(g) = g.Jδ
@inline lm_xt(::Nothing) = nothing
@inline lm_xt(g) = g.xt
@inline lm_Ft(::Nothing) = nothing
@inline lm_Ft(g) = g.Ft
@inline lm_a(::Nothing) = nothing
@inline lm_a(g) = g.a

# The factor of `μ` after an accepted step with the gain ratio `ρ`, and after a rejected trial, for
# the two updates. `ν` is the factor of Nielsen's update, which the trial loop doubles at each
# rejection of a step.
@inline lm_decrease(::Val{:multiplicative}, lm, ρ::R) where {R} = R(lm.μ_decrease)
@inline function lm_decrease(::Val{:nielsen}, lm, ρ::R) where {R}
    return max(one(R) / 3, one(R) - (2 * ρ - one(R))^3)
end
@inline lm_increase(::Val{:multiplicative}, lm, ν::R) where {R} = R(lm.μ_increase)
@inline lm_increase(::Val{:nielsen}, lm, ν) = ν

# The damping factor `g` times the power `δ` of the reduction of the residual norm in an accepted
# step. The quotient comes before the power, so that neither norm overflows or underflows in one.
@inline lm_residual_power(::Nothing, g, fnorm₊, fnorm) = g
@inline function lm_residual_power(δ::Real, g::R, fnorm₊::R, fnorm::R) where {R}
    return g * (fnorm₊ / fnorm)^R(δ)
end

# The damping after a step that is accepted at `μ` with the gain ratio `ρ`, at least the lower bound
# `μ_low` of the schedule. With Nielsen's update or a residual power it is also at most `μ_max`, and
# where `μ_max < μ_low`, the lower bound decides. The multiplicative update alone has no upper bound:
# a step that starts above `μ_max`, as the one after a stalled step does, can leave `μ` above it.
@inline function lm_accepted_damping(
        lm::LevenbergMarquardt, μ::R, ρ::R, fnorm₊::R, fnorm::R, μ_low::R) where {R}
    μ₊ = μ * lm_residual_power(
        lm.residual_power, lm_decrease(lm.update, lm, ρ), fnorm₊, fnorm)
    if lm.update === Val(:multiplicative) && lm.residual_power === nothing
        return max(μ₊, μ_low)
    end
    return max(min(μ₊, R(lm.μ_max)), μ_low)
end

# The damping a trial step uses. The schedule floors `μ` at `max(μ_min, 4 eps(R))` after every
# accepted and every rejected trial, so a `μ` below that floor arrives only as the initial `μ₀`
# that `start!!` stores, and the schedule never returns to it. It is taken as no damping: the
# truncated Newton step, which is the `μ → 0` limit of the damped one.
@inline function lm_step_damping(μ::R) where {R <: AbstractFloat}
    return μ < 4 * eps(R) ? zero(R) : μ
end

# The damped coefficient of the SVD step: the coordinate `y = u_jᴴ F(x)` is multiplied by
# `2^-e σ̂_j / (σ̂_j² + 2^{-2e} μ)` from the stored singular value `σ̂_j` of the scaled matrix
# `J / 2^e`. That coefficient is `σ_j / (σ_j² + μ)` with `σ_j = 2^e σ̂_j`: the damping is absolute,
# in the units of `Jᴴ J`, so it is one number whatever the scale of `J`, and the `2^{-e}` and
# `2^{-2e}` only keep it inside the float range.
#
# `s = max(σ̂, 2^{-e} √μ)` evaluates the ratio without forming `σ̂² + 2^{-2e} μ`: `σ̂` and the
# rescaled `√μ` are divided by their larger one first, so neither a tiny `σ̂` nor a `μ` far above
# `σ̂²` can underflow or overflow the weight, and the `2^-e` is applied to the weight alone rather
# than to `σ̂`, which would overflow.
@inline function lm_svd_coord(σ̂::R, e::Int, y::T, μ::R) where {
        R <: AbstractFloat, T <: Number}
    damping = lm_step_damping(μ)
    sqrt_damping = ldexp2(sqrt(damping), -e)
    # `2^{-e} √μ` overflows for `μ > 2^{2(emax + 1 + e)}`, `emax = exponent(floatmax(R))`, so for
    # a `μ` far below `μ_max` where `e` is at or below `-emax`, which the static SVD of a matrix of
    # subnormal entries reaches (down to `exponent(nextfloat(zero(R)))`). The coefficient is then
    # below `σ̂ · 2^{-2(emax + 1) - e}`, and the coordinate is dropped rather than formed as a
    # `NaN`.
    isfinite(sqrt_damping) || return zero(T)
    s = max(σ̂, sqrt_damping)
    σ_s = σ̂ / s
    μ_s = sqrt_damping / s
    w = (σ_s / (σ_s * σ_s + μ_s * μ_s)) / s
    return T(ldexp2(w, -e)) * y
end

# Evaluate δ = -∑_{j=1}^{rank} w_j (u_jᴴ Fx) v_j from a StaticSVD or StaticRectSVD factorisation.
# One method per factor type: over their `Union` the fields of `fac` are read at run time.
@inline function lm_svd_step(
        ::Nothing, fac::StaticSVD{N, TF}, Fx::StaticVector{M, T},
        μ::R) where {M, N, TF, T, R <: AbstractFloat}
    return lm_svd_step(fac.factors, fac.V, fac.σ̂, Int(fac.rank),
        Int(fac.scale_exponent), Fx, μ)
end

@inline function lm_svd_step(
        ::Nothing, fac::StaticRectSVD{<:Any, N, TF}, Fx::StaticVector{M, T},
        μ::R) where {M, N, TF, T, R <: AbstractFloat}
    return lm_svd_step(getfield(fac, :U), getfield(fac, :V), getfield(fac, :σ̂),
        Int(getfield(fac, :rank)), Int(getfield(fac, :scale_exponent)), Fx, μ)
end

function lm_svd_step(
        U::StaticMatrix, V::StaticMatrix{<:Any, N}, σ̂::StaticVector,
        rk::Int, e::Int, Fx::StaticVector{M, T}, μ::R) where {M, N, T, R <: AbstractFloat}
    δ = local_array(zero(SVector{N, T}))
    @inbounds for j in 1:rk
        y_j = zero(T)
        for i in 1:M
            y_j += T(conj(U[i, j])) * Fx[i]
        end
        c_j = -lm_svd_coord(R(σ̂[j]), e, y_j, μ)
        for i in 1:N
            δ[i] += T(V[i, j]) * c_j
        end
    end
    return SVector{N, T}(δ)
end

function lm_svd_step(
        δ_buf::StaticVector{N, T},
        fac::Union{StaticSVD{N, TF}, StaticRectSVD{<:Any, N, TF}},
        Fx::StaticVector{M, T}, μ::R) where {M, N, TF, T, R <: AbstractFloat}
    s = lm_svd_step(nothing, fac, Fx, μ)
    copyto!(δ_buf, s)
    return δ_buf
end

function lm_svd_step(
        ::Nothing, fac::StaticSVD{1, TF}, Fx::T,
        μ::R) where {TF, T <: Number, R <: AbstractFloat}
    s = lm_svd_step(nothing, fac, SVector{1, T}((Fx,)), μ)
    return s[1]
end

# Evaluate δ = -∑_{j=1}^{rank} w_j (u_jᴴ Fx) v_j from a DenseSVD factorisation.
function lm_svd_step(
        δ::AbstractVector{T}, fac::DenseSVD, Fx::AbstractVector{T},
        μ::R) where {T <: Number, R <: AbstractFloat}
    m = length(Fx)
    n = length(δ)
    rk = Int(fac.rank)
    e = Int(fac.scale_exponent)
    U = fac.U
    VT = fac.VT
    AccT = svd_acc_type(T)
    if AccT === T
        fill!(δ, zero(T))
        @inbounds for j in 1:rk
            y_j = zero(T)
            for i in 1:m
                y_j += T(conj(U[i, j])) * Fx[i]
            end
            c_j = -lm_svd_coord(R(fac.rwork[j]), e, y_j, μ)
            for i in 1:n
                δ[i] += T(conj(VT[j, i])) * c_j
            end
        end
        return δ
    end
    iszero(rk) && return fill!(δ, zero(T))
    AccR = real(AccT)
    damping = AccR(lm_step_damping(μ))
    c_buf = eltype(fac.work) === T ? reinterpret(AccT, fac.work) : fac.tmp
    @inbounds for j in 1:rk
        y_j = zero(AccT)
        for i in 1:m
            y_j += AccT(conj(U[i, j])) * AccT(Fx[i])
        end
        c_buf[j] = -lm_svd_coord(AccR(fac.rwork[j]), e, y_j, damping)
    end
    @inbounds for i in 1:n
        s = zero(AccT)
        for j in 1:rk
            s += AccT(conj(VT[j, i])) * AccT(c_buf[j])
        end
        δ[i] = T(s)
    end
    return δ
end

@kernel function ka_lm_svd_ut_kernel!(tmp, @Const(U), @Const(Fx), m::Int, n::Int, rk::Int)
    j = @index(Global, Linear)
    @inbounds if j <= n
        F = eltype(tmp)
        if j <= rk
            acc = zero(F)
            for i in 1:m
                acc += conj(U[i, j]) * F(Fx[i])
            end
            tmp[j] = acc
        else
            tmp[j] = zero(F)
        end
    end
end

@kernel function ka_lm_svd_weight_kernel!(
        tmp, @Const(σ̂), rk::Int, e::Int, μ::R) where {R <: AbstractFloat}
    j = @index(Global, Linear)
    @inbounds if j <= rk
        F = eltype(tmp)
        tmp[j] = -F(lm_svd_coord(R(σ̂[j]), e, tmp[j], μ))
    end
end

function lm_svd_step(
        δ::AbstractVector{T}, fac::DeviceSVD, Fx::AbstractVector{T},
        μ::R) where {T <: Number, R <: AbstractFloat}
    m = length(Fx)
    n = length(δ)
    rk = Int(fac.rank)
    if rk == 0 || n == 0
        fill!(δ, zero(T))
        return δ
    end
    backend = get_backend(fac.U)
    ka_lm_svd_ut_kernel!(backend)(fac.tmp, fac.U, Fx, m, n, rk; ndrange = n)
    ka_lm_svd_weight_kernel!(backend)(
        fac.tmp, fac.σ̂, rk, Int(fac.scale_exponent), μ; ndrange = rk)
    ka_svd_v_mul_kernel!(backend)(δ, fac.VT, fac.tmp, n; ndrange = n)
    isgpu(backend) && synchronize(backend)
    return δ
end

# The diagonal `D` of the damping term for the stacked solve of `[J; √μ D] δ = [-Fx; 0]`, written
# in place. `scaling = :none` takes `D = I`, so the damping is `√μ` in the units of `Jᴴ J`, the
# same number the SVD weight `σ_j/(σ_j² + μ)` divides by. `scaling = :diagonal` takes
# Marquardt's column norms, floored at `√eps(R)` of the largest of them, so that a zero or
# near-zero column still receives positive damping; it is scale-invariant on its own.
#
# The caller folds `√μ` into the diagonal; a damping entry that is not representable is a failed
# trial.
@inline function lm_damping_diagonal!(
        d::AbstractVector, J::AbstractMatrix, ::Val{:diagonal})
    R = real(eltype(d))
    n = length(d)
    dmax = zero(R)
    @inbounds for j in 1:n
        d[j] = rnorm(view(J, :, j))
        dmax = max(dmax, d[j])
    end
    floor = iszero(dmax) ? one(R) : sqrt(eps(R)) * dmax
    @inbounds for j in 1:n
        d[j] = max(d[j], floor)
    end
    return d
end

@inline function lm_damping_diagonal!(
        d::AbstractVector, ::AbstractMatrix, ::Val{:none})
    return fill!(d, one(real(eltype(d))))
end

# The same diagonal of a static matrix, as a value: the damping of the R1 stacked solve. Inlined,
# as the stacked routines are, so that the `MVector` it fills stays in the caller's frame.
@inline function lm_damping_diagonal(
        J::StaticMatrix{M, N, T}, scaling::Val{SC}) where {M, N, T, SC}
    R = real(T)
    d = local_array(zero(SVector{N, R}))
    lm_damping_diagonal!(d, J, scaling)
    return SVector{N, R}(d)
end

# The stacked damped solve `[J; √μ D] δ = [-F; 0]` without forming `Jᴴ J`, in two phases:
# `[J | -F]` is reduced once per outer step to the upper-triangular pair `(R0, c0)`, and each
# trial `μ` copies that pair and eliminates only its own diagonal damping rows, so a rejected
# trial costs no factorisation of `J`.

# Reduce `[J | -F]`, written into `R0` and `c0`, to the upper-triangular pair `(R0, c0)` by
# Givens rotations on its rows: the first `n` rows of the `m × n` matrix `J` in place, then each
# further row of a `LeastSquaresProblem` eliminated into that triangle through the scratch row `w`,
# or a new one like `c0` where `w` is `nothing`. Inlined because the caller's `MMatrix` buffers
# must not escape a call for the R1 step to stay off the heap.
@inline function lm_qr_factor!(
        R0::AbstractMatrix, c0::AbstractVector, J::AbstractMatrix, Fx::AbstractVector,
        w = nothing)
    n = length(c0)
    @inbounds for j in 1:n
        c0[j] = -Fx[j]
        for i in 1:n
            R0[i, j] = J[i, j]
        end
    end
    @inbounds for j in 1:n
        for i in (j + 1):n
            b = R0[i, j]
            iszero(b) && continue
            a = R0[j, j]
            G, r_val = givens(a, b, 1, 2)
            cs = G.c
            sn = G.s
            R0[j, j] = r_val
            R0[i, j] = zero(eltype(R0))
            for k in (j + 1):n
                u = R0[j, k]
                v = R0[i, k]
                R0[j, k] = cs * u + sn * v
                R0[i, k] = -conj(sn) * u + cs * v
            end
            u_r = c0[j]
            v_r = c0[i]
            c0[j] = cs * u_r + sn * v_r
            c0[i] = -conj(sn) * u_r + cs * v_r
        end
    end
    m = size(J, 1)
    m > n || return R0, c0
    T = eltype(c0)
    w = w === nothing ? similar(c0) : w
    @inbounds for i in (n + 1):m
        for k in 1:n
            w[k] = J[i, k]
        end
        w_rhs = T(-Fx[i])
        for k in 1:n
            b = w[k]
            iszero(b) && continue
            a = R0[k, k]
            G, r_val = givens(a, b, 1, 2)
            cs = G.c
            sn = G.s
            R0[k, k] = r_val
            w[k] = zero(T)
            for l in (k + 1):n
                u = R0[k, l]
                v = w[l]
                R0[k, l] = cs * u + sn * v
                w[l] = -conj(sn) * u + cs * v
            end
            u_r = c0[k]
            c0[k] = cs * u_r + sn * w_rhs
            w_rhs = -conj(sn) * u_r + cs * w_rhs
        end
    end
    return R0, c0
end

# Whether `√μ D` is representable: a damping entry that overflows is a failed trial, which raises
# `μ`, not a step along a non-finite direction.
@inline function lm_damping_ok(sqrt_μ::Real, d_diag)
    isfinite(sqrt_μ) || return false
    for j in eachindex(d_diag)
        isfinite(sqrt_μ * d_diag[j]) || return false
    end
    return true
end

# Copy the stored factor `(R0, c0)` into the trial buffers `(R, c)` of the state, eliminate the
# damping rows `√μ d_j e_jᵀ` of `[R; √μ D] δ = [c; 0]` against the copy by Givens rotations, and
# back-substitute into `δ`; `w` is the length-`n` scratch row of the elimination. Returns `false`
# and zeroes `δ` where a pivot is zero or not finite. Inlined because the caller's `MMatrix`
# buffers must not escape a call for the R1 step to stay off the heap.
@inline function lm_qr_solve!(
        δ::AbstractVector, R::AbstractMatrix, c::AbstractVector, w::AbstractVector,
        R0::AbstractMatrix, c0::AbstractVector, sqrt_μ::Real, d_diag::AbstractVector)
    n = length(c)
    T = eltype(c)
    copyto!(R, R0)
    copyto!(c, c0)
    @inbounds for j in 1:n
        fill!(w, zero(T))
        w[j] = T(sqrt_μ * d_diag[j])
        w_rhs = zero(T)
        for k in j:n
            b = w[k]
            iszero(b) && continue
            a = R[k, k]
            G, r_val = givens(a, b, 1, 2)
            cs = G.c
            sn = G.s
            R[k, k] = r_val
            w[k] = zero(T)
            for l in (k + 1):n
                u = R[k, l]
                v = w[l]
                R[k, l] = cs * u + sn * v
                w[l] = -conj(sn) * u + cs * v
            end
            u_r = c[k]
            c[k] = cs * u_r + sn * w_rhs
            w_rhs = -conj(sn) * u_r + cs * w_rhs
        end
    end
    @inbounds for i in n:-1:1
        s = c[i]
        for j in (i + 1):n
            s -= R[i, j] * δ[j]
        end
        r_ii = R[i, i]
        if iszero(r_ii) || !isfinite(r_ii)
            fill!(δ, zero(T))
            return false
        end
        δ[i] = s / r_ii
    end
    return all(isfinite, δ)
end

# The reduction of `[J | -F]` is the `O(n³)` factorisation that an outer step of the stacked path
# does once, and each trial then pays only the elimination of its own damping rows. A test counts
# the reduction through a `LinearMethod` of its own, as it counts a factorisation through
# `factorize!!`.
@inline lm_stacked_factor!(::LinearMethod, R₀, c₀, J, Fx) = lm_qr_factor!(R₀, c₀, J, Fx)

# The same reduction with the scratch row `w` of an array workspace, which the rows of a
# `LeastSquaresProblem` past its `n` columns are eliminated through; a square `J` takes the
# reduction above.
@inline function lm_stacked_factor!(m::LinearMethod, R₀, c₀, J, Fx, w)
    size(J, 1) == length(c₀) && return lm_stacked_factor!(m, R₀, c₀, J, Fx)
    return lm_qr_factor!(R₀, c₀, J, Fx, w)
end

# The workspace of the stacked solve for a vector iterate: the factor `(R₀, c₀)` of `[J | -F]` and
# the damping diagonal, as values. It is immutable, so it crosses a call and a loop iteration
# without a heap array, and each trial builds the copies it eliminates in the call that reads them.
# `L` is the length parameter of the static arrays the factor is stored in: without it the field
# type is the `SMatrix{N, N, T}` alias with `L` free, which is not concrete, and the workspace
# would not be `isbits`.
struct LMStacked{N, T, L, D}
    R₀::SMatrix{N, N, T, L}
    c₀::SVector{N, T}
    d_diag::D
end

# The same workspace for a scalar iterate, whose step is the scalar `δ` of a 1×1 system. That step
# is written out below rather than routed through `lm_qr_solve!`: at `N = 1` the elimination and
# the back-substitution of that routine are one rotation and one division, and the scalar path
# needs none of its four buffers.
struct LMScalar{T, D}
    R₀::SMatrix{1, 1, T, 1}
    c₀::SVector{1, T}
    d_diag::D
end

# The workspace of the stacked solve for a static vector iterate, factored at the start of an outer
# step: an `N × N` factor of the `M × N` Jacobian, `M > N` for a `LeastSquaresProblem` alone.
@inline function lm_qr_prepare(
        linsolve, ::Nothing, g, J::StaticMatrix{M, N, T}, Fx::StaticVector{M, T},
        scaling::Union{Val{:none}, Val{:diagonal}}) where {M, N, T}
    R₀ = local_array(zero(SMatrix{N, N, T}))
    c₀ = local_array(zero(SVector{N, T}))
    lm_stacked_factor!(linsolve, R₀, c₀, J, Fx)
    d_diag = lm_damping_diagonal(J, scaling)
    return LMStacked(
        SMatrix{N, N, T}(R₀), SVector{N, T}(c₀), d_diag)
end

# A scalar iterate is the 1×1 case of the same reduction.
@inline function lm_qr_prepare(
        linsolve, ::Nothing, g, J::T, Fx::T,
        scaling::Union{Val{:none}, Val{:diagonal}}) where {T <: Number}
    Jm = SMatrix{1, 1, T}((J,))
    Fv = SVector{1, T}((Fx,))
    R₀ = local_array(zero(SMatrix{1, 1, T}))
    c₀ = local_array(zero(SVector{1, T}))
    lm_stacked_factor!(linsolve, R₀, c₀, Jm, Fv)
    d_diag = lm_damping_diagonal(Jm, scaling)
    return LMScalar{T, typeof(d_diag)}(
        SMatrix{1, 1, T}(R₀), SVector{1, T}(c₀), d_diag)
end

# The same workspace for an array iterate, whose buffers `init_globalization` holds in the state.
@inline function lm_qr_prepare(
        linsolve, δ::AbstractVector, g, J::AbstractMatrix, Fx::AbstractVector,
        scaling::Union{Val{:none}, Val{:diagonal}})
    lm_damping_diagonal!(g.d_diag, J, scaling)
    lm_stacked_factor!(linsolve, g.R₀, g.c₀, J, Fx, g.w)
    return (; R₀ = g.R₀, c₀ = g.c₀, R = g.R, c = g.c, w = g.w, δ, d_diag = g.d_diag)
end

# The workspace of the trial loop for the path that reads the factor of `J(x)` it already has: the
# SVD step needs no reduction, only the factor, the residual at `x` and the direction slot.
struct LMSvd{F, D, X}
    fac::F
    δ::D
    Fx::X
end

# The workspace of the trial loop of an outer step: the stored SVD factor on the one path that needs
# no reduction, and the reduction of `[J | -F]` that the stacked path does once.
@inline function lm_trial_workspace(linsolve, scaling, d, g, fac, J, Fx)
    lm_svd_path(linsolve, scaling) && return LMSvd(fac, d, Fx)
    return lm_qr_prepare(linsolve, d, g, J, Fx, scaling)
end

# One trial at the damping `μ`: the damped step, and whether it is finite.
@inline function lm_trial(p, μ::Real)
    δ, ok, _ = lm_trial_factor(p, μ)
    return δ, ok
end

# The same trial with the triangular factor `R` of its damped system, `Rᴴ R = Jᴴ J + μ D²`, that the
# second solve of the geodesic step reads: an `n × n` matrix whose upper triangle counts, the pivot
# of a scalar iterate, or `nothing` on the SVD path. It is that factor only where the trial is finite.
#
# For a static vector iterate the stacked solve eliminates the damping rows `√μ d_j e_jᵀ` against a
# copy of the stored factor by Givens rotations, on `MMatrix` copies local to this call. `false`
# where the damping is not representable or the damped factor is singular, and `δ` is then zero.
@inline function lm_trial_factor(p::LMStacked{N, T}, μ::R) where {N, T, R <: Real}
    sqrt_μ = sqrt(lm_step_damping(μ))
    lm_damping_ok(sqrt_μ, p.d_diag) || return zero(SVector{N, T}), false, p.R₀
    Rm = local_array(zero(SMatrix{N, N, T}))
    cm = local_array(zero(SVector{N, T}))
    w = local_array(zero(SVector{N, T}))
    δ = local_array(zero(SVector{N, T}))
    ok = lm_qr_solve!(δ, Rm, cm, w, p.R₀, p.c₀, sqrt_μ, p.d_diag)
    return SVector{N, T}(δ), ok, SMatrix{N, N, T}(Rm)
end

# The same trial for a scalar iterate: `[J; √μ d] δ = [-F; 0]` is one rotation of the pair, and
# the rotated right-hand side over the rotated pivot is `δ`. A zero pivot, or a `δ` that overflows,
# is a failed trial, as on the other paths.
@inline function lm_trial_factor(p::LMScalar{T}, μ::R) where {T, R <: Real}
    sqrt_μ = sqrt(lm_step_damping(μ))
    lm_damping_ok(sqrt_μ, p.d_diag) || return zero(T), false, zero(T)
    G, r = givens(p.R₀[1, 1], T(sqrt_μ * p.d_diag[1]), 1, 2)
    δ = G.c * p.c₀[1] / r
    return δ, isfinite(δ), T(r)
end

# The same trial for an array iterate, whose buffers the state holds.
@inline function lm_trial_factor(p::NamedTuple, μ::R) where {R <: Real}
    sqrt_μ = sqrt(lm_step_damping(μ))
    if !lm_damping_ok(sqrt_μ, p.d_diag)
        fill!(p.δ, zero(eltype(p.δ)))
        return p.δ, false, p.R
    end
    return p.δ, lm_qr_solve!(p.δ, p.R, p.c, p.w, p.R₀, p.c₀, sqrt_μ, p.d_diag), p.R
end

# The same trial on the SVD path: the damped step over the truncated rank of the stored factor.
@inline function lm_trial_factor(p::LMSvd, μ::R) where {R <: Real}
    δ = lm_svd_step(p.δ, p.fac, p.Fx, μ)
    return δ, (δ isa Number ? isfinite(δ) : all(isfinite, δ)), nothing
end

# Solve `Rᴴ R a = -b` in place, with the upper triangle of `R` and `b` given in `a`: the semi-normal
# equations of the stacked path. A trial with a zero pivot has failed before this solve; a pivot near
# zero can give an `a` that is not finite, which the caller's ratio test refuses. Inlined, as
# `lm_qr_solve!` is, so that the buffer of an R1 step stays off the heap.
@inline function lm_seminormal_solve!(a::AbstractVector, R::AbstractMatrix)
    n = length(a)
    @inbounds for i in 1:n
        s = -a[i]
        for j in 1:(i - 1)
            s -= conj(R[j, i]) * a[j]
        end
        a[i] = s / conj(R[i, i])
    end
    @inbounds for i in n:-1:1
        s = a[i]
        for j in (i + 1):n
            s -= R[i, j] * a[j]
        end
        a[i] = s / R[i, i]
    end
    return a
end

# The second solve of a geodesic trial, `a = -(Jᴴ J + μ D²)⁻¹ Jᴴ f`, in the slot `a`, with the factor
# `Rμ` that `lm_trial_factor` returns for the same `μ`: the stacked path solves the semi-normal
# equations, because it keeps no orthogonal factor, and the SVD path takes its damped step for `f`.
@inline function lm_acceleration(
        ::Nothing, ::LMStacked{N, T}, Rμ, J, f, μ) where {N, T}
    a = local_array(SVector{N, T}(adjoint(J) * f))
    return SVector{N, T}(lm_seminormal_solve!(a, Rμ))
end
@inline function lm_acceleration(::Nothing, ::LMScalar, Rμ, J, f, μ)
    return -(conj(J) * f / conj(Rμ)) / Rμ
end
@inline function lm_acceleration(a::AbstractVector, ::NamedTuple, Rμ, J, f, μ)
    return lm_seminormal_solve!(mul!(a, adjoint(J), f), Rμ)
end
@inline lm_acceleration(a, p::LMSvd, ::Nothing, J, f, μ) = lm_svd_step(a, p.fac, f, μ)

# The step of a trial from its damped step `v`, and the gain ratio above which it is accepted: `v`
# and `ρ_accept` without the geodesic step.
@inline function lm_geodesic_step(
        ::Val{false}, lm, g, trial, Rμ, prob, x, Fx, p, J, shift, v, Jv, μ::R) where {R}
    return v, R(lm.ρ_accept)
end

# With it, `f = f_vv / 2` from one evaluation of `F` at `x + v / 10`, the correction `a` from `f`, and
# the step `v + a` where `2 ‖a‖ ≤ α_geo ‖v‖`. The comparison is false for a `NaN` norm, and its bound
# is finite, so that an infinite `a` fails it too; the step is then `v`, with the stricter bound on
# the gain ratio. `J` and `Jv` carry the diagonal shift of `regularization`, which `F` does not, so
# `shift * v` is taken out of `Jv`. The buffers `xt`, `Ft` and `Jδ` are overwritten: the caller forms
# its predicted reduction from `Jv` before.
@inline function lm_geodesic_step(
        ::Val{true}, lm, g, trial, Rμ, prob, x, Fx, p, J, shift, v, Jv, μ::R) where {R}
    h = one(R) / 10
    xh = update_iterate!!(lm_xt(g), x, h, v)
    Fh = primal_residual!!(lm_Ft(g), prob, xh, p)
    Jv₀ = iszero(shift) ? Jv : axpby!!(lm_Jδ(g), one(R), Jv, -R(shift), v)
    ΔF = axpby!!(lm_Ft(g), one(R), Fh, -one(R), Fx)
    f = axpby!!(lm_Jδ(g), inv(h * h), ΔF, -inv(h), Jv₀)
    a = lm_acceleration(lm_a(g), trial, Rμ, J, f, μ)
    bound = min(R(lm.α_geo) * R(rnorm(v)), floatmax(R))
    if 2 * R(rnorm(a)) <= bound
        return axpby!!(lm_a(g), one(R), v, one(R), a), R(lm.ρ_accept)
    end
    return v, max(R(lm.ρ_accept), R(9) / 10)
end

# Relative reduction `(‖F‖² - ‖F₊‖²) / ‖F‖² = ((‖F‖ - ‖F₊‖) / ‖F‖) · (1 + ‖F₊‖ / ‖F‖)`:
# scale-free in `‖F‖`, so it neither underflows below `√floatmin` nor overflows above `√floatmax`,
# and subtracts `fnorm - fnorm₊` before dividing so nearby norms keep full precision.
@inline function lm_norm_diff_rel(fnorm::R, fnorm₊::R) where {R <: AbstractFloat}
    return ((fnorm - fnorm₊) / fnorm) * (one(R) + fnorm₊ / fnorm)
end

# Relative predicted reduction `(‖F‖² - ‖F + Jδ‖²) / ‖F‖²`, scale-free in `‖F‖`. On the fast
# path where `‖F‖²` stays inside the normal range and the unscaled inner product is finite and
# above `length(Fx) * floatmin(R)`, it evaluates `(-2 rdot(F, Jδ) - norm2(Jδ)) / ‖F‖²` directly
# unless a positive numerator underflows to zero. Outside that range it scales `F` and `Jδ` by
# their own powers of two through `scaled_rdot` and `rnorm` so that the ratio neither underflows
# below `√floatmin` nor overflows above `√floatmax`. When a positive scaled reduction underflows
# the final `ldexp2` to zero, it saturates at `nextfloat(zero(R))` so the gain-ratio check keeps
# the positive sign (any positive `lm_norm_diff_rel` is at least `eps(R) / 4 ≫ nextfloat(zero(R))`,
# so `ρ > ρ_accept` for every `ρ_accept < 1`). When the quadratic expansion is non-positive, it
# falls back to the scaled norm difference of `F + Jδ`.
@inline function lm_pred_rel(Fx, Jδ, fnorm::R, Ft_buf) where {R <: AbstractFloat}
    (isfinite(fnorm) && fnorm > zero(R)) || return R(NaN)
    pred_rel = R(NaN)
    fnorm2 = fnorm * fnorm
    if isfinite(fnorm2) && fnorm2 >= floatmin(R) && fnorm2 <= floatmax(R) / 16
        d = rdot(Fx, Jδ)
        n2 = norm2(Jδ)
        if isfinite(d) && isfinite(n2) && abs(d) >= length(Fx) * floatmin(R)
            num = -2 * d - n2
            cand = num / fnorm2
            if isfinite(cand) && (cand != zero(R) || num <= zero(R))
                pred_rel = cand
            end
        end
    end
    if isnan(pred_rel)
        jδ_norm = R(rnorm(Jδ))
        if iszero(jδ_norm)
            return zero(R)
        elseif !isfinite(jδ_norm)
            return R(NaN)
        end
        e_f = exponent(fnorm)
        e_j = exponent(jδ_norm)
        fnorm_s = ldexp2(fnorm, -e_f)
        jδ_norm_s = ldexp2(jδ_norm, -e_j)
        d_s = scaled_rdot(Fx, -e_f, Jδ, -e_j)
        Δ = e_j - e_f
        a_s = d_s / (fnorm_s * fnorm_s)
        q_s = jδ_norm_s / fnorm_s
        pred_s = -2 * a_s - ldexp2(q_s * q_s, Δ)
        pred_rel = ldexp2(pred_s, Δ)
        if pred_s > zero(R) && iszero(pred_rel)
            return nextfloat(zero(R))
        end
    end
    if pred_rel <= zero(R)
        Flin = axpby!!(Ft_buf, one(R), Fx, one(R), Jδ)
        flin_norm = R(rnorm(Flin))
        pred_rel = lm_norm_diff_rel(fnorm, flin_norm)
    end
    return pred_rel
end
