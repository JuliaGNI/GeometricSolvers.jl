"""
    NaturalMonotonicity(; λ_min = 1e-4, θ_max = 0.5, maxiter = 20)

The affine-invariant damping of [`Newton`](@ref) by the natural monotonicity test of Deuflhard:
`Newton(; globalization = NaturalMonotonicity())`. It is not a [`LineSearch`](@ref): it tests a
trial in the norm of a Newton correction and not in the norm of the residual, so it needs the
factor of the Jacobian, and `Newton` runs the trial loop with its own.

Each step takes one Jacobian and one factorisation, with the direction ``d = -J(x)^{-1} F(x)``. A
trial of the damping ``α`` evaluates ``F(x + α d)`` once and solves once more with the same factor,
for the simplified correction ``\\bar d = -J(x)^{-1} F(x + α d)``. The trial is accepted when the norm
of its residual is finite and

```math
θ(α) = \\frac{\\|\\bar d\\|_2}{\\|d\\|_2} \\le 1 - (1 - θ_{\\max})\\, α,
```

which for the default `θ_max = 0.5` is ``\\|\\bar d\\| \\le (1 - α/2) \\|d\\|``, and for a full step
``θ \\le θ_{\\max}``. Along an affine residual ``\\bar d = (1 - α) d``, and the distance from it
estimates the nonlinearity along the step:

```math
h(α) = \\frac{2\\, \\|\\bar d - (1 - α) d\\|_2}{α^2\\, \\|d\\|_2}.
```

After a rejected trial, ``α`` becomes ``\\max(λ_{\\min}, \\mathrm{clamp}(1/h, α/10, α/2))``, or
``\\max(λ_{\\min}, α/2)`` where ``h`` is not finite. The first trial of a step is
``α = \\mathrm{clamp}(1/h_0, λ_{\\min}, 1)`` with the prediction
``h_0 = h_{\\mathrm{acc}} \\|d\\| / \\|d_{\\mathrm{prev}}\\|`` from the last accepted trial and the norm of
its direction. The first step of each solve has ``h_0 = 0``, so its first trial is the full step. An
accepted step with ``α < 1`` sets `shortened` in its [`StepInfo`](@ref), and costs no evaluation of
`F` beyond those of its trials.

# Invariance

For a nonsingular matrix ``D``, the equations ``D F(x) = 0`` have the directions ``d`` and the
corrections ``\\bar d`` of ``F(x) = 0``, so they have the same steps, up to the round-off of the
solve with the factor and where that solve keeps every direction. The round-off grows with the
condition of ``D J``, so a [`QRFactorization`](@ref) loses accuracy under a badly scaled ``D``. An
[`SVDFactorization`](@ref) drops each direction below its cutoff: where it drops one of ``D J`` or
of ``J``, the steps can differ by more than round-off. The invariance is tested with
[`LUFactorization`](@ref) only. The stopping tests of [`Options`](@ref) read ``\\|F(x)\\|``, so they
are not invariant.

# Edges

Each edge but an accepted trial keeps the iterate and the residual:

- a residual norm or a direction that is not finite, and a step on a state that no
  [`start!!`](@ref) saw or that [`solve!!`](@ref) returned, give `NONFINITE`;
- ``F(x) = 0`` gives `SUCCESS` with a step of zero norm, before the Jacobian is read;
- a singular factor gives `SINGULAR`, and a zero direction, which a truncated
  [`SVDFactorization`](@ref) solve can give, `STALLED`;
- a trial whose residual or correction is not finite is rejected, and the damping shortened;
- where the trial at ``λ_{\\min}`` or the trial number `maxiter` is rejected, the step returns
  `LINESEARCH_FAILED`, or `STALLED` where that trial point equals `x` in every entry.

Where the tolerance of a solve lies below the residual that an ill-conditioned problem attains, the
correction near the root is round-off, and either of the last two codes can end the solve.

# Fields

- `λ_min::R`: the smallest damping, ``0 < λ_{\\min} \\le 1``.
- `θ_max::R`: the largest ratio ``θ`` of an accepted full step, ``0 < θ_{\\max} < 1``.
- `maxiter::Int32`: the largest number of trials of a step, at least 1.

`R` is the floating-point type of the promoted keywords, and [`ToReal`](@ref) converts both reals
to the real type of the iterate. Any other value raises an `ArgumentError`, also one that the
conversion moves out of its range.

# Refused combinations

`Newton` raises an `ArgumentError` for `reuse = k`, a [`Refinement`](@ref) or a
[`GMRESRefinement`](@ref), `regularization > 0`, a matrix-free linear method
([`matrix_free`](@ref)) and a [`KroneckerFactorization`](@ref), and where the state is built for a
factorisation precision below the element type of the iterate and for a
[`LeastSquaresProblem`](@ref).

# References

- P. Deuflhard, *Newton Methods for Nonlinear Problems: Affine Invariance and Adaptive Algorithms*,
  Springer 2011, [doi:10.1007/978-3-642-23899-4](https://doi.org/10.1007/978-3-642-23899-4).
"""
struct NaturalMonotonicity{R <: Real}
    λ_min::R
    θ_max::R
    maxiter::Int32
    # `adapt` rebuilds a `NaturalMonotonicity` through this constructor, inside a device kernel
    # too, so the checks read the converted values, and each message is constant, because a kernel
    # cannot format one.
    function NaturalMonotonicity{R}(
            λ_min::Real, θ_max::Real, maxiter::Integer) where {R <: Real}
        λ, θ = R(λ_min), R(θ_max)
        0 < λ <= 1 || throw(ArgumentError("NaturalMonotonicity needs 0 < λ_min ≤ 1"))
        0 < θ < 1 || throw(ArgumentError("NaturalMonotonicity needs 0 < θ_max < 1"))
        1 <= maxiter <= typemax(Int32) ||
            throw(ArgumentError("NaturalMonotonicity needs 1 ≤ maxiter ≤ typemax(Int32)"))
        return new{R}(λ, θ, maxiter)
    end
end

function NaturalMonotonicity(;
        λ_min::Real = 1e-4, θ_max::Real = 0.5, maxiter::Integer = 20)
    R = float(promote_type(typeof(λ_min), typeof(θ_max)))
    return NaturalMonotonicity{R}(λ_min, θ_max, maxiter)
end

function Adapt.adapt_structure(::ToReal{R}, nm::NaturalMonotonicity) where {R}
    return NaturalMonotonicity{R}(nm.λ_min, nm.θ_max, nm.maxiter)
end

# The rule state of `Newton` with `NaturalMonotonicity`, from which the first damping of a step is
# predicted: the estimate `h` of the last accepted trial, `2 ‖d̄ - (1 - α) d‖ / (α² ‖d‖)`, and the
# norm `dnorm` of the direction `d` of that trial. The estimate is that of Deuflhard (2011,
# doi:10.1007/978-3-642-23899-4). The two are kept apart, because their quotient overflows for a
# small direction. `start!!` sets `h = 0`, which predicts a full step; both are `NaN` in
# `init_state` and after `finish!!`, so that a step outside a solve fails closed.
struct NonlinearityEstimate{R}
    h::R
    dnorm::R
end

# The buffers of a trial: the iterate and the residual at `x + α d`, and the simplified correction.
@inline function init_globalization(::NaturalMonotonicity, ::LinearMethod, x, Fx)
    return (; xt = buffer(x), Ft = buffer(Fx), ct = buffer(x))
end

@inline g_ct(::Nothing) = nothing
@inline g_ct(g) = g.ct

# The trial loop of `NaturalMonotonicity` at `(x, Fx)` along the Newton direction `d` of the finite
# and positive norm `dnorm`, with the factor `fac` that gave it, and the residual norm `fnorm` of
# `Fx`. Returns `(x₊, F₊, rule₊, info)`; a step that accepts no trial keeps `x`, `Fx` and `rule`.
@inline function natural_step(g, nm::NaturalMonotonicity, prob, x, Fx, p, fac, d, dnorm::R,
        fnorm::R, rule::NonlinearityEstimate{R}) where {R}
    λ_min = R(nm.λ_min)
    h₀ = rule.h * (dnorm / rule.dnorm)
    # `clamp(1 / h₀, λ_min, 1)`, and a full step where the quotient of the norms leaves the range
    # and `h₀` is `NaN`
    α = h₀ > 1 ? max(inv(h₀), λ_min) : one(R)
    trials = Int32(0)
    while true
        trials += Int32(1)
        x₊ = update_iterate!!(g_xt(g), x, α, d)
        F₊ = primal_residual!!(g_Ft(g), prob, x₊, p)
        fnorm₊ = R(rnorm(F₊))
        h = R(NaN)
        if isfinite(fnorm₊)
            # `c = -d̄`, so that `d̄ - (1 - α) d` has the norm of `c + (1 - α) d`
            c = ldiv!!(g_ct(g), fac, F₊)
            θ = R(rnorm(c)) / dnorm
            e = R(rnorm(axpby!!(g_ct(g), one(R), c, one(R) - α, d)))
            h = 2 * (e / dnorm / α / α)
            # false for a `θ` that is not finite; `θ < 1` rejects zero-contraction trials when
            # `1 - (1 - θ_max) * α` rounds to `1`
            if θ < one(R) && θ <= 1 - (1 - R(nm.θ_max)) * α
                x = copy!!(x, x₊)
                Fx = copy!!(Fx, F₊)
                return x, Fx,
                NonlinearityEstimate{R}(h, dnorm),
                StepInfo{R}(
                    SUCCESS, fnorm₊, α * dnorm, Int32(0), false, false, α < one(R))
            end
        end
        if α <= λ_min || trials >= nm.maxiter
            info = x₊ == x ?
                   StepInfo{R}(STALLED, fnorm, zero(R), Int32(0), false, false) :
                   StepInfo{R}(LINESEARCH_FAILED, fnorm, zero(R), Int32(1), false, false)
            return x, Fx, rule, info
        end
        α = max(λ_min, isfinite(h) ? clamp(inv(h), α / 10, α / 2) : α / 2)
    end
end
