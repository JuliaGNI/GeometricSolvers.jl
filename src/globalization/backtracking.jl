"""
    Backtracking(; c₁ = 1e-4, p = 0.5, expand = false, maxiter = 100)

The Armijo line search with a safeguarded quadratic and cubic interpolation step. It shrinks the
trial step until the [`sufficient_decrease`](@ref) test

```math
φ(α) - φ(0) ≤ \\min\\bigl(0,\\ c_1 α φ′(0) + τ\\bigr)
```

holds, where ``τ`` is the [`roundoff`](@ref) of ``φ(0)``. Each backtrack takes the minimiser of
the model through ``φ(0)``, ``φ′(0)`` and the last one or two trials, clamped to
``[0.1 α, p α]``. A trial whose merit is not finite gives no model; the next trial is then the
smaller of ``0.1 α`` and the geometric mean of ``α`` and the step floor. The search stops at the
step floor [`smallest_step`](@ref), after two trials at steps below ``\\sqrt{\\mathrm{eps}}``
whose merit equals ``φ(0)`` bit for bit, or after `maxiter` trials.

The slope ``φ′(0)`` comes from the step kind: ``-2φ(0)`` for an [`ExactStep`](@ref), one
evaluation for a [`MeasuredSlope`](@ref), the number itself for a slope passed in. For an
[`InexactStep`](@ref) with residual ``η`` the test is Eisenstat and Walker's
``\\|r(x + α d)\\| ≤ [1 - c_1 (1 - η(α))] \\|r\\|`` with ``η(α) = |1 - α| + α η``, and the model
slope is ``-2(1 - η) φ(0)``.

The model is built from differences of the merit divided by ``|φ′(0)|``, and the cubic step uses
the form that does not cancel on a near-quadratic merit, so the trials do not depend on the
scale of the merit.

With `expand = true` the search lengthens an accepted first trial, for a direction whose length
carries no scale, such as a gradient. The next trial is the minimiser of the quadratic through
``φ(0)``, ``φ′(0)`` and the merit at the best step ``α``, at most ``10 α`` and at most the ceiling.
The search takes it where its merit is lower than the best one and passes the same test, and then
extrapolates again, for at most three longer trials within `maxiter`. It spends no evaluation where
the model gives less than ``2 α``. It returns the best step. The step of an [`InexactStep`](@ref)
is not lengthened, because its test rejects every step of 2 or more.

`expand` is a type parameter, read as `ls.expand`, so a search without it compiles no code of the
longer trials. A value of `expand` known only at run time gives a `Union` of the two types.
"""
struct Backtracking{R <: Real, E} <: LineSearch{R}
    c₁::R
    p::R
    maxiter::Int32
    # `adapt` rebuilds a `Backtracking` through this constructor, inside a device kernel too. A
    # kernel cannot format a message, so the messages are constant.
    function Backtracking{R, E}(c₁::Real, p::Real, maxiter::Integer) where {R <: Real, E}
        E isa Bool || throw(ArgumentError("Backtracking type parameter E must be a Bool"))
        0 < c₁ < 1 || throw(ArgumentError("Backtracking needs 0 < c₁ < 1"))
        0 < p < 1 || throw(ArgumentError("Backtracking needs 0 < p < 1"))
        1 ≤ maxiter ≤ typemax(Int32) ||
            throw(ArgumentError("Backtracking needs 1 ≤ maxiter ≤ typemax(Int32)"))
        new{R, E}(c₁, p, maxiter)
    end
end

# The positional forms leave the option off.
function Backtracking{R}(c₁::Real, p::Real, maxiter::Integer) where {R <: Real}
    Backtracking{R, false}(c₁, p, maxiter)
end
function Backtracking(c₁::Real, p::Real, maxiter::Integer)
    Backtracking{float(promote_type(typeof(c₁), typeof(p)))}(c₁, p, maxiter)
end
# Constant propagation carries a literal `expand` into the type.
Base.@constprop :aggressive function Backtracking(;
        c₁::Real = 1e-4, p::Real = 0.5, expand::Bool = false, maxiter::Integer = 100)
    R = float(promote_type(typeof(c₁), typeof(p)))
    expand ? Backtracking{R, true}(c₁, p, maxiter) : Backtracking{R, false}(c₁, p, maxiter)
end

@inline function Base.getproperty(ls::Backtracking{R, E}, name::Symbol) where {R, E}
    name === :expand ? E : getfield(ls, name)
end
Base.propertynames(::Backtracking) = (:c₁, :p, :expand, :maxiter)

# `Adapt.@adapt_structure` rebuilds from the fields, which do not hold the option.
function Adapt.adapt_structure(to, ls::Backtracking{R, E}) where {R, E}
    c₁, p = Adapt.adapt(to, ls.c₁), Adapt.adapt(to, ls.p)
    Backtracking{float(promote_type(typeof(c₁), typeof(p))), E}(c₁, p, ls.maxiter)
end

"""
    backtrack_step(φ₀, d₀, α, φα, αp, φp, p)

The next trial step after the rejected trial `α` with merit `φα`; `αp` and `φp` are the trial
before it, and `αp` is `NaN` on the first backtrack. The model of ``φ`` is a quadratic through
``φ(0)``, ``φ′(0) = d_0`` and ``φ(α)``, then a cubic through ``φ(α_p)`` as well, both in the
merit divided by ``|d_0|``. The cubic minimiser is ``1 / (b + \\sqrt{b^2 + 3a})`` for ``b > 0``,
which does not cancel as ``a → 0``. The result is clamped to ``[0.1 α, p α]``; a model without a
minimiser gives ``p α``, and a merit that is not finite at `α` gives ``0.1 α``.
"""
function backtrack_step(φ₀::R, d₀::R, α::R, φα::R, αp::R, φp::R, p::R) where {R}
    isfinite(φα) || return R(0.1) * α
    αₙ = R(NaN)
    s = abs(d₀)
    # The model m(t) = φ₀/s - t + b t² + a t³ of the merit divided by s = |d₀|, and r(t) = b t² + a t³.
    r₁ = (φα - φ₀) / s + α
    if !(αp > zero(R))
        r₁ > zero(R) && (αₙ = α^2 / (2r₁))
    elseif isfinite(φp) && α != αp
        q₁ = r₁ / α^2
        q₂ = ((φp - φ₀) / s + αp) / αp^2
        a = (q₁ - q₂) / (α - αp)
        b = (α * q₂ - αp * q₁) / (α - αp)
        disc = b^2 + 3a
        if disc ≥ zero(R)
            αₙ = b > zero(R) ? inv(b + sqrt(disc)) : (-b + sqrt(disc)) / (3a)
        end
    end
    (isfinite(αₙ) && αₙ > zero(R)) || (αₙ = p * α)
    min(max(αₙ, R(0.1) * α), p * α)
end

# An inexact step bounds the slope only; the model uses the bound.
function search_slope(::Backtracking, step::InexactStep, lf, φ₀)
    (-2 * (1 - oftype(φ₀, step.η)) * φ₀, Int32(0))
end

# The acceptance test at the trial step α.
accepts(step, ls, φα, φ₀, d₀, α, τ) = sufficient_decrease(φα, φ₀, ls.c₁ * α * d₀, τ)
function accepts(step::InexactStep, ls, φα, φ₀, d₀, α, τ)
    η = abs(1 - α) + α * oftype(α, step.η)
    η < 1 && sufficient_decrease(φα, φ₀, ((1 - ls.c₁ * (1 - η))^2 - 1) * φ₀, τ)
end

# Whether a longer trial can pass the acceptance test of the step kind: that of an inexact step
# rejects every α ≥ 2, where |1 - α| + α η ≥ 1.
can_expand(step) = true
can_expand(::InexactStep) = false

# The longer trial after the accepted trial α with merit φα, or α itself where no longer trial is
# worth an evaluation: the minimiser α² / 2r of the quadratic with r = (φα - φ₀) / |d₀| + α,
# between 2α and 10α and at most `top`. For r ≤ 0 the quadratic has no minimiser, and the step
# grows by 10.
function longer_step(φ₀::R, d₀::R, α::R, φα::R, top::R) where {R}
    r = (φα - φ₀) / abs(d₀) + α
    isfinite(r) || return α
    g = r > zero(R) ? min(α / (2r), R(10)) : R(10)
    g < 2 ? α : min(g * α, top)
end

# Lengthen the accepted first trial α with merit φα and residual Fα, and return the best step with
# its merit, residual and evaluation count.
function lengthen(ls::Backtracking{R}, lf, step, φ₀::R, d₀::R, τ::R, α::R, φα::R, Fα,
        ceiling::R, n::Int32) where {R}
    top = min(ceiling, floatmax(R))
    αₜ = α                                  # the last trial
    trips = Int32(1)                        # the first trial of the search
    longer = true
    while longer && trips < min(ls.maxiter, Int32(4))
        αₙ = longer_step(φ₀, d₀, α, φα, top)
        longer = αₙ > α
        if longer
            trips += Int32(1)
            αₜ = αₙ
            φₜ, Fₜ = merit_and_residual(lf, αₜ)
            n += Int32(1)
            longer = isfinite(φₜ) && φₜ < φα && accepts(step, ls, φₜ, φ₀, d₀, αₜ, τ)
            longer && ((α, φα, Fα) = (αₜ, φₜ, Fₜ))
        end
    end
    # A rejected trial overwrote the shared buffer of the residual; evaluating at α restores
    # F(x + α d) without changing the count n.
    if shared_trial_residual(lf) && αₜ != α
        _, Fα = merit_and_residual(lf, α)
    end
    return α, φα, Fα, n
end

function search(ls::Backtracking{R}, lf, step, φ₀::R, d₀::R, τ::R, α::R, ceiling::R,
        n::Int32) where {R}
    αmin = smallest_step(d₀, τ)
    αₐ, φₐ, Fₐ = α, R(NaN), anchor_residual(lf)    # the last trial, its merit and residual
    αp, φp = R(NaN), R(NaN)
    frozen = 0             # consecutive trials whose merit equals φ₀ bit for bit
    code = LINESEARCH_FAILED
    done = false
    trips = Int32(0)
    while !done && trips < ls.maxiter
        trips += Int32(1)
        αₐ = α
        φₐ, Fₐ = merit_and_residual(lf, α)
        n += Int32(1)
        # A merit equal to φ₀ is taken as a frozen trial point only for a step small enough that
        # x + αd may round to x; a larger step with φ = φ₀ is an ordinary rejected trial.
        frozen = φₐ == φ₀ && α ≤ sqrt(eps(R)) ? frozen + 1 : 0
        if accepts(step, ls, φₐ, φ₀, d₀, α, τ)
            if ls.expand && trips == 1 && can_expand(step)
                αₐ, φₐ, Fₐ, n = lengthen(
                    ls, lf, step, φ₀, d₀, τ, α, φₐ, Fₐ, ceiling, n)
            end
            code = classify(φₐ, φ₀, τ)
            done = true
        elseif frozen ≥ 2
            # the trial point no longer differs from the anchor in floating point
            code = STALLED
            done = true
        elseif α ≤ αmin
            code = floor_code(φₐ, φ₀, τ)
            done = true
        else
            # a merit that is not finite gives no model: shrink in log space towards the floor,
            # so that a trial step many decades too long costs log₂ of the decades, not tens
            αₙ = isfinite(φₐ) ? backtrack_step(φ₀, d₀, α, φₐ, αp, φp, ls.p) :
                 min(R(0.1) * α, sqrt(α) * sqrt(αmin))
            αp, φp, α = α, φₐ, max(αₙ, αmin)
        end
    end
    LineSearchResult{R, typeof(Fₐ)}(αₐ, φₐ, code, n, Fₐ)
end
