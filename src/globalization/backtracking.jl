"""
    Backtracking(; c₁ = 1e-4, p = 0.5, expand = false, nonmonotone = 0, maxiter = 100)

The Armijo line search with a safeguarded quadratic and cubic interpolation step. It shrinks the
trial step until the [`sufficient_decrease`](@ref) test

```math
φ(α) - φ(0) ≤ \\min\\bigl(0,\\ c_1 α φ′(0) + τ\\bigr)
```

holds, where ``τ`` is the [`roundoff`](@ref) of ``φ(0)``. Each backtrack takes the minimiser of
the model through ``φ(0)``, ``φ′(0)`` and the last one or two trials, clamped to
``[0.1 α, p α]``. The search stops at the step floor [`smallest_step`](@ref), after two trials at
steps below ``\\sqrt{\\mathrm{eps}}`` whose merit equals ``φ(0)`` bit for bit, or after `maxiter`
trials.

A trial whose merit is not finite, as outside the domain of the residual, gives no model. The
``k``-th such trial of a search multiplies the step by ``10^{-2^{k-1}}``, that is by ``10^{-1}``,
``10^{-2}``, ``10^{-4}`` and so on, down to the step floor at most. The step accepted directly
after such a trial can lie many decades below the edge of the domain. The search then bisects
between the two steps in ``\\log α`` until they differ by at most a factor 10 or `maxiter` trials
are spent. It takes a trial of the bisection where its merit is finite, lower than that of the
best step, and passes the same test, and it returns the best step.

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

With `nonmonotone = η`, ``0 < η < 1``, a solver tests a step against an average of the merits of
its iterates instead of ``φ(0)``, so that the merit may rise for some steps, as along a curved
valley. The average is that of Zhang and Hager (2004,
[doi:10.1137/S1052623403428208](https://doi.org/10.1137/S1052623403428208)): with ``φ_k`` the
merit of the iterate ``k``, ``C_0 = φ_0`` and ``Q_0 = 1``,

```math
Q_{k+1} = η Q_k + 1, \\qquad C_{k+1} = \\frac{η Q_k C_k + φ_{k+1}}{Q_{k+1}},
```

and the test is ``φ(α) - C_k ≤ \\min(0, c_1 α φ′(0) + τ)`` with ``τ`` the round-off of ``C_k``. For
an [`InexactStep`](@ref) the demand is ``([1 - c_1 (1 - η(α))]^2 - 1) C_k`` instead, with the
``η(α)`` above. Where ``C_k < φ(0)``, as after a step of another member of a combinator that raised
the merit, ``φ(0)`` takes the place of ``C_k``. The default `nonmonotone = 0` is the monotone
search, whose reference is ``φ(0)``; a value near 1 weights all earlier merits alike. An accepted
step is `SUCCESS` where its merit is below ``C_k`` by more than ``τ``, also where it is above
``φ(0)``, and `STALLED` where it is within ``τ`` of ``C_k``. While ``C_k`` is far above the merit,
a step at the round-off floor of the residual is therefore `SUCCESS`, where the monotone search
reports `STALLED`. A step that the solver does not take leaves ``C_k`` and ``Q_k`` as they are.
[`Newton`](@ref) and [`Picard`](@ref) carry ``(C_k, Q_k)`` in their state; [`linesearch`](@ref)
itself keeps no state and takes the reference as its argument `φ_ref`, whatever the value of
`nonmonotone`. The interpolation model always goes through ``φ(0)``.

`expand` is a type parameter, read as `ls.expand`, so a search without it compiles no code of the
longer trials. Whether `nonmonotone` is zero is a type parameter too, so a solver with the monotone
search carries the merit alone. A value of `expand` or of `nonmonotone` known only at run time
gives a `Union` of two types.
"""
struct Backtracking{R <: Real, E, N} <: LineSearch{R}
    c₁::R
    p::R
    nonmonotone::R
    maxiter::Int32
    # `adapt` rebuilds a `Backtracking` through this constructor, inside a device kernel too. A
    # kernel cannot format a message, so the messages are constant. `nonmonotone` is checked in `R`
    # too, where a value below 1 can round to 1. With `N = true` it may be zero, because a
    # conversion to a narrower `R` keeps the type of a value that rounds to zero.
    function Backtracking{R, E, N}(c₁::Real, p::Real, nonmonotone::Real,
            maxiter::Integer) where {R <: Real, E, N}
        E isa Bool || throw(ArgumentError("Backtracking type parameter E must be a Bool"))
        N isa Bool || throw(ArgumentError("Backtracking type parameter N must be a Bool"))
        0 < c₁ < 1 || throw(ArgumentError("Backtracking needs 0 < c₁ < 1"))
        0 < p < 1 || throw(ArgumentError("Backtracking needs 0 < p < 1"))
        0 ≤ nonmonotone && R(nonmonotone) < 1 ||
            throw(ArgumentError("Backtracking needs 0 ≤ nonmonotone < 1"))
        N || iszero(nonmonotone) ||
            throw(ArgumentError("Backtracking with N = false needs nonmonotone = 0"))
        1 ≤ maxiter ≤ typemax(Int32) ||
            throw(ArgumentError("Backtracking needs 1 ≤ maxiter ≤ typemax(Int32)"))
        new{R, E, N}(c₁, p, nonmonotone, maxiter)
    end
end

# The positional forms without `nonmonotone` give the monotone search, and those without `E`
# leave `expand` off.
function Backtracking{R, E}(c₁::Real, p::Real, maxiter::Integer) where {R <: Real, E}
    Backtracking{R, E, false}(c₁, p, zero(R), maxiter)
end
function Backtracking{R}(c₁::Real, p::Real, maxiter::Integer) where {R <: Real}
    Backtracking{R, false}(c₁, p, maxiter)
end
function Backtracking(c₁::Real, p::Real, maxiter::Integer)
    Backtracking{float(promote_type(typeof(c₁), typeof(p)))}(c₁, p, maxiter)
end
# Constant propagation carries a literal `expand` and a literal `nonmonotone` into the type. For
# both beside a run-time value of another keyword it needs the inlining.
Base.@constprop :aggressive @inline function Backtracking(;
        c₁::Real = 1e-4, p::Real = 0.5, expand::Bool = false, nonmonotone::Real = 0,
        maxiter::Integer = 100)
    R = float(promote_type(typeof(c₁), typeof(p), typeof(nonmonotone)))
    if iszero(nonmonotone)
        expand ? Backtracking{R, true, false}(c₁, p, nonmonotone, maxiter) :
        Backtracking{R, false, false}(c₁, p, nonmonotone, maxiter)
    else
        expand ? Backtracking{R, true, true}(c₁, p, nonmonotone, maxiter) :
        Backtracking{R, false, true}(c₁, p, nonmonotone, maxiter)
    end
end

@inline function Base.getproperty(ls::Backtracking{R, E}, name::Symbol) where {R, E}
    name === :expand ? E : getfield(ls, name)
end
Base.propertynames(::Backtracking) = (:c₁, :p, :expand, :nonmonotone, :maxiter)

# `Adapt.@adapt_structure` rebuilds from the fields, which do not hold the type parameters.
function Adapt.adapt_structure(to, ls::Backtracking{R, E, N}) where {R, E, N}
    c₁, p, η = Adapt.adapt(to, ls.c₁), Adapt.adapt(to, ls.p),
    Adapt.adapt(to, ls.nonmonotone)
    Backtracking{float(promote_type(typeof(c₁), typeof(p), typeof(η))), E, N}(
        c₁, p, η, ls.maxiter)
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

# The acceptance test at the trial step α, against the reference merit φ_ref with its round-off τ.
accepts(step, ls, φα, φ_ref, d₀, α, τ) = sufficient_decrease(φα, φ_ref, ls.c₁ * α * d₀, τ)
function accepts(step::InexactStep, ls, φα, φ_ref, d₀, α, τ)
    η = abs(1 - α) + α * oftype(α, step.η)
    η < 1 && sufficient_decrease(φα, φ_ref, ((1 - ls.c₁ * (1 - η))^2 - 1) * φ_ref, τ)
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
# its merit, residual and evaluation count. The model goes through φ₀, and the acceptance test
# reads the reference φ_ref with its round-off τ_ref.
function lengthen(ls::Backtracking{R}, lf, step, φ₀::R, d₀::R, φ_ref::R, τ_ref::R, α::R,
        φα::R, Fα, ceiling::R, n::Int32) where {R}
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
            longer = isfinite(φₜ) && φₜ < φα &&
                     accepts(step, ls, φₜ, φ_ref, d₀, αₜ, τ_ref)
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

# Bisect in log space between the accepted step α, with merit φα and residual Fα, and the step αᵤ
# of the trial before it, whose merit is not finite, until they differ by at most a factor 10 or
# the cap on the trials is spent. Return the best step with its merit, residual and evaluation
# count. A trial is better where its merit is lower and passes the acceptance test; any other trial
# is the new upper end.
function approach_edge(ls::Backtracking{R}, lf, step, d₀::R, φ_ref::R, τ_ref::R, α::R,
        φα::R, Fα, αᵤ::R, trips::Int32, n::Int32) where {R}
    αₜ = α                                  # the last trial
    while trips < ls.maxiter && α < R(0.1) * αᵤ
        trips += Int32(1)
        αₜ = sqrt(α) * sqrt(αᵤ)
        φₜ, Fₜ = merit_and_residual(lf, αₜ)
        n += Int32(1)
        if isfinite(φₜ) && φₜ < φα && accepts(step, ls, φₜ, φ_ref, d₀, αₜ, τ_ref)
            α, φα, Fα = αₜ, φₜ, Fₜ
        else
            αᵤ = αₜ
        end
    end
    # As in `lengthen`: restore the residual of α in the shared buffer, outside the count n.
    if shared_trial_residual(lf) && αₜ != α
        _, Fα = merit_and_residual(lf, α)
    end
    return α, φα, Fα, n
end

reads_reference(::Backtracking) = true

# The step floor and the model read φ₀ and its round-off τ; the acceptance test and the code of
# the result read the reference φ_ref and its round-off.
function search(ls::Backtracking{R}, lf, step, φ₀::R, d₀::R, τ::R, α::R, ceiling::R,
        n::Int32, φ_ref::R) where {R}
    τ_ref = roundoff(φ_ref)
    αmin = smallest_step(d₀, τ)
    αₐ, φₐ, Fₐ = α, R(NaN), anchor_residual(lf)    # the last trial, its merit and residual
    αp, φp = R(NaN), R(NaN)
    cut = R(0.1)           # the factor after the next trial whose merit is not finite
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
        if accepts(step, ls, φₐ, φ_ref, d₀, α, τ_ref)
            if ls.expand && trips == 1 && can_expand(step)
                αₐ, φₐ, Fₐ, n = lengthen(
                    ls, lf, step, φ₀, d₀, φ_ref, τ_ref, α, φₐ, Fₐ, ceiling, n)
            elseif isfinite(φₐ) && αp > α && !isfinite(φp)
                # the cut from the trial before can end many decades below the edge
                αₐ, φₐ, Fₐ, n = approach_edge(
                    ls, lf, step, d₀, φ_ref, τ_ref, α, φₐ, Fₐ, αp, trips, n)
            end
            code = classify(φₐ, φ_ref, τ_ref)
            done = true
        elseif frozen ≥ 2
            # the trial point no longer differs from the anchor in floating point
            code = STALLED
            done = true
        elseif α ≤ αmin
            code = floor_code(φₐ, φ_ref, τ_ref)
            done = true
        else
            # A merit that is not finite gives no model. The cuts by 10, 10², 10⁴, … double their
            # decades, so that a trial step many decades too long costs log₂ of the decades. The
            # factor underflows to 0, and the next trial is then the floor.
            if isfinite(φₐ)
                αₙ = backtrack_step(φ₀, d₀, α, φₐ, αp, φp, ls.p)
            else
                αₙ = cut * α
                cut *= cut
            end
            αp, φp, α = α, φₐ, max(αₙ, αmin)
        end
    end
    LineSearchResult{R, typeof(Fₐ)}(αₐ, φₐ, code, n, Fₐ)
end
