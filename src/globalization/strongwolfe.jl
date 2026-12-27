"""
    StrongWolfe(; c₁ = 1e-4, c₂ = 0.9, αmax = 65536.0, approximate = false, maxiter = 100)

The line search for a step with the strong Wolfe conditions

```math
φ(α) - φ(0) ≤ c_1 α φ′(0), \\qquad |φ′(α)| ≤ c_2 |φ′(0)|,
```

``0 < c_1 < c_2 < 1``: Nocedal and Wright's Algorithms 3.5 and 3.6. The first condition is the
[`sufficient_decrease`](@ref) test without a round-off allowance. The bracketing phase doubles
the trial step up to the smaller of `αmax` and the caller's ceiling until a trial fails the
first condition, does not decrease the merit, or has ``φ′ ≥ 0``. The zoom phase then takes the
minimiser of the cubic through the merit and its derivative at both ends of the bracket, or of
the quadratic through both merits and the derivative at the lower end where the upper end has
no derivative. The trial is safeguarded to the inner 80 % of the bracket, and it is the middle
after a trial that shrinks the bracket by less than a factor 0.66, as in Moré and Thuente. The
lower end is the trial with the lowest merit that meets the first condition, up to the
[`roundoff`](@ref) of the larger of two merits: a trial within it of the lower end ties with it,
and the sign of ``φ′`` at the trial decides the side of the minimiser. A zoom trial that meets
both conditions is accepted whatever its merit.

``φ′`` is evaluated only at a trial that meets the first condition and, in the bracketing phase,
decreases the merit: a trial that fails costs one ``φ``, a trial that passes one ``φ`` and one
``φ′``. Along a line function whose [`φφ′`](@ref) returns the slope, each trial is one `φφ′`, and
the search does not read the slope of a trial that fails.

It returns `SUCCESS` only for a step that meets both conditions and decreases the merit by more
than its round-off. Every other search returns its lowest trial that meets the first condition,
or else its last trial. At the ceiling, at a collapsed bracket or at the step floor
[`smallest_step`](@ref) the code is `STALLED` if the merit is at its round-off floor and
`LINESEARCH_FAILED` otherwise; after `maxiter` trials it is `LINESEARCH_FAILED`.

With `approximate = true` the slope decides where the merit shows only rounding. A trial is flat
where ``|φ(α) - φ(0)| ≤ τ``, with ``τ`` the [`roundoff`](@ref) of ``φ(0)``. At a flat trial the
approximate Wolfe condition of Hager and Zhang (2005,
[doi:10.1137/030601880](https://doi.org/10.1137/030601880)),

```math
φ′(α) ≤ (2 c_1 - 1) φ′(0),
```

replaces the first condition. A flat trial that meets it and the curvature condition ends the
search with `SUCCESS`, also where its merit is above ``φ(0)``, by at most ``τ``. A trial that is
not flat is judged as without the option. In the bracketing phase a flat trial counts as higher
than the trial before it only where its merit is higher by more than ``τ``. Each flat trial costs
one ``φ′``. The caller's trial step is not raised to the step floor, and the zoom goes down to a
step ``\\mathrm{eps}(R)`` times the trial step where that is lower than [`smallest_step`](@ref).

The option serves a minimisation whose stopping test reads the gradient: near a minimiser the
merit falls by about the square of the gradient, so a test on values cannot see a decrease for a
gradient below about ``\\sqrt{\\mathrm{eps}\\,|φ(0)|}``, where the slope is still accurate. It
assumes that the merit is evaluated with an error of at most ``τ``. For the residual norm of a
nonlinear solver the option can replace a `STALLED` at the round-off floor by further accepted
steps.

`approximate` is a type parameter, read as `ls.approximate`, so a search without it compiles no
code of the approximate test. A value of `approximate` known only at run time gives a `Union` of
the two types.
"""
struct StrongWolfe{R <: Real, A} <: LineSearch{R}
    c₁::R
    c₂::R
    αmax::R
    maxiter::Int32
    # `adapt` rebuilds a `StrongWolfe` through this constructor, inside a device kernel too. A
    # kernel cannot format a message, so the messages are constant.
    function StrongWolfe{R, A}(
            c₁::Real, c₂::Real, αmax::Real, maxiter::Integer) where {R <: Real, A}
        A isa Bool || throw(ArgumentError("StrongWolfe type parameter A must be a Bool"))
        0 < c₁ < c₂ < 1 ||
            throw(ArgumentError("StrongWolfe needs 0 < c₁ < c₂ < 1"))
        αmax > 0 || throw(ArgumentError("StrongWolfe needs αmax > 0"))
        1 ≤ maxiter ≤ typemax(Int32) ||
            throw(ArgumentError("StrongWolfe needs 1 ≤ maxiter ≤ typemax(Int32)"))
        new{R, A}(c₁, c₂, αmax, maxiter)
    end
end

# The positional forms leave the option off.
function StrongWolfe{R}(c₁::Real, c₂::Real, αmax::Real, maxiter::Integer) where {R <: Real}
    StrongWolfe{R, false}(c₁, c₂, αmax, maxiter)
end
function StrongWolfe(c₁::Real, c₂::Real, αmax::Real, maxiter::Integer)
    R = float(promote_type(typeof(c₁), typeof(c₂), typeof(αmax)))
    StrongWolfe{R}(c₁, c₂, αmax, maxiter)
end
# Constant propagation carries a literal `approximate` into the type.
Base.@constprop :aggressive function StrongWolfe(;
        c₁::Real = 1e-4, c₂::Real = 0.9, αmax::Real = 65536.0,
        approximate::Bool = false, maxiter::Integer = 100)
    R = float(promote_type(typeof(c₁), typeof(c₂), typeof(αmax)))
    approximate ? StrongWolfe{R, true}(c₁, c₂, αmax, maxiter) :
    StrongWolfe{R, false}(c₁, c₂, αmax, maxiter)
end

@inline function Base.getproperty(ls::StrongWolfe{R, A}, name::Symbol) where {R, A}
    name === :approximate ? A : getfield(ls, name)
end
Base.propertynames(::StrongWolfe) = (:c₁, :c₂, :αmax, :approximate, :maxiter)

# `Adapt.@adapt_structure` rebuilds from the fields, which do not hold the option.
function Adapt.adapt_structure(to, ls::StrongWolfe{R, A}) where {R, A}
    c₁, c₂ = Adapt.adapt(to, ls.c₁), Adapt.adapt(to, ls.c₂)
    αmax = Adapt.adapt(to, ls.αmax)
    R′ = float(promote_type(typeof(c₁), typeof(c₂), typeof(αmax)))
    StrongWolfe{R′, A}(c₁, c₂, αmax, ls.maxiter)
end

method_αmax(ls::StrongWolfe) = ls.αmax

"""
    zoom_step(a, φa, da, b, φb, db)

The minimiser of the cubic through the merit `φa`, `φb` and its derivative `da`, `db` at the two
ends `a` and `b` of a bracket (Nocedal and Wright, (3.59)), clamped to the inner 80 % of the
bracket. The discriminant is scaled by the largest of ``|θ|``, ``|d_a|``, ``|d_b|``, as in
Moré and Thuente, so it neither overflows nor depends on the scale of the merit. A cubic without
a minimiser gives the middle of the bracket. Without a finite `db` it is the minimiser of the
quadratic through `φa`, `da` and `φb`.
"""
function zoom_step(a::R, φa::R, da::R, b::R, φb::R, db::R) where {R}
    lo, hi = minmax(a, b)
    δ = R(0.1) * (hi - lo)
    if isfinite(db)
        θ = 3 * (φa - φb) / (b - a) + da + db
        s = max(abs(θ), abs(da), abs(db))
        γ² = (θ / s)^2 - (da / s) * (db / s)
        γ² ≥ zero(R) || return midpoint(a, b)
        γ = b > a ? s * sqrt(γ²) : -s * sqrt(γ²)
        αc = b - (b - a) * (db + γ - θ) / (db - da + 2γ)
    else
        c = (φb - φa - da * (b - a)) / (b - a)^2
        c > zero(R) || return midpoint(a, b)
        αc = a - da / (2c)
    end
    isfinite(αc) ? clamp(αc, lo + δ, hi - δ) : midpoint(a, b)
end

# The two strong Wolfe conditions, exact: no round-off allowance.
armijo(φα, φ₀, c₁, α, d₀) = sufficient_decrease(φα, φ₀, c₁ * α * d₀, zero(φ₀))
curvature(dα, c₂, d₀) = abs(dα) ≤ -c₂ * d₀

# The slope condition of the approximate test, which stands for `armijo` at a flat trial. For a
# quadratic merit it is the first condition itself.
slope_condition(dα, c₁, d₀) = dα ≤ (2c₁ - 1) * d₀

# Whether the approximate test decides the trial with merit φα: a merit within τ of φ₀ shows
# rounding and no decrease.
isflat(ls::StrongWolfe, φα, φ₀, τ) = ls.approximate && abs(φα - φ₀) ≤ τ

# Judge the trial α with merit φα, where `dα` is the slope that its evaluation gave, or `nothing`,
# and `higher` says that a trial before it has a lower merit. It returns the slope, `NaN` where the
# judgement does not read it; its cost; whether the trial can be the lower end of a bracket; and
# whether it meets both conditions. A flat trial that meets both ends the search also where it is
# higher, so its slope is always read; that of any other higher trial is not.
function judge(ls::StrongWolfe{R}, lf, α::R, φα, dα, φ₀::R, d₀::R, flat, higher) where {R}
    first = flat || armijo(φα, φ₀, ls.c₁, α, d₀)
    flat || (first && !higher) || return R(NaN), Int32(0), false, false
    s, cost = trial_slope(lf, α, dα)
    flat && (first = slope_condition(s, ls.c₁, d₀))
    return s, cost, first && !higher, first && curvature(s, ls.c₂, d₀)
end

# With the approximate test the slope decides below the step floor too, so the trial step of the
# caller stays as it is, and the floor of the zoom is at most `eps` times it.
function raised_step(ls::StrongWolfe, d₀, τ, α)
    ls.approximate ? α : max(α, smallest_step(d₀, τ))
end
function zoom_floor(ls::StrongWolfe{R}, d₀::R, τ::R, α::R) where {R}
    αmin = smallest_step(d₀, τ)
    ls.approximate ? min(αmin, max(eps(R) * α, floatmin(R))) : αmin
end

function search(ls::StrongWolfe{R}, lf, step, φ₀::R, d₀::R, τ::R, α::R, ceiling::R,
        n::Int32) where {R}
    αmin = zoom_floor(ls, d₀, τ, α)
    top = min(ceiling, floatmax(R))    # without a ceiling the doubling stops at floatmax

    F₀ = anchor_residual(lf)
    # the previous trial of the bracketing phase, and the next one
    αp, φp, dp, Fp = zero(R), φ₀, d₀, F₀
    αi = α
    # the bracket of the zoom phase: `lo` has the lowest merit of the trials that meet the first
    # condition
    lo, φlo, dlo, Flo = zero(R), φ₀, d₀, F₀
    hi, φhi, dhi = zero(R), φ₀, d₀
    # the step to return if no trial meets both conditions, and its residual
    αres, φres, Fres = α, R(NaN), F₀
    αlast = zero(R)
    code = LINESEARCH_FAILED
    zooming = false
    bisect = false    # the last zoom trial shrank the bracket by less than 0.66
    initial = true
    done = false
    trips = Int32(0)
    while !done && trips < ls.maxiter
        trips += Int32(1)
        if !zooming
            φi, di, Fi = trial(lf, αi)
            αlast = αi
            n += trial_cost(di)
            αres, φres, Fres = αi, φi, Fi
            flat = isflat(ls, φi, φ₀, τ)
            higher = !initial && (flat ? φi - φp > τ : φi ≥ φp)
            si, cost, lower, accepted = judge(ls, lf, αi, φi, di, φ₀, d₀, flat, higher)
            n += cost
            if accepted
                code = flat ? SUCCESS : classify(φi, φ₀, τ)
                done = true
            elseif !lower
                zooming = true
                lo, φlo, dlo, Flo = αp, φp, dp, Fp
                hi, φhi, dhi = αi, φi, si
            elseif si ≥ zero(R)
                zooming = true
                lo, φlo, dlo, Flo = αi, φi, si, Fi
                hi, φhi, dhi = αp, φp, dp
            elseif αi == top
                code = floor_code(φi, φ₀, τ)
                done = true
            else
                αp, φp, dp, Fp = αi, φi, si, Fi
                αi = min(2αi, top)
            end
            initial = false
            # entering the zoom, the best step so far is its lower end, if it is a step
            zooming && lo > zero(R) && ((αres, φres, Fres) = (lo, φlo, Flo))
        elseif abs(hi - lo) ≤ eps(R) * max(lo, hi) || max(lo, hi) ≤ αmin
            # a collapsed bracket, or one below the step floor
            code = floor_code(φres, φ₀, τ)
            done = true
        else
            width = abs(hi - lo)
            # no trial below the step floor
            αj = max(bisect ? midpoint(lo, hi) : zoom_step(lo, φlo, dlo, hi, φhi, dhi), αmin)
            φj, dj, Fj = trial(lf, αj)
            αlast = αj
            n += trial_cost(dj)
            # the round-off of the two merits compared, which may be far from φ₀
            τj = roundoff(max(abs(φj), abs(φlo)))
            flat = isflat(ls, φj, φ₀, τ)
            sj, cost, lower, accepted = judge(
                ls, lf, αj, φj, dj, φ₀, d₀, flat, φj > φlo + τj)
            n += cost
            if accepted
                αres, φres, Fres = αj, φj, Fj
                code = flat ? SUCCESS : classify(φj, φ₀, τ)
                done = true
            elseif !lower
                hi, φhi, dhi = αj, φj, sj
                lo > zero(R) || ((αres, φres, Fres) = (αj, φj, Fj))
            else
                # the sign of φ′ at αj decides the side of the minimiser, also for a merit
                # that ties with φlo within the round-off
                samesign(sj, hi - lo) && ((hi, φhi, dhi) = (lo, φlo, dlo))
                lo, φlo, dlo, Flo = αj, φj, sj, Fj
                αres, φres, Fres = αj, φj, Fj
            end
            bisect = abs(hi - lo) > R(0.66) * width
        end
    end
    # When `Fres` is a shared buffer (`lf.Ft`), a rejected trial after `αres` overwrote its contents;
    # re-evaluating at `αres` restores `F(x + αres * d)` without changing the search count `n`.
    if shared_trial_residual(lf) && !(Fres === F₀) && isfinite(φres) && αres != αlast
        _, Fres = merit_and_residual(lf, αres)
    end
    LineSearchResult{R, typeof(Fres)}(αres, φres, code, n, Fres)
end
