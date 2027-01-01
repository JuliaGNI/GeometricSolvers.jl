# What the four line searches share: the line-function interface, the result, the kinds of step
# a caller can hand in, the one entry point with its ceiling, trial-step and anchor checks, and
# the round-off rules. Every function here is scalar, allocates nothing and never throws, so the
# same code runs on the host and inside a kernel.

"""
    LineSearch{R}

The supertype of the line searches [`Static`](@ref), [`Backtracking`](@ref),
[`Bisection`](@ref) and [`StrongWolfe`](@ref), whose numbers are of the real type `R`. A line
search is a method: it is `isbits`, it holds numbers and, except [`Static`](@ref), an `Int32` cap
and nothing else, and [`linesearch`](@ref) runs it.

Every line search keeps six contracts:

1. It never throws. A constructor checks its parameters on the host and raises an
   `ArgumentError`; [`linesearch`](@ref) raises nothing.
2. It returns ``α > 0``.
3. It reports through the `code` of its [`LineSearchResult`](@ref) and never logs.
4. A non-finite or ascending anchor is reported, not searched: `NONFINITE` and
   `LINESEARCH_FAILED`. A stationary anchor, ``φ′(0) = 0``, is `STALLED`. [`Static`](@ref) is
   the exception: it reads no anchor and returns its step.
5. Its number of evaluations does not depend on the scale of the merit.
6. It returns ``α ≤ α_{max}``, for the caller's `αmax` and for its own.

It never evaluates the merit at ``α = 0``: the caller passes ``φ(0)``, which is the residual it
already has.
"""
abstract type LineSearch{R <: Real} end

"""
    φ(lf, α)

The merit of the line function `lf` at the step `α`, in the real type of `α`. The merit is any
smooth function of the step, such as ``φ(α) = f(x + α d)`` for an objective `f` along a direction
`d`; for a nonlinear solver it is ``φ(α) = \\|r(x + α d)\\|^2``.

A line function is a value of any type. Its type defines a method of `φ` and one of
[`φ′`](@ref), and can define one of [`φφ′`](@ref), which gives both from one evaluation. A line
search sees the line only through these three. `lf` is `isbits` for a search inside a kernel.
"""
function φ end

# The merit at the step α and the residual it was computed from. A line function with no
# residual returns `nothing` beside its merit; `LineFunction` returns its residual, so that the
# caller of a search does not evaluate it again.
merit_and_residual(lf, α) = (φ(lf, α), nothing)

# The residual at α = 0, which a result carries for a step the search did not evaluate. It
# gives every result of a search along `lf` the same type.
anchor_residual(lf) = nothing

# Whether the trials of a search along `lf` share one residual buffer, so that a later trial
# overwrites the residual of an earlier one. A line function with no residual shares none.
shared_trial_residual(lf) = false

"""
    φ′(lf, α)

The derivative ``dφ/dα`` of the merit of the line function `lf` at the step `α`, in the real type
of `α`. For an objective `f` along a direction `d` it is ``∇f(x + α d) ⋅ d``; for the merit
``\\|r\\|^2`` of a nonlinear solver it is one Jacobian–vector product.
"""
function φ′ end

"""
    φφ′(lf, α)

The merit of the line function `lf` at the step `α` and its slope there, as a pair: `(φ, φ′)`, or
`(φ, nothing)` where the evaluation gives no slope. The default method returns
`(φ(lf, α), nothing)`.

A line function whose merit and slope share their work, such as an objective with a reverse-mode
gradient, defines a method that returns both. [`StrongWolfe`](@ref) evaluates each trial through
`φφ′` and calls [`φ′`](@ref) only where it needs a slope that `φφ′` did not return. A slope that
`φφ′` returns counts as one evaluation beside that of the merit, whether the search reads it or
not. [`Backtracking`](@ref) and [`Bisection`](@ref) do not call `φφ′`.
"""
φφ′(lf, α) = (φ(lf, α), nothing)

# One trial of a search that reads slopes: the merit at the step α, the slope there or `nothing`,
# and the residual or `nothing`. A line function with a residual returns no slope.
function trial(lf, α)
    φα, dα = φφ′(lf, α)
    return φα, dα, nothing
end

# The evaluations of a trial, from the slope that it returned.
trial_cost(::Nothing) = Int32(1)
trial_cost(dα) = Int32(2)

# The slope at the step α of a trial that returned `dα`, and what it cost.
trial_slope(lf, α, ::Nothing) = (φ′(lf, α), Int32(1))
trial_slope(lf, α, dα) = (dα, Int32(0))

"""
    ExactStep()

The step kind of a direction from a fresh Jacobian and an exact linear solve. For the merit
``φ = \\|r\\|^2`` it gives ``φ′(0) = -2φ(0)``, so no line search evaluates ``φ′(0)``. For
``φ(0) > \\mathrm{floatmax}(R)/2`` that slope overflows, and the search reports `NONFINITE`.
"""
struct ExactStep end

"""
    InexactStep(η)

The step kind of a direction `d` with the linear residual ``\\|r + J d\\| ≤ η \\|r\\|``,
``0 ≤ η < 1``. It gives only ``φ′(0) ≤ -2(1 - η) φ(0)`` (Eisenstat and Walker 1996, (1.2)).
Along ``α d`` the linear residual is ``(1 - α) r + α (r + J d)``, so its bound is
``η(α) = |1 - α| + α η``. [`Backtracking`](@ref) tests
``\\|r(x + α d)\\| ≤ [1 - c_1 (1 - η(α))] \\|r\\|`` with this ``η(α)``, which for ``α ≤ 1`` is the
update ``η ← 1 - θ (1 - η)`` of each backtrack by ``θ``, and evaluates no ``φ′``. A step with
``η(α) ≥ 1`` promises no decrease and is rejected. [`Bisection`](@ref) and
[`StrongWolfe`](@ref) need the true slope and evaluate ``φ′(0)``. The constructor checks
nothing, so that solver code can build one in a kernel: a search given an ``η`` outside
``[0, 1)`` evaluates nothing and returns `LINESEARCH_FAILED`. [`Static`](@ref) reads no step kind
and returns its step.
"""
struct InexactStep{R <: Real}
    η::R
end

Adapt.@adapt_structure InexactStep

"""
    MeasuredSlope()

The step kind of any other descent direction, such as one from a reused Jacobian: every line
search except [`Static`](@ref) evaluates ``φ′(0)`` once. A caller that already has ``φ′(0)``
passes the number itself as the step kind, and no search evaluates it.
"""
struct MeasuredSlope end

const StepKind{R} = Union{ExactStep, MeasuredSlope, InexactStep{R}, R}

"""
    LineSearchResult{R <: Real, Q}

The result of one [`linesearch`](@ref). It is `isbits` when the residual is.
`LineSearchResult{R}(α, φ, code, evaluations)` builds one with the residual `nothing`.

# Fields

- `α::R`: the step, ``0 < α ≤ α_{max}``.
- `φ::R`: the merit at `α`, or `NaN` if the search did not evaluate it there.
- `code::ReturnCode`: `SUCCESS` for an accepted step that decreases the merit by more than its
  round-off, for a step that the approximate test of [`StrongWolfe`](@ref) accepts, whose merit
  may be above ``φ(0)``, by at most the round-off, and for the step of [`Static`](@ref), which
  evaluates nothing; `STALLED` for any other step that changes the merit by no more than its
  round-off, or a stationary anchor; `NONFINITE` for a non-finite anchor; `LINESEARCH_FAILED` for
  anything else: an ascending anchor, a spent cap, an increase of the merit, an invalid `αmax`, or
  a [`StrongWolfe`](@ref) step without the curvature condition. `φ` tells the caller whether the
  step of a failure still decreases the merit. For [`Backtracking`](@ref) with a reference merit
  `φ_ref` above ``φ(0)`` the change is that from `φ_ref`, so the merit of a `SUCCESS` may be above
  ``φ(0)``, and a non-finite `φ_ref` is `NONFINITE`.
- `evaluations::Int32`: the evaluations of [`φ`](@ref) and [`φ′`](@ref) together, where a
  [`φφ′`](@ref) that returns a slope counts as one of each. A search by [`StrongWolfe`](@ref) or
  [`Backtracking`](@ref) whose trials share one residual buffer evaluates `F` once more at a result
  step that is not its last trial, to restore `residual`; that evaluation is not counted. For
  [`Backtracking`](@ref) this happens after the longer trials of `expand = true` and after the
  bisection that follows a trial whose merit is not finite.
- `residual::Q`: the residual at `α` that gave `φ`; the residual at ``α = 0`` where `φ` is `NaN`;
  `nothing` for a line function with no residual.
"""
struct LineSearchResult{R <: Real, Q}
    α::R
    φ::R
    code::ReturnCode
    evaluations::Int32
    residual::Q
end

function LineSearchResult{R}(α, φ, code, evaluations) where {R <: Real}
    LineSearchResult{R, Nothing}(α, φ, code, evaluations, nothing)
end

"""
    linesearch(ls::LineSearch{R}, lf, step, φ₀::R, α::R, αmax::R = R(Inf), φ_ref::R = φ₀)

Run the line search `ls` along the line function `lf` from the trial step `α`, and return a
[`LineSearchResult{R}`](@ref LineSearchResult). `lf` is a value of any type with methods of
[`φ`](@ref) and [`φ′`](@ref). `φ₀` is the merit at ``α = 0``, which the caller
has; `step` is the slope ``φ′(0)::R``, such as ``∇f(x) ⋅ d`` for an objective `f`; `αmax` is the
caller's ceiling on the step. A trial step that is not positive or not finite is replaced by 1,
and one below the step floor [`smallest_step`](@ref) is raised to it, except by
[`StrongWolfe`](@ref) with `approximate = true`. No line function needs a residual.

A nonlinear solver of this package that does not have the slope passes one of three internal step
kinds as `step` instead: [`ExactStep`](@ref), [`InexactStep{R}`](@ref InexactStep) or
[`MeasuredSlope`](@ref).

A non-positive or `NaN` `αmax` is a caller error. The search then evaluates nothing and returns
`LINESEARCH_FAILED` with the trial step, bounded by the ceiling of the method.

`φ_ref` is the reference merit of a non-monotone search, and only [`Backtracking`](@ref) reads it.
Its acceptance test is then ``φ(α) - φ_{ref} ≤ \\min(0, c_1 α φ′(0) + τ_{ref})`` with
``τ_{ref}`` the round-off of ``φ_{ref}``, so that a step may raise the merit above ``φ(0)``, up to
the reference. For an [`InexactStep`](@ref) the demand is
``([1 - c_1 (1 - η(α))]^2 - 1) φ_{ref}``. The code of the result compares with the reference as
well, and the interpolation goes through ``φ(0)`` and ``φ′(0)``. A caller with its own iteration
passes an average of its past merits, such as the ``C_k`` of Zhang and Hager
([`Backtracking`](@ref) gives the recurrence), and updates it after each step that it takes.
A `φ_ref` below `φ₀` counts as `φ₀`, which is the default and gives the monotone search. A `φ_ref`
that is not finite is a caller error: `Backtracking` returns `NONFINITE` with the trial step. It
evaluates nothing, except where `φ_ref` is `φ₀` itself, as in a call without a reference: the check
of the anchor then reports it, after the one evaluation of ``φ′(0)`` of a [`MeasuredSlope`](@ref).

This is the one entry point: it applies the ceiling, the trial step and the anchor checks, then
runs the loop of the method. Each loop runs while it has no result, for at most `ls.maxiter`
trips. [`Static`](@ref) has no loop.
"""
function linesearch(ls::LineSearch{R}, lf, step::StepKind{R}, φ₀::R, α::R,
        αmax::R = R(Inf), φ_ref::R = φ₀) where {R}
    F₀ = anchor_residual(lf)
    usable_ceiling(αmax) ||
        return LineSearchResult{R, typeof(F₀)}(
            trial_step(α, method_αmax(ls)), R(NaN), LINESEARCH_FAILED, 0, F₀)
    ceiling = min(method_αmax(ls), αmax)
    α = trial_step(α, ceiling)
    usable_step(step) ||
        return LineSearchResult{R, typeof(F₀)}(α, R(NaN), LINESEARCH_FAILED, 0, F₀)
    usable_reference(ls, φ₀, φ_ref) ||
        return LineSearchResult{R, typeof(F₀)}(α, R(NaN), NONFINITE, 0, F₀)
    d₀, n = search_slope(ls, step, lf, φ₀)
    usable_anchor(φ₀, d₀) ||
        return LineSearchResult{R, typeof(F₀)}(α, R(NaN), anchor_code(φ₀, d₀), n, F₀)
    τ = roundoff(φ₀)
    α = min(raised_step(ls, d₀, τ, α), ceiling)
    # The reference is at least φ(0), so that no step that the monotone search takes is refused.
    reads_reference(ls) ?
    search(ls, lf, step, φ₀, d₀, τ, α, ceiling, n, max(φ_ref, φ₀)) :
    search(ls, lf, step, φ₀, d₀, τ, α, ceiling, n)
end

# Whether the acceptance test of the method reads the reference merit. The other methods test
# against φ(0), and their `search` takes no reference.
reads_reference(ls) = false

# A reference that is read is finite. One that is φ₀ itself, as in a call without a reference, is
# left to the check of the anchor.
function usable_reference(ls, φ₀, φ_ref)
    !reads_reference(ls) || isfinite(φ_ref) || isequal(φ_ref, φ₀)
end

# An inexact step needs 0 ≤ η < 1; `NaN` fails both tests.
usable_step(step) = true
usable_step(step::InexactStep) = zero(step.η) ≤ step.η < one(step.η)

# The ceiling of the method itself.
method_αmax(ls::LineSearch{R}) where {R} = R(Inf)

# A ceiling is usable when it is positive; `NaN > 0` is false.
usable_ceiling(αmax) = αmax > zero(αmax)

# The trial step: a non-positive or non-finite one is replaced by the unit step, then bounded.
function trial_step(α::R, ceiling::R) where {R}
    min(α > zero(R) && isfinite(α) ? α : one(R), ceiling)
end

# A trial step below the step floor is raised to it. A method whose test does not read the merit
# there adds a method that keeps the trial step.
raised_step(ls, d₀, τ, α) = max(α, smallest_step(d₀, τ))

# The anchor may be searched from when it is finite and descending.
usable_anchor(φ₀, d₀) = isfinite(φ₀) & isfinite(d₀) & (d₀ < zero(d₀))

# The code of an anchor that may not be searched from.
function anchor_code(φ₀, d₀)
    isfinite(φ₀) && isfinite(d₀) || return NONFINITE
    d₀ > zero(d₀) ? LINESEARCH_FAILED : STALLED
end

# The slope at the anchor, and what it cost. `search_slope` is what a method uses; a method with
# its own rule for a step kind adds a method of it.
anchor_slope(::ExactStep, lf, φ₀) = (-2φ₀, Int32(0))
anchor_slope(::Union{InexactStep, MeasuredSlope}, lf, φ₀) = (φ′(lf, zero(φ₀)), Int32(1))
anchor_slope(d₀::Real, lf, φ₀) = (d₀, Int32(0))
search_slope(ls, step, lf, φ₀) = anchor_slope(step, lf, φ₀)

"""
    roundoff(φ₀)

The round-off resolution ``τ = 4\\,\\mathrm{eps}(R)\\,|φ(0)|`` of the merit, four units of
relative round-off. A step that changes the merit by no more than ``τ`` is at the round-off
floor of the merit. It is proportional to ``|φ(0)|``, not a count of ulps of ``φ(0)``, so that
it and the step floor [`smallest_step`](@ref) scale with the merit and do not jump by a factor 2
at a power of two. For a subnormal ``φ(0)``, where the product underflows, it is at least four
of the smallest subnormals, so it is never 0.
"""
roundoff(φ₀) = max(4 * eps(typeof(φ₀)) * abs(φ₀), 4 * nextfloat(zero(φ₀)))

"""
    smallest_step(d₀, τ)

The step floor ``τ / |φ′(0)|`` of every search: below it the decrease that the
slope predicts, ``α |φ′(0)|``, is smaller than the round-off ``τ``, so no trial can show it. It
is at least `floatmin(R)`, so that no search tries a step of 0 when the quotient underflows.
[`StrongWolfe`](@ref) with `approximate = true` reads the slope there and can go below it.
"""
smallest_step(d₀, τ) = max(τ / abs(d₀), floatmin(typeof(τ)))

"""
    sufficient_decrease(φα, φ₀, demand, τ)

The Armijo test on the difference, ``φ(α) - φ(0) ≤ \\min(0, \\mathrm{demand} + τ)``, where
`demand` is the negative decrease the test demands and ``τ`` the round-off allowance. The
difference keeps a demand below one ulp of ``φ(0)``, which ``φ(0) + \\mathrm{demand}`` would
round away; the `min` lets ``τ`` lower the demand, never accept an increase. [`StrongWolfe`](@ref)
passes ``τ = 0``, and [`Backtracking`](@ref) its reference merit, with the round-off of that, in the
place of ``φ(0)``.
"""
sufficient_decrease(φα, φ₀, demand, τ) = φα - φ₀ ≤ min(zero(φ₀), demand + τ)

"""
    classify(φα, φ₀, τ)

The code of an accepted step: `SUCCESS` for a finite decrease by more than ``τ``, `STALLED` for
a change by no more than ``τ``, and `LINESEARCH_FAILED` for an increase by more than ``τ`` or a
merit that is not finite. [`Backtracking`](@ref) passes its reference merit as `φ₀`.
"""
function classify(φα, φ₀, τ)
    isfinite(φα) && φα - φ₀ < -τ && return SUCCESS
    floor_code(φα, φ₀, τ)
end

# The code of a step that is not accepted: `STALLED` at the round-off floor of the merit, where
# it changes by no more than τ, and `LINESEARCH_FAILED` otherwise.
floor_code(φα, φ₀, τ) = abs(φα - φ₀) ≤ τ ? STALLED : LINESEARCH_FAILED

# The middle of a and b. Halving is exact, so it rounds as (a + b) / 2 does, but it does not
# overflow when a and b are both above floatmax / 2.
midpoint(a, b) = a / 2 + b / 2

# Whether d and Δ have the same sign, or d is zero: the sign test of d · Δ ≥ 0 without the
# product, which can underflow to -0.0.
samesign(d, Δ) = iszero(d) || ((d > zero(d)) == (Δ > zero(Δ)))
