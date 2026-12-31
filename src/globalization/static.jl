"""
    Static(α = 1.0)

The line search that takes the fixed step `α`, bounded by the caller's `αmax`, and evaluates
nothing: the common case inside an integrator. It ignores the trial step and the reference merit
`φ_ref` of [`linesearch`](@ref), and returns `SUCCESS` with `φ = NaN`.
"""
struct Static{R <: Real} <: LineSearch{R}
    α::R
    # `adapt` rebuilds a `Static` through this constructor, inside a device kernel too, so the
    # check also refuses a step that `ToReal` narrows to `Inf` or to zero. A kernel cannot format a
    # message, so the message is constant.
    function Static{R}(α::R) where {R <: Real}
        α > 0 && isfinite(α) ||
            throw(ArgumentError("the step of Static must be positive and finite"))
        new{R}(α)
    end
end

Static(α::Real = 1.0) = Static{float(typeof(α))}(float(α))

Adapt.@adapt_structure Static

function linesearch(ls::Static{R}, lf, step::StepKind{R}, φ₀::R, α::R, αmax::R = R(Inf),
        φ_ref::R = φ₀) where {R}
    F₀ = anchor_residual(lf)
    usable_ceiling(αmax) ||
        return LineSearchResult{R, typeof(F₀)}(ls.α, R(NaN), LINESEARCH_FAILED, 0, F₀)
    LineSearchResult{R, typeof(F₀)}(min(ls.α, αmax), R(NaN), SUCCESS, 0, F₀)
end
