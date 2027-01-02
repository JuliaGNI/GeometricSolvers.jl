"""
    Picard(; damping = 1, globalization = Static())

Damped fixed-point (Picard) iteration for a [`NonlinearProblem`](@ref), a
[`StationarityProblem`](@ref) or a [`LeftPreconditionedProblem`](@ref), with search direction
``d = -\\mathrm{damping}\\,F(x, p)`` and globalization `globalization` ([`Static`](@ref),
[`Backtracking`](@ref), [`Bisection`](@ref) or [`StrongWolfe`](@ref)).

# Fields

- `damping::D`: positive finite damping factor ``\\omega > 0``, stored in floating-point.
- `globalization::G`: the globalization method, a [`LineSearch`](@ref). Any other one, such as
  [`DogLeg`](@ref), raises an `ArgumentError`. Any line search uses [`MeasuredSlope`](@ref),
  and takes its merit at `α = 0` from the state, where [`start!!`](@ref) sets it to
  `norm2(F(x₀))` and each [`step!!`](@ref) to the merit of the residual it returns. A `step!!`
  with a line search therefore takes only the `(x, Fx)` that the last `start!!` or `step!!` on its
  state returned, as in [`solve!!`](@ref). A line-search step on a state that no `start!!` saw, or
  that `solve!!` returned, returns `NONFINITE` and keeps its iterate.
"""
struct Picard{D <: Real, G} <: NonlinearMethod
    damping::D
    globalization::G
    # `adapt` rebuilds a `Picard` through this constructor, inside a device kernel too, so the
    # check also refuses a damping that `ToReal` narrows to `Inf` or to zero. A kernel cannot
    # format a message, so the message is constant.
    function Picard{D, G}(damping::D, globalization::G) where {D <: Real, G}
        damping > zero(D) && isfinite(damping) ||
            throw(ArgumentError("Picard damping must be positive and finite"))
        G <: LineSearch || throw(ArgumentError(
            "Picard takes a line search as its globalization: Static, Backtracking, Bisection or StrongWolfe. Any other globalization reads the Jacobian or its factor, which only Newton has"))
        new{D, G}(damping, globalization)
    end
end

function Picard(damping::D, globalization::G) where {D <: Real, G}
    Picard{D, G}(damping, globalization)
end

function Picard(; damping::Real = 1, globalization = Static())
    d = float(damping)
    return Picard{typeof(d), typeof(globalization)}(d, globalization)
end

Adapt.@adapt_structure Picard

needs_jacobian(::Picard{<:Real, <:Static}) = false

@inline function picard_jvpprep(m::Picard, prob::NonlinearProblem, Fx, x, p)
    if prob.J !== nothing
        return Fx === nothing ? nothing : jacobian_matrix_jvp(m.globalization, x, Fx)
    else
        return prepare_ad(AutoForwardDiff(), prob, Fx, x, p)
    end
end

# The state of `Picard`: the Jacobian-vector preparation of its line search, the residual,
# direction and globalization workspace, each `nothing` for a value iterate, and the merit
# `norm2(Fx)` of the current residual for a line search (a `NonMonotoneMerit` with its average for
# a non-monotone `Backtracking`), `nothing` for `Static`, which reads no merit.
struct PicardState{VP, FX, D, G, PH}
    jvpprep::VP
    Fx::FX
    d::D
    g::G
    merit::PH
end

@inline init_state(m::Picard, prob::NonlinearProblem, x, p) = picard_state(m, prob, x, p)

# The state of `Picard` on any problem whose derivative it reads through `picard_jvpprep`, so that
# the problem types of the composition layer reach the same body. The `init_state` signatures stay
# on `NonlinearProblem` because a `Picard` method on `AbstractNonlinearProblem` ties with the
# generic `init_state` methods of `Reparametrized` and `StationarityProblem`.
@inline function picard_state(m::Picard, prob, x, p)
    Fx = buffer(x)
    jvpprep = picard_jvpprep(m, prob, Fx, x, p)
    merit = init_merit(m.globalization, x)
    if Fx === nothing
        return PicardState(jvpprep, nothing, nothing, nothing, merit)
    else
        return PicardState(
            jvpprep, Fx, buffer(x), init_globalization(m.globalization, x), merit)
    end
end

@inline residual_buffer(state::PicardState) = state.Fx

@inline function with_merit(s::PicardState, merit)
    return PicardState(s.jvpprep, s.Fx, s.d, s.g, merit)
end

@inline function start!!(state::PicardState, m::Picard, prob, x, Fx, p, fnorm₀)
    return with_merit(state, start_merit(m.globalization, Fx))
end

# The state that `solve!!` returns carries the merit of `init_state` again, so that a line-search
# step on it fails closed as on a fresh state.
@inline function finish!!(state::PicardState, m::Picard, prob, x, Fx, status)
    return x, status, with_merit(state, init_merit(m.globalization, x))
end

# The damping is real, so that `-ω F` of a complex `F` is the real scaling of each part.
@inline function step!!(
        state::PicardState, m::Picard, prob::AbstractNonlinearProblem, x, Fx, p)
    ω = real(eltype(x))(m.damping)
    d = map!!(fi -> -ω * fi, state.d, Fx)
    x₊, F₊, _, info, merit = globalize_merit!!(
        state.g, m.globalization, prob, x, Fx, d, p, state.jvpprep, MeasuredSlope(), state.merit)
    return x₊, F₊, with_merit(state, merit), info
end
