# The `Repeat` combinator: runs `count` sub-steps of a single member per outer iteration.

"""
    Repeat(method, count)

Sequential nonlinear combinator that runs `count` sub-steps of `method` (`count >= 1`) per
outer solver iteration, synchronising any line-search baseline merit between sub-steps and
reporting the combined outer step norm ``\\|x^{(\\text{count})} - x^{(0)}\\|``. The outer step is
`STALLED` when every sub-step is. An outer step of two or more sub-steps that is shorter than its
longest sub-step is `shortened` in its [`StepInfo`](@ref), so the rate test of [`Options`](@ref)
does not read it: its sub-steps cancel, as along a cycle of `method`, and its small norm is no
sign of a contraction.
"""
struct Repeat{M} <: NonlinearMethod
    method::M
    count::Int32
    # `adapt` rebuilds a `Repeat` through this constructor, and a device kernel cannot format a
    # message, so the message is constant.
    function Repeat{M}(method::M, count::Integer) where {M}
        count >= 1 ||
            throw(ArgumentError("Repeat requires count >= 1"))
        return new{M}(method, Int32(count))
    end
end

Repeat(method::M, count::Integer) where {M} = Repeat{M}(method, count)

Adapt.@adapt_structure Repeat

needs_jacobian(m::Repeat) = needs_jacobian(m.method)

# State of `Repeat`: inner member state, residual buffer, and starting-iterate buffer `x₀`
# used to measure the outer step norm in R3.
struct RepeatState{S, FX, X0}
    state::S
    Fx::FX
    x₀::X0
end

@inline function sync_merit(state::RepeatState, m::Repeat, merit::Real)
    return RepeatState(sync_merit(state.state, m.method, merit), state.Fx, state.x₀)
end

@inline function init_state(m::Repeat, prob::CombinatorProblem, x, p)
    return RepeatState(init_state(m.method, prob, x, p), buffer(x), buffer(x))
end

@inline residual_buffer(state::RepeatState) = state.Fx

# The factor of `Repeat` is that of its member, which observes the rate of the outer step.
@inline rate_test_rank(state::RepeatState, x) = rate_test_rank(state.state, x)
@inline function observe_rate!!(state::RepeatState, m::Repeat, rate)
    return RepeatState(observe_rate!!(state.state, m.method, rate), state.Fx, state.x₀)
end
@inline function drop_factor!!(state::RepeatState, m::Repeat)
    return RepeatState(drop_factor!!(state.state, m.method), state.Fx, state.x₀)
end

@inline function start!!(state::RepeatState, m::Repeat, prob, x, Fx, p, fnorm₀)
    return RepeatState(
        start!!(state.state, m.method, prob, x, Fx, p, fnorm₀), state.Fx, state.x₀)
end

@inline function finish!!(
        state::RepeatState, m::Repeat, prob, x, Fx,
        status::SolverStatus{R}) where {R}
    x_out, st_out, s_inner = finish!!(state.state, m.method, prob, x, Fx, status)
    return x_out, st_out, RepeatState(s_inner, state.Fx, state.x₀)
end

# A hard failure of a sub-step ends the outer step with its code and keeps the iterate that the
# sub-steps before it reached. The step norm is the outer one, also after such a failure: a
# `LINESEARCH_FAILED` step that earlier sub-steps moved is not a zero step. Otherwise the outer
# step is `STALLED` when every sub-step is, and `SUCCESS` else, so `Repeat(m, 1)` stalls where
# `m` does. Sub-steps that cancel mark the outer step `shortened`, as `cancelled_substeps` says.
function step!!(
        state::RepeatState, m::Repeat,
        prob::AbstractNonlinearProblem, x, Fx, p)
    R = real(eltype(x))
    x_start = copy!!(state.x₀, x)
    s = state.state
    stalled = true
    code = SUCCESS
    fnorm = zero(R)
    failures = Int32(0)
    promoted = false
    limited = false
    shortened = false
    substeps = Int32(0)
    longest = zero(R)
    for _ in Base.OneTo(m.count)
        s = sync_merit(s, m.method, norm2(Fx))
        x, Fx, s, info = step!!(s, m.method, prob, x, Fx, p)
        fnorm = info.fnorm
        failures += info.failures
        promoted |= info.promoted
        limited |= info.limited
        shortened |= info.shortened
        stalled &= info.code == STALLED
        substeps += one(Int32)
        longest = max(longest, R(info.stepnorm))
        if is_hard_failure(info)
            code = info.code
            break
        end
    end
    stalled && (code = STALLED)
    stepnorm = rnorm(map!!(-, state.x₀, x, x_start))
    shortened |= cancelled_substeps(substeps, stepnorm, longest)
    info_out = StepInfo{R}(code, fnorm, stepnorm, failures, promoted, limited, shortened)
    return x, Fx, RepeatState(s, state.Fx, state.x₀), info_out
end
