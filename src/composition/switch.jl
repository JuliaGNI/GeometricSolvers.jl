# The `Switch` combinator: steps `first` until `‖F(x)‖ <= threshold * ‖F(x₀)‖`, then latches
# permanently to `second` for the remainder of the solve.

"""
    Switch(first, second; threshold = 1e-2)
    Switch(first, second, threshold)

Two-stage nonlinear combinator that runs `first` while
``\\|F(x)\\| > \\text{threshold} \\cdot \\|F(x_0)\\|`` and latches permanently to `second`
for the remainder of the solve once
``\\|F(x)\\| \\le \\text{threshold} \\cdot \\|F(x_0)\\|``.
Calling `step!!` on a state that has not been initialised by `start!!`
(`!isfinite(state.fnorm₀)`) fails closed with `NONFINITE` and a zero step norm.
"""
struct Switch{M, N, R <: Real} <: NonlinearMethod
    first::M
    second::N
    threshold::R
    # `adapt` rebuilds a `Switch` through this constructor, and a device kernel cannot format a
    # message, so the message is constant.
    function Switch{M, N, R}(first::M, second::N, threshold::R) where {M, N, R <: Real}
        isfinite(threshold) && threshold > zero(R) ||
            throw(ArgumentError("Switch threshold must be finite and positive"))
        return new{M, N, R}(first, second, threshold)
    end
end

function Switch(first::M, second::N, threshold::Real) where {M, N}
    r = float(threshold)
    return Switch{M, N, typeof(r)}(first, second, r)
end

function Switch(first, second; threshold::Real = 1e-2)
    return Switch(first, second, threshold)
end

Adapt.@adapt_structure Switch

needs_jacobian(m::Switch) = needs_jacobian(m.first) || needs_jacobian(m.second)

# State of `Switch`: member states `s1` and `s2`, residual buffer `Fx`, initial residual
# norm `fnorm₀` (`NaN` before `start!!` and after `finish!!`), and latch `switched`.
struct SwitchState{S1, S2, FX, R <: Real}
    s1::S1
    s2::S2
    Fx::FX
    fnorm₀::R
    switched::Bool
end

@inline function sync_merit(state::SwitchState, m::Switch, merit::Real)
    s1 = sync_merit(state.s1, m.first, merit)
    s2 = sync_merit(state.s2, m.second, merit)
    return SwitchState(s1, s2, state.Fx, state.fnorm₀, state.switched)
end

@inline function init_state(m::Switch, prob::CombinatorProblem, x, p)
    R = real(eltype(x))
    s1 = init_state(m.first, prob, x, p)
    s2 = init_state(m.second, prob, x, p)
    return SwitchState(s1, s2, buffer(x), R(NaN), false)
end

@inline residual_buffer(state::SwitchState) = state.Fx

# The rate test and the rate of a step read the member that took the step, the second once
# `switched` is set; `refactorize` drops the factors of both.
@inline function rate_test_rank(state::SwitchState, x)
    return state.switched ? rate_test_rank(state.s2, x) : rate_test_rank(state.s1, x)
end
@inline function observe_rate!!(state::SwitchState, m::Switch, rate)
    state.switched || return SwitchState(observe_rate!!(state.s1, m.first, rate), state.s2,
        state.Fx, state.fnorm₀, state.switched)
    return SwitchState(state.s1, observe_rate!!(state.s2, m.second, rate),
        state.Fx, state.fnorm₀, state.switched)
end
@inline function drop_factor!!(state::SwitchState, m::Switch)
    return SwitchState(drop_factor!!(state.s1, m.first), drop_factor!!(state.s2, m.second),
        state.Fx, state.fnorm₀, state.switched)
end

@inline function start!!(state::SwitchState, m::Switch, prob, x, Fx, p, fnorm₀)
    R = typeof(state.fnorm₀)
    s1 = start!!(state.s1, m.first, prob, x, Fx, p, fnorm₀)
    s2 = start!!(state.s2, m.second, prob, x, Fx, p, fnorm₀)
    return SwitchState(s1, s2, state.Fx, R(fnorm₀), false)
end

@inline function finish!!(
        state::SwitchState, m::Switch, prob, x, Fx,
        status::SolverStatus{R}) where {R}
    # the second member finishes on the iterate and the residual norm that the first returned, so
    # it restores its best iterate only where that beats the first member's
    x1, st1, s1 = finish!!(state.s1, m.first, prob, x, Fx, status)
    x2, st2, s2 = finish!!(
        state.s2, m.second, prob, x1, Fx, restored_best_status(status, st1.fnorm))
    # each member counts only its own steps, so `Switch` keeps no count
    st_out = with_calls(restored_best_status(state.switched ? st2 : st1, st2.fnorm), 0, 0)
    return x2, st_out, SwitchState(s1, s2, state.Fx, R(NaN), state.switched)
end

function step!!(
        state::SwitchState{S1, S2, FX, R}, m::Switch,
        prob::AbstractNonlinearProblem, x, Fx, p) where {S1, S2, FX, R <: Real}
    fnorm = rnorm(Fx)
    if !isfinite(state.fnorm₀)
        return x, Fx, state,
        StepInfo{R}(NONFINITE, fnorm, zero(R), Int32(0), false, false)
    end
    switched = state.switched || (fnorm <= R(m.threshold) * state.fnorm₀)
    merit = norm2(Fx)
    if switched
        s2 = sync_merit(state.s2, m.second, merit)
        x₊, F₊, s2_new, info = step!!(s2, m.second, prob, x, Fx, p)
        return x₊, F₊, SwitchState(state.s1, s2_new, state.Fx, state.fnorm₀, true), info
    else
        s1 = sync_merit(state.s1, m.first, merit)
        x₊, F₊, s1_new, info = step!!(s1, m.first, prob, x, Fx, p)
        return x₊, F₊, SwitchState(s1_new, state.s2, state.Fx, state.fnorm₀, false), info
    end
end
