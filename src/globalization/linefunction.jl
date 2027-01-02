"""
    LineFunction(prob, x, Fx, d, p, jvpprep, xt = nothing, Ft = nothing, Jv = nothing)

The line function along the ray from `x` in the direction `d` for
[`AbstractNonlinearProblem`](@ref) `prob` with parameters `p`, Jacobian-vector preparation
`jvpprep`, and workspace slots `xt`, `Ft` and `Jv`;
`Fx` is the residual at `x`. It is a callable struct, not a subtype of `Function`, so `isbits` holds
when its fields are `isbits`.

[`φ(lf, α)`](@ref φ) advances `x` along `d` by `α` through `update_iterate!!`, evaluates the
residual through `residual!!`, and returns its merit [`norm2`](@ref), ``\\|F\\|_2^2``.
[`φ′(lf, α)`](@ref φ′) evaluates the derivative of the merit,
``2\\,\\mathrm{Re}\\langle F, J d\\rangle``, through `jvp!!` and [`rdot`](@ref). A line search
along `lf` returns the residual at its step in its [`LineSearchResult`](@ref), and `Fx` for a step
it did not evaluate. Calling `lf(α)` delegates to `φ(lf, α)`.
"""
struct LineFunction{P, X, FX, D, Q, JP, XT, FT, JV}
    prob::P
    x::X
    Fx::FX
    d::D
    p::Q
    jvpprep::JP
    xt::XT
    Ft::FT
    Jv::JV
end

function LineFunction(prob, x, Fx, d, p, jvpprep)
    return LineFunction(prob, x, Fx, d, p, jvpprep, nothing, nothing, nothing)
end

# The merit has the real type of the residual at the anchor. The residual of a trial can have another
# one: `NaN * x`, which a residual returns outside its domain, is a `Float64` value for a `Float32`
# scalar or `SVector` `x`, and the scalar rules of a search take numbers of one type.
@inline function merit_and_residual(lf::LineFunction, α)
    xα = update_iterate!!(lf.xt, lf.x, α, lf.d)
    Fα = primal_residual!!(lf.Ft, lf.prob, xα, lf.p)
    return convert(real(eltype(lf.Fx)), norm2(Fα)), Fα
end

# A trial keeps the residual of its one evaluation of `F`, and gives no slope.
@inline function trial(lf::LineFunction, α)
    φα, Fα = merit_and_residual(lf, α)
    return φα, nothing, Fα
end

anchor_residual(lf::LineFunction) = lf.Fx

shared_trial_residual(lf::LineFunction) = !(lf.Ft === nothing)

@inline φ(lf::LineFunction, α) = merit_and_residual(lf, α)[1]

@inline (lf::LineFunction)(α) = φ(lf, α)

@inline function φ′(lf::LineFunction, α)
    xα = update_iterate!!(lf.xt, lf.x, α, lf.d)
    Fα = primal_residual!!(lf.Ft, lf.prob, xα, lf.p)
    Jv = jvp!!(lf.Jv, lf.jvpprep, lf.prob, xα, lf.d, lf.p)
    return convert(real(eltype(lf.Fx)), 2 * rdot(Fα, Jv))
end

"""
    init_globalization(g, x)
    init_globalization(g, linsolve, x)
    init_globalization(g, linsolve, x, Fx)

Allocate the workspace named tuple for globalization method `g` at iterate `x` through
[`buffer(x)`](@ref buffer): `(; xt, Ft)` for [`Static`](@ref), `(; xt, Ft, Jv)` for a
[`LineSearch`](@ref), `(; g̃, ĝ, Jg, s, xt, Ft, u, b)` for [`DogLeg`](@ref), whose `u` and `b`
share the storage of `s` and `Jg` for a square problem, and
`(; Jδ, xt, Ft, R₀, c₀, R, c, d_diag, w, a)` for [`LevenbergMarquardt`](@ref), whose stacked slots
`R₀` to `w` are `nothing` where the step reads the SVD factor and not the stacked solve, and whose
slot `a` is `nothing` without `geodesic = true`. In R1 every slot is `nothing`; in R3 each slot is
a preallocated array like `x`. The method with `linsolve` takes the linear method of the solve into
account, and for any `g` but `LevenbergMarquardt` it is the method without it. The method with the
residual `Fx` is the one `Newton` calls: it gives the residual-shaped slots the length of `Fx`.
[`NaturalMonotonicity`](@ref) has this method only, with the workspace `(; xt, Ft, ct)`, where `ct`
holds the simplified correction of a trial. [`BlockFilter`](@ref) has this method only too, and its
workspace is a mutable struct that also holds the filter and the scales of the blocks.
"""
@inline init_globalization(::Static, x) = (; xt = buffer(x), Ft = buffer(x))
@inline init_globalization(::LineSearch, x) = (;
    xt = buffer(x), Ft = buffer(x), Jv = buffer(x))

# A globalization whose workspace depends on the linear method of the solve — `LevenbergMarquardt`
# allocates the stacked buffers only for the paths that read them — takes the method; any other
# globalization has the workspace above.
@inline init_globalization(g, ::LinearMethod, x) = init_globalization(g, x)

# What a solve tells the workspace `g` of a globalization: `open_workspace!` at its start, and
# `close_workspace!` at its end. Only a workspace that carries data from step to step, as that of a
# `BlockFilter` does, has methods of its own.
@inline open_workspace!(g) = nothing
@inline close_workspace!(g) = nothing

# The merit that a solver carries in its state for a `Backtracking` with `nonmonotone > 0`: the
# merit `φ = norm2(F)` of the current residual, the average `C` of the merits of the iterates,
# which is the reference of the next search, and its weight `Q` (Zhang and Hager 2004,
# doi:10.1137/S1052623403428208).
struct NonMonotoneMerit{R <: Real}
    φ::R
    C::R
    Q::R
end

Adapt.@adapt_structure NonMonotoneMerit

# The state after a step to an iterate of the merit `φ₊`: `Q₊ = η Q + 1` and
# `C₊ = (η Q C + φ₊) / Q₊`, as a weighted mean, so that no product of `Q` and `C` overflows. `Q`
# grows to the fixed point of its recurrence, at most `1 / (1 - η)`. A `φ₊` that is not finite
# leaves the average as it is.
@inline function advance_merit(m::NonMonotoneMerit{R}, η::R, φ₊::R) where {R}
    isfinite(φ₊) || return NonMonotoneMerit(φ₊, m.C, m.Q)
    Q₊ = η * m.Q + one(R)
    w = η * m.Q / Q₊
    return NonMonotoneMerit(φ₊, w * m.C + (one(R) - w) * φ₊, Q₊)
end

# The merit `norm2(F)` of the current residual, which a solver carries in its state for a line
# search, the one globalization that reads it: the anchor merit of the next step, in a
# `NonMonotoneMerit` for a non-monotone `Backtracking`. Any other globalization carries `nothing`,
# and computes none; `Static` searches nothing. `init_merit` is `NaN` until `start!!` sets the
# merit from `F(x₀)`, so that a step on a state that no `start!!` saw meets a non-finite anchor and
# returns `NONFINITE` with its iterate kept.
@inline init_merit(::LineSearch, x) = real(eltype(x))(NaN)
@inline function init_merit(::Backtracking{<:Real, E, true}, x) where {E}
    R = real(eltype(x))
    return NonMonotoneMerit{R}(R(NaN), R(NaN), zero(R))
end
@inline init_merit(::Static, x) = nothing
@inline init_merit(g, x) = nothing
@inline start_merit(::LineSearch, Fx) = norm2(Fx)
@inline function start_merit(::Backtracking{<:Real, E, true}, Fx) where {E}
    φ₀ = norm2(Fx)
    return NonMonotoneMerit(φ₀, φ₀, one(φ₀))
end
@inline start_merit(::Static, Fx) = nothing
@inline start_merit(g, Fx) = nothing

# The merit `φ(x)` that a carried merit holds.
@inline merit_value(merit) = merit
@inline merit_value(merit::NonMonotoneMerit) = merit.φ

# The carried merit after a step of the globalization `g` to an iterate of the merit `φ₊`.
@inline next_merit(g, merit::Real, φ₊) = φ₊
@inline function next_merit(g::Backtracking, merit::NonMonotoneMerit{R}, φ₊) where {R}
    return advance_merit(merit, R(g.nonmonotone), R(φ₊))
end

# The carried merit of a state whose iterate moved, outside a step of its own, to the merit `φ₊`.
# A merit that is not finite belongs to a state that no `start!!` saw, or to one that failed, and
# stays. An equal merit counts as the same iterate, because a combinator synchronises a member
# before each of its steps, also where nothing moved. So another iterate of exactly the same merit
# is not counted, and the average moves towards that merit one update later.
@inline synced_merit(::Nothing, g, φ₊) = nothing
@inline synced_merit(merit::Real, g, φ₊) = isfinite(merit) ? oftype(merit, φ₊) : merit
@inline function synced_merit(merit::NonMonotoneMerit{R}, g, φ₊) where {R}
    isfinite(merit.φ) && R(φ₊) != merit.φ || return merit
    return next_merit(g, merit, φ₊)
end

# The search from the unit step, with the average of a non-monotone merit as its reference.
@inline function merit_search(ls::LineSearch{R}, lf, stepkind, φ₀) where {R}
    return linesearch(ls, lf, stepkind, φ₀, one(R))
end
@inline function merit_search(
        ls::LineSearch{R}, lf, stepkind, merit::NonMonotoneMerit) where {R}
    return linesearch(ls, lf, stepkind, merit.φ, one(R), R(Inf), merit.C)
end

@inline g_xt(::Nothing) = nothing
@inline g_xt(g) = g.xt
@inline g_Ft(::Nothing) = nothing
@inline g_Ft(g) = g.Ft
@inline g_Jv(::Nothing) = nothing
@inline g_Jv(g) = g.Jv

"""
    globalize!!(g, ls, prob, x, Fx, d, p, jvpprep, stepkind = MeasuredSlope())

Advance `x` along `d` under the globalization method `ls` using workspace `g` and return
`(x₊, F₊, g, info)` where `info` is a [`StepInfo`](@ref).

For [`Static`](@ref), `globalize!!` takes the fixed step `ls.α` through `update_iterate!!` and
evaluates `residual!!` once, without a line-search loop. When the step `d` or the new residual norm
is not finite, it returns `(x, Fx, g, StepInfo{R}(NONFINITE, rnorm(Fx), abs(ls.α) * rnorm(d), 0,
false, false))` without advancing the iterate or evaluating `F` at a non-finite trial point.

For [`Backtracking`](@ref), [`Bisection`](@ref) and [`StrongWolfe`](@ref), `globalize!!` returns
`NONFINITE` immediately when `rnorm(d)` is not finite; otherwise it builds a
[`LineFunction`](@ref) and calls [`linesearch`](@ref) from `α = 1`. An accepted step returns the
residual that the search evaluated at `res.α`, so it costs no further evaluation of `F`. A
`LINESEARCH_FAILED` result whose `φ` is finite and strictly less than `φ₀ = norm2(Fx)` takes the
step `res.α` and reports `failures = 1`; otherwise the iterate stays at `x` with `stepnorm = 0`.
`globalize!!` holds no merits of earlier steps, so a `Backtracking` with `nonmonotone > 0` tests
against `φ₀` here, as the monotone one does.
"""
@inline function globalize!!(
        g, ls::Static{R}, prob, x, Fx, d, p, jvpprep, stepkind = MeasuredSlope()) where {R}
    s = ls.α
    dn = rnorm(d)
    stepnorm = abs(s) * dn
    if !isfinite(stepnorm)
        return x, Fx, g, StepInfo{R}(NONFINITE, rnorm(Fx), stepnorm, Int32(0), false, false)
    end
    x₊ = update_iterate!!(g_xt(g), x, s, d)
    F₊ = primal_residual!!(g_Ft(g), prob, x₊, p)
    fnorm₊ = rnorm(F₊)
    if !isfinite(fnorm₊)
        return x, Fx, g, StepInfo{R}(NONFINITE, rnorm(Fx), stepnorm, Int32(0), false, false)
    end
    x = copy!!(x, x₊)
    Fx = copy!!(Fx, F₊)
    return x, Fx, g, StepInfo{R}(SUCCESS, fnorm₊, stepnorm, Int32(0), false, false)
end

@inline function globalize!!(
        g, ls::LineSearch{R}, prob, x, Fx, d, p,
        jvpprep, stepkind = MeasuredSlope()) where {R}
    x₊, F₊, g₊, info, _ = globalize_merit!!(
        g, ls, prob, x, Fx, d, p, jvpprep, stepkind, norm2(Fx))
    return x₊, F₊, g₊, info
end

# `globalize!!` for a solver that carries the merit of `Fx` in its state: it returns
# `(x₊, F₊, g, info, merit₊)`. For a line search, `merit` is the anchor merit `φ₀ = norm2(Fx)`,
# so that the step computes no merit at `α = 0`, and `merit₊` is the merit that the search
# computed for the residual `F₊` it returns, or `merit` where the step keeps `Fx`. A
# `NonMonotoneMerit` holds `φ₀` and the reference of the search, and a step that is taken, also
# one of a failed search, advances its average. Any other `method` takes the public `globalize!!`,
# which a globalization outside the package may be alone in defining, and returns `merit` as it
# came, `nothing` in a solver.
@inline function globalize_merit!!(
        g, method, prob, x, Fx, d, p, jvpprep, stepkind, merit)
    x₊, F₊, g₊, info = globalize!!(g, method, prob, x, Fx, d, p, jvpprep, stepkind)
    return x₊, F₊, g₊, info, merit
end

@inline function globalize_merit!!(
        g, ls::Static, prob, x, Fx, d, p, jvpprep, stepkind, merit)
    x₊, F₊, g₊, info = globalize!!(g, ls, prob, x, Fx, d, p, jvpprep, stepkind)
    return x₊, F₊, g₊, info, merit
end

@inline function globalize_merit!!(
        g, ls::LineSearch{R}, prob, x, Fx, d, p, jvpprep, stepkind, merit) where {R}
    dn = rnorm(d)
    if !isfinite(dn)
        return x, Fx, g, StepInfo{R}(NONFINITE, rnorm(Fx), dn, Int32(0), false, false),
        merit
    end
    lf = LineFunction(prob, x, Fx, d, p, jvpprep, g_xt(g), g_Ft(g), g_Jv(g))
    res = merit_search(ls, lf, stepkind, merit)
    code = res.code
    if code == SUCCESS
        x₊ = update_iterate!!(g_xt(g), x, res.α, d)
        x = copy!!(x, x₊)
        Fx = copy!!(Fx, res.residual)
        return x, Fx,
        g,
        StepInfo{R}(
            SUCCESS, sqrt(res.φ), res.α * dn, Int32(0), false, false, res.α < one(R)),
        next_merit(ls, merit, res.φ)
    elseif code == LINESEARCH_FAILED
        if isfinite(res.φ) && res.φ < merit_value(merit)
            x₊ = update_iterate!!(g_xt(g), x, res.α, d)
            x = copy!!(x, x₊)
            Fx = copy!!(Fx, res.residual)
            return x, Fx,
            g,
            StepInfo{R}(LINESEARCH_FAILED, sqrt(res.φ), res.α * dn, Int32(1), false, false,
                res.α < one(R)),
            next_merit(ls, merit, res.φ)
        else
            return x, Fx,
            g,
            StepInfo{R}(LINESEARCH_FAILED, rnorm(Fx), zero(R), Int32(1), false, false),
            merit
        end
    elseif code == STALLED
        return x, Fx, g, StepInfo{R}(STALLED, rnorm(Fx), zero(R), Int32(0), false, false),
        merit
    else
        return x, Fx, g, StepInfo{R}(NONFINITE, rnorm(Fx), zero(R), Int32(0), false, false),
        merit
    end
end
