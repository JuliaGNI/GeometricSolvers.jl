"""
    IntervalNonlinearProblem(f)

The root find of a scalar function `f(x, p)` on a bracket `(a, b)`, which
[`solve`](@ref)`(prob, (a, b), ITP(), p)` solves. It holds `f` and nothing else: the bracket and
the parameters `p` are arguments of `solve`. It is no [`AbstractNonlinearProblem`](@ref),
because no method of the nonlinear loop solves it.
"""
struct IntervalNonlinearProblem{F}
    f::F
end

"""
    ITP(; κ1 = 0.2, κ2 = 2, n0 = 1)

The ITP method (interpolate, truncate, project) of Oliveira and Takahashi for a bracketed scalar
root: I. F. D. Oliveira and R. H. C. Takahashi, "An Enhancement of the Bisection Method Average
Performance Preserving Minmax Optimality", ACM Trans. Math. Softw. 47(1), 1–24 (2021),
doi:10.1145/3423597.

Each step takes the regula falsi point of the bracket, moves it towards the midpoint by
``δ = κ_1 (b - a)^{κ_2}``, and projects it into the interval about the midpoint that keeps the
bracket within ``2ε \\, 2^{n_{max} - j}`` after step ``j``, with ``n_{max} = n_{1/2} + n_0``. So
the method takes at most ``n_{1/2} + n_0`` interior evaluations to reach the width ``2ε``, where
bisection takes ``n_{1/2}``, and on a smooth function it takes fewer than bisection. Rounding can
leave the last bracket a few ulps above ``2ε``; the solve then ends at ``n_{max}`` interior
evaluations all the same.

`κ1` is scale-free: the step uses ``κ_1 = \\hat κ_1 (b_0 - a_0)^{1 - κ_2}`` for the `κ1` given
here as ``\\hat κ_1`` and the first bracket ``(a_0, b_0)``, so that ``δ`` scales with the bracket:
``δ = \\hat κ_1 (b_0 - a_0) ((b - a)/(b_0 - a_0))^{κ_2}``. The defaults are the
package's own. A `κ1` that is not finite and positive in the floating-point type of the method,
`κ2` outside ``[1, 1 + φ)`` with the golden ratio ``φ``, or `n0` outside `0:typemax(Int32)`
raises an `ArgumentError`.
The solve converts the method to the type of the bracket, so a `κ1` that is `0` or `Inf` there,
such as `1e-50` in `Float32`, raises it at the solve, with that type named.

`ITP` is no [`NonlinearMethod`](@ref): it solves an [`IntervalNonlinearProblem`](@ref) only.

```jldoctest
julia> prob = IntervalNonlinearProblem((x, p) -> x^3 - 2x - p);

julia> x, status = solve(prob, (2.0, 3.0), ITP(), 5.0; f_abstol = 1e-12, f_reltol = 0);

julia> status.code === SUCCESS && abs(x^3 - 2x - 5) ≤ 1e-12
true
```
"""
struct ITP{R <: Real}
    κ1::R
    κ2::R
    n0::Int32
    function ITP{R}(κ1::Real, κ2::Real, n0::Integer) where {R <: Real}
        # the guard reads κ1 in `R`, so that a value that rounds to 0 or overflows there is refused
        isfinite(R(κ1)) && R(κ1) > 0 ||
            throw(ArgumentError("ITP needs a finite κ1 > 0 in $R, got κ1 = $κ1"))
        1 ≤ κ2 < 1 + Base.MathConstants.golden ||
            throw(ArgumentError("ITP needs 1 ≤ κ2 < 1 + φ, with φ the golden ratio"))
        0 ≤ n0 ≤ typemax(Int32) || throw(ArgumentError("ITP needs 0 ≤ n0 ≤ typemax(Int32)"))
        new{R}(κ1, κ2, n0)
    end
end

function ITP(κ1::Real, κ2::Real, n0::Integer)
    ITP{float(promote_type(typeof(κ1), typeof(κ2)))}(κ1, κ2, n0)
end
ITP(; κ1::Real = 0.2, κ2::Real = 2, n0::Integer = 1) = ITP(κ1, κ2, n0)

Adapt.@adapt_structure ITP

"""
    solve(prob::IntervalNonlinearProblem, (a, b), method::ITP, p = nothing;
          options = nothing, kwargs...) -> (x, status)

Find a root of `prob.f(x, p)` in the bracket `(a, b)` with the [`ITP`](@ref) method, and return
the point `x` and a [`SolverStatus`](@ref). The ends are made one floating-point type `T` by
`float.(promote(a, b))`, and every computation runs in `T`. An end that is not finite, `a > b`,
or a width `b - a` that is not finite raises an `ArgumentError`; a reversed bracket is not
swapped. The options are [`Options`](@ref) in `T`, or its keywords.

The solve reads five fields of the options, with the tolerances taken relative to the interval:

- the residual test ``|f(x)| ≤ \\max(f_{abstol}, f_{reltol} \\, f_0)`` with
  ``f_0 = \\max(|f(a_0)|, |f(b_0)|)`` at the ends ``a_0``, ``b_0`` of the bracket, in place of the
  norm ``\\|F(x_0)\\|`` of a start;
- the width stop ``b - a ≤ 2ε`` or `b ≤ nextfloat(a)` with
  ``ε = \\max(x_{abstol}, x_{reltol} \\max(|a_0|, |b_0|), \\mathrm{floatmin}(T))``, in place of
  the step test on ``\\|x\\|_2``; it also holds after ``n_{1/2} + n_0`` interior evaluations,
  where rounding can leave the bracket a few ulps above ``2ε``;
- `max_iterations`, the cap on the interior evaluations.

The other fields have no effect. The checks run in this order: both ends are evaluated, a value
that is not finite returns `NONFINITE` at its end, an end that passes the residual test returns
`SUCCESS`, a bracket with `a == b` (also `(-0.0, 0.0)`) or two ends of the same sign (by
`signbit`) return `NOBRACKET`, `max_iterations = 0` returns `MAXITERS`, and then the loop runs.
Each pass of the loop returns `SUCCESS` at the width stop, else `MAXITERS` at the cap, else
evaluates one interior point: a value there that is not finite returns `NONFINITE` at that point,
and a value that passes the residual test returns `SUCCESS` there. The other returns, `SUCCESS` by
the end test or the width stop, `NOBRACKET` and `MAXITERS`, take for `x` the end of the bracket
with the smaller ``|f|``, the lower end on a tie. So `x` is always a point where `f` was
evaluated.

The status has `iterations` the interior evaluations, `f_calls = iterations + 2` (saturated),
`fnorm = |f(x)|`, `stepnorm` the width of the last bracket, and the other fields at the values of
a solve that keeps no factorisation and no rate. A `SUCCESS` by the width stop has
[`stopping_test`](@ref) `:residual`, as one by the residual test does. An exception of `f`
propagates.
"""
function solve(prob::IntervalNonlinearProblem, bracket::Tuple{Real, Real}, method::ITP,
        p = nothing; options = nothing, kwargs...)
    a, b = float.(promote(bracket...))
    T = typeof(a)
    isfinite(a) && isfinite(b) ||
        throw(ArgumentError("the bracket (a, b) needs finite ends, got $bracket"))
    a ≤ b || throw(ArgumentError("the bracket (a, b) needs a ≤ b, got $bracket"))
    isfinite(b - a) ||
        throw(ArgumentError("the bracket (a, b) needs a finite width b - a, got $bracket"))
    opt = resolve_options(T, options, kwargs)
    return itp_solve(prob.f, a, b, Adapt.adapt(ToReal{T}(), method), p, opt)
end

# The status of an interval solve after `n` interior evaluations, with the other fields at the
# values of the short `SolverStatus` constructors.
@inline function interval_status(code::ReturnCode, n::Integer, fnorm::R, width::R) where {R}
    return SolverStatus{R}(code, sat16(n + 2), Int32(n), fnorm, width, Int32(0), false,
        false, Int16(0), Int32(-1), R(NaN), R(NaN))
end

# The smallest `n ≥ 0` with `ε 2ⁿ ≥ w / 2`: `⌈log₂(w / (2ε))⌉` for `w > 2ε`, else `0`. It counts
# by `ldexp`, which is exact here, so that neither `log2(0)` nor an overflow of `w / (2ε)` occurs.
# For `h = w / 2 > ε ≥ floatmin`, the difference of the exponents is `n` or `n - 1`, so the loop
# runs at most once.
@inline function halving_count(w::T, ε::T) where {T}
    h = w / 2
    h ≤ ε && return 0
    n = exponent(h) - exponent(ε)
    while ldexp(ε, n) < h
        n += 1
    end
    return n
end

function itp_solve(f::F, a::T, b::T, m::ITP{T}, p, opt::Options{T}) where {F, T}
    # `abs`, so that the bracket `(0.0, -0.0)` has the width `0.0`
    w₀ = abs(b - a)
    fa = convert(T, f(a, p))
    fb = convert(T, f(b, p))
    isfinite(fa) || return a, interval_status(NONFINITE, 0, abs(fa), w₀)
    isfinite(fb) || return b, interval_status(NONFINITE, 0, abs(fb), w₀)
    ftol = max(opt.f_abstol, opt.f_reltol * max(abs(fa), abs(fb)))
    (abs(fa) ≤ ftol || abs(fb) ≤ ftol) && return end_point(SUCCESS, 0, a, fa, b, fb)
    # a bracket of zero width holds no root unless an end passed the residual test; `a == b`
    # also catches `(-0.0, 0.0)`, whose ends can differ in their sign bits
    (a == b || signbit(fa) == signbit(fb)) && return end_point(NOBRACKET, 0, a, fa, b, fb)
    opt.max_iterations == 0 && return end_point(MAXITERS, 0, a, fa, b, fb)
    ε = max(opt.x_abstol, opt.x_reltol * max(abs(a), abs(b)), floatmin(T))
    nmax = halving_count(w₀, ε) + Int(m.n0)
    n = 0
    while true
        # the width stop; after `nmax` interior points rounding can leave the bracket a few ulps
        # above `2ε`, and the count stops it there, so that `nmax` bounds the interior points
        (b - a ≤ 2ε || b ≤ nextfloat(a) || n ≥ nmax) &&
            return end_point(SUCCESS, n, a, fa, b, fb)
        n ≥ opt.max_iterations && return end_point(MAXITERS, n, a, fa, b, fb)
        w = b - a
        x½ = a + w / 2
        # interpolate: the regula falsi point a + w |fa| / (|fa| + |fb|), which no overflow of
        # `fa` or `fb` turns into `NaN`
        xf = a + w * inv(1 + abs(fb / fa))
        # truncate: towards the midpoint by δ = κ₁ (b - a)^κ₂ with κ₁ = κ̂₁ w₀^(1 - κ₂)
        δ = m.κ1 * w₀ * (w / w₀)^m.κ2
        σ = sign(x½ - xf)
        xt = δ ≤ abs(x½ - xf) ? xf + σ * δ : x½
        # project: into the interval of radius r about the midpoint
        r = ldexp(ε, nmax - n) - w / 2
        x = abs(xt - x½) ≤ r ? xt : x½ - σ * r
        # `a + w` can round above `b`, so the regula falsi point can lie on or past an end where
        # `δ` is below the spacing of the floats there; the midpoint then takes its place
        a < x < b || (x = x½)
        fx = convert(T, f(x, p))
        n += 1
        isfinite(fx) || return x, interval_status(NONFINITE, n, abs(fx), w)
        abs(fx) ≤ ftol && return x, interval_status(SUCCESS, n, abs(fx), w)
        if signbit(fx) == signbit(fa)
            a, fa = x, fx
        else
            b, fb = x, fx
        end
    end
end

# The end of the bracket `(a, b)` with the smaller `|f|`, the lower end on a tie, and its status.
@inline function end_point(code::ReturnCode, n::Integer, a::T, fa::T, b::T, fb::T) where {T}
    x, fx = abs(fa) ≤ abs(fb) ? (a, fa) : (b, fb)
    return x, interval_status(code, n, abs(fx), abs(b - a))
end
