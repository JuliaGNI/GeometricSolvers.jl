# The bracketing scalar root finder: `IntervalNonlinearProblem`, `ITP` and `NOBRACKET`.
#
# Each testset names the edge of the root finder that it checks. The functions take `(x, p)`, as
# the residual of a `NonlinearProblem` does, and are written in the element type of `x`.

using Test

using GeometricSolvers
using GeometricSolvers: AbstractNonlinearProblem, NonlinearMethod

include("../helpers/matrix.jl")

# `solve` on the interval problem of `f`, with every option given by keyword.
itp(f, br, p = nothing; kw...) = solve(IntervalNonlinearProblem(f), br, ITP(), p; kw...)

# The functions of the accuracy and cost checks, each with its bracket.
const ACCURACY_CASES = (
    ("x³ − 2x − 5", (x, _) -> x^3 - 2x - 5, (2.0, 3.0)),
    ("x − 0.3 + 1e-3x²", (x, _) -> x - 0.3 + 1e-3x^2, (0.0, 1.0)),
    ("1e8(x − 0.37)", (x, _) -> 1e8 * (x - 0.37), (0.0, 1.0)),
    ("1e-8(x − 0.37)", (x, _) -> 1e-8 * (x - 0.37), (0.0, 1.0))
)

# The root find of a step of PGLRK: smooth, nearly linear in `λ`, bracketed by `±λmax`.
pglrk_model(r) = (x, _) -> 0.7 * (x - r) + 30 * (x - r)^2
const PGLRK_ROOTS = (1e-4, -7.3e-4, 1.9e-3, 3.3e-7)
const PGLRK_BRACKET = (-2e-3, 2e-3)

# A function that is flat to all orders at `0`, of the `exp(−1/x²)` kind, with its root near
# `0.25` where `exp(−1/x²) = 1e-8`.
flat(x, _) = (x == 0 ? -1e-8 : (x < 0 ? -1.0 : exp(-1 / x^2))) - 1e-8

# `ε` as the root finder takes it, by default from `x_abstol = 0` and `x_reltol = 2eps`.
function x_eps(a, b; x_abstol = 0.0, x_reltol = 2eps(typeof(float(a))))
    T = typeof(float(a))
    return max(T(x_abstol), T(x_reltol) * max(abs(a), abs(b)), floatmin(T))
end

# `n½ = ⌈log₂((b₀ − a₀)/(2ε))⌉`, computed here in `BigFloat`.
function n_half(a, b; kw...)
    ε = x_eps(a, b; kw...)
    b - a ≤ 2ε && return 0
    return ceil(Int, log2((big(b) - big(a)) / (2 * big(ε))))
end

# The width that a solve ends on at its width stop: `2ε`, and up to a few spacings of the floats
# at the ends of the first bracket above it, where the projected point rounds outside its radius
# and the count of `n½ + n₀` interior points stops the solve. The excess over `2ε` is at most
# 1.88 spacings in `Float32` and 1.33 in `Float64` over a sample of 20 000 random jumps each.
width_bound(a, b; kw...) = 2 * x_eps(a, b; kw...) + 4 * eps(max(abs(a), abs(b)))

@testset "exports and the types of the API" begin
    @test :IntervalNonlinearProblem in names(GeometricSolvers)
    @test :ITP in names(GeometricSolvers)
    @test :NOBRACKET in names(GeometricSolvers)
    @test !(IntervalNonlinearProblem <: AbstractNonlinearProblem)
    @test !(ITP <: NonlinearMethod)
    f(x, p) = x - p
    prob = IntervalNonlinearProblem(f)
    @test prob.f === f
    @test fieldnames(typeof(prob)) === (:f,)
    m = ITP()
    @test isbits(m)
    @test m.κ1 == 0.2 && m.κ2 == 2 && m.n0 == 1
    # `ITP` is adapted to the working precision, as the other methods are
    m32 = GeometricSolvers.Adapt.adapt(GeometricSolvers.ToReal{Float32}(), m)
    @test m32.κ1 isa Float32 && m32.κ2 isa Float32
    @test isbits(m32)
end

@testset "the return type is inferred in $T" for T in REAL_ELTYPES
    prob = IntervalNonlinearProblem((x, p) -> x^3 - 2x - p)
    opt = Options(T; f_abstol = 8eps(T), f_reltol = 0)
    @test (@inferred solve(prob, (T(2), T(3)), ITP(), T(5); options = opt)) isa
          Tuple{T, SolverStatus{T}}
    _, st = solve(prob, (T(2), T(3)), ITP(), T(5); options = opt)
    @test st.code === SUCCESS
end

# The scale of `f_abstol = 8eps·scale`: the larger value of `f` at the ends, so that the
# tolerance follows the magnitude of `f`. The PGLRK model runs at scale 1 too, the scale of
# PGLRK's own tolerance `max(|h₀|, 1)·8eps` for `|h₀| ≤ 1`.
end_scale(f, br) = max(abs(f(br[1], nothing)), abs(f(br[2], nothing)))
const PGLRK_CASES = Tuple(("PGLRK model, r = $r", pglrk_model(r), PGLRK_BRACKET)
for r in PGLRK_ROOTS)

@testset "the residual test holds at the returned point" begin
    for (name, f, br) in ACCURACY_CASES, scale in (end_scale(f, br),)

        tol = 8eps() * scale
        x, st = itp(f, br; f_abstol = tol, f_reltol = 0)
        @test st.code === SUCCESS
        @test abs(f(x, nothing)) ≤ tol
        @test st.fnorm == abs(f(x, nothing))
        @test br[1] ≤ x ≤ br[2]
    end
    for (name, f, br) in PGLRK_CASES, scale in (1.0, end_scale(f, br))

        tol = 8eps() * scale
        x, st = itp(f, br; f_abstol = tol, f_reltol = 0)
        @test st.code === SUCCESS
        @test abs(f(x, nothing)) ≤ tol
        @test st.fnorm == abs(f(x, nothing))
    end
end

@testset "the interior evaluations stay within n½ + n₀" begin
    n0 = ITP().n0
    for (name, f, br) in (ACCURACY_CASES..., PGLRK_CASES..., ("flat", flat, (-1.0, 4.0)))
        _, st = itp(f, br; f_abstol = 0, f_reltol = 0)
        @test st.code === SUCCESS
        @test st.iterations ≤ n_half(br...) + n0
        @test st.f_calls == st.iterations + 2
    end
    # a jump with unequal sides, where the interpolation lands far from the root at every step
    # and the projection alone keeps the count; this bound is sharp here
    for c in (0.1, 0.3, 0.7), (lo, hi) in ((-1e10, 1.0), (-1.0, 1.0), (-1.0, 1e10)),
        br in ((-1.0, 1.0), (0.0, 1.0), (-1.0, 4.0))
        _, st = itp((x, _) -> x < c ? lo : hi, br; f_abstol = 0, f_reltol = 0)
        @test st.code === SUCCESS
        @test st.iterations ≤ n_half(br...) + n0
        @test st.stepnorm ≤ width_bound(br...)
    end
    _, st = itp(flat, (-1.0, 4.0); f_abstol = 0, f_reltol = 0)
    @test st.stepnorm ≤ width_bound(-1.0, 4.0)
    # brackets where rounding leaves the bracket a few ulps above `2ε` after `n½ + n₀` interior
    # points; a width stop without the count takes one point more there
    for (c, lo, hi, br) in ((0.5805097055341872, -1.0, 1.0e10, (-3.7, 2.2)),
        (0.4199915187762102, -0.001, 100000.0, (0.1, 0.9)))
        _, st = itp((x, _) -> x < c ? lo : hi, br; f_abstol = 0, f_reltol = 0)
        @test st.code === SUCCESS
        @test st.iterations ≤ n_half(br...) + n0
        @test st.stepnorm ≤ width_bound(br...)
    end
    a, b, r = 23852.07587575642, 23857.218842667648, 23855.62735661439
    ε = 0.05142966911225814
    _, st = itp((x, _) -> (x - r)^3, (a, b); f_abstol = 0, f_reltol = 0, x_abstol = ε,
        x_reltol = 0, max_iterations = 1000)
    @test st.code === SUCCESS
    @test st.iterations ≤ n_half(a, b; x_abstol = ε, x_reltol = 0) + n0
    @test st.stepnorm ≤ width_bound(a, b; x_abstol = ε, x_reltol = 0)
    a32, b32, r32 = 0.03627412f0, 0.03627419f0, 0.036274165f0
    _, st = itp(
        (x, _) -> x < r32 ? -0.01f0 : 1.0f0, (a32, b32); f_abstol = 0, f_reltol = 0,
        max_iterations = 1000)
    @test st.code === SUCCESS
    @test st.iterations ≤ n_half(a32, b32) + n0
    @test st.stepnorm ≤ width_bound(a32, b32)
end

@testset "n0 sets the interior points above n½" begin
    # the projection bounds the flat function by `n½ + n0` for each `n0`; at the default the
    # bound is sharp, so a count that ignores `n0 = 0` takes one point more
    @test itp(flat, (-1.0, 4.0); f_abstol = 0, f_reltol = 0)[2].iterations ==
          n_half(-1.0, 4.0) + 1
    for n0 in (0, 3)
        _, st = solve(
            IntervalNonlinearProblem(flat), (-1.0, 4.0), ITP(n0 = n0); f_abstol = 0,
            f_reltol = 0)
        @test st.code === SUCCESS
        @test st.iterations ≤ n_half(-1.0, 4.0) + n0
        @test st.stepnorm ≤ width_bound(-1.0, 4.0)
    end
end

@testset "x_abstol sets the width stop" begin
    for x_abstol in (1e-3, 0.07)
        _, st = itp(
            (x, _) -> x < 1 / 3 ? -1.0 : 1.0, (0.0, 1.0); f_abstol = 0, f_reltol = 0,
            x_abstol, x_reltol = 0)
        @test st.code === SUCCESS
        @test st.iterations ≤ n_half(0.0, 1.0; x_abstol, x_reltol = 0) + ITP().n0
        @test st.stepnorm ≤ 2x_abstol
    end
end

@testset "κ2 sets the truncation, scaled by the first bracket" begin
    # `x − 0.1s` on `[0, s]`: the first point is `0.3s` (regula falsi `0.1s`, moved by
    # `δ = κ1 s = 0.2s` towards the midpoint), and the second, on `[0, 0.3s]`, is the regula falsi
    # point `0.1s` moved by `δ = 0.2s (0.3)^κ2`, or the midpoint `0.15s` where `δ ≥ 0.05s`
    second(κ2) = (δ = 0.2 * 0.3^κ2; δ < 0.05 ? 0.1 + δ : 0.15)
    for κ2 in (1.0, 1.5, 2.0), s in (1.0, 2.0)

        xs = Float64[]
        g(x, _) = (push!(xs, x); x - 0.1s)
        solve(
            IntervalNonlinearProblem(g), (0.0, s), ITP(κ2 = κ2); f_abstol = 0, f_reltol = 0,
            max_iterations = 2)
        @test length(xs) == 4
        @test isapprox(xs[3], 0.3s; rtol = 8eps())
        @test isapprox(xs[4], second(κ2) * s; rtol = 8eps())
    end
    # an interior SUCCESS after two points reports the width of the bracket of its step
    x, st = itp((x, _) -> x - 0.1, (0.0, 1.0); f_abstol = 0.0181, f_reltol = 0)
    @test st.code === SUCCESS
    @test st.iterations == 2
    @test isapprox(x, 0.118; rtol = 8eps())
    @test isapprox(st.stepnorm, 0.3; rtol = 8eps())
end

@testset "the PGLRK model takes at most 12 evaluations" begin
    for (name, f, br) in PGLRK_CASES, scale in (1.0, end_scale(f, br))

        _, st = itp(f, br; f_abstol = 8eps() * scale, f_reltol = 0)
        @test st.code === SUCCESS
        @test st.f_calls ≤ 12
    end
end

@testset "no sign change gives NOBRACKET" begin
    x, st = itp((x, _) -> x^2 + 1, (-1.0, 2.0))
    @test st.code === NOBRACKET
    @test st.iterations == 0
    @test st.f_calls == 2
    @test x == -1.0
    @test st.fnorm == 2
    @test st.stepnorm == 3
end

@testset "the sign test reads the sign bits, and a tie takes the lower end" begin
    x, st = itp((x, _) -> 1e-170, (0.0, 1.0); f_abstol = 0)
    @test st.code === NOBRACKET
    @test x == 0.0
    @test st.fnorm == 1e-170
end

@testset "a root at an end is found before the sign test" begin
    x, st = itp((x, _) -> x, (0.0, 1.0))
    @test st.code === SUCCESS
    @test st.iterations == 0
    @test st.f_calls == 2
    @test x === 0.0
    x, st = itp((x, _) -> zero(x), (1.0, 2.0))
    @test st.code === SUCCESS
    @test x == 1.0
    @test st.fnorm == 0
end

@testset "an end within the residual tolerance is a root" begin
    x, st = itp((x, _) -> x - 1e-12, (0.0, 1.0); f_abstol = 1e-10)
    @test st.code === SUCCESS
    @test st.iterations == 0
    @test x == 0.0
    # Both ends are positive, and the lower one passes the residual test: SUCCESS, not NOBRACKET.
    x, st = itp((x, _) -> x, (1e-12, 1.0); f_abstol = 1e-10)
    @test st.code === SUCCESS
    @test st.iterations == 0
    @test st.f_calls == 2
    @test x == 1e-12
    @test st.fnorm == 1e-12
end

@testset "a non-finite value at an end gives NONFINITE" begin
    x, st = itp((x, _) -> x < 0.5 ? NaN : x - 0.7, (0.0, 1.0))
    @test st.code === NONFINITE
    @test st.iterations == 0
    @test st.f_calls == 2
    @test x == 0.0
    @test isnan(st.fnorm)
    x, st = itp((x, _) -> x == 0 ? -Inf : x - 0.3, (0.0, 1.0))
    @test st.code === NONFINITE
    @test st.iterations == 0
    @test x == 0.0
    @test st.fnorm == Inf
    x, st = itp((x, _) -> x == 1 ? Inf : x - 0.3, (0.0, 1.0))
    @test st.code === NONFINITE
    @test x == 1.0
end

@testset "a non-finite value inside gives NONFINITE at that point" begin
    x, st = itp((x, _) -> abs(x - 0.5) < 0.2 ? NaN : x - 0.55, (0.0, 1.0))
    @test st.code === NONFINITE
    @test st.iterations == 1
    @test st.f_calls == 3
    @test abs(x - 0.5) < 0.2
    @test isnan(st.fnorm)
    @test st.stepnorm == 1
end

@testset "the residual test admits equality, at an end and inside" begin
    x, st = itp((x, _) -> x - 0.25, (0.0, 1.0); f_abstol = 0.25, f_reltol = 0)
    @test st.code === SUCCESS
    @test st.iterations == 0
    @test x == 0.0
    # the first interior point of `x − 0.55` on `[0, 1]` is the midpoint
    tol = abs(0.5 - 0.55)
    x, st = itp((x, _) -> x - 0.55, (0.0, 1.0); f_abstol = tol, f_reltol = 0)
    @test st.code === SUCCESS
    @test st.iterations == 1
    @test x == 0.5
    @test st.stepnorm == 1
end

@testset "every interior point lies inside the bracket, and none twice" begin
    # `f(b)` is far below `|f(a)|`, so the regula falsi point of a late bracket lies on `b` or
    # past it by rounding, where the truncation `δ` is below the spacing of the floats
    a, b, c = -704.7669708161244, 0.005774332936357412, 0.005774332359275092
    xs = Float64[]
    g(x, _) = (push!(xs, x); x < c ? -1.0 : 1e-200)
    x, st = itp(g, (a, b); f_abstol = 0, f_reltol = 0, x_abstol = 0, x_reltol = 0,
        max_iterations = 3000)
    @test st.code === SUCCESS
    @test all(y -> a < y < b, xs[3:end])
    @test allunique(xs)
    @test length(xs) == st.f_calls
    @test x == c
end

@testset "n½ counts exactly, also where (b − a)/(2ε) is a power of two" begin
    hc = GeometricSolvers.halving_count
    for (w, ε) in ((1.0, 0.5), (1.0, 0.25), (1.0, 0.3), (1.0, 2.0^-10), (3.0, 2.0^-10),
        (1.0, 1.0), (2.0, 1.0), (2.0, 0.999), (1.0e300, floatmin()), (
        floatmax(), floatmin()),
        (0.0, floatmin()), (1.5, 1.5 * 2.0^-20), (5.0, 8eps()))
        @test hc(w, ε) == (w ≤ 2ε ? 0 : ceil(Int, log2(big(w) / (2 * big(ε)))))
    end
    @test hc(1.0f0, 2.0f0^-10) == 9
end

@testset "a bracket of zero width" begin
    x, st = itp((x, _) -> x - 0.3, (0.3, 0.3))
    @test st.code === SUCCESS
    @test st.f_calls == 2
    @test x == 0.3
    @test st.stepnorm == 0
    x, st = itp((x, _) -> x - 0.7, (0.3, 0.3))
    @test st.code === NOBRACKET
    @test st.f_calls == 2
    @test st.iterations == 0
    # zero width and zero tolerances: `ε = floatmin`, and `n½ = 0` with no `log2(0)`
    x, st = itp((x, _) -> x - 0.7, (0.0, 0.0); x_abstol = 0, x_reltol = 0)
    @test st.code === NOBRACKET
    # the signed zeros: `a == b`, though `f` may differ in sign at the two ends; the width is
    # `0.0`, never `-0.0`
    sgn(x, _) = signbit(x) ? -1.0 : 1.0
    for br in ((-0.0, 0.0), (0.0, -0.0))
        x, st = itp(sgn, br)
        @test st.code === NOBRACKET
        @test st.iterations == 0
        @test st.f_calls == 2
        @test x === br[1]
        @test st.fnorm == 1
        @test st.stepnorm === 0.0
        x, st = itp((x, _) -> x, br)
        @test st.code === SUCCESS
        @test st.stepnorm === 0.0
        x, st = itp((x, _) -> inv(x), br)
        @test st.code === NONFINITE
        @test st.stepnorm === 0.0
    end
    # a wide bracket with `ε = floatmin`, where `(b₀ − a₀)/(2ε)` overflows: `n½` stays finite
    x, st = itp((x, _) -> x - 3, (-1e300, 1e300); f_abstol = 0, f_reltol = 0, x_abstol = 0,
        x_reltol = 0, max_iterations = 5000)
    @test st.code === SUCCESS
    @test x == 3
    @test st.iterations ≤ n_half(-1e300, 1e300; x_reltol = 0) + ITP().n0
end

@testset "the truncation keeps a steep function cheap" begin
    _, st = itp((x, _) -> x^9 - 1e-3, (-1.0, 1.0); f_abstol = 8eps(), f_reltol = 0)
    @test st.code === SUCCESS
    @test st.iterations ≤ 20
end

@testset "the projection bounds a flat function by n½ + n₀" begin
    _, st = itp(flat, (-1.0, 4.0); f_abstol = 0, f_reltol = 0)
    @test st.code === SUCCESS
    @test st.iterations ≤ n_half(-1.0, 4.0) + ITP().n0
end

@testset "the width stop at adjacent floats is SUCCESS" begin
    step(x, _) = x < 1 / 3 ? -1.0 : 1.0
    x, st = itp(step, (0.0, 1.0); f_abstol = 0, f_reltol = 0, x_abstol = 0, x_reltol = 0)
    @test st.code === SUCCESS
    @test stopping_test(st) === :residual
    # the final bracket is two adjacent floats around the jump; a tie takes its lower end
    @test x < 1 / 3 ≤ nextfloat(x)
    @test st.stepnorm == nextfloat(x) - x
    @test st.fnorm == 1
end

@testset "the relative residual test reads the larger end value" begin
    x, st = itp((x, _) -> x < 0 ? 1e-3x : 1e3x, (-1.0, 1.0); f_abstol = 0, f_reltol = 1e-5)
    @test st.code === SUCCESS
    @test st.iterations == 0
    @test x == -1.0
end

@testset "max_iterations" begin
    f(x, _) = x - 1 / 3
    x, st = itp(f, (0.0, 1.0); f_abstol = 0, f_reltol = 0, max_iterations = 2)
    @test st.code === MAXITERS
    @test st.iterations == 2
    @test st.f_calls == 4
    @test st.fnorm == abs(f(x, nothing))
    # `x − 2/3`: the points are the midpoint `0.5` and `2/3 + 0.05` (regula falsi on
    # `[0.5, 1]`, moved by `δ = 0.2 · 0.5²`); the final bracket has the smaller `|f|` at its
    # upper end, which the cap returns
    g(x, _) = x - 2 / 3
    x, st = itp(g, (0.0, 1.0); f_abstol = 0, f_reltol = 0, max_iterations = 2)
    @test st.code === MAXITERS
    @test st.iterations == 2
    @test isapprox(x, 2 / 3 + 0.05; rtol = 8eps())
    @test st.fnorm == abs(g(x, nothing))
    @test isapprox(st.stepnorm, 2 / 3 + 0.05 - 0.5; rtol = 8eps())
    x, st = itp(f, (0.0, 1.0); f_abstol = 0, f_reltol = 0, max_iterations = 0)
    @test st.code === MAXITERS
    @test st.iterations == 0
    @test st.f_calls == 2
    @test x == 0.0
    @test st.fnorm == abs(f(x, nothing))
    # the cap of 0 holds before the width stop, on a bracket that the width stop would end
    x, st = itp(f, (prevfloat(1 / 3), nextfloat(1 / 3)); f_abstol = 0, f_reltol = 0,
        max_iterations = 0)
    @test st.code === MAXITERS
    @test st.iterations == 0
    # the end tests run before the cap
    x, st = itp((x, _) -> x, (0.0, 1.0); max_iterations = 0)
    @test st.code === SUCCESS
    _, st = itp((x, _) -> x^2 + 1, (0.0, 1.0); max_iterations = 0)
    @test st.code === NOBRACKET
end

@testset "the parameters reach f" begin
    x, st = itp((x, p) -> x - p, (0.0, 1.0), 0.25)
    @test st.code === SUCCESS
    @test x ≈ 0.25
end

@testset "a Float32 solve stays in Float32" begin
    f(x, _) = x^3 - 2x - 5
    x, st = itp(f, (2.0f0, 3.0f0); options = Options(
        Float32; f_abstol = 16 * 8eps(Float32),
        f_reltol = 0))
    @test x isa Float32
    @test st isa SolverStatus{Float32}
    @test st.code === SUCCESS
    @test abs(f(x, nothing)) ≤ 16 * 8eps(Float32)
    @test_throws r"^ArgumentError: options are Options\{Float64\}, but the iterate has element type Float32" itp(
        f, (2.0f0, 3.0f0); options = Options(Float64))
end

@testset "the input guards" begin
    f(x, _) = x - 0.5
    @test_throws r"^ArgumentError: the bracket \(a, b\) needs a ≤ b" itp(f, (1.0, 0.0))
    @test_throws r"^ArgumentError: the bracket \(a, b\) needs finite ends" itp(f, (
        NaN, 1.0))
    @test_throws r"^ArgumentError: the bracket \(a, b\) needs finite ends" itp(f, (
        0.0, Inf))
    @test_throws r"^ArgumentError: the bracket \(a, b\) needs a finite width" itp(f, (
        -floatmax(), floatmax()))
    @test_throws r"^ArgumentError: ITP needs a finite κ1 > 0 in Float64" ITP(κ1 = 0)
    @test_throws r"^ArgumentError: ITP needs a finite κ1 > 0 in Float64" ITP(κ1 = NaN)
    @test_throws r"^ArgumentError: ITP needs a finite κ1 > 0 in Float64" ITP(κ1 = Inf)
    @test ITP(κ1 = 1e-50).κ1 == 1e-50
    # the guard reads κ1 in the working type: `1e-50` is `0` in `Float32`, `1e300` is `Inf`
    @test_throws r"^ArgumentError: ITP needs a finite κ1 > 0 in Float32" ITP{Float32}(
        1e-50, 2, 1)
    @test_throws r"^ArgumentError: ITP needs a finite κ1 > 0 in Float32" ITP{Float32}(
        1e300, 2, 1)
    @test_throws r"^ArgumentError: ITP needs a finite κ1 > 0 in Float32" solve(
        IntervalNonlinearProblem((x, _) -> x - 0.3f0), (0.0f0, 1.0f0), ITP(κ1 = 1e-50))
    @test_throws r"^ArgumentError: ITP needs 1 ≤ κ2 < 1 \+ φ" ITP(κ2 = 0.5)
    @test_throws r"^ArgumentError: ITP needs 1 ≤ κ2 < 1 \+ φ" ITP(κ2 = 1 +
                                                                       Base.MathConstants.golden)
    @test_throws r"^ArgumentError: ITP needs 0 ≤ n0" ITP(n0 = -1)
    @test_throws r"^ArgumentError: ITP needs 0 ≤ n0 ≤ typemax\(Int32\)" ITP(
        n0 = Int(typemax(Int32)) + 1)
    @test ITP(n0 = typemax(Int32)).n0 == typemax(Int32)
    # the edges of the parameter ranges are accepted
    @test ITP(κ2 = 1).κ2 == 1
    @test ITP(n0 = 0).n0 == 0
    @test itp(f, (0.0, 1.0); f_abstol = 0, f_reltol = 0)[2].code === SUCCESS
    _, st = solve(IntervalNonlinearProblem(f), (0.0, 1.0), ITP(κ2 = 1, n0 = 0))
    @test st.code === SUCCESS
    # a complex end has no method: CommonSolve's fallback `solve!(init(…))` finds no `init`
    @test_throws r"^MethodError: no method matching init\(::(GeometricSolvers\.)?IntervalNonlinearProblem\{.*\}, ::Tuple\{ComplexF64, Float64\}" itp(
        f, (0.0 + 0im, 1.0))
end

@testset "an exception of f propagates" begin
    @test_throws r"^DomainError with -1\.0" itp((x, _) -> sqrt(x), (-1.0, 1.0))
end

# The bytes of a warm call, measured behind a function barrier with concrete argument types.
allocations(f::F, a::A) where {F, A} = (f(a); @allocated f(a))

struct ShiftedCubic end
(::ShiftedCubic)(x, p) = x^3 - 2x - p

@testset "a warm solve allocates nothing in $T" for T in REAL_ELTYPES
    prob = IntervalNonlinearProblem(ShiftedCubic())
    opt = Options(T; f_abstol = 8eps(T), f_reltol = 0)
    run(br) = solve(prob, br, ITP(), T(5); options = opt)
    @test allocations(run, (T(2), T(3))) == 0
    @test allocations(collect, (T(2), T(3))) > 0
end

@testset "the bracket is promoted to one float type" begin
    x, _ = itp((x, _) -> x - 0.5, (0, 1))
    @test x isa Float64
    x, st = itp((x, _) -> x - 0.5f0, (0, 1.0f0))
    @test x isa Float32
    @test st isa SolverStatus{Float32}
end

@testset "the status's other fields are the defaults" begin
    _, st = itp((x, _) -> x - 1 / 3, (0.0, 1.0))
    @test st.step_failures == 0
    @test !st.promoted
    @test !st.stationary
    @test st.jvp_calls == 0
    @test st.rank == -1
    @test isnan(st.nullnorm) && isnan(st.gradratio) && isnan(st.rate)
    @test !st.contracted && !st.reused
    @test stopping_test(st) === :residual
end
