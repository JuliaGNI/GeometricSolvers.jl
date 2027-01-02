using ADTypes: AutoForwardDiff
using GeometricSolvers
using StaticArrays
using Test

include("../helpers/matrix.jl")

# The residual `f` where `inside(x)` holds, and `value * x` elsewhere, as the manual writes it: for a
# `Float64` value and an x in `Float32` the residual outside is in `Float64`.
struct Guarded{F, D, V}
    f::F
    inside::D
    value::V
end
(g::Guarded)(x, p) = g.inside(x) ? g.f(x) : g.value * x
(g::Guarded)(y, x, p) = (y .= g(x, p); y)

positive(x) = all(>(0), x)

# Residuals on x > 0 with the one root 1. The Newton step of each from a distant start ends at a
# negative x.
logs(x) = log.(x)
inverse(x) = 1 ./ x .- 1
inverse_square(x) = 1 ./ x .^ 2 .- 1
coupled(x) = log.(x) .+ (x .- 1) ./ 10

# The action whose gradient is log.(x). Outside it returns NaN times its argument, and the second
# form a constant NaN.
action(x, p) = sum(t -> t > 0 ? t * log(t) - t : NaN * t, x)
constant_action(x, p) = sum(t -> t > 0 ? t * log(t) - t : oftype(t, NaN), x)

newton(g; kw...) = Newton(; globalization = g, kw...)

# Whether a solve ended with SUCCESS at the root 1. The default stop is ‖F(x)‖ ≤ √eps ‖F(x₀)‖,
# and ‖F(x₀)‖ / |F′(1)| < 7 for each residual here, so the error is below 10 √eps.
function at_root(x, status)
    status.code == SUCCESS && all(t -> isapprox(t, 1; rtol = 10 * sqrt(eps(typeof(t)))), x)
end

@testset "Backtracking reaches the root behind the edge of the domain, $T" for T in REAL_ELTYPES
    for value in (NaN, Inf)
        # the edge lies between 0.6 and 4e-7 of the first Newton step
        for (f, x₀) in ((logs, 5), (logs, 1000), (inverse, 5.3), (inverse, 137),
            (inverse, 3.7e4), (inverse_square, 2.3e3))
            x, status = solve(NonlinearProblem(Guarded(f, positive, value)), T(x₀),
                newton(Backtracking()))
            @test at_root(x, status)
            @test x isa T
            @test status.iterations ≤ 30
        end
        for f in (logs, coupled)
            x, status = solve(NonlinearProblem(Guarded(f, positive, value)), T[5, 4, 6],
                newton(Backtracking()))
            @test at_root(x, status)
            @test x isa Vector{T}
        end
    end
    for g in (Backtracking(; expand = true), Backtracking(; nonmonotone = 0.5))
        x, status = solve(
            NonlinearProblem(Guarded(inverse, positive, NaN)), T(137), newton(g))
        @test at_root(x, status)
    end
end

@testset "a predicate inside the residual, $T" for T in REAL_ELTYPES
    # without its predicate this residual is finite outside, and has the root -1 there
    twin(x) = (x .- 1) .* (x .+ 1) ./ 4
    for g in (Backtracking(), StrongWolfe(), DogLeg())
        inside = Bool[]
        watch(x, Fx, status) = (push!(inside, positive(x)); false)
        x, status = solve(NonlinearProblem(Guarded(twin, positive, NaN)), T[0.2, 0.1, 0.3],
            newton(g); callback = watch)
        @test at_root(x, status)
        @test !isempty(inside) && all(inside)
    end
    # a scalar and an SVector, where the residual outside has the number type of `NaN * x`
    for g in (Backtracking(), StrongWolfe(), DogLeg())
        for (f, x₀) in ((logs, T(5)), (inverse, T(137)), (inverse_square, T(2.3e3)),
            (logs, SVector{3, T}(5, 4, 6)), (twin, SVector{3, T}(0.2, 0.1, 0.3)))
            x, status = solve(NonlinearProblem(Guarded(f, positive, NaN)), x₀, newton(g))
            @test at_root(x, status)
            @test x isa typeof(x₀)
        end
    end
    # LineFunction merit and slope keep the anchor's real type even where the trial returns `NaN * x`
    for x₀ in (T(5), SVector{3, T}(5, 4, 6))
        prob = NonlinearProblem(Guarded(logs, positive, NaN))
        lf = GeometricSolvers.LineFunction(
            prob, x₀, logs(x₀), -T(8) * one.(x₀), nothing, AutoForwardDiff())
        φ_out = @inferred GeometricSolvers.φ(lf, one(T))
        φ′_out = @inferred GeometricSolvers.φ′(lf, one(T))
        @test φ_out isa T && isnan(φ_out)
        @test φ′_out isa T && isnan(φ′_out)
    end
    for g in (Backtracking(), StrongWolfe(), DogLeg(), Steihaug())
        x, status = solve(StationarityProblem(action), T[5, 4, 6],
            newton(g; linsolve = MINRESQLP()))
        @test at_root(x, status)
    end
end

@testset "without a predicate a solve leaves the domain" begin
    # the root of x³ - 2x - 1/2 next to the start is negative
    cubic(y, x, p) = (y .= x .^ 3 .- 2 .* x .- 0.5; y)
    x, status = solve(NonlinearProblem(cubic), [0.1, 0.2, 0.3], newton(Backtracking()))
    @test status.code == SUCCESS
    @test any(<(0), x)
end

@testset "a start outside, and a constant NaN" begin
    for T in REAL_ELTYPES, g in (Backtracking(), StrongWolfe(), DogLeg()),
        value in (NaN, Inf),
        x₀ in (T(-5), SVector{3, T}(5, -4, 6), T[5, -4, 6])
        x, status = solve(
            NonlinearProblem(Guarded(logs, positive, value)), copy(x₀), newton(g))
        @test status.code == NONFINITE
        @test x == x₀
        @test x isa typeof(x₀)
        @test !isfinite(status.fnorm)
    end
    # the derivative of a constant NaN is zero, which the solve takes for a stationarity point
    x, status = solve(StationarityProblem(constant_action), [5.0, 4.0, 6.0],
        newton(StrongWolfe(); linsolve = MINRESQLP()))
    @test status.code == SUCCESS
    @test !positive(x)
end
