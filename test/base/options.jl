using GeometricSolvers
using GeometricSolvers: converged, record, residual_converged, rnorm, step_converged
using StaticArrays: SVector, SMatrix
using Test

include("../helpers/matrix.jl")

@testset "Options(T) is Options{real(T)} and isbits" for T in ELTYPES
    R = real(T)
    opt = Options(T)
    @test opt isa Options{R}
    @test isbits(opt)
    @test opt.f_abstol === zero(R)
    @test opt.f_reltol === sqrt(eps(R))
    @test opt.x_abstol === zero(R)
    @test opt.x_reltol === 2 * eps(R)
    @test opt.min_iterations === Int32(0)
    @test opt.max_iterations === Int32(100)
    @test opt.max_stalls === Int32(2)
end

@testset "an integer or a rational element type is refused: $T" for T in (
    Int64, Int32, Bool, BigInt, Rational{Int}, Complex{Int}, Complex{Rational{Int}})
    @test_throws r"^ArgumentError: a solve takes an iterate of a floating-point type" Options(T)
    @test_throws r"^ArgumentError: a solve takes an iterate of a floating-point type" Options(
        T; f_reltol = 1e-3)
    @test_throws r"^ArgumentError: a solve takes an iterate of a floating-point type" GeometricSolvers.check_options(
        T, Options(Float64))
end

@testset "keywords are converted to R and Int32" begin
    opt = Options(Float32; f_abstol = 1e-6, f_reltol = 1 // 1000, max_iterations = 20)
    @test opt.f_abstol === 1.0f-6
    @test opt.f_reltol === 1.0f-3
    @test opt.max_iterations === Int32(20)
end

@testset "Options(Float32) has only Float32 fields" begin
    opt = Options(Float32; f_abstol = 1e-9, max_stalls = 5)
    @test opt isa Options{Float32}
    for name in (:f_abstol, :f_reltol, :x_abstol, :x_reltol)
        @test getfield(opt, name) isa Float32
    end
    @test all(
        T -> T === Float32 || T === Int32 || T === Bool ||
             T <: GeometricSolvers.StoppingNorm,
        fieldtypes(typeof(opt)))
    @test opt.f_abstol === 1.0f-9
    @test opt.max_stalls === Int32(5)
end

# The Float64 defaults, √eps(Float64) and 2 eps(Float64), are below eps(Float32): no `Options`
# converts to another `R`, and a solve raises an `ArgumentError` for options of another precision.
@testset "no Options converts to another R" begin
    @test_throws MethodError convert(Options{Float32}, Options(Float64))
    @test_throws MethodError convert(Options{Float64}, Options(Float32))
end

@testset "check_options accepts Options{real(T)} only: $T" for T in ELTYPES
    R = real(T)
    other = R === Float32 ? Float64 : Float32
    for opt in (Options(T), Options(T; f_reltol = 0, x_reltol = 0))
        @test GeometricSolvers.check_options(T, opt) === nothing
    end
    @test_throws ArgumentError GeometricSolvers.check_options(T, Options(other))
    @test_throws ArgumentError GeometricSolvers.check_options(T, Options(Complex{other}))
end

@testset "invalid values raise an ArgumentError" begin
    @test_throws ArgumentError Options(Float64; f_abstol = -1)
    @test_throws ArgumentError Options(Float64; f_reltol = NaN)
    @test_throws ArgumentError Options(Float64; x_abstol = -eps())
    @test_throws ArgumentError Options(Float64; x_reltol = -1)
    @test_throws ArgumentError Options(Float64; min_iterations = -1)
    @test_throws ArgumentError Options(Float64; min_iterations = 5, max_iterations = 4)
    @test_throws ArgumentError Options(Float64; max_stalls = 0)
end

# A minimal Newton loop over the stopping test. It runs the test where a solver loop runs it:
# once before the first step and once after each step.
function newton(F, J, x, opt::Options{R}) where {R}
    Fx = F(x)
    fnorm₀ = rnorm(Fx)
    st = SolverStatus{R}(MAXITERS, Int32(0), fnorm₀, zero(R), Int32(0), false)
    while !converged(opt, st, fnorm₀, rnorm(x)) && st.iterations < opt.max_iterations
        d = -(J(x) \ Fx)
        x = x + d
        Fx = F(x)
        st = record(st, StepInfo{R}(MAXITERS, rnorm(Fx), rnorm(d), Int32(0), false, false))
    end
    return x, st, converged(opt, st, fnorm₀, rnorm(x))
end

@testset "a start at the root returns after 0 iterations" begin
    F(x) = x .^ 2 .- 4
    J(x) = SMatrix{2, 2}(2x[1], 0, 0, 2x[2])
    x₀ = SVector(2.0, -2.0)
    x, st, ok = newton(F, J, x₀, Options(Float64))
    @test ok
    @test st.iterations == 0
    @test x === x₀
end

@testset "the default test converges when ‖J‖ ‖x‖ ≫ 1" begin
    # At the root x = (√π, √ℯ) · 1e10, eps ‖J‖ ‖x‖ ≈ 2e5: the attainable residual depends on the
    # scale of the problem (Tisseur 2001, Cor. 2.5), which the default test does not assume.
    c = SVector(π * 1e20, ℯ * 1e20)
    F(x) = x .^ 2 .- c
    J(x) = SMatrix{2, 2}(2x[1], 0, 0, 2x[2])
    x₀ = SVector(2.5e10, 2.5e10)
    x, st, ok = newton(F, J, x₀, Options(Float64))
    @test ok
    @test st.iterations < 20
    @test x ≈ sqrt.(c) rtol = 1e-8
    @test st.fnorm > 1                # the relative test, not a small absolute one, stopped it
end

@testset "a start at the limiting accuracy returns after 0 iterations through f_abstol" begin
    # The same problem, started one ulp from the rounded root. There ‖F‖ is at its floor but not
    # zero: x² moves by about 2x ulp(x) ≈ 1.4e5, more than one ulp of c (6.6e4).
    c = SVector(π * 1e20, ℯ * 1e20)
    F(x) = x .^ 2 .- c
    J(x) = SMatrix{2, 2}(2x[1], 0, 0, 2x[2])
    x₀ = nextfloat.(sqrt.(c))
    @test 0 < rnorm(F(x₀)) < 1e6
    # the relative test alone cannot see it, so Newton steps from it
    _, st, _ = newton(F, J, x₀, Options(Float64))
    @test st.iterations > 0
    # an f_abstol at the floor of F returns it unchanged
    x, st, ok = newton(F, J, x₀, Options(Float64; f_abstol = 1e6))
    @test ok
    @test st.iterations == 0
    @test x === x₀
end

@testset "min_iterations defers the test, and the step test waits for a step" begin
    opt = Options(Float64; min_iterations = 1)
    st₀ = SolverStatus{Float64}(MAXITERS, Int32(0), 0.0, 0.0, Int32(0), false)
    @test !converged(opt, st₀, 1.0, 1.0)
    @test converged(Options(Float64), st₀, 1.0, 1.0)
    # before the first step, a zero `stepnorm` means no step, not a converged one
    st₀ = SolverStatus{Float64}(MAXITERS, Int32(0), 1.0, 0.0, Int32(0), false)
    @test !converged(Options(Float64), st₀, 1.0, 1.0)
    # after a step, a zero `stepnorm` means no progress: the step test needs a nonzero step
    st₁ = SolverStatus{Float64}(MAXITERS, Int32(1), 1.0, 0.0, Int32(0), false)
    @test !converged(Options(Float64), st₁, 1.0, 1.0)
    st₁ = SolverStatus{Float64}(MAXITERS, Int32(1), 1.0, 1e-20, Int32(0), false)
    @test converged(Options(Float64), st₁, 1.0, 1.0)
end

# `converged` is the residual test or the step test, and each holds alone.
@testset "residual_converged and step_converged, and converged is their union" begin
    opt = Options(Float64)
    # a small residual and a large step: only the residual test holds
    st = SolverStatus{Float64}(MAXITERS, Int32(1), 1e-20, 1.0, Int32(0), false)
    @test residual_converged(opt, st, 1.0) && !step_converged(opt, st, 1.0)
    # a large residual and a tiny step: only the step test holds
    st = SolverStatus{Float64}(MAXITERS, Int32(1), 1.0, 1e-20, Int32(0), false)
    @test !residual_converged(opt, st, 1.0) && step_converged(opt, st, 1.0)
    # neither holds
    st = SolverStatus{Float64}(MAXITERS, Int32(1), 1.0, 1.0, Int32(0), false)
    @test !residual_converged(opt, st, 1.0) && !step_converged(opt, st, 1.0)
    @test !converged(opt, st, 1.0, 1.0)
    # min_iterations defers both
    opt₂ = Options(Float64; min_iterations = 2)
    st = SolverStatus{Float64}(MAXITERS, Int32(1), 1e-20, 1e-20, Int32(0), false)
    @test !residual_converged(opt₂, st, 1.0) && !step_converged(opt₂, st, 1.0)
    @test !converged(opt₂, st, 1.0, 1.0)
    # a zero step is no step, at any iteration
    st = SolverStatus{Float64}(MAXITERS, Int32(1), 1.0, 0.0, Int32(0), false)
    @test !step_converged(opt, st, 1.0)
end

# The stopping norm is a type parameter of `Options` and a field of no size, so `Options` stays
# `isbits` at the size of its other fields, 72 bytes in `Float64` and 40 in `Float32`.
@testset "the norm of Options(T; norm), $T" for T in ELTYPES
    R = real(T)
    opt = Options(T)
    opt_max = Options(T; norm = MaxNorm())
    @test opt.norm === L2Norm()
    @test opt_max.norm === MaxNorm()
    @test opt isa Options{R} && opt_max isa Options{R}
    @test typeof(opt) !== typeof(opt_max)
    @test isbits(opt) && isbits(opt_max)
    @test sizeof(opt) == sizeof(opt_max) == (R === Float32 ? 40 : 72)
    @test Options(T; norm = L2Norm()) === opt
    @test GeometricSolvers.check_options(T, opt_max) === nothing
end

@testset "the norm keyword takes a StoppingNorm only" begin
    @test_throws r"^TypeError: in keyword argument norm, expected GeometricSolvers\.StoppingNorm, got a value of type Int64$" Options(
        Float64; norm = 1)
    @test_throws r"^TypeError: in keyword argument norm, expected GeometricSolvers\.StoppingNorm, got a value of type Symbol$" Options(
        Float64; norm = :max)
    @test L2Norm() isa GeometricSolvers.StoppingNorm
    @test MaxNorm() isa GeometricSolvers.StoppingNorm
    @test Base.isexported(GeometricSolvers, :L2Norm)
    @test Base.isexported(GeometricSolvers, :MaxNorm)
    @test !Base.isexported(GeometricSolvers, :StoppingNorm)
end

@testset "the positional Options{R} constructors take the norm" begin
    o = Options(
        Float64; f_abstol = 1e-3, max_iterations = 7, g_tol = 1e-5, norm = MaxNorm())
    # seven arguments give `L2Norm()` and `g_tol = √eps(R)`
    o7 = Options{Float64}(o.f_abstol, o.f_reltol, o.x_abstol, o.x_reltol,
        o.min_iterations, o.max_iterations, o.max_stalls)
    @test o7.norm === L2Norm()
    @test o7.g_tol === sqrt(eps(Float64))
    # eight arguments give `L2Norm()`, and a ninth sets the norm
    o8 = Options{Float32}(o.f_abstol, o.f_reltol, o.x_abstol, o.x_reltol,
        o.min_iterations, o.max_iterations, o.max_stalls, o.g_tol)
    @test o8 isa Options{Float32}
    @test o8.norm === L2Norm()
    @test o8.g_tol === 1.0f-5
    o9 = Options{Float32}(o.f_abstol, o.f_reltol, o.x_abstol, o.x_reltol,
        o.min_iterations, o.max_iterations, o.max_stalls, o.g_tol, o.norm)
    @test o9.norm === MaxNorm()
    @test o9.f_abstol === 1.0f-3 && o9.max_iterations === Int32(7)
end

# An R1 solve of an eliminated problem rebuilds its inner options through the positional form
# inside a device kernel, so its check of `κ` raises the constant message, with no value in it.
@testset "the positional Options{R} refuses κ outside (0, 1) with a constant message" begin
    msg = ArgumentError("kappa must be finite and in (0, 1)")
    # `1 - 1e-9` lies in `(0, 1)` in Float64 and rounds to `1f0` in Float32
    for κ in (2.0f0, 1 - 1e-9, NaN32)
        @test_throws msg Options{Float32}(
            1.0f-3, 0.0f0, 0.0f0, 0.0f0, 0, 10, 2, 1.0f-3, L2Norm(), κ)
    end
end
