using GeometricSolvers
using GeometricSolvers: linesearch, φ, φ′, φφ′, ExactStep, InexactStep, MeasuredSlope,
                        LineSearchResult, ToReal, roundoff, smallest_step,
                        sufficient_decrease, classify, floor_code,
                        backtrack_step, zoom_step
using JET: JET
using JLArrays: JLArray
using KernelAbstractions: KernelAbstractions, @kernel, @index, @Const
using LinearAlgebra: I, dot, norm
using Random: Random
using Test

include("../helpers/matrix.jl")
include("../helpers/linefunctions.jl")
include("../helpers/jet.jl")

const adapt = GeometricSolvers.Adapt.adapt
inR(R, m) = adapt(ToReal{R}(), m)

const EXPAND = Backtracking(; expand = true)
const APPROXIMATE = StrongWolfe(; approximate = true)
const NONMONOTONE = Backtracking(; nonmonotone = 0.85)
const EXPAND_NONMONOTONE = Backtracking(; expand = true, nonmonotone = 0.85)
const SEARCHES = (Backtracking(), Bisection(), StrongWolfe(), EXPAND, APPROXIMATE,
    NONMONOTONE, EXPAND_NONMONOTONE)
const METHODS = (Static(), SEARCHES...)
const STEPS = (ExactStep(), MeasuredSlope(), InexactStep(0.1))

# Run `m` in precision `R` along `lf` from the trial step `α`. The anchor merit `φ₀` is the
# caller's, computed outside any `Watched` wrapper, as a solver would have it.
function search(m, lf, R; step = MeasuredSlope(), α = 1, αmax = Inf)
    linesearch(inR(R, m), lf, inR(R, step), φ(bare(lf), zero(R)), R(α), R(αmax))
end

# `search` on the merit f and its slope d, both multiplied by the constant c.
function scaled(m, f, d, R, c; kwargs...)
    search(m, Line(α -> R(c) * f(α), α -> R(c) * d(α)), R; kwargs...)
end

function strong_wolfe(lf, α, φ₀, d₀, c₁, c₂)
    φ(lf, α) - φ₀ ≤ c₁ * α * d₀ &&
        abs(φ′(lf, α)) ≤ c₂ * abs(d₀)
end

# The most evaluations a method can spend, from the structure of its loop: the slope at the
# anchor, at most two per trip, and the merit at the step of Bisection.
max_evaluations(::Static) = 0
max_evaluations(m::Backtracking) = 1 + m.maxiter
max_evaluations(m::Bisection) = 1 + m.maxiter + 1
max_evaluations(m::StrongWolfe) = 1 + 2m.maxiter

# The code agrees with the merit at the step: a finite decrease by more than τ for SUCCESS, a
# change within τ for STALLED. A SUCCESS of the approximate test allows a rise by τ. Static
# evaluates nothing and carries φ = NaN, and so does a search that stops at its anchor.
function agrees(m, r, φ₀)
    τ = roundoff(φ₀)
    m isa Static && r.code == SUCCESS && return isnan(r.φ)
    m isa StrongWolfe && m.approximate && r.code == SUCCESS &&
        return isfinite(r.φ) && r.φ - φ₀ ≤ τ
    r.code == SUCCESS && return isfinite(r.φ) && r.φ - φ₀ < -τ
    r.code == STALLED && return isnan(r.φ) || abs(r.φ - φ₀) ≤ τ
    true
end

@testset "the methods are isbits and convert with ToReal" begin
    for m in METHODS, R in REAL_ELTYPES

        mR = inR(R, m)
        @test isbits(mR)
        @test all(f -> !(getfield(mR, f) isa AbstractFloat) || getfield(mR, f) isa R,
            fieldnames(typeof(mR)))
    end
    @test Static().α === 1.0
    @test Static(0.8).α === 0.8
    @test inR(Float32, Backtracking()).maxiter === Int32(100)
    @test isbits(LineSearchResult{Float32}(1.0f0, 0.0f0, SUCCESS, Int32(1)))
    @test isbitstype(InexactStep{Float32})
    # a step kind converts too, so that no Float64 reaches a Float32 kernel
    @test inR(Float32, InexactStep(0.1)) === InexactStep(0.1f0)
    @test inR(Float32, -0.5) === -0.5f0
    # the options survive a change of the precision and a rebuild by `Adapt`
    for R in REAL_ELTYPES, option in (false, true)

        @test inR(R, Backtracking(; expand = option)) ===
              Backtracking{R, option}(1e-4, 0.5, 100)
        @test adapt(Array, Backtracking(; expand = option)).expand === option
        @test inR(R, StrongWolfe(; approximate = option)) ===
              StrongWolfe{R, option}(1e-4, 0.9, 65536, 100)
        @test adapt(Array, StrongWolfe(; approximate = option)).approximate === option
    end
end

@testset "the options are off by default and are type parameters" begin
    @test Backtracking() isa Backtracking{Float64, false}
    @test EXPAND isa Backtracking{Float64, true}
    @test StrongWolfe() isa StrongWolfe{Float64, false}
    @test APPROXIMATE isa StrongWolfe{Float64, true}
    @test EXPAND.expand === true
    @test APPROXIMATE.approximate === true
    @test propertynames(EXPAND) == (:c₁, :p, :expand, :nonmonotone, :maxiter)
    @test propertynames(APPROXIMATE) == (:c₁, :c₂, :αmax, :approximate, :maxiter)
    # a constant option beside run-time values of the other keywords is inferred
    @test (@inferred (c -> Backtracking(; c₁ = c))(0.1)).c₁ === 0.1
    @test (@inferred (c -> Backtracking(; c₁ = c, expand = true))(0.1)).expand
    @test (@inferred ((c, n) -> StrongWolfe(; c₁ = c, maxiter = n))(1e-4, 100)) ===
          StrongWolfe()
    @test (@inferred ((c, n) -> StrongWolfe(; c₁ = c, approximate = true, maxiter = n))(
        1e-4, 100)) === APPROXIMATE
    @test Backtracking().expand === false
    @test Backtracking(1e-4, 0.5, 100) === Backtracking()
    @test Backtracking{Float32}(1e-4, 0.5, 100) === inR(Float32, Backtracking())
    @test Backtracking{Float64, true}(1e-4, 0.5, 100) === EXPAND
    @test fieldnames(Backtracking) == (:c₁, :p, :nonmonotone, :maxiter)
    @test StrongWolfe().approximate === false
    @test StrongWolfe(1e-4, 0.9, 65536.0, 100) === StrongWolfe()
    @test StrongWolfe{Float32}(1e-4, 0.9, 65536, 100) === inR(Float32, StrongWolfe())
    @test StrongWolfe{Float64, true}(1e-4, 0.9, 65536.0, 100) === APPROXIMATE
    @test fieldnames(StrongWolfe) == (:c₁, :c₂, :αmax, :maxiter)
    # an option is a `Bool`
    @test_throws r"^TypeError: non-boolean" Backtracking(; expand = 1)
    @test_throws r"^TypeError: non-boolean" StrongWolfe(; approximate = 1)
    for E in (1, :on, nothing, Bool)
        @test_throws r"^ArgumentError: Backtracking type parameter E must be a Bool" begin
            Backtracking{Float64, E}(1e-4, 0.5, 100)
        end
        @test_throws r"^ArgumentError: StrongWolfe type parameter A must be a Bool" begin
            StrongWolfe{Float64, E}(1e-4, 0.9, 1.0, 100)
        end
    end
end

@testset "Backtracking() is monotone by default" begin
    @test Backtracking().nonmonotone === 0.0
    @test Backtracking() isa Backtracking{Float64, false, false}
    @test Backtracking() === Backtracking(; nonmonotone = 0) ===
          Backtracking(; nonmonotone = 0.0) === Backtracking(; nonmonotone = false)
    @test EXPAND isa Backtracking{Float64, true, false}
    for R in REAL_ELTYPES,
        m in (Backtracking(1e-4, 0.5, 100),
            Backtracking{R}(1e-4, 0.5, 100), Backtracking{R, false}(1e-4, 0.5, 100),
            Backtracking{R, true}(1e-4, 0.5, 100))

        @test iszero(m.nonmonotone)
        @test typeof(m).parameters[3] === false
    end
end

@testset "nonmonotone is a number of the working type and a type parameter" begin
    @test NONMONOTONE isa Backtracking{Float64, false, true}
    @test EXPAND_NONMONOTONE isa Backtracking{Float64, true, true}
    @test NONMONOTONE.nonmonotone === 0.85
    @test isbits(NONMONOTONE) && isconcretetype(typeof(NONMONOTONE))
    # a literal value beside run-time values of the other keywords is inferred
    @test (@inferred (c -> Backtracking(; c₁ = c, nonmonotone = 0.0))(1e-4)) ===
          Backtracking()
    @test (@inferred (c -> Backtracking(; c₁ = c, nonmonotone = 0.85))(1e-4)) ===
          NONMONOTONE
    @test (@inferred (c -> Backtracking(; c₁ = c, expand = true, nonmonotone = 0.85))(
        1e-4)) === EXPAND_NONMONOTONE
    # the real type is promoted over the three numbers
    single = Backtracking(; c₁ = 1.0f-4, p = 0.5f0, nonmonotone = 0.85f0)
    @test single isa Backtracking{Float32, false, true}
    @test single.nonmonotone === 0.85f0
    @test Backtracking(; c₁ = 1.0f-4, p = 0.5f0) isa Backtracking{Float32, false, false}
    @test Backtracking(; c₁ = 1.0f-4, p = 0.5f0, nonmonotone = 0.85).nonmonotone === 0.85
end

@testset "nonmonotone is in [0, 1), in the working type" begin
    refused = r"^ArgumentError: Backtracking needs 0 ≤ nonmonotone < 1"
    for η in (-0.1, 1.0, 1.5, NaN, Inf, -Inf, 1, true, -1), expand in (false, true)

        @test_throws refused Backtracking(; nonmonotone = η, expand)
    end
    @test Backtracking(; nonmonotone = prevfloat(1.0)).nonmonotone === prevfloat(1.0)
    # a value that rounds to 1 in the working type, and a negative one that rounds to zero
    @test_throws refused Backtracking{Float32, false, true}(1e-4, 0.5, prevfloat(1.0), 100)
    @test_throws refused Backtracking{Float32, false, true}(1e-4, 0.5, -1e-60, 100)
    for N in (1, :on, nothing, Bool)
        @test_throws r"^ArgumentError: Backtracking type parameter N must be a Bool" begin
            Backtracking{Float64, false, N}(1e-4, 0.5, 0.85, 100)
        end
    end
    # a monotone type does not hold a value that it would ignore
    @test_throws r"^ArgumentError: Backtracking with N = false needs nonmonotone = 0" begin
        Backtracking{Float64, false, false}(1e-4, 0.5, 0.85, 100)
    end
end

@testset "Adapt keeps nonmonotone, $R" for R in REAL_ELTYPES
    for expand in (false, true), η in (0.0, 0.85)

        m = Backtracking(; expand, nonmonotone = η)
        mR = inR(R, m)
        @test mR isa Backtracking{R, expand, η > 0}
        @test mR.nonmonotone === R(η)
        @test (mR.c₁, mR.p, mR.maxiter) === (R(1e-4), R(0.5), Int32(100))
        @test adapt(Array, m) === m
    end
    near = Backtracking(; nonmonotone = prevfloat(1.0))
    if R === Float32
        @test_throws r"^ArgumentError: Backtracking needs 0 ≤ nonmonotone < 1" inR(R, near)
    else
        @test inR(R, near) === near
    end
    # a value that rounds to zero keeps the type
    @test inR(R, Backtracking(; nonmonotone = 1e-60)) isa Backtracking{R, false, true}
end

# `linesearch` with a reference merit, in precision `R`.
function referenced(m, lf, R, φ_ref; step = MeasuredSlope(), α = 1, αmax = Inf)
    linesearch(inR(R, m), lf, inR(R, step), φ(bare(lf), zero(R)), R(α), R(αmax), R(φ_ref))
end

@testset "a reference merit admits a controlled rise, $R" for R in REAL_ELTYPES
    # φ(0) = 1, φ′(0) = -2, and φ(1) = 1.5
    rising = Line(α -> 1 - 2α + R(2.5) * α^2, α -> -2 + 5α)
    for m in (Backtracking(), NONMONOTONE, EXPAND, EXPAND_NONMONOTONE),
        step in (ExactStep(), MeasuredSlope(), InexactStep(0.1), -2.0), c in (3e-8, 1, 3e8)
        lf = Line(α -> R(c) * rising.f(α), α -> R(c) * rising.d(α))
        step = step isa Real ? step * c : step
        w = Watched(lf, R)
        r = referenced(m, w, R, 2c; step)
        @test r === LineSearchResult{R}(1, R(c) * R(1.5), SUCCESS, length(w.atφ′) + 1)
        @test w.atφ == [1]
        @test w.atφ′ == (step isa MeasuredSlope ? [0] : [])
        # the same trial is refused against φ(0), and against a reference below it
        r₀ = search(m, lf, R; step)
        @test r₀.α < 1 && r₀.code == SUCCESS
        @test referenced(m, lf, R, 1.4c; step).α < 1
    end
    # the demand is taken from the reference: 1.5 against 1.5 + c₁ φ′(0) fails, and against
    # a reference that is higher by twice the demand it passes
    m = Backtracking(; c₁ = 0.01)
    @test referenced(m, rising, R, 1.5).α < 1
    @test referenced(m, rising, R, 1.51).α < 1
    @test referenced(m, rising, R, 1.54).α == 1
    # Eisenstat and Walker's factor multiplies the reference: ((1 - 0.9c₁)² - 1) φ_ref is
    # -0.0269 at 1.5, so 1.52 is too low and 1.54 is not
    @test referenced(m, rising, R, 1.52; step = InexactStep(0.1)).α < 1
    @test referenced(m, rising, R, 1.54; step = InexactStep(0.1)).α == 1
    # with a reference of 10⁴ the demand is -179, so 9900 fails, where the factor on φ(0) = 1
    # demands -0.018
    cliff = Line(α -> α > R(0.5) ? R(9900) : 1 - α, α -> -one(R))
    @test referenced(m, cliff, R, 1e4; step = InexactStep(0.1)).α < 1
end

@testset "an accepted step is classified against the reference, $R" for R in REAL_ELTYPES
    φ_ref = R(2)
    τ = roundoff(φ_ref)
    for (φ₁, code) in ((φ_ref - 2τ, SUCCESS), (φ_ref - τ / 2, STALLED), (
        φ_ref - τ, STALLED))
        # the demand c₁ φ′(0) = -10⁻²⁰ is below τ in magnitude
        lf = Line(α -> α > 0 ? φ₁ : one(R), α -> -one(R))
        r = referenced(Backtracking(; c₁ = 1e-20), lf, R, φ_ref)
        @test (r.α, r.φ, r.code) === (one(R), φ₁, code)
    end
    # the step floor of a high reference is that of φ(0), so the trial step is not raised
    lf = Line(α -> (α - 1)^2, α -> 2 * (α - 1))
    r = referenced(Backtracking(), lf, R, 1 / eps(R)^2; α = 0.5)
    @test r.α == R(0.5)
    # at the step floor, a merit above the reference is a failure and one within its
    # round-off is at the floor of the merit
    for (φ₁, code) in ((R(3), LINESEARCH_FAILED), (φ_ref + τ / 2, STALLED))
        lf = Line(α -> α > 0 ? φ₁ : one(R), α -> -one(R))
        r = referenced(Backtracking(), lf, R, φ_ref)
        @test (r.φ, r.code) === (φ₁, code)
        @test r.α == smallest_step(-one(R), roundoff(one(R)))
    end
end

@testset "the interpolation model goes through φ(0), not the reference, $R" for R in REAL_ELTYPES
    # the quadratic model through φ(0) = 1, φ′(0) = -2 and φ(1) = 4 has its minimiser at
    # 1 / 5, which is where the second trial goes; through the reference 2 it is at 1 / 4
    lf = Line(α -> 1 - 2α + 5α^2, α -> -2 + 10α)
    w = Watched(lf, R)
    r = referenced(NONMONOTONE, w, R, 2)
    @test r.code == SUCCESS
    @test w.atφ ≈ [1, R(0.2)] rtol = 8eps(R)
    # so does the model that lengthens a step: that of (α - 3)² reaches 3, and a rise is
    # not lengthened
    w = Watched(Line(α -> (α - 3)^2, α -> 2 * (α - 3)), R)
    @test referenced(EXPAND_NONMONOTONE, w, R, 20).α ≈ 3 rtol = 16eps(R)
    @test length(w.atφ) == 2
    # a longer trial is taken only where it is below the first one: 0.5 is below the
    # reference and above the merit 0 of the first trial
    w = Watched(Line(α -> α ≤ 2 ? 1 - α : R(0.5), α -> -one(R)), R)
    @test referenced(EXPAND_NONMONOTONE, w, R, 2).α == 1
    @test w.atφ == [1, 10]
    # and the acceptance test of a longer trial reads the reference: -1 at α = 10 is refused
    # against φ(0) = 1 with c₁ = 0.4 and accepted against 4
    lf = Line(α -> α ≤ 2 ? 1 - α : -one(R), α -> -one(R))
    @test referenced(Backtracking(; c₁ = 0.4, expand = true), lf, R, 1).α == 1
    @test referenced(Backtracking(; c₁ = 0.4, expand = true), lf, R, 4).α == 10
end

@testset "hostile reference merits, $R" for R in REAL_ELTYPES
    lf = Line(α -> 1 - 2α + 5α^2, α -> -2 + 10α)
    for m in (Backtracking(), NONMONOTONE, EXPAND, EXPAND_NONMONOTONE),
        step in (STEPS..., -2.0)
        # a non-finite reference is a caller error: nothing is evaluated
        for φ_ref in (NaN, Inf, -Inf),
            (α, αmax, α₁) in ((1, Inf, 1), (4, 0.5, 0.5), (-1, Inf, 1))

            w = Watched(lf, R)
            r = referenced(m, w, R, φ_ref; step, α, αmax)
            @test r === LineSearchResult{R}(α₁, r.φ, NONFINITE, 0)
            @test isnan(r.φ)
            @test evaluated(w) == 0
        end
        # a reference at or below φ(0) gives the monotone search
        for φ_ref in (1, prevfloat(one(R)), 0.5, 0, -3, -floatmax(R))
            @test referenced(m, lf, R, φ_ref; step) === search(m, lf, R; step)
        end
        # the largest reference accepts any finite merit below it
        @test referenced(m, lf, R, floatmax(R); step).α == 1
        # an anchor that is not finite is reported as without a reference
        for φ₀ in (R(NaN), R(Inf))
            bad = Line(α -> φ₀, α -> -one(R))
            @test isequal(referenced(m, bad, R, φ₀; step), search(m, bad, R; step))
            r = search(m, bad, R; step)
            @test (r.code, r.evaluations) == (NONFINITE, step isa MeasuredSlope ? 1 : 0)
            @test referenced(m, bad, R, 1; step).code == NONFINITE
        end
        # the checks of the ceiling come first
        r = referenced(m, lf, R, NaN; step, αmax = -1)
        @test (r.code, r.evaluations) == (LINESEARCH_FAILED, 0)
    end
    # the other searches do not read the reference
    for m in (Static(), Static(0.8), Bisection(), StrongWolfe(), APPROXIMATE),
        step in (STEPS..., -2.0), φ_ref in (NaN, Inf, -Inf, 0.5, 1, 2)
        @test isequal(referenced(m, lf, R, φ_ref; step), search(m, lf, R; step))
    end
    # a residual line function returns the residual of its anchor with a non-finite reference
    prob = NonlinearProblem((x, p) -> x)
    ray = GeometricSolvers.LineFunction(prob, R(2), R(2), R(-2), nothing, nothing)
    r = linesearch(inR(R, NONMONOTONE), ray, ExactStep(), R(4), one(R), R(Inf), R(NaN))
    @test (r.residual, r.code, r.evaluations) === (R(2), NONFINITE, Int32(0))
end

@testset "the evaluations with a reference do not depend on the scale, $R" for R in REAL_ELTYPES
    for m in (NONMONOTONE, EXPAND_NONMONOTONE),
        step in (ExactStep(), MeasuredSlope(),
            InexactStep(0.1)), k in (2.5, 5, 1000)
        counts = map((1, 3e-8, 3e8)) do c
            lf = Line(α -> R(c) * (1 - 2α + R(k) * α^2), α -> R(c) * (-2 + 2R(k) * α))
            w = Watched(lf, R)
            r = referenced(m, w, R, 2c; step)
            @test r.code == SUCCESS
            length(w.atφ)
        end
        @test allequal(counts)
        # the reference 2 admits the first trial on the first line only
        @test (first(counts) == 1) == (k == 2.5)
    end
end

@testset "a search with a reference is inferred and allocation-free, $R" for R in REAL_ELTYPES
    lf = MoreThuente(R, 1)
    φ₀ = φ(lf, zero(R))
    for m in METHODS, step in (STEPS..., -0.5)

        ls, stepr = inR(R, m), inR(R, step)
        r = @inferred linesearch(ls, lf, stepr, φ₀, one(R), R(Inf), φ₀ + one(R))
        @test r isa LineSearchResult{R, Nothing}
        @test min_allocated(linesearch, ls, lf, stepr, φ₀, one(R), R(Inf), φ₀ + one(R)) == 0
    end
end

@testset "the names for a caller with its own line function are public" begin
    for name in (:linesearch, :LineSearchResult, :φ, :φ′, :φφ′)
        @test Base.ispublic(GeometricSolvers, name)
        @test !Base.isexported(GeometricSolvers, name)
        @test Base.Docs.hasdoc(GeometricSolvers, name)
    end
end

@testset "a combined evaluation keeps the path of StrongWolfe" begin
    for R in REAL_ELTYPES, kind in 1:6, α in MT_STEPS, approximate in (false, true)
        lf = MoreThuente(R, kind)
        m = StrongWolfe(; c₂ = MT_C[kind][2], approximate)
        w, c = Watched(lf, R), Combined(lf, R)
        r, rc = search(m, w, R; α), search(m, c, R; α)
        @test (rc.α, rc.φ, rc.code) === (r.α, r.φ, r.code)
        @test c.atφφ′ == w.atφ                          # one φφ′ per trial, at the same steps
        @test isempty(c.watched.atφ)
        @test c.watched.atφ′ == [zero(R)]
        @test rc.evaluations == 2 * length(c.atφφ′) + 1
    end
    for R in REAL_ELTYPES
        # the default gives the merit and no slope
        @test φφ′(MoreThuente(R, 1), one(R)) === (φ(MoreThuente(R, 1), one(R)), nothing)
        # the other searches do not call φφ′
        for m in (Backtracking(), Bisection())
            c = Combined(MoreThuente(R, 1), R)
            w = Watched(MoreThuente(R, 1), R)
            @test search(m, c, R; α = 10) === search(m, w, R; α = 10)
            @test isempty(c.atφφ′)
        end
    end
end

@testset "constructors check their parameters on the host" begin
    for α in (0.0, -1.0, NaN, Inf)
        @test_throws ArgumentError Static(α)
    end
    @test_throws ArgumentError Backtracking(; p = 1.5)
    @test_throws ArgumentError Backtracking(; p = 0.0)
    @test_throws ArgumentError Backtracking(; c₁ = -1e-4)
    @test_throws ArgumentError Backtracking(; c₁ = 1.0)
    @test_throws ArgumentError Backtracking(; maxiter = 0)
    @test_throws ArgumentError StrongWolfe(; c₁ = 0.9, c₂ = 0.1)
    @test_throws ArgumentError StrongWolfe(; c₂ = 1.0)
    @test_throws ArgumentError StrongWolfe(; αmax = -1.0)
    @test_throws ArgumentError StrongWolfe(; αmax = NaN)
    @test_throws ArgumentError Bisection(; αmax = 0.0)
    @test_throws ArgumentError Bisection(; maxiter = -1)
    # the cap is an Int32
    for M in (Backtracking, Bisection, StrongWolfe)
        @test_throws ArgumentError M(; maxiter = 2^40)
        @test M(; maxiter = typemax(Int32)).maxiter === typemax(Int32)
    end
    @test Bisection(; αmax = Inf).αmax == Inf
end

# The contracts of the `LineSearch` docstring, for every method, step kind and precision, on the
# pathological anchors of the `SimpleSolvers` contract test.
@testset "contracts 1-4 and 6 hold for every method on every pathological line" begin
    for R in REAL_ELTYPES
        o = one(R)
        pathological = (
            Line(α -> R(NaN), α -> R(NaN)),                         # NaN merit
            Line(α -> o - α, α -> R(NaN)),                          # NaN derivative
            Line(α -> R(Inf), α -> -o),                             # Inf merit
            Line(α -> α + o, α -> o),                               # ascent anchor
            Line(α -> -o, α -> zero(R)),                            # stationary anchor
            Line(α -> α > 0 ? nextfloat(o) : o, α -> -2o),          # flat to round-off
            Line(α -> (α + o)^2, α -> 2 * (α + o)),                 # minimiser at α < 0
            Line(α -> o + α, α -> -2o),                             # slope contradicts values
            Line(α -> α > 0 ? R(NaN) : o, α -> -2o),                # NaN beyond the anchor
            Line(α -> nextfloat(zero(R)) + α, α -> -2nextfloat(zero(R))),  # subnormal anchor, rises
            Line(α -> α > 0 ? zero(R) : nextfloat(zero(R)), α -> -2nextfloat(zero(R))), # subnormal, falls
            Line(α -> o + α, α -> α < R(0.5) ? -2o : 2o),           # φ′ turns where φ rises
            Line(α -> α > 0 ? R(-Inf) : o, α -> -2o),               # -Inf beyond α = 0
            Line(α -> α > R(0.3) ? R(-Inf) : (α - o)^2, α -> 2 * (α - o)),  # -Inf beyond 0.3
            Line(α -> α > R(0.5) ? R(Inf) : (α - o)^2, α -> 2 * (α - o)),   # Inf beyond 0.5
            Line(α -> α > 2 ? R(NaN) : (α - 4)^2, α -> 2 * (α - 4)),        # NaN beyond 2
            Line(α -> α > 0 ? o + α : o, α -> α > 0 ? o : -o),      # minimum at α = 0⁺
            Line(α -> 2 - sin(3α), α -> -3cos(3α)),                 # not convex
            Line(α -> o - α, α -> -o),                              # falls forever
            Line(α -> (α - R(0.7))^2, α -> 2 * (α - R(0.7)))        # healthy
        )
        for m in (METHODS..., Bisection(; αmax = Inf), StrongWolfe(; αmax = Inf),
                StrongWolfe(; αmax = Inf, approximate = true)),
            step in (STEPS..., -2.0), lf in pathological,
            αmax in (Inf, 0.5, floatmin(R), nextfloat(zero(R))),
            α in (1.0, 0.0, -3.0, Inf, NaN)

            w = Watched(lf, R)
            r = @test_logs search(m, w, R; step, αmax, α)          # 3: it logs nothing
            @test r isa LineSearchResult{R}                         # 1: it did not throw
            @test 0 < r.α < Inf                                     # 2
            @test r.α ≤ αmax                                        # 6
            @test r.α ≤ GeometricSolvers.method_αmax(inR(R, m))
            @test 0 ≤ r.evaluations ≤ max_evaluations(m)            # the evaluation bound
            @test r.evaluations == evaluated(w)
            @test !(0 in w.atφ)                                     # φ(0) is the caller's
            @test all(≤(αmax), w.atφ) && all(≤(αmax), w.atφ′)
            @test agrees(m, r, φ(lf, zero(R)))
        end
        # 4: the anchor is reported, not searched
        for m in SEARCHES
            @test search(m, pathological[1], R).code == NONFINITE
            @test search(m, pathological[2], R).code == NONFINITE
            @test search(m, pathological[3], R).code == NONFINITE
            @test search(m, pathological[4], R).code == LINESEARCH_FAILED
            @test search(m, pathological[5], R).code == STALLED
            @test search(m, pathological[7], R).code == LINESEARCH_FAILED
            w = Watched(pathological[4], R)
            r = search(m, w, R; α = 0.7)
            @test r.α == R(0.7)                    # the caller's step, not the anchor
            @test isempty(w.atφ)                   # nothing beyond the slope at the anchor
            @test w.atφ′ == [zero(R)]
            @test r.evaluations == 1
        end
    end
end

@testset "Static returns its own step, bounded by the ceiling, and evaluates nothing" begin
    for R in REAL_ELTYPES
        w = Watched(Line(α -> (α - 1)^2, α -> 2 * (α - 1)), R)
        @test search(Static(), w, R; α = 0) == LineSearchResult{R}(1, NaN, SUCCESS, 0)
        @test search(Static(0.8), w, R).α == R(0.8)
        @test search(Static(0.8), w, R; αmax = 0.5).α == R(0.5)
        @test evaluated(w) == 0
    end
end

@testset "no method evaluates the merit at α = 0: φ₀ is the caller's" begin
    for R in REAL_ELTYPES, m in SEARCHES, step in STEPS, α in (0.25, 1.0, 4.0)
        w = Watched(Line(α -> 1 - 2α + 1000α^2, α -> -2 + 2000α), R)
        r = search(m, w, R; step, α)
        @test all(>(0), w.atφ)
        @test r.evaluations == evaluated(w)
    end
end

@testset "Backtracking: the exact step needs no φ′, a measured slope one" begin
    for R in REAL_ELTYPES, AT in ARRAY_BACKENDS

        lf = Watched(NewtonLine(AT(R.(range(0.5, 3; length = 8)))), R)
        exact = search(Backtracking(), lf, R; step = ExactStep())
        @test isempty(lf.atφ′)
        @test exact.code == SUCCESS
        measured = search(Backtracking(), lf, R; step = MeasuredSlope())
        @test lf.atφ′ == [zero(R)]
        # the measured slope is -2φ₀ up to the rounding of two sums of 8 terms
        @test measured.α ≈ exact.α rtol = 8eps(R)
        @test measured.evaluations == exact.evaluations + 1
    end
end

@testset "Backtracking lengthens an accepted first trial, $R" for R in REAL_ELTYPES
    o = one(R)
    falls = Line(α -> 1 - α, α -> -o)
    @testset "the extrapolation" begin
        # each merit, its slope, the step and the number of trials. The model of (α - 11)² gives
        # 11, bounded to 10, and from there a growth of 1.1; that of (α - 1.9)² a growth of 1.9.
        for (f, d, α, trials) in (
            (α -> (α - 1)^2, α -> 2 * (α - 1), 1, 1),
            (α -> (α - R(1.9))^2, α -> 2 * (α - R(1.9)), 1, 1),
            (α -> (α - 11)^2, α -> 2 * (α - 11), 10, 2),
            (α -> (α - 100)^2 / 10^4, α -> 2 * (α - 100) / 10^4, 100, 3),
            (falls.f, falls.d, 1000, 4))
            w = Watched(Line(f, d), R)
            r = search(EXPAND, w, R)
            @test r.α ≈ α rtol = 160eps(R)
            @test r.φ === f(r.α)
            @test r.code == SUCCESS
            @test length(w.atφ) == trials
            @test w.atφ′ == [zero(R)]
            @test r.evaluations == trials + 1
        end
        # the model's minimiser is reached where it lies between twice and ten times the step
        w = Watched(Line(α -> (α - 3)^2, α -> 2 * (α - 3)), R)
        @test search(EXPAND, w, R).α ≈ 3 rtol = 16eps(R)
        @test length(w.atφ) == 2
        # a merit that falls faster than its slope at 0 gives a model without a minimiser
        w = Watched(Line(α -> 1 - α - α^2, α -> -1 - 2α), R)
        @test search(EXPAND, w, R).α == 1000
        @test w.atφ == [1, 10, 100, 1000]
        # a growth of exactly 2 is worth a trial
        w = Watched(Line(α -> (α - 2)^2, α -> 2 * (α - 2)), R)
        @test search(EXPAND, w, R).α == 2
    end
    @testset "a rejected longer trial" begin
        # the merit beyond α = 2; 0.5 passes the acceptance test at α = 10 and is above the merit
        # 0 of the first trial
        for beyond in (α -> R(Inf), α -> R(NaN), α -> R(-Inf), α -> R(5), α -> -1 + (α - 2),
            α -> R(0.5))
            w = Watched(Line(α -> α ≤ 2 ? 1 - α : beyond(α), α -> -o), R)
            @test search(EXPAND, w, R) === LineSearchResult{R}(1, 0, SUCCESS, 3)
            @test w.atφ == [1, 10]
        end
        # a longer trial with the merit of the best step is not taken
        w = Watched(Line(α -> α ≤ 2 ? 1 - α : zero(R), α -> -o), R)
        @test search(EXPAND, w, R).α == 1
        # and neither is one that is lower and fails the acceptance test
        w = Watched(Line(α -> α ≤ 2 ? 1 - α : -o, α -> -o), R)
        @test search(Backtracking(; c₁ = 0.4, expand = true), w, R).α == 1
        @test w.atφ == [1, 10]
        # a rejected first trial is cut back and never lengthened
        far = Line(α -> α > R(0.6) ? R(Inf) : 1 - α, α -> -o)
        @test search(EXPAND, far, R) === search(Backtracking(), far, R)
        # a merit of -Inf at the first trial gives no model
        w = Watched(Line(α -> α > 0 ? R(-Inf) : o, α -> -o), R)
        @test search(EXPAND, w, R).code == LINESEARCH_FAILED
        @test w.atφ == [1]
    end
    @testset "the bounds" begin
        w = Watched(falls, R)
        r = search(EXPAND, w, R; αmax = 5)
        @test (r.α, r.code) == (5, SUCCESS)
        @test w.atφ == [1, 5]
        for maxiter in 1:5
            w = Watched(falls, R)
            r = search(Backtracking(; expand = true, maxiter), w, R)
            @test length(w.atφ) == min(maxiter, 4)
            @test (r.α, r.code) == (10^(min(maxiter, 4) - 1), SUCCESS)
        end
        w = Watched(falls, R)
        r = search(EXPAND, w, R; α = floatmax(R) / 4)
        @test all(isfinite, w.atφ)
        @test r.α == floatmax(R)
    end
    @testset "the step kinds" begin
        # residuals that vanish at α = 20 and at α = 1. The second falls faster than the slope of
        # an inexact step says, so the model asks for a longer trial there.
        residual = Line(α -> (1 - α / 20)^2, α -> -(1 - α / 20) / 10)
        newton = Line(α -> (1 - α)^2, α -> -2(1 - α))
        for lf in (residual, newton), η in (0.1, 0.5, 0.9), α in (0.1, 1)
            plain, w = Watched(lf, R), Watched(lf, R)
            r = search(EXPAND, w, R; step = InexactStep(η), α)
            @test r === search(Backtracking(), plain, R; step = InexactStep(η), α)
            @test w.atφ == plain.atφ == [R(α)]
        end
        for lf in (residual, newton, NewtonLine(R[0.5, 2, 3]),
            Cubic((o, -2o, 6o, -4o)), Line(α -> α > 0 ? zero(R) : o, α -> -2o))
            plain, w = Watched(lf, R), Watched(lf, R)
            r = search(EXPAND, w, R; step = ExactStep())
            @test r === search(Backtracking(), plain, R; step = ExactStep())
            @test w.atφ == plain.atφ
        end
    end
end

@testset "Backtracking: Eisenstat and Walker's test for an inexact step" begin
    for R in REAL_ELTYPES
        # The merit of a linear problem along a step with linear residual η‖r‖:
        # r(x + αd) = (1 - α(1 - η)) r. With η near 1 the Armijo test of an exact step rejects
        # α = 1, and Eisenstat and Walker's test accepts it, without a φ′.
        η = R(0.99999)
        linear = Watched(
            Line(α -> (1 - α * (1 - η))^2, α -> -2 * (1 - η) * (1 - α * (1 - η))),
            R)
        r = search(Backtracking(), linear, R; step = InexactStep(η))
        @test r == LineSearchResult{R}(1, (1 - (1 - η))^2, SUCCESS, 1)
        @test isempty(linear.atφ′)
        # an η or slope of another real type raises MethodError on linesearch
        Other = R === Float32 ? Float64 : Float32
        for ls in (inR(R, Backtracking()), inR(R, Static()))
            err_η = try
                linesearch(ls, linear.lf, InexactStep(Other(η)), one(R), one(R))
                nothing
            catch e
                e
            end
            @test err_η isa MethodError
            @test err_η.f === linesearch

            err_s = try
                linesearch(ls, linear.lf, Other(-2), one(R), one(R))
                nothing
            catch e
                e
            end
            @test err_s isa MethodError
            @test err_s.f === linesearch
        end
        @test search(Backtracking(), linear, R; step = ExactStep()).α < 1

        # A backtrack must update η ← 1 - θ(1 - η): the step accepted here decreases the merit by
        # less than the test at α = 1 demands, and by more than the updated test demands.
        η₀ = R(0.2)
        c₁ = R(0.5)
        curved = Line(α -> (1 - (1 - η₀) * α)^2 + 3α^2, α -> -2(1 - η₀) *
                                                             (1 - (1 - η₀) * α) + 6α)
        w = Watched(curved, R)
        r = search(Backtracking(; c₁ = 0.5), w, R; step = InexactStep(η₀))
        @test r.code == SUCCESS
        @test isempty(w.atφ′)
        @test 0 < r.α < 1
        @test r.φ ≤ (1 - c₁ * r.α * (1 - η₀))^2          # the updated test holds
        @test r.φ > (1 - c₁ * (1 - η₀))^2                 # the test of α = 1 does not
        @test r.evaluations == 2

        # A trial step past α = 1 / (c₁(1 - η₀)) makes the factor 1 - c₁(1 - η) negative; its
        # square must not accept a step with almost no decrease.
        flat = Line(α -> α > 0 ? 1 - R(1e-6) : one(R), α -> -2 * one(R))
        for (c₁, α) in ((0.5, 5.0), (1e-4, 3e4))
            r = search(Backtracking(; c₁), flat, R; step = InexactStep(0.1), α)
            @test r.α < 1 / (c₁ * (1 - 0.1))
            # the test with its round-off allowance τ
            @test r.code != SUCCESS || r.φ ≤ (1 - R(c₁) * r.α * R(0.9))^2 + roundoff(one(R))
        end
    end
end

@testset "StrongWolfe returns SUCCESS only for a strong Wolfe step" begin
    # The six functions of Moré and Thuente (1994), their curvature constant η and their initial
    # steps. Their μ equals η for five of the functions, which the c₁ < c₂ of Nocedal and Wright
    # excludes, so c₁ keeps its default.
    for R in REAL_ELTYPES, kind in 1:6, α₀ in MT_STEPS
        lf = MoreThuente(R, kind)
        c₁, c₂ = 1e-4, MT_C[kind][2]
        m = StrongWolfe(; c₂)
        φ₀, d₀ = φ(lf, zero(R)), φ′(lf, zero(R))
        r = search(m, lf, R; α = α₀)
        if r.code == SUCCESS
            @test strong_wolfe(lf, r.α, φ₀, d₀, R(c₁), R(c₂))
        end
        # Every case is solved in Float32 and in Float64; Moré and Thuente ran them in Float64.
        @test r.code == SUCCESS
        @test r.α > 0
    end

    # The zoom interpolates: on a quadratic merit from an overshooting trial step the first
    # zoom trial is the minimiser. Plain bisection needs two more evaluations.
    for R in REAL_ELTYPES
        w = Watched(Line(α -> (α - 1)^2, α -> 2 * (α - 1)), R)
        r = search(StrongWolfe(), w, R; α = 4)
        @test r.code == SUCCESS
        @test r.α ≈ 1 atol = 4eps(R)
        # φ′(0), φ at 4, which fails the first condition and so costs no φ′, then φ and φ′ at 1
        @test r.evaluations == 4
        @test w.atφ′ ≈ R[0, 1] atol = 4eps(R)
    end
    # The cubic step is exact on a cubic, in either orientation of the bracket and at any
    # scale: φ(α) = α³ - 3α has its minimiser at 1.
    cubic(α) = (α^3 - 3α, 3α^2 - 3)
    for (a, b) in ((0.0, 1.5), (1.5, 0.0), (0.5, 2.0)), s in (2.0^-40, 1.0, 2.0^40)

        (φa, da), (φb, db) = s .* cubic(a), s .* cubic(b)
        @test zoom_step(a, φa, da, b, φb, db) ≈ 1.0 rtol = 4eps()
    end
    # clamped to the inner 80 % of the bracket, and the middle for a cubic without a minimiser
    @test zoom_step(0.0, 0.0, -1.0, 1.0, -0.999, -1.0e-3) ≈ 0.9
    @test zoom_step(0.0, 0.0, 1.0, 1.0, 2 / 3, 1.0) == 0.5

    # A step that fails the curvature condition is never a success: at the ceiling, or after the
    # cap is spent.
    for R in REAL_ELTYPES
        far = Line(α -> (α - R(1e7))^2 / R(1e14), α -> 2 * (α - R(1e7)) / R(1e14))
        r = search(StrongWolfe(), far, R)
        @test r.α == R(65536)
        @test r.code == LINESEARCH_FAILED
        @test r.φ < φ(far, zero(R))                       # the step still decreases the merit
        lf = MoreThuente(R, 3)
        r = search(StrongWolfe(; c₂ = 0.1, maxiter = 1), lf, R; α = 1e-3)
        @test r.code != SUCCESS
    end
end

@testset "Bisection at a lower end of 0 bisects in log space, within a stated bound" begin
    # The minimiser lies below the step floor, or φ′ is positive right after the anchor: the
    # lower end of the bracket stays at 0 and a relative-width stop cannot fire. The search
    # bisects in log space down to the floor instead. Its count is at most
    # 3 + ⌈log₂ log₂(α / floatmin(R))⌉: φ′(0), one bracket, the geometric trials from α down to
    # the floor, which is at least floatmin, and the merit at the step. That is 10 in Float32
    # and 13 in Float64 for α = 1, 11 and 14 for the default ceiling 2¹⁶, and 11 and 14 for
    # 1e16 with αmax = Inf: it stays bounded without a ceiling.
    bound(R, α) = 3 + ceil(Int, log2(log2(α) - log2(floatmin(R))))
    for R in REAL_ELTYPES
        near = Line(α -> 1 + (α - R(1e-12))^2, α -> 2 * (α - R(1e-12)))
        lying = Line(α -> α > 0 ? 1 + α : one(R), α -> α > 0 ? one(R) : -2 * one(R))
        # a steep anchor puts the floor far down: φ′(0) = -1e30 in Float64, -1e10 in Float32
        s = R == Float64 ? 1e30 : 1e10
        kink = Line(α -> α > 0 ? 1 + α : one(R), α -> α > 0 ? one(R) : -R(s))
        steep = Line(α -> 1 + R(s)^3 * (α - R(1 / s)^2)^2, α -> 2R(s)^3 * (α - R(1 / s)^2))
        trials = (
            (Bisection(), 1.0), (Bisection(), 65536.0), (Bisection(; αmax = Inf), 1e16),
            (Bisection(; αmax = Inf), R == Float64 ? 1e300 : 1e38),
            # trial steps above the minimiser, so that the lower end stays at 0
            ((Bisection(; αmax = Inf), 10.0^e)
            for e in (R == Float64 ? (0:25:300) : (0:5:35)))...)
        for lf in (near, lying, kink, steep), (m, α) in trials

            w = Watched(lf, R)
            r = search(m, w, R; α)
            @test r.α > 0
            @test all(>(0), w.atφ)                    # φ₀ is reused, never evaluated
            @test r.evaluations ≤ bound(R, α)
            @test r.code != SUCCESS                   # no detectable decrease exists
        end
        @test bound(R, 1.0) == (R == Float64 ? 13 : 10)
        @test bound(R, 65536.0) == (R == Float64 ? 14 : 11)
        @test bound(R, 1e16) == (R == Float64 ? 14 : 11)
        # a trial step below the floor is raised to it: the search then brackets up from there
        for m in SEARCHES
            r = search(m, Line(α -> (α - 1)^2, α -> 2 * (α - 1)), R; α = 1e-30)
            @test r.α ≥ smallest_step(-2one(R), roundoff(one(R)))
            @test r.evaluations < max_evaluations(m)
            m isa Backtracking || @test r.code == SUCCESS
        end
        # Only a spent cap is a spent cap: φ′(0), three trips, and the merit at the step.
        r = search(Bisection(; maxiter = 3), Line(α -> (α - 1)^2, α -> 2 * (α - 1)), R; α = 1e-3)
        @test r.code == LINESEARCH_FAILED
        @test r.evaluations == 1 + 3 + 1
        @test r.α > 0
    end
end

@testset "a large increase of the merit is a failure, never STALLED" begin
    for R in REAL_ELTYPES, step in (MeasuredSlope(), ExactStep())

        cliff = Line(α -> α > 0 ? 1 + 1000α : one(R), α -> -2 * one(R))
        steep = Line(α -> α > 0 ? 1 + 10α + R(1e6) * α^2 : one(R), α -> -2 * one(R))
        for lf in (cliff, steep), m in SEARCHES

            r = search(m, lf, R; step)
            @test r.code == LINESEARCH_FAILED
            @test r.φ > φ(lf, zero(R)) + roundoff(one(R))
        end
    end
end

@testset "contract 6 and the caller's αmax" for R in REAL_ELTYPES
    far = Line(α -> (α - R(1e7))^2 / R(1e14), α -> 2(α - R(1e7)) / R(1e14))
    near = Line(α -> (α - 1)^2, α -> 2(α - 1))
    # A ceiling is not a failure: the minimising search stops at its own and reports a decrease.
    r = search(Bisection(), far, R)
    @test r.α == R(65536)
    @test r.code == SUCCESS
    @test r.φ == φ(far, r.α)
    @test search(Bisection(; αmax = Inf), far, R).α > 1e6
    # the method's own ceiling binds under a caller's ceiling that does not
    @test search(Bisection(), far, R; αmax = 1e6) === r

    for m in METHODS, ceiling in (10.0, 0.25, 0.005)

        w = Watched(far, R)
        r = search(m, w, R; αmax = ceiling)
        @test 0 < r.α ≤ R(ceiling)
        @test all(≤(R(ceiling)), w.atφ) && all(≤(R(ceiling)), w.atφ′)  # nothing above it
    end
    for m in METHODS
        # it binds below the minimiser, and on an ascent anchor
        @test 0 < search(m, near, R; αmax = 0.5).α ≤ R(0.5)
        @test 0 < search(m, Line(α -> (α + 1)^2, α -> 2(α + 1)), R; α = 4, αmax = 0.5).α ≤
              R(0.5)
        # a ceiling that does not bind changes nothing
        @test search(m, near, R; αmax = 1e6) === search(m, near, R)
        # a ceiling that is not a step is a caller error: nothing is evaluated
        for bad in (0.0, -1.0, NaN)
            w = Watched(near, R)
            r = search(m, w, R; αmax = bad)
            @test r.code == LINESEARCH_FAILED
            @test r.evaluations == 0 == evaluated(w)
            @test r.α > 0
        end
    end
    # a merit that only falls: the ceiling is the step
    for ceiling in (2.0, 1.0, 0.5, 0.05, 0.005)
        w = Watched(Line(α -> 1 - α, α -> -one(R)), R)
        r = search(Bisection(), w, R; αmax = ceiling)
        @test r.α == R(ceiling)
        @test r.code == SUCCESS
        @test r.φ == 1 - R(ceiling)
        @test r.evaluations ≤ 4
    end
end

@testset "the step floor is τ/|φ′(0)|" begin
    # φ = 1 - 2α + kα² accepts only steps below 2/k, far below √eps, and decreases by about 1/k
    # there, many times τ. A floor τ/(c₁|φ′(0)|) clamped to √eps lies above those steps.
    for (R, ks) in ((Float32, (1e4, 1e5, 1e6)), (Float64, (1e10, 1e11, 1e12))),
        k in ks, m in (Backtracking(), StrongWolfe(), EXPAND, APPROXIMATE),
        step in (ExactStep(), MeasuredSlope())
        lf = Line(α -> 1 - 2α + R(k) * α^2, α -> -2 + 2R(k) * α)
        r = search(m, lf, R; step)
        @test r.code == SUCCESS
        @test r.φ - 1 ≤ -2 * R(1e-4) * r.α                  # the Armijo condition holds
    end
end

@testset "a subnormal anchor: τ and the step floor stay positive" begin
    for R in REAL_ELTYPES, m in SEARCHES, step in (ExactStep(), MeasuredSlope())
        s = nextfloat(zero(R))
        @test roundoff(s) > 0
        # a steep slope makes τ/|φ′(0)| underflow as well
        for slope in (-2s, -R(1e10))
            w = Watched(Line(α -> s + α, α -> slope), R)
            r = search(m, w, R; step)
            @test r.α > 0 && !(0 in w.atφ) && !(0 in filter(!iszero, w.atφ′))
            @test r.code != SUCCESS                 # the merit rises at every step
            # with the true slope the floor stops it, not the cap; the lying slope -1e10 puts the
            # floor at floatmin, 300 decades below the trial step, so the cap may end it first
            @test r.evaluations ≤ (slope == -2s ? 20 : max_evaluations(m))
        end
    end
end

@testset "the Armijo test on the difference keeps a demand below one ulp of φ₀" begin
    # φ(0) + demand rounds to φ(0) for a demand of eps/16, so the sum form accepts no decrease
    for R in REAL_ELTYPES
        o, demand = one(R), -eps(R) / 16
        @test o + demand == o
        @test !sufficient_decrease(o, o, demand, zero(R))
        @test sufficient_decrease(prevfloat(o), o, demand, zero(R))
    end
end

@testset "every exit of StrongWolfe" begin
    for R in REAL_ELTYPES
        # A kink: φ′ jumps from -1 to 2 at α = a, so no step meets the curvature condition with
        # c₂ = 0.9. For a = 0.3 and 3e-5 the zoom collapses onto the kink with its lower end
        # above 0; for 3e5 the bracketing reaches the ceiling 2¹⁶. Neither is a success.
        vee(a) = Line(α -> α < a ? 1 - α : 1 - a + 2 * (α - a), α -> α < a ? -one(R) :
                                                                     2one(R))
        for a in (R(3e-5), R(0.3), R(3e5))
            lf = vee(a)
            r = search(StrongWolfe(; αmax = 65536.0), lf, R)
            φ₀ = one(R)
            @test r.code == LINESEARCH_FAILED
            @test r.φ < φ₀                                # the step still decreases the merit
            # the collapse and the ceiling end the search: no point is evaluated twice, which a
            # search that runs on to its cap does on a collapsed bracket, and far below the cap
            w = Watched(lf, R)
            @test search(StrongWolfe(; αmax = 65536.0), w, R) === r
            @test allunique(w.atφ)
            @test r.evaluations ≤ 100
            a < 1 && @test r.α ≈ a rtol = 8eps(R)
        end
        # A C¹ wall at α = 0.5: the steps with the curvature condition lie within 1e-8 above it
        # in Float64. The 0.66 safeguard bisects a bracket that does not shrink.
        K = R == Float64 ? 1e8 : 1e4
        wall = Line(α -> 1 - α + R(K) * max(α - R(0.5), 0)^2,
            α -> -1 + 2R(K) * max(α - R(0.5), 0))
        r = search(StrongWolfe(), wall, R)
        @test r.code == SUCCESS
        @test strong_wolfe(wall, r.α, one(R), -one(R), R(1e-4), R(0.9))
        # the safeguard bisects at least every other trial: about 2 log₂(0.5 / 1e-8) ≈ 51
        # trials of at most 2 evaluations bound it
        @test r.evaluations ≤ 80
        # the step floor: a merit one ulp above φ₀ at every step
        noise = Line(α -> α > 0 ? nextfloat(one(R)) : one(R), α -> -2one(R))
        r = search(StrongWolfe(), noise, R)
        @test r.code == STALLED
        @test r.α ≥ smallest_step(-2one(R), roundoff(one(R)))
        # the ceiling exit at the round-off floor: at α = 1.5eps the decrease 3eps is below τ
        r = search(StrongWolfe(), Line(α -> 1 - 2α, α -> -2one(R)), R; αmax = 1.5eps(R))
        @test r.α == R(1.5eps(R))
        @test r.code == STALLED
        # and a decrease at the ceiling that fails the curvature condition is a failure
        r = search(StrongWolfe(), Line(α -> 1 - 2α, α -> -2one(R)), R; αmax = 0.25)
        @test r.code == LINESEARCH_FAILED && r.φ < 1
        # without a ceiling the doubling stops at floatmax: the step is never Inf
        r = search(StrongWolfe(; αmax = Inf), Line(α -> 1 - α, α -> -one(R)), R;
            α = floatmax(R) / 4)
        @test r.α == floatmax(R)
        @test r.code == LINESEARCH_FAILED
    end
end

@testset "Eisenstat and Walker's η(α) = |1 - α| + α η₀" begin
    # F(x) = x² - 2 with the direction (1 + η₀) d_N, which overshoots the Newton step d_N:
    # ‖F + J d‖ = η₀ ‖F‖ exactly. Every trial the search rejects fails the test with η(α), and
    # the step it returns meets it.
    for R in REAL_ELTYPES
        x = R[0.1, 0.2, 0.15]
        η₀ = R(0.5)
        newton = NewtonLine(x)
        lf = Watched(NewtonLine(x, (1 + η₀) .* newton.d), R)
        φ₀ = φ(lf.lf, zero(R))
        r = linesearch(inR(R, Backtracking()), lf, InexactStep(η₀), φ₀, one(R))
        @test r.code == SUCCESS
        @test length(lf.atφ) ≥ 2                     # it backtracks
        @test isempty(lf.atφ′)
        for (k, α) in enumerate(lf.atφ)
            η = abs(1 - α) + α * η₀
            meets = η < 1 && sqrt(φ(lf.lf, α)) ≤ (1 - R(1e-4) * (1 - η)) * sqrt(φ₀)
            @test meets == (k == length(lf.atφ))
        end
    end
    # beyond α = 1 the bound is |1 - α| + α η₀, not 1 - α(1 - η₀): on the linear model of this
    # direction the residual at α = 1.5 is |1 - 1.5(1 + η)| = 0.65 of ‖r‖, and the step passes
    for R in REAL_ELTYPES
        η = R(0.1)
        linear = Line(α -> (1 - α * (1 + η))^2, α -> -2 * (1 + η) * (1 - α * (1 + η)))
        r = search(Backtracking(; c₁ = 0.5), linear, R; step = InexactStep(η), α = 1.5)
        @test r.α == R(1.5)
        @test r.code == SUCCESS
        @test r.evaluations == 1
    end
end

@testset "a slope passed as a number costs no evaluation" begin
    for R in REAL_ELTYPES, m in SEARCHES

        w = Watched(Line(α -> (α - 1)^2, α -> 2 * (α - 1)), R)
        r = search(m, w, R; step = -2.0)
        @test all(>(0), w.atφ′)
        rm = search(m, w.lf, R)
        @test (r.α, r.φ, r.code, r.evaluations + 1) == (rm.α, rm.φ, rm.code, rm.evaluations)
    end
end

@testset "Bisection does not grow into a non-finite region" begin
    for R in REAL_ELTYPES
        trap = Line(α -> α > R(0.5) ? R(Inf) : (α - 1)^2, α -> α > R(0.5) ? -R(Inf) :
                                                               2 * (α - 1))
        r = search(Bisection(), trap, R; α = 0.25)
        @test r.α ≤ R(0.5)
        @test isfinite(r.φ) && r.φ < 1
    end
end

@testset "the sign test does not underflow" begin
    for R in REAL_ELTYPES
        s = R == Float64 ? 1e-200 : 1e-30
        a, b = R(s), -R(s)
        @test a * b == 0 && -zero(R) ≥ 0               # the product would say "same sign"
        @test !GeometricSolvers.samesign(a, b)
        @test GeometricSolvers.samesign(b, b)
        @test GeometricSolvers.samesign(zero(R), -one(R))
    end
end

@testset "the positional constructors check their parameters" begin
    @test_throws ArgumentError Bisection(-1.0, Int32(10))
    @test_throws ArgumentError Backtracking(0.5, 1.5, Int32(10))
    @test_throws ArgumentError StrongWolfe(0.9, 0.1, 1.0, Int32(10))
    @test_throws ArgumentError Backtracking{Float32}(1.0, 0.5, 10)
    # a merit that is not finite at the trial gives the shortest backtrack, 0.1α
    for R in REAL_ELTYPES, bad in (Inf, NaN)

        @test backtrack_step(one(R), -2one(R), one(R), R(bad), R(NaN), R(NaN), R(0.5)) ==
              R(0.1)
    end
end

@testset "an η outside [0, 1) is a failure that evaluates nothing" begin
    for R in REAL_ELTYPES, m in SEARCHES, η in (1.0, 1.5, -0.5, NaN, Inf)
        w = Watched(Line(α -> (α - 1)^2, α -> 2 * (α - 1)), R)
        r = search(m, w, R; step = InexactStep(η), α = 0.7)
        @test r.code == LINESEARCH_FAILED
        @test r.evaluations == 0 == evaluated(w)
        @test r.α == R(0.7)
    end
end

@testset "Backtracking from floatmax cuts a non-finite merit by 10, 10², 10⁴, …" begin
    # φ is finite below the square root of floatmax. The cuts of 1, 2, 4, … decades reach 3.4e7
    # after 5 trials in Float32 and 1.8e53 after 8 in Float64. From there the 0.1α safeguard
    # allows one decade per backtrack, for 8 and 54 more trials.
    line = Line(α -> (α - 1)^2, α -> 2 * (α - 1))
    for (R, cuts, decades) in ((Float32, 5, 8), (Float64, 8, 54))
        w = Watched(line, R)
        r = search(Backtracking(), w, R; α = floatmax(R))
        @test r.code == SUCCESS
        @test count(α -> !isfinite(line.f(α)), w.atφ) == cuts
        @test r.evaluations == evaluated(w) ≤ 1 + cuts + 1 + decades + 2
    end
end

# A merit that falls along a line from 1 at α = 0 to 1/2 at the edge, and is `beyond` from there
# on. Its trials share one residual buffer, which holds the last step.
struct Edge{R}
    edge::R
    beyond::R
    buffer::Vector{R}
    trials::Vector{R}
end
Edge(edge::R, beyond = NaN) where {R} = Edge{R}(edge, beyond, [R(NaN)], R[])
GeometricSolvers.φ(l::Edge, α) = α < l.edge ? 1 - α / l.edge / 2 : l.beyond
GeometricSolvers.φ′(l::Edge, α) = -inv(l.edge) / 2
GeometricSolvers.anchor_residual(l::Edge) = l.buffer
GeometricSolvers.shared_trial_residual(::Edge) = true
function GeometricSolvers.merit_and_residual(l::Edge, α)
    push!(l.trials, α)
    l.buffer[1] = α
    return φ(l, α), l.buffer
end

@testset "Backtracking approaches the edge of the domain of the merit, $R" for R in REAL_ELTYPES
    @testset "the trials of one search" begin
        # the cuts from 1 by 10, 10² and 10⁴, then the geometric means of the two ends
        l = Edge(R(10)^R(-4.5))
        r = search(Backtracking(), l, R)
        expected = (1, 1e-1, 1e-3, 1e-7, 1e-5, 1e-4)
        @test length(l.trials) ≥ 6
        @test all(isapprox(α, β; rtol = 16eps(R)) for (α, β) in zip(l.trials, expected))
        @test r.code == SUCCESS
    end
    @testset "the evaluations and the step" begin
        restored = 0
        # the searches that end with the two ends a factor 10 apart up to rounding, and the trials
        # taken from such ends
        stopped, continued = 0, 0
        δ = 100eps(R)
        for m in (Backtracking(), EXPAND, NONMONOTONE), beyond in (NaN, Inf),
            e in 0.2:0.1:(R == Float64 ? 9.5 : 4.5), α in (1, 1e4, 1e12)
            l = Edge(R(10)^R(-e), beyond)
            r = search(m, l, R; step = φ′(l, zero(R)), α)
            @test r.code == SUCCESS
            @test l.edge / 10 * (1 - 100eps(R)) ≤ r.α < l.edge
            @test r.φ == φ(l, r.α)
            # log₂ of the decades on the way down and again on the way up, one more where a trial
            # lands on the edge, and one more where rounding leaves the ends above a factor 10
            @test r.evaluations ≤ 2 * ceil(Int, log2(log10(α) + e + 1)) + 3
            # each trial counts once, and the evaluation that restores the residual after a
            # rejected last trial does not
            distinct = unique(l.trials)
            @test r.evaluations == length(distinct)
            @test length(l.trials) - r.evaluations == (last(distinct) != r.α)
            @test only(r.residual) == r.α
            restored += length(l.trials) - r.evaluations
            # the ends of the bisection before each of its trials: each trial below the edge has a
            # lower merit than the lower end, and replaces it
            k = findfirst(<(l.edge), distinct)
            lo, hi = distinct[k], distinct[k - 1]
            ratios = R[]
            for αₜ in distinct[(k + 1):end]
                push!(ratios, hi / lo)
                αₜ < l.edge ? (lo = αₜ) : (hi = αₜ)
            end
            @test all(>(10 * (1 - δ)), ratios)
            continued += count(<(10 * (1 + δ)), ratios)
            stopped += isapprox(hi, 10lo; rtol = δ)
        end
        # the loop holds searches whose last trial is rejected
        @test restored > 100
        # where the ends are a factor 10 apart up to rounding, the rounding decides about one more
        # trial: it is taken in fewer than one of ten such cases
        @test stopped > 100
        @test continued < stopped / 5
    end
    @testset "the step kinds" begin
        for step in STEPS
            l = Edge(R(10)^R(-3.5))
            r = search(Backtracking(), l, R; step)
            @test r.code == SUCCESS
            @test l.edge / 10 * (1 - 100eps(R)) ≤ r.α < l.edge
        end
    end
    @testset "the cap counts the trials of the way back" begin
        uncapped = Edge(R(10)^R(-4.5))
        search(Backtracking(), uncapped, R)
        full = length(unique(uncapped.trials))
        @test full ≥ 6
        for maxiter in 1:12
            l = Edge(R(10)^R(-4.5))
            r = search(Backtracking(; maxiter), l, R; step = φ′(l, zero(R)))
            @test r.evaluations == length(unique(l.trials)) == min(maxiter, full)
            @test (r.code == SUCCESS) == (r.α < l.edge) == (maxiter ≥ 4)
            @test only(r.residual) == r.α
        end
    end
    @testset "only a better step that passes the test is taken" begin
        # a merit with its minimum at 1e-7, where the first step is accepted; it rises from there
        # to the edge, and passes the acceptance test on the way
        valley = α -> α < R(10)^R(-3.5) ? 1 - (1 - (log10(α) + 7)^2 / 16) / 10 : R(NaN)
        w = Watched(Line(valley, α -> -R(1e6)), R)
        r = linesearch(inR(R, Backtracking()), w, -R(1e6), one(R), one(R))
        @test r.α ≈ 1e-7 rtol = 16eps(R)
        @test any(α -> valley(r.α) < valley(α) < 1 - R(1e-4) * α * R(1e6), w.atφ)
        @test r.φ == valley(r.α) && r.code == SUCCESS
        # the last trial is rejected, and without a shared buffer nothing is evaluated again
        @test last(w.atφ) != r.α && allunique(w.atφ)
        # an equal merit is not taken
        flat = Line(α -> α < R(10)^R(-3.5) ? R(0.5) : R(NaN), α -> -one(R))
        r = linesearch(inR(R, Backtracking()), flat, -R(1e6), one(R), one(R))
        @test r.α ≈ 1e-7 rtol = 16eps(R)
        # and neither is a merit of -Inf, here at the trial 1e-5
        pit = Line(α -> α < R(5e-6) ? 1 - α * R(1e5) : α < R(5e-5) ? R(-Inf) : R(NaN),
            α -> -R(1e5))
        r = search(Backtracking(), pit, R)
        @test r.code == SUCCESS && 1e-7 < r.α < 5e-6
        # a merit that is level at 1/2 from about 1e-6 on: 1e-5 and 1e-6 are lower than the first
        # accepted step 1e-7, and fail the test with c₁ = 0.4
        level = α -> α < R(5e-4) ? 1 + expm1(-R(1e7) * α) / 2 : R(NaN)
        c₁, d₀ = R(0.4), -R(5e6)
        w = Watched(Line(level, α -> d₀ * exp(-R(1e7) * α)), R)
        r = linesearch(inR(R, Backtracking(; c₁)), w, d₀, one(R), one(R))
        @test r.α ≈ 1e-7 rtol = 16eps(R)
        @test r.φ ≤ 1 + c₁ * r.α * d₀
        @test count(α -> level(α) < r.φ, w.atφ) ≥ 2
        # against the reference merit 5 the step 1e-6 passes, and 3e-6 and 1e-5 fail
        r = linesearch(inR(R, Backtracking(; c₁)), w, d₀, one(R), one(R), R(Inf), R(5))
        @test r.α ≈ 1e-6 rtol = 16eps(R)
    end
    @testset "no step with a finite merit" begin
        w = Watched(Line(α -> R(NaN), α -> -one(R)), R)
        r = linesearch(inR(R, Backtracking()), w, -one(R), one(R), one(R))
        @test r.code == LINESEARCH_FAILED
        @test r.evaluations == length(w.atφ) ≤ 8
        @test r.α == last(w.atφ) == smallest_step(-one(R), roundoff(one(R)))
    end
    @testset "a merit of -Inf is no edge" begin
        l = Edge(R(10)^R(-2.5), -Inf)
        r = search(Backtracking(), l, R; step = φ′(l, zero(R)))
        @test r.code == LINESEARCH_FAILED && r.evaluations == 1
        # after a non-finite trial, a merit of -Inf stops without entering approach_edge
        w = Watched(Line(α -> α ≥ R(1e-5) ? R(NaN) : R(-Inf), α -> -one(R)), R)
        r = linesearch(inR(R, Backtracking()), w, -one(R), one(R), one(R))
        @test r.code == LINESEARCH_FAILED
        @test r.φ == R(-Inf)
        @test r.evaluations == length(w.atφ) == 4
    end
end

@testset "a trial with a finite merit is followed by no way back" begin
    # each merit, its slope, the first step, p and the trials. With p = 0.05 a backtrack shrinks
    # by more than a factor 10. The last merit is not finite at the first trial, and the trial
    # before the accepted one is finite.
    parabola, slope = α -> (α - 1e-3)^2, α -> 2 * (α - 1e-3)
    for (f, d, α, p, trials) in (
        (parabola, slope, 1.0, 0.5, [1.0, 1e-1, 1e-2, 1e-3]),
        (α -> exp(20α) - 30α, α -> 20 * exp(20α) - 30, 1.0, 0.5,
        [1.0, 0.1, 0.05, 0.021438999252532797]),
        (α -> 1 - α + 50α^4, α -> -1 + 200α^3, 7.0, 0.5, [7.0, 0.7, 0.35, 0.175]),
        (parabola, slope, 1.0, 0.05, [1.0, 5e-2, 2.5e-3, 1.25e-4]),
        (α -> α > 0.5 ? NaN : parabola(α), slope, 1.0, 0.05, [1.0, 1e-1, 5e-3, 2.5e-4]))
        w = Watched(Line(f, d), Float64)
        r = search(Backtracking(; p), w, Float64; α)
        @test r.code == SUCCESS
        @test length(w.atφ) == length(trials)
        @test w.atφ ≈ trials rtol = 1e-12
    end
end

@testset "a lying φ₀ below every merit gives no success" begin
    for R in REAL_ELTYPES, m in SEARCHES, step in (ExactStep(), MeasuredSlope())
        lf = Line(α -> (α - 1)^2 + 1, α -> 2 * (α - 1))
        r = linesearch(inR(R, m), lf, inR(R, step), R(0.5), one(R))
        @test r.code != SUCCESS
    end
end

@testset "no point is evaluated twice, and a larger cap changes nothing" begin
    for R in REAL_ELTYPES
        o, c = one(R), R(0.7)
        lines = (
            (α -> (α - c)^2, α -> 2(α - c), 1.0), (α -> (α - c)^2, α -> 2(α - c), 0.5),
            (α -> (α - 1)^2, α -> 2(α - 1), 0.5), (α -> (α - 100)^2, α -> 2(α - 100), 1.0),
            (α -> 1 - 2α + 1000α^2, α -> -2 + 2000α, 1.0),
            (α -> (α - 1)^2, α -> -(α - R(0.3)) * (α - 2), 0.01), (
                α -> 1 - α, α -> -o, 1.0),
            (α -> α > 0 ? nextfloat(o) : o, α -> -2o, 1.0))
        for m in SEARCHES, (f, d, α) in lines

            w = Watched(Line(f, d), R)
            r = search(m, w, R; α)
            @test allunique(w.atφ) && allunique(w.atφ′)
            long = typeof(m)(
                (getfield(m, k) for k in fieldnames(typeof(m))[1:(end - 1)])...,
                400)
            @test search(long, Line(f, d), R; α) === r
        end
    end
end

@testset "the cost does not depend on the merit's scale" for R in REAL_ELTYPES
    o = one(R)
    # Merits whose tests lie far from their thresholds, with the trial step: a minimiser past
    # the trial step, an overshoot by 1000 that the cubic model answers, a minimiser 100 or 11
    # times beyond it and one a thousand times below it, a cubic and an exponential.
    steady = ((α -> (α - 1)^2, α -> 2 * (α - 1), R(0.4)),
        (α -> 1 - 2α + 1000α^2, α -> -2 + 2000α, o),
        (α -> (α - 100)^2 / 10^4, α -> 2 * (α - 100) / 10^4, o),
        (α -> (α - 11)^2, α -> 2 * (α - 11), o),
        (α -> (α - R(1e-3))^2, α -> 2 * (α - R(1e-3)), o),
        (α -> 1 - 2α + 100α^2 + 50α^3, α -> -2 + 200α + 150α^2, o),
        (α -> exp(8α) - 9α, α -> 8exp(8α) - 9, o))
    decimal = R == Float32 ? (1e-8, 1e8) : (1e-200, 1e-8, 1e8, 1e200)
    e = R == Float64 ? 12 : 8
    random = R.(10 .^ (2e .* rand(Random.Xoshiro(20260925), 500) .- e))
    same(r, b) = (r.α, r.code, r.evaluations) === (b.α, b.code, b.evaluations)
    for m in SEARCHES, (f, d, α) in steady

        base = scaled(m, f, d, R, o; α)
        # a power of two changes nothing; any other scale changes the step by rounding only
        @test all(k -> same(scaled(m, f, d, R, R(2)^k; α), base), -30:30)
        rs = map(c -> scaled(m, f, d, R, c; α), (decimal..., random...))
        @test all(r -> r.code == base.code && r.evaluations == base.evaluations, rs)
        # an expansion multiplies the rounding error of the merit by a growth of up to 10
        rtol = m in (EXPAND, EXPAND_NONMONOTONE) ? 160eps(R) : 16eps(R)
        @test all(r -> isapprox(r.α, base.α; rtol), rs)
    end
    for m in SEARCHES
        # the Moré–Thuente functions, and the round-off-floor path: a merit one ulp above φ₀
        # and a cliff. A power of two scales them exactly; a decimal scale changes the relative
        # size of one ulp, so there only the code of the noise merit must agree.
        for kind in 1:6
            lf = MoreThuente(R, kind)
            b = scaled(m, α -> φ(lf, α), α -> φ′(lf, α), R, 1; α = 0.1)
            @test all(
                c -> same(scaled(m, α -> φ(lf, α), α -> φ′(lf, α), R, c; α = 0.1), b),
                (2.0^-20, 2.0^20))
        end
        noise = (α -> α > 0 ? nextfloat(o) : o, α -> -2o)
        cliff = (α -> α > 0 ? 1 + 1000α : o, α -> -2o)
        exact = R == Float32 ? (2.0^-60, 2.0^60) : (2.0^-600, 2.0^600)
        for (f, d) in (noise, cliff)
            b = scaled(m, f, d, R, 1)
            @test all(c -> same(scaled(m, f, d, R, c), b), exact)
            @test all(c -> scaled(m, f, d, R, c).code == b.code, decimal)
        end
        n₁ = scaled(m, cliff..., R, 1).evaluations
        @test all(c -> scaled(m, cliff..., R, c).evaluations == n₁, decimal)
    end
    # On the near-quadratic merit the cubic model is the quadratic itself, so the ladder is
    # 1, 0.1, 0.01 and then the minimiser 0.001: the stable form of the cubic step, where the
    # textbook form (-b + √(b² - 3a d₀)) / 3a cancels.
    for s in (1e-8, 1.0, 1e8)
        w = Watched(Line(α -> R(s) * (1 - 2α + 1000α^2), α -> R(s) * (-2 + 2000α)), R)
        @test search(Backtracking(), w, R).code == SUCCESS
        @test w.atφ ≈ R[1, 0.1, 0.01, 0.001] rtol = 64eps(R)
    end
    @test backtrack_step(o, -2o, R(0.1), R(10.8), o, R(999), R(0.5)) ≈ R(0.01)
    # a Float32 Newton merit near the top of its range, where an unscaled square overflows
    if R == Float32
        δ = -10 * atan(3.0f0)
        for m in SEARCHES, step in (MeasuredSlope(), ExactStep())

            counts = map((1.0f0, 2.0f0^32)) do c
                f = α -> (c * atan(3 + α * δ))^2
                d = α -> 2 * c^2 * atan(3 + α * δ) * δ / (1 + (3 + α * δ)^2)
                search(m, Line(f, d), Float32; step).evaluations
            end
            @test allequal(counts)
        end
    end
end

@testset "the exits and boundaries that other tests do not reach" for R in REAL_ELTYPES
    o = one(R)
    # classify and floor_code at their boundaries: a change by exactly τ is at the round-off
    # floor, and one ulp more of a decrease is a SUCCESS
    τ = roundoff(o)
    @test classify(o - τ, o, τ) == STALLED
    @test classify(prevfloat(o - τ), o, τ) == SUCCESS
    @test floor_code(o + τ, o, τ) == STALLED
    # Bisection: a bracket trial where φ′ is exactly 0 is the step: φ′(0), φ′(1), φ(1)
    r = search(Bisection(), Line(α -> (α - 1)^2, α -> 2 * (α - 1)), R; α = 1)
    @test (r.α, r.code, r.evaluations) == (1, SUCCESS, 3)
    # and so is a bisection trial where φ′ is exactly 0: φ′ at 0, 0.5, 1 and 0.75, then φ
    r = search(Bisection(), Line(α -> (α - R(0.75))^2, α -> 2 * (α - R(0.75))), R; α = 0.5)
    @test (r.α, r.code, r.evaluations) == (R(0.75), SUCCESS, 5)
    # a midpoint of two steps above floatmax / 2 does not overflow: from 0.6 floatmax to a
    # minimiser at 0.9 floatmax, no trial is at Inf
    fm = floatmax(R)
    top = Line(α -> abs(α / fm - R(0.9)), α -> (α / fm < R(0.9) ? -o : o) / fm)
    for m in (Bisection(; αmax = Inf), StrongWolfe(; αmax = Inf),
        StrongWolfe(; αmax = Inf, approximate = true))
        w = Watched(top, R)
        r = search(m, w, R; α = R(0.6) * fm)
        @test all(isfinite, w.atφ) && all(isfinite, w.atφ′)
        @test 0 < r.α < Inf
    end
    # StrongWolfe: a trial that meets the first condition but has a higher merit than the one
    # before it ends the bracketing; the zoom then finds the lower merit below it
    bump = Line(α -> α ≤ R(0.6) ? 1 - α : R(0.7), α -> -o)
    r = search(StrongWolfe(), bump, R; α = 0.5)
    @test r.α < 1 && r.φ < R(0.5)
    # Backtracking: the frozen stop needs two trials below √eps whose merit equals φ₀. In
    # Float32 a merit equal to φ₀ is accepted first, because below 1e-6 the demanded decrease
    # is already below τ; in Float64 it is not, and the frozen stop ends the search.
    w = Watched(Line(α -> α ≤ R(1e-6) ? o : 1 + α, α -> -2o), R)
    r = search(Backtracking(), w, R)
    @test r.code == STALLED
    R == Float64 && @test count(α -> α ≤ sqrt(eps(R)) && φ(w.lf, α) == o, w.atφ) ≥ 2
end

@testset "the round-off τ decides a decrease" begin
    # the merit falls by `ulps` ulps of φ₀ = 1 at its minimiser: 2 is the floor, 8 a decrease
    # from α = 4, StrongWolfe reaches the minimiser through its zoom, and classifies it there
    for T in REAL_ELTYPES, (ulps, code) in ((2, STALLED), (8, SUCCESS)),
        (m, α) in ((Backtracking(), 1), (EXPAND, 1), (StrongWolfe(), 1), (
            StrongWolfe(), 4),
            (APPROXIMATE, 1), (APPROXIMATE, 4))
        a = T(ulps) * eps(T)
        r = search(m, Line(α -> one(T) - 2a * α + a * α^2, α -> -2a + 2a * α), T; α)
        # the approximate test decides by the slope, which vanishes at the minimiser
        @test r.code == (m === APPROXIMATE ? SUCCESS : code)
    end
end

@testset "the approximate test decides by the slope at a flat merit, $R" for R in REAL_ELTYPES
    o, ε = one(R), eps(R)
    @testset "a flat merit" begin
        for (c, a) in ((R(0.1), 1), (R(1e-3), 37), (R(100), R(1e-3)))
            lf = Line(α -> 1 + c * ε * (α - a)^2, α -> 2c * ε * (α - a))
            w = Watched(lf, R)
            r = search(APPROXIMATE, w, R)
            @test r.code == SUCCESS
            @test abs(φ′(lf, r.α)) ≤ R(0.9) * abs(φ′(lf, zero(R)))
            # the trial step of the caller stays, although the step floor is 20
            a == 1 && @test (r.α, r.evaluations, w.atφ) == (1, 3, [1])
        end
        # a rise within τ = 4ε is accepted, a rise by 2τ is not
        plateau(rise) = Line(α -> α > 0 ? 1 + rise : o, α -> α > 0 ? o / 2 : -o)
        r = search(APPROXIMATE, plateau(2ε), R)
        @test (r.α, r.φ, r.code) == (1, 1 + 2ε, SUCCESS)
        @test search(APPROXIMATE, plateau(4ε), R).code == SUCCESS
        @test search(APPROXIMATE, plateau(8ε), R).code == LINESEARCH_FAILED
        @test search(StrongWolfe(), plateau(2ε), R).code == STALLED
    end
    @testset "the slope condition" begin
        # at α = 1 the slope 0.6s meets the curvature condition 0.9s and not the bound 0.4s
        s = ε / 1000
        lf = Line(α -> o, α -> s * (R(1.6) * α - 1))
        w = Watched(lf, R)
        r = search(StrongWolfe(; c₁ = 0.3, approximate = true), w, R)
        @test w.atφ[1] == 1
        @test r.code == SUCCESS
        @test 0 < r.α < 1
        @test -R(0.9) * s ≤ φ′(lf, r.α) ≤ R(0.4) * s
        # for c₁ > 1/2 a slope above the bound is negative, and the step is again too long:
        # 0.6 ≤ -φ′/s ≤ 0.9 holds on [0.0625, 0.25] only
        r = search(StrongWolfe(; c₁ = 0.8, approximate = true), lf, R; α = 0.5)
        @test r.code == SUCCESS
        @test -R(0.9) * s ≤ φ′(lf, r.α) ≤ -R(0.6) * s
    end
    @testset "the bracketing" begin
        # a flat trial one ulp above the one before it does not end the bracketing: the slope
        # vanishes from α = 3 only
        lf = Line(α -> α == 2 ? 1 + ε : o, α -> α < 3 ? -o : zero(R))
        r = search(APPROXIMATE, lf, R)
        @test (r.α, r.code) == (4, SUCCESS)
        # one that is higher by more than τ does: the merit falls by 6ε up to 1.9, where the
        # slope vanishes, and is φ(0) beyond it
        lf = Line(α -> 0 < α < R(1.9) ? 1 - 6ε : o, α -> 1 < α < R(1.9) ? zero(R) : -ε)
        r = search(APPROXIMATE, lf, R)
        @test r.code == SUCCESS
        @test 1 < r.α < R(1.9)
        # unless both conditions hold at it
        lf = Line(α -> 0 < α < R(1.9) ? 1 - 6ε : o, α -> α ≥ 2 ? zero(R) : -ε)
        r = search(APPROXIMATE, lf, R)
        @test (r.α, r.φ, r.code) == (2, 1, SUCCESS)
    end
    @testset "a slope that contradicts the merit" begin
        for lf in (Line(α -> o, α -> α > 0 ? R(NaN) : -o), Line(α -> o, α -> α > 0 ? 5o :
                                                                             -o),
                Line(α -> 1 + 1000α, α -> -2o), Line(α -> o, α -> -2o)),
            maxiter in (1, 3, 10, 100), α in (1e-3, 1, 100)

            w = Watched(lf, R)
            r = search(StrongWolfe(; approximate = true, maxiter), w, R; α)
            @test r.code != SUCCESS
            @test r.evaluations == evaluated(w) ≤ 1 + 2maxiter
            @test 0 < r.α ≤ R(65536)
            if abs(r.φ - 1) ≤ roundoff(o) && length(w.atφ) < maxiter
                @test r.code == STALLED
            end
        end
    end
    @testset "only the approximate test keeps a trial step below the step floor" begin
        lf = Line(α -> (α - 1)^2, α -> 2 * (α - 1))
        for (m, first) in ((APPROXIMATE, R(1e-30)), (StrongWolfe(), 2ε))
            w = Watched(lf, R)
            @test search(m, w, R; α = 1e-30).code == SUCCESS
            @test w.atφ[1] == first
        end
    end
    @testset "a steep merit keeps the lower step floor" begin
        # the minimiser lies far below ε times the trial step, where the merit still shows it
        a = R(1e-12)^(R == Float64 ? 2 : 1)
        lf = Line(α -> (1 - α / a)^2, α -> -2 * (1 - α / a) / a)
        r = search(APPROXIMATE, lf, R)
        @test r.code == SUCCESS
        @test r.φ < 1
    end
end

# The merit of Rosenbrock's function plus the constant c along a ray, with its gradient: an
# objective that is no residual norm.
struct Rosenbrock{R}
    c::R
end
(f::Rosenbrock)(x) = 100 * (x[2] - x[1]^2)^2 + (1 - x[1])^2 + f.c
function gradient(::Rosenbrock, x)
    [-400 * x[1] * (x[2] - x[1]^2) - 2 * (1 - x[1]), 200 * (x[2] - x[1]^2)]
end
struct Ray{F, V}
    f::F
    x::V
    d::V
end
GeometricSolvers.φ(r::Ray, α) = r.f(r.x .+ α .* r.d)
function GeometricSolvers.φ′(r::Ray, α)
    g = gradient(r.f, r.x .+ α .* r.d)
    g[1] * r.d[1] + g[2] * r.d[2]
end

# A BFGS iteration to `‖∇f‖ ≤ tol`, which passes the slope as a number. It returns the code of the
# last search, the gradient norm and the steps with their merits.
function minimise(m, f, x::Vector{R}, tol; line = identity) where {R}
    fx, g, Q = f(x), gradient(f, x), Matrix(one(R) * I, 2, 2)
    code, path = SUCCESS, Tuple{R, R}[]
    while norm(g) > tol && code == SUCCESS && length(path) < 500
        d = -Q * g
        r = linesearch(m, line(Ray(f, x, d)), dot(g, d), fx, one(R))
        code = r.code
        push!(path, (r.α, r.φ))
        code == SUCCESS || break
        s = r.α * d
        x, fx = x + s, r.φ
        y = gradient(f, x) - g
        g += y
        sy = dot(s, y)
        if sy > R(1e-12) * norm(s) * norm(y)
            length(path) == 1 && (Q = Matrix(sy / dot(y, y) * I, 2, 2))
            V = I - s * y' / sy
            Q = V * Q * V' + s * s' / sy
        end
    end
    (; code, gnorm = norm(g), path)
end

@testset "BFGS on an objective that is no residual norm, $R" for (R, tol) in (
    (Float64, 1e-8), (Float32, 1.0f-4))
    start = [-1.2, 1.0]
    starts = [R.(start .+ 0.3 .* (2 .* rand(Random.Xoshiro(k), 2) .- 1)) for k in 1:40]
    solved(m, c, x; kwargs...) = begin
        r = minimise(inR(R, m), Rosenbrock(R(c)), x, tol; kwargs...)
        r.code == SUCCESS && r.gnorm ≤ tol
    end
    for c in (0, 1, -10, 1000)
        @test solved(APPROXIMATE, c, R.(start))
        @test all(x -> solved(APPROXIMATE, c, x), starts)
    end
    # the tests on values of the merit end above the target where the constant is large
    for m in (Backtracking(), StrongWolfe())
        @test count(x -> solved(m, 1000, x), starts) < 20
    end
    # the same solve through φφ′ takes the same path
    f = Rosenbrock(R(-10))
    m = inR(R, APPROXIMATE)
    a = minimise(m, f, R.(start), tol)
    b = minimise(m, f, R.(start), tol; line = ray -> Combined(ray, R))
    @test a.path == b.path
end

# The tests of `SimpleSolvers/test/linesearch_tests.jl` for the four methods, where the design
# keeps the behaviour. Not ported: `Quadratic` and `BierlaireQuadratic`; the `τ_ulps` key of
# `Backtracking` and its curvature warning, the `Float16` rows, the `Linesearch` and
# `LinesearchProblem` objects, `change_precision`, `bracket_minimum`, `triple_point_finder` and
# the message tests, none of which this package has. The expansion of `Backtracking` has a testset
# of its own above.
@testset "ported from SimpleSolvers: $R" for R in REAL_ELTYPES
    o = one(R)
    f(x) = x^2 - 1
    g(x) = 2x
    δx(x) = -g(x) / 2
    parabola(x₀) = Line(α -> f(x₀ + α * δx(x₀)), α -> g(x₀ + α * δx(x₀)) * δx(x₀))
    function iterate(m, x, n)
        for _ in 1:n
            x += search(m, parabola(x), R).α * δx(x)
        end
        x
    end
    tol = ∛(2eps(R))

    @testset "Static" begin
        @test Static() === Static(1.0)
        @test search(Static(), parabola(-3o), R; α = 0).α == 1
        @test search(Static(0.8), parabola(-3o), R; α = 0).α == R(0.8)
    end

    @testset "Bisection, Backtracking and StrongWolfe reach the minimiser" begin
        @test iterate(Bisection(), -3o, 1) ≈ 0 atol = tol
        @test iterate(Backtracking(), -3o, 20) ≈ 0 atol = tol
        @test iterate(StrongWolfe(), -3o, 20) ≈ 0 atol = tol
        for α₀ in (0.25, 0.5, 1.0, 2.0, 4.0)
            @test -3 + search(Bisection(), parabola(-3o), R; α = α₀).α * 3 ≈ 0 atol = tol
        end
    end

    @testset "Backtracking stall" begin
        r = search(Backtracking(), Line(α -> (α - 100)^2, α -> 2 * (α - 100)), R)
        @test r.α == 1
        @test r.code == SUCCESS
    end

    @testset "Backtracking: non-descent and stationary anchors are reported, not searched" begin
        ascent = Line(α -> α + 1, α -> o)
        r = search(Backtracking(), ascent, R; α = 0.7)
        @test r.code == LINESEARCH_FAILED
        @test r.α == R(0.7)
        @test r.α == search(StrongWolfe(), ascent, R; α = 0.7).α
        @test search(Backtracking(), Line(α -> -o, α -> zero(R)), R).code == STALLED
        # the slope contradicts the values; at the step floor the rise is within τ
        @test search(Backtracking(), Line(α -> 1 + α, α -> -2o), R).code != SUCCESS
    end

    @testset "Backtracking: stagnation at the merit's round-off floor" begin
        # frozen below α = 1e-6, increasing above: no α decreases it
        t = R(1e-6)
        w = Watched(Line(α -> α ≤ t ? o : 1 + α, α -> -2o), R)
        r = search(Backtracking(), w, R)
        @test r.code == STALLED
        @test length(w.atφ) < 43
        # the frozen stop counts only steps below √eps, where x + αd may round to x
        @test min(t, sqrt(eps(R))) / 10 < r.α ≤ sqrt(eps(R))
        # every α > 0 lands one ulp above φ₀: pure round-off, down to the floor 2eps
        w = Watched(Line(α -> α > 0 ? nextfloat(o) : o, α -> -2o), R)
        r = search(Backtracking(), w, R)
        @test r.code == STALLED
        @test length(w.atφ) ≤ 2 + ceil(Int, log2(1 / (2eps(R))))
        @test r.α == smallest_step(-2o, roundoff(o)) == 2eps(R)
    end

    @testset "no method accepts a step that increases the merit" begin
        for m in SEARCHES, step in (MeasuredSlope(), ExactStep())

            τ = roundoff(o)
            creep = Line(α -> o + (α > 0 ? τ / 2 : zero(R)), α -> -2o)
            @test search(m, creep, R; step).code != SUCCESS
        end
    end

    @testset "a merit equal to φ₀ at a large step is not the round-off floor" begin
        # φ = 1 - 2α + 6α² - 4α³ equals φ₀ at α = 1 and at α = 1/2, and has φ(0.21) ≈ 0.81
        for s in (1e-8, 1.0, 1e8), step in (MeasuredSlope(), ExactStep())

            lf = Line(α -> R(s) * (1 - 2α + 6α^2 - 4α^3), α -> R(s) * (-2 + 12α - 12α^2))
            r = search(Backtracking(), lf, R; step)
            @test r.code == SUCCESS
            @test r.φ < R(0.9) * R(s)
        end
    end

    @testset "roundoff, smallest_step and the interpolation" begin
        @test roundoff(o) == 4eps(R)
        @test roundoff(R(1e-20)) == 4eps(R) * R(1e-20)       # relative, not a count of ulps
        @test roundoff(-3o) == 12eps(R)
        τ = roundoff(o)
        # τ/|φ′(0)|, with no c₁ and no clamp above floatmin
        @test smallest_step(-2o, τ) == 2eps(R)
        @test smallest_step(-R(1e30), τ) == max(τ / R(1e30), floatmin(R))
        @test smallest_step(-R(1e-30), τ) == τ / R(1e-30)
        for (φα, αp, φp) in ((3.0, NaN, NaN), (3.0, 2.0, 5.0), (NaN, NaN, NaN), (
            Inf, 1.5, 2.0))
            @test 0.1 ≤ backtrack_step(o, -2o, o, R(φα), R(αp), R(φp), R(0.5)) ≤ 0.5
        end
        w = Watched(Line(α -> 1 - 2α + 1000α^2, α -> -2 + 2000α), R)
        r = search(Backtracking(), w, R)
        @test r.code == SUCCESS
        @test length(w.atφ) < 10
        @test r.evaluations == length(w.atφ) + 1
        @test r.α ≤ 0.5
    end

    @testset "sufficient decrease with the round-off allowance" begin
        c = R(1e-4)
        @test !sufficient_decrease(nextfloat(o), o, c * -2, zero(R))
        @test !sufficient_decrease(nextfloat(o), o, c * R(1e-13) * -2, zero(R))
        target = 1 + c * R(0.1) * -2
        @test !sufficient_decrease(nextfloat(target, 2), o, c * R(0.1) * -2, zero(R))
        @test sufficient_decrease(nextfloat(target, 2), o, c * R(0.1) * -2, 4eps(R))
        @test !sufficient_decrease(nextfloat(o), o, c * -2, 4eps(R))
        @test !sufficient_decrease(nextfloat(o), o, c * R(1e-13) * -2, 4eps(R))
        @test 1 + c * R(1e-13) * -2 == 1
        @test sufficient_decrease(o, o, c * R(1e-13) * -2, 4eps(R))
    end

    @testset "every method reports a decrease as one" begin
        lf = Line(α -> (α - R(0.7))^2, α -> 2 * (α - R(0.7)))
        for m in METHODS
            @test search(m, lf, R).code == SUCCESS
        end
    end

    @testset "the cap bounds the ladder, and a spent cap is not the floor" begin
        noise = Line(α -> α > 0 ? nextfloat(o) : o, α -> -2o)
        @test search(Backtracking(), noise, R).code == STALLED
        w = Watched(noise, R)
        r = search(Backtracking(; maxiter = 3), w, R)
        @test length(w.atφ) == 3
        @test r.code == LINESEARCH_FAILED
    end

    @testset "a Bisection converges onto a minimum, never onto a maximum" begin
        # φ′ has a minimum at 0.3 and a maximum at 2; the bracket stops at √eps relative width
        lf = Line(a -> (a - 1)^2, a -> -(a - R(0.3)) * (a - 2))
        for α₀ in (0.01, 1.0)
            r = search(Bisection(), lf, R; α = α₀)
            @test r.α ≈ R(0.3) rtol = 2sqrt(eps(R))
            @test r.code == SUCCESS
        end
        @test search(Bisection(), Line(a -> (a - 1)^2, a -> 2(a - 1)), R).α ≈ 1 atol = tol
    end

    @testset "a Bisection that cannot bracket never reports a floor" begin
        for lf in (Line(α -> (α - 1)^2, α -> -o), Line(α -> (α + 1)^2, α -> -o))
            r = search(Bisection(), lf, R; α = 0.01)
            @test r.code == LINESEARCH_FAILED
            @test r.α > 0
            @test r.φ == φ(lf, r.α)
        end
        forever = Line(α -> 1 - α, α -> -o)
        r = search(Bisection(), forever, R)
        @test r.code == SUCCESS
        @test r.α == R(65536)
        @test r.φ == 1 - r.α
        r = search(Bisection(; αmax = Inf), forever, R)
        @test r.code == LINESEARCH_FAILED
        @test r.φ == 1 - r.α
    end

    @testset "StrongWolfe line search (bracket + zoom)" begin
        lf = parabola(-3o)
        φ₀, d₀ = φ(lf, zero(R)), φ′(lf, zero(R))
        for α₀ in (0.1, 0.5, 1.0, 2.0)
            r = search(StrongWolfe(), lf, R; α = α₀)
            @test strong_wolfe(lf, r.α, φ₀, d₀, R(1e-4), R(0.9))
            @test r.code == SUCCESS
        end
        @test search(StrongWolfe(; c₂ = 1e-2), lf, R; α = 2.0).α ≈ 1 atol = sqrt(eps(R))
        @test search(StrongWolfe(), Line(a -> (a + 1)^2, a -> 2(a + 1)), R; α = 0.7).α ==
              R(0.7)
    end

    @testset "StrongWolfe reports a non-finite anchor instead of asserting" begin
        for lf in (Line(α -> R(NaN), α -> R(NaN)), Line(α -> 1 - α, α -> R(NaN)))
            sw = search(StrongWolfe(), lf, R; α = 0.7)
            bt = search(Backtracking(), lf, R; α = 0.7)
            @test sw.code == bt.code == NONFINITE
            @test sw.α == bt.α == R(0.7)
        end
    end

    @testset "Linesearch Integration Tests" begin
        # the ‖F‖² merit of a scalar Newton step on F(x) = eˣ(x³/2 - 5x² + 2x) + 2
        x₀ = R(-10 * rand(Random.Xoshiro(1234)))
        F(x) = exp(x) * (R(0.5) * x^3 - 5x^2 + 2x) + 2o
        J(x) = exp(x) * (R(0.5) * x^3 - 5x^2 + 2x) + exp(x) * (R(1.5) * x^2 - 10x + 2)
        d = -F(x₀) / J(x₀)
        lf = Line(α -> F(x₀ + α * d)^2, α -> 2F(x₀ + α * d) * J(x₀ + α * d) * d)
        r = search(Bisection(), lf, R)
        @test φ′(lf, r.α) ≈ 0 atol = tol
    end

    @testset "Linesearch T-consistency" begin
        for m in METHODS
            lf = Line(α -> (α - 2o)^2, α -> 2 * (α - 2o))
            @test search(m, lf, R).α isa R
        end
    end
end

@testset "the searches on arrays: Array and JLArray" begin
    for R in REAL_ELTYPES, m in METHODS, step in (ExactStep(), MeasuredSlope())
        x₀ = R.(range(0.5, 3; length = 8))
        results = map(ARRAY_BACKENDS) do AT
            x = AT(copy(x₀))
            for _ in 1:50
                lf = NewtonLine(x)
                # the residual floor: |x² - 2| is a few eps near √2 in each of the 8 terms
                φ(lf, zero(R)) ≤ length(x) * (8eps(R))^2 && break
                r = search(m, lf, R; step)
                @test r.code == SUCCESS
                x = lf.x .+ r.α .* lf.d
            end
            Array(x)
        end
        # the Newton iteration converges to √2 on both: |x - √2| ≤ |x² - 2| / 2x
        @test all(r -> all(isapprox.(r, sqrt(R(2)); rtol = 8eps(R))), results)
        # and the first search takes the same step on both
        lfA, lfJ = NewtonLine(x₀), NewtonLine(JLArray(x₀))
        rA, rJ = search(m, lfA, R; step), search(m, lfJ, R; step)
        @test rA.code == rJ.code
        @test rA.evaluations == rJ.evaluations
        @test rA.α ≈ rJ.α rtol = 8eps(R)
    end
end

@kernel function search_kernel!(αs, φs, codes, counts, @Const(lfs), @Const(α₀s), ls, step)
    i = @index(Global)
    lf = lfs[i]
    r = linesearch(ls, lf, step, φ(lf, zero(eltype(αs))), α₀s[i])
    αs[i] = r.α
    φs[i] = r.φ
    codes[i] = r.code
    counts[i] = r.evaluations
end

@testset "the searches run inside a KernelAbstractions kernel on CPU()" begin
    backend = KA_BACKEND
    # the Moré–Thuente set, the cubics of the step-floor and equal-merit tests, the kinks, the
    # cliff, and a Bisection line whose lower end stays at 0; one kernel launch per type
    lines(R) = (
        ([MoreThuente(R, kind) for kind in 1:6 for _ in MT_STEPS],
            [R(α) for _ in 1:6 for α in MT_STEPS]),
        (
            [Cubic((one(R), -2one(R), R(k), zero(R))) for k in (1e4, 1e6, 1e10, 1e12)] ∪
            [Cubic((one(R), -2one(R), 6one(R), -4one(R)))] ∪
            [Cubic(R(s) .* (1, -2, 1000, 0)) for s in (1e-8, 1.0, 1e8)],
            ones(R, 8)),
        ([Kink(R(a)) for a in (3e-5, 0.3, 3e5)], ones(R, 3)),
        ([Cliff()], ones(R, 1)),
        ([Rising(), Rising()], R[1, 1e16]))
    for R in REAL_ELTYPES, m in (METHODS..., Bisection(; αmax = Inf)),
        step in (MeasuredSlope(), InexactStep(0.1), ExactStep(), -0.5),
        (lfs, α₀s) in lines(R)

        ls = inR(R, m)
        stepr = inR(R, step)
        n = length(lfs)
        αs, φs = zeros(R, n), zeros(R, n)
        codes, counts = fill(MAXITERS, n), zeros(Int32, n)
        search_kernel!(backend)(αs, φs, codes, counts, lfs, α₀s, ls, stepr; ndrange = n)
        KernelAbstractions.synchronize(backend)
        host = [linesearch(ls, lf, stepr, φ(lf, zero(R)), α) for (lf, α) in zip(lfs, α₀s)]
        # The compiled kernel and the host may evaluate a polynomial of the line function a last
        # bit apart — measured on the `MoreThuente` lines for `Float32`, 1 case in 24, by 1 eps —
        # and a search that sits on its acceptance boundary then follows another path: it lands
        # elsewhere within the search's own accuracy, with another evaluation count. So the outcome
        # must agree, and each kernel result must keep the contract its method promises; the step
        # itself is not compared.
        @test codes == getfield.(host, :code)
        @test all(0 .<= counts .<= max_evaluations(ls))
        @test all(agrees(ls, LineSearchResult{R}(αs[i], φs[i], codes[i], counts[i]),
                      φ(lfs[i], zero(R))) for i in eachindex(αs))
    end
end

# An isbits line function with a combined `φφ′`, for the allocation and JET checks.
struct IsbitsCombined{L}
    lf::L
end
GeometricSolvers.φ(c::IsbitsCombined, α) = φ(c.lf, α)
GeometricSolvers.φ′(c::IsbitsCombined, α) = φ′(c.lf, α)
GeometricSolvers.φφ′(c::IsbitsCombined, α) = (φ(c.lf, α), φ′(c.lf, α))

# An isbits merit that is not finite from the edge on.
struct IsbitsEdge{R}
    edge::R
end
GeometricSolvers.φ(l::IsbitsEdge, α) = α < l.edge ? 1 - α : oftype(α, NaN)
GeometricSolvers.φ′(::IsbitsEdge, α) = -one(α)

@testset "the searches are isbits, inferred and allocation-free" begin
    for R in REAL_ELTYPES, m in METHODS,
        lf in (MoreThuente(R, 1), IsbitsCombined(MoreThuente(R, 1)), IsbitsEdge(R(1e-4))),
        step in (STEPS..., -0.5)
        ls, stepr = inR(R, m), inR(R, step)
        φ₀ = φ(lf, zero(R))
        r = @inferred linesearch(ls, lf, stepr, φ₀, one(R))
        @test isbits(r)
        @test min_allocated(linesearch, ls, lf, stepr, φ₀, one(R)) == 0
    end
end

@testset "JET: the searches are optimisable and error-free" begin
    @jet begin
        for R in REAL_ELTYPES, m in METHODS,
            L in (MoreThuente{R}, IsbitsCombined{MoreThuente{R}}, IsbitsEdge{R}),
            step in (STEPS..., -0.5)
            types = (typeof(inR(R, m)), L, typeof(inR(R, step)), R, R, R)
            JET.test_opt(linesearch, types)
            JET.test_call(linesearch, types)
        end
    end
end
