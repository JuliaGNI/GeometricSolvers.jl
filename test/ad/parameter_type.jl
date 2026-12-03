# A state built with parameters of one type solves with parameters of another, for every
# DifferentiationInterface back end of this environment: the contract of `init_state` and
# `solve!!`. A caller that cannot build its parameters before the solver, because they hold the
# solver, builds the state with `p = nothing` and passes the real parameters to each `solve!!`.
#
# The references are independent of the path under test: the closed-form Jacobian of the residual,
# and the solution of the own chunked ForwardDiff mode, whose state does not depend on the type of
# the parameters. An `AutoSparse` back end that detects its sparsity pattern in the preparation is
# the exception, and is checked to refuse other parameter types rather than to use a pattern found
# for the placeholder.

using ADTypes: AutoFiniteDiff, AutoForwardDiff, AutoSparse, KnownJacobianSparsityDetector
using FiniteDiff: FiniteDiff
using LinearAlgebra: Diagonal, norm
using SparseArrays: sparse
using SparseConnectivityTracer: TracerSparsityDetector
using SparseMatrixColorings: GreedyColoringAlgorithm
using Sparspak: Sparspak
using Test

using GeometricSolvers
using GeometricSolvers: jacobian!!, jvp!!, prepare_ad, prepare_jvp

const N_PT = 5
const PERM_PT = [2, 3, 4, 5, 1]

# The coefficient of the linear term: one for the placeholder, `p[i]` for real parameters.
coefficient(::Nothing, i) = 1.0
coefficient(p::AbstractVector, i) = p[i]

# `r_i = x_i³ + c_i x_i + x_{perm_i} - 1`, with `c = coefficient(p)`; the Jacobian is
# `Diagonal(3x² + c)` plus the permutation matrix of `PERM_PT`.
function coupled!(r, x, p)
    for i in eachindex(r)
        r[i] = x[i]^3 + coefficient(p, i) * x[i] + x[PERM_PT[i]] - 1
    end
    return r
end

function coupled_jacobian(x, p)
    J = Matrix(Diagonal(3 .* x .^ 2 .+ [coefficient(p, i) for i in eachindex(x)]))
    for i in eachindex(x)
        J[i, PERM_PT[i]] += 1
    end
    return J
end

const PATTERN_PT = sparse(coupled_jacobian(ones(N_PT), ones(N_PT)) .!= 0)

# A back end, whether it is a finite difference, and the problem it differentiates; the
# `AutoSparse` back ends have a known pattern, so that their state holds for every parameter type.
const BACKENDS_PT = [
    "AutoFiniteDiff" => (AutoFiniteDiff(), true, NonlinearProblem(coupled!)),
    "AutoSparse(AutoForwardDiff), jacobian_prototype" => (
        AutoSparse(AutoForwardDiff(); sparsity_detector = TracerSparsityDetector(),
            coloring_algorithm = GreedyColoringAlgorithm()),
        false, NonlinearProblem(coupled!; jacobian_prototype = PATTERN_PT)),
    "AutoSparse(AutoFiniteDiff), KnownJacobianSparsityDetector" => (
        AutoSparse(AutoFiniteDiff();
            sparsity_detector = KnownJacobianSparsityDetector(PATTERN_PT),
            coloring_algorithm = GreedyColoringAlgorithm()),
        true, NonlinearProblem(coupled!))
]

const X_PT = collect(1.0:N_PT) ./ 4
const P_PT = collect(2.0:(N_PT + 1))
const V_PT = collect(1.0:N_PT) ./ 3

# Every Jacobian here has a diagonal of at least 2 and one unit entry off it per row, so its
# smallest singular value is at least 1, and `‖F(x)‖ ≤ 1e-12` bounds `‖x - x*‖` by about 1e-12.
# The steps are switched off, so that only the residual test stops a solve.
const OPTIONS_PT = Options(Float64; f_abstol = 1.0e-12, f_reltol = 0.0, x_abstol = 0.0,
    x_reltol = 0.0)

@testset "a preparation with `nothing` differentiates at real parameters" begin
    @testset "$name" for (name, (backend, fd, prob)) in BACKENDS_PT
        # a finite difference is accurate to about the square root of eps
        rtol = fd ? 1.0e-6 : 8 * eps()
        prep = prepare_ad(backend, prob, zeros(N_PT), X_PT, nothing)
        J = zeros(N_PT, N_PT)
        jacobian!!(J, prep, prob, X_PT, P_PT)
        @test J ≈ coupled_jacobian(X_PT, P_PT) rtol = rtol
        # the placeholder still works after the real parameters
        jacobian!!(J, prep, prob, X_PT, nothing)
        @test J ≈ coupled_jacobian(X_PT, nothing) rtol = rtol

        Jv = zeros(N_PT)
        jvp!!(Jv, prep, prob, X_PT, V_PT, P_PT)
        @test Jv ≈ coupled_jacobian(X_PT, P_PT) * V_PT rtol = rtol

        jprep = prepare_jvp(backend, prob, zeros(N_PT), X_PT, nothing)
        fill!(Jv, 0)
        jvp!!(Jv, jprep, prob, X_PT, V_PT, P_PT)
        @test Jv ≈ coupled_jacobian(X_PT, P_PT) * V_PT rtol = rtol
    end
end

@testset "a solver built with `nothing` solves with real parameters" begin
    prob = NonlinearProblem(coupled!)
    x₀ = fill(0.5, N_PT)
    # the reference: the own chunked ForwardDiff mode, solved with the real parameters
    x_ref, st_ref = solve(prob, x₀, Newton(), P_PT; options = OPTIONS_PT)
    @test st_ref.code == SUCCESS
    @test norm(coupled!(zeros(N_PT), x_ref, P_PT)) ≤ OPTIONS_PT.f_abstol

    cases = [name => (Newton(; jacobian = backend), bprob)
             for (name, (backend, _, bprob)) in BACKENDS_PT]
    push!(cases,
        "AutoFiniteDiff, GMRES" => (
            Newton(; jacobian = AutoFiniteDiff(), linsolve = GMRES()), prob))
    @testset "$name" for (name, (method, bprob)) in cases
        solver = init(bprob, x₀, method, nothing; options = OPTIONS_PT)
        x, st,
        _ = GeometricSolvers.solve!!(
            solver.state, solver.prob, copy(x₀), solver.method, P_PT, solver.options)
        @test st.code == SUCCESS
        @test x ≈ x_ref rtol = 1.0e-10
    end
end

@testset "a stationarity solver built with `nothing` solves with real parameters" begin
    # `S = Σ x_i⁴ / 4 + c_i x_i² / 2 - x_i`, so `∇S = x³ + c x - 1`, separable, with one real root
    # per entry
    S(x, p) = sum(i -> x[i]^4 / 4 + coefficient(p, i) * x[i]^2 / 2 - x[i], eachindex(x))
    prob = StationarityProblem(S)
    x₀ = fill(0.5, N_PT)
    x_ref, st_ref = solve(prob, x₀, Newton(), P_PT; options = OPTIONS_PT)
    @test st_ref.code == SUCCESS
    # Here the residual itself is a finite-difference gradient, whose error of about 1e-8 bounds
    # how far the solve gets; the solve therefore stops on the default tolerances, and the
    # solution agrees with the reference to about that error. The placeholder's coefficient `1`
    # in place of `p_i ≥ 2` moves every entry of the solution by more than 0.05.
    solver = init(prob, x₀, Newton(; jacobian = AutoFiniteDiff()), nothing)
    x, st,
    _ = GeometricSolvers.solve!!(
        solver.state, solver.prob, copy(x₀), solver.method, P_PT, solver.options)
    @test st.code == SUCCESS
    @test x ≈ x_ref rtol = 1.0e-6
end

@testset "a sparsity pattern detected with `nothing` refuses other parameters" begin
    # the pattern depends on the type of the parameters: diagonal for the placeholder, coupled for
    # real parameters, so a pattern detected with the placeholder misses the coupling
    patterned!(r, x, ::Nothing) = (r .= x .^ 3 .- 1; r)
    patterned!(r, x, p::AbstractVector) = coupled!(r, x, p)
    prob = NonlinearProblem(patterned!)
    backend = AutoSparse(AutoForwardDiff(); sparsity_detector = TracerSparsityDetector(),
        coloring_algorithm = GreedyColoringAlgorithm())
    prep = prepare_ad(backend, prob, zeros(N_PT), X_PT, nothing)
    J = zeros(N_PT, N_PT)
    @test_throws r"^ArgumentError: the AutoSparse back end detected its sparsity pattern with parameters of type Nothing, and that pattern need not hold for parameters of type Vector\{Float64\}\..*$"s jacobian!!(
        J, prep, prob, X_PT, P_PT)
    # the parameters of the preparation's type still work
    jacobian!!(J, prep, prob, X_PT, nothing)
    @test J == Diagonal(3 .* X_PT .^ 2)
    # and a preparation with real parameters takes real parameters of other values
    rprep = prepare_ad(backend, prob, zeros(N_PT), X_PT, P_PT)
    jacobian!!(J, rprep, prob, X_PT, 2 .* P_PT)
    @test J ≈ coupled_jacobian(X_PT, 2 .* P_PT) rtol = 8 * eps()

    solver = init(prob, fill(0.5, N_PT), Newton(; jacobian = backend), nothing)
    @test_throws r"^ArgumentError: the AutoSparse back end detected its sparsity pattern with parameters of type Nothing, and that pattern need not hold for parameters of type Vector\{Float64\}\..*$"s GeometricSolvers.solve!!(
        solver.state, solver.prob, fill(0.5, N_PT), solver.method, P_PT, solver.options)
end
