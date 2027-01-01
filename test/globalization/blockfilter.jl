# `BlockFilter`, the filter globalization of a `Newton` step on the norms of the residual blocks: the
# method type and its adaptation, the accepted damping against a `BigFloat` evaluation of the filter
# test, solves with a solved block and with blocks of different scales, the entries of the filter
# against a reference on a growing `Vector`, the codes at the edges of a step, the partition, the
# refused combinations, and the regimes with their allocations and inference.

using ADTypes: AutoForwardDiff
using Adapt: Adapt
using GPUArraysCore: GPUArraysCore
using JET: JET, @test_opt
using JLArrays: JLArray
using LinearAlgebra: Diagonal, SymTridiagonal, diagind, mul!, norm
using Random: Xoshiro
using SparseArrays: nonzeros, nzrange, sparse
using Sparspak: Sparspak
using StaticArrays: SVector
using Test

using GeometricSolvers
using GeometricSolvers: LineSearch, ToReal, globalize!!, init_globalization, init_state,
                        insert_entry!, open_workspace!, passes_filter, primal_residual!!,
                        residual_buffer, rnorm, solve!!, start!!, step!!

include("../helpers/matrix.jl")
include("../helpers/jet.jl")

GPUArraysCore.allowscalar(false)

blocks(sets...) = BlockPartition(collect(sets), collect(sets))
filtered(partition; kwargs...) = Newton(; globalization = BlockFilter(partition; kwargs...))

# The adapted method, the started state and the residual of a solve from `x₀`.
function started(prob, x₀, p, m)
    m = Adapt.adapt(ToReal{real(eltype(x₀))}(), m)
    state = init_state(m, prob, x₀, p)
    Fx = primal_residual!!(residual_buffer(state), prob, x₀, p)
    return m, start!!(state, m, prob, x₀, Fx, p, rnorm(Fx)), Fx
end

# One step from a copy of `x₀`: the iterate, its residual, the state and the `StepInfo`.
function one_step(prob, x₀, p, m)
    x = copy(x₀)
    m, state, Fx = started(prob, x, p, m)
    return step!!(state, m, prob, x, Fx, p)
end

# The iterates and the `StepInfo`s of `n` steps from `x₀`.
function run_steps(prob, x₀, p, m, n)
    x = copy(x₀)
    m, state, Fx = started(prob, x, p, m)
    return map(1:n) do _
        x, Fx, state, info = step!!(state, m, prob, x, Fx, p)
        (; x = Array(x), info)
    end
end

# The problem with the residual `F(x, p)` and the Jacobian `J(x, p)` of vectors and matrices, and the
# count of the evaluations of `F`.
function counted(F, J)
    n = Ref(0)
    return NonlinearProblem((y, x, p) -> (n[] += 1; y .= F(x, p); y),
        (A, x, p) -> (A .= J(x, p); A)),
    n
end

# The coupled problems of an arctangent in `x₁` and a linear or a shifted block: `p = (s, t)` scales
# the row of `x₁` and the other rows. At the start of `DRIFT`, the second row of `weak_f` rounds to
# `5.6e-17` and not to zero, so the scale of its block there is tiny and not absent.
atan_J(x) = 1 / (1 + x^2)
function weak_f(x, p)
    return [p[1] * atan(x[1]), p[2] * (0.1 * x[2] + 0.2 * x[3] - 0.3), p[2] * (x[2] - x[3])]
end
function weak_j(x, p)
    return [p[1]*atan_J(x[1]) 0 0; 0 p[2]/10 p[2]/5; 0 p[2] -p[2]]
end
function drift_f(x, p)
    return weak_f(x, p) + [0, p[2] * (x[1] - 10)^2 / 10, 0]
end
drift_j(x, p) = weak_j(x, p) + [0 0 0; p[2] * (x[1] - 10)/5 0 0; 0 0 0]
plain_f(x, p) = [p[1] * atan(x[1]), p[2] * (x[2] - 1), p[2] * (x[3] - 1)]
plain_j(x, p) = [p[1]*atan_J(x[1]) 0 0; 0 p[2] 0; 0 0 p[2]]

const TWO_BLOCKS = blocks([1], [2, 3])
const THREE_BLOCKS = blocks([1], [2], [3])
const WEAK = (;
    F = weak_f, J = weak_j, partition = TWO_BLOCKS, x₀ = [10, 3, -4], maxiter = 12)
const DRIFT = (; F = drift_f, J = drift_j, partition = THREE_BLOCKS,
    x₀ = [10, 1.5, 0.75], maxiter = 30)
const PLAIN = (;
    F = plain_f, J = plain_j, partition = TWO_BLOCKS, x₀ = [10, 1, 1], maxiter = 12)

relative_tol(::Type{Float64}) = 1e-10
relative_tol(::Type{Float32}) = 1.0f-5

function solve_case(c, ::Type{R}, scales, m = filtered(c.partition; c.maxiter)) where {R}
    return solve(
        NonlinearProblem((y, x, p) -> (y .= c.F(x, p); y), (A, x, p) -> (
            A .= c.J(x, p); A)),
        R.(c.x₀), m, R.(scales); f_abstol = 0, f_reltol = relative_tol(R))
end

# The reference of the filter, written from its definition: the entries are vectors in a growing
# `Vector`, the oldest first.
below(a, b) = all(a .<= b)
scaled(θ, s) = [iszero(sᵢ) ? zero(sᵢ) : θᵢ / sᵢ for (θᵢ, sᵢ) in zip(θ, s)]
function reference_insert(entries, θ, s, capacity)
    any(e -> below(e, θ), entries) && return entries
    entries = filter(e -> !below(θ, e), entries)
    length(entries) == capacity &&
        deleteat!(entries, argmax([maximum(scaled(e, s)) for e in entries]))
    return push!(entries, θ)
end
function reference_passes(θ, entry, s, γ)
    margin = γ * norm(scaled(entry, s))
    return any(i -> s[i] > 0 && θ[i] / s[i] <= entry[i] / s[i] - margin, eachindex(s))
end

# The damping that the filter test accepts at the last of the iterates `xs`, in `BigFloat`.
function reference_damping(F, J, owners, xs, p; γ = big(1e-4), capacity = 16)
    p = big.(p)
    norms(x) = [norm(F(x, p)[I]) for I in owners]
    s, entries = zeros(BigFloat, length(owners)), Vector{BigFloat}[]
    for x in xs
        θ = norms(big.(x))
        s = max.(s, θ)
        entries = reference_insert(entries, θ, s, capacity)
    end
    x = big.(last(xs))
    d = -(J(x, p) \ F(x, p))
    α = big(1.0)
    for _ in 1:64
        θ = norms(x + α * d)
        all(e -> reference_passes(θ, e, s, γ), (norms(x), entries...)) && return α, d
        α /= 2
    end
    error("no damping down to 2^-63 passes the reference test")
end

@testset "construction, validation and adaptation" begin
    m = @inferred BlockFilter(TWO_BLOCKS)
    @test m isa BlockFilter{typeof(TWO_BLOCKS), Float64}
    @test !(m isa LineSearch)
    @test m.partition === TWO_BLOCKS
    @test (m.γ, m.max_entries, m.maxiter) === (1e-4, Int32(16), Int32(12))
    @test all(isconcretetype, fieldtypes(typeof(m)))

    build(partition, γ, k, n) = BlockFilter(partition; γ, max_entries = k, maxiter = n)
    m32 = @inferred build(TWO_BLOCKS, 1.0f-3, 3, 7)
    @test m32 isa BlockFilter{typeof(TWO_BLOCKS), Float32}
    @test (m32.γ, m32.max_entries, m32.maxiter) === (1.0f-3, Int32(3), Int32(7))
    @test BlockFilter(TWO_BLOCKS; γ = 1 // 8).γ === 0.125
    @test BlockFilter(TWO_BLOCKS; max_entries = 1, maxiter = 1).maxiter === Int32(1)

    # the bound of `γ` is `1/√m`
    one_block = blocks([1, 2, 3])
    @test BlockFilter(TWO_BLOCKS; γ = 0.7).γ === 0.7
    @test BlockFilter(one_block; γ = 0.8).γ === 0.8
    message = r"^ArgumentError: BlockFilter needs 0 < γ < 1/√m"
    @test_throws message BlockFilter(TWO_BLOCKS; γ = 0.8)
    @test_throws message BlockFilter(one_block; γ = 1)
    for γ in (0, -1, NaN, Inf)
        @test_throws message BlockFilter(TWO_BLOCKS; γ)
    end
    for n in (0, -1, Int64(typemax(Int32)) + 1)
        @test_throws r"^ArgumentError: BlockFilter needs 1 ≤ max_entries ≤ typemax\(Int32\)$" BlockFilter(
            TWO_BLOCKS; max_entries = n)
        @test_throws r"^ArgumentError: BlockFilter needs 1 ≤ maxiter ≤ typemax\(Int32\)$" BlockFilter(
            TWO_BLOCKS; maxiter = n)
    end
    @test_throws r"^MethodError: no method matching .*BlockFilter\(\)" BlockFilter()
    @test_throws r"^MethodError: no method matching .*BlockFilter\(; γ" BlockFilter(;
        γ = 1e-3)

    a = @inferred Adapt.adapt(ToReal{Float32}(), m)
    @test a isa BlockFilter{typeof(TWO_BLOCKS), Float32}
    @test a.partition === TWO_BLOCKS
    @test (a.γ, a.max_entries, a.maxiter) === (1.0f-4, Int32(16), Int32(12))
    @test_throws message Adapt.adapt(ToReal{Float32}(), BlockFilter(TWO_BLOCKS; γ = 1e-60))
end

@testset "the accepted damping in closed form, $R" for R in REAL_ELTYPES
    # three blocks whose first trial lowers none of them
    overshoot_f(x, p) = atan.(x)
    overshoot_j(x, p) = Diagonal(atan_J.(x))
    for (F, J, partition, x₀, first_damping) in (
        (plain_f, plain_j, TWO_BLOCKS, [10, 3, -4], 1),
        (plain_f, plain_j, TWO_BLOCKS, [10, 1, 1], 1 / 8),
        (overshoot_f, overshoot_j, THREE_BLOCKS, [3, 4, 10], 1 / 4))
        p = R[1, 1]
        prob, n = counted(F, J)
        x = R.(x₀)
        m, state, Fx = started(prob, x, p, filtered(partition))
        xs = [copy(x)]
        for k in 1:2
            n[] = 0
            α, d = reference_damping(F, J, partition.owners, xs, p)
            k == 1 && @test α == first_damping
            start = copy(x)
            x, Fx, state, info = step!!(state, m, prob, x, Fx, p)
            push!(xs, copy(x))
            @test eltype(x) === R && info isa StepInfo{R}
            @test info.code == SUCCESS
            @test isapprox(x, start + α * d; rtol = 100 * eps(R))
            @test isapprox(info.stepnorm, α * norm(d); rtol = 100 * eps(R))
            @test info.shortened == (α < 1)
            @test !info.limited && !info.promoted && info.failures == 0
            @test Fx == F(x, p)
            @test isapprox(info.fnorm, norm(Fx); rtol = 8 * eps(R))
            @test n[] == 1 - Int(log2(α))
        end
    end
end

@testset "a solved block gives no progress, $R" for R in REAL_ELTYPES
    for (c, scales) in ((WEAK, (1, 1)), (WEAK, (3e-8, 3e-8)), (DRIFT, (1, 1)), (
        PLAIN, (1, 1)))
        x, status = solve_case(c, R, scales)
        @test eltype(x) === R
        @test status.code == SUCCESS
        @test abs(x[1]) ≤ 1e-5
    end
    for c in (WEAK, PLAIN)
        @test solve_case(c, R, (1, 1), Newton())[2].code != SUCCESS
    end
end

@testset "the scale of the blocks, $R" for R in REAL_ELTYPES
    for c in (WEAK, DRIFT, PLAIN)
        for scales in ((3e8, 3e8), (3e-8, 3e-8), (3e8, 3e-8))
            x, status = solve_case(c, R, scales)
            @test eltype(x) === R
            @test status.code == SUCCESS
            @test abs(x[1]) ≤ 1e-5
        end
        # a scaling of both rows by a power of two leaves the direction and the damping
        prob, _ = counted(c.F, c.J)
        m = filtered(c.partition; c.maxiter)
        ref = run_steps(prob, R.(c.x₀), R[1, 1], m, 6)
        @test any(r -> r.info.shortened, ref)
        for k in (-20, 20)
            run = run_steps(prob, R.(c.x₀), fill(R(2)^k, 2), m, 6)
            for (a, b) in zip(run, ref)
                @test a.info.code == b.info.code == SUCCESS
                @test isapprox(a.info.stepnorm, b.info.stepnorm; rtol = 100 * eps(R))
                @test a.info.shortened == b.info.shortened
            end
        end
    end
end

# The workspace of a filter for an iterate of zeros.
function workspace(::Type{R}, partition; kwargs...) where {R}
    x = zeros(R, partition.n)
    g = init_globalization(BlockFilter(partition; kwargs...), LUFactorization(), x, x)
    open_workspace!(g)
    return g
end
entries(g) = [g.entries[:, j] for j in 1:(g.count)]

@testset "insertion, dominance and eviction, $R" for R in REAL_ELTYPES
    rng = Xoshiro(1)
    evictions, dominated, removed = 0, 0, 0
    for partition in (TWO_BLOCKS, THREE_BLOCKS), _ in 1:200

        nblocks = length(partition.owners)
        g = workspace(R, partition; max_entries = 3)
        reference = Vector{R}[]
        # the last block of some runs is zero throughout, so that its scale is zero
        zero_block = rand(rng, Bool)
        units = [10.0^rand(rng, -3:3) for _ in 1:nblocks]
        for _ in 1:12
            θ = R.(units .* rand(rng, 0:9, nblocks))
            zero_block && (θ[end] = 0)
            iszero(θ) && continue
            g.s .= max.(g.s, θ)
            before = reference
            reference = reference_insert(reference, θ, copy(g.s), 3)
            insert_entry!(g, θ)
            @test entries(g) == reference
            @test g.count ≤ 3
            dominated += reference === before
            survivors = count(e -> e in reference, before)
            removed += any(e -> below(θ, e), before)
            evictions += reference !== before &&
                         survivors < count(e -> !below(θ, e), before)
        end
    end
    @test min(evictions, dominated, removed) > 20 # each rule ran

    # an entry equal to the new one counts as one
    g = workspace(R, TWO_BLOCKS)
    g.s .= 2
    foreach(_ -> insert_entry!(g, R[1, 2]), 1:2)
    @test entries(g) == [[1, 2]]
end

@testset "the filter in a solve, $R" for R in REAL_ELTYPES
    prob, _ = counted(WEAK.F, WEAK.J)
    p = R[1, 1]
    for (capacity, largest) in ((1, 1), (3, 2)) # with `largest` the largest count of the entries
        m, state, Fx = started(
            prob, R.(WEAK.x₀), p, filtered(TWO_BLOCKS; max_entries = capacity))
        x = R.(WEAK.x₀)
        reference, s, counts = Vector{R}[], zeros(R, 2), Int[]
        for _ in 1:6
            θ = [rnorm(Fx[I]) for I in TWO_BLOCKS.owners]
            s = max.(s, θ)
            reference = reference_insert(reference, θ, s, capacity)
            x, Fx, state, info = step!!(state, m, prob, x, Fx, p)
            @test info.code == SUCCESS
            @test state.g.s == s
            @test entries(state.g) == reference
            push!(counts, state.g.count)
        end
        @test maximum(counts) == largest
        x, status = solve_case(
            WEAK, R, (1, 1), filtered(TWO_BLOCKS; max_entries = capacity))
        @test status.code == SUCCESS && status.iterations > 3
        @test abs(x[1]) ≤ 1e-5
    end

    # a trial that passes each entry but not the current iterate, which an entry dominates
    g = workspace(R, TWO_BLOCKS)
    g.s .= (1, 3)
    insert_entry!(g, R[1, 1])
    g.θ .= (1, 3)
    insert_entry!(g, g.θ)
    @test g.count == 1
    g.θt .= (0.87, 3)
    @test !passes_filter(g, R(0.1))
    g.θt .= (0.85, 3)
    @test passes_filter(g, R(0.1))
    # the margin is that of the formula: with one entry `(1, 1)` it is `γ √2`
    g.s .= 1
    g.θ .= 1
    g.θt .= (1 - 0.1 * 1.41, 1)
    @test !passes_filter(g, R(0.1))
    g.θt .= (1 - 0.1 * 1.42, 1)
    @test passes_filter(g, R(0.1))
    # a trial with the norms of the iterate does not pass a margin below its round-off
    g.θt .= g.θ
    @test !passes_filter(g, eps(R)^2)
    # a trial at the margin passes: with one block the margin is `γ θ`
    g = workspace(R, blocks([1, 2, 3]))
    g.s .= 1
    g.θ .= 1
    g.θt .= 0.875
    @test passes_filter(g, R(0.125))
    g.θt .= 0.875 + eps(R)
    @test !passes_filter(g, R(0.125))
    # a trial that passes the current iterate but not an entry
    g = workspace(R, TWO_BLOCKS)
    g.s .= 4
    g.θ .= (2, 2)
    g.θt .= (3, 1)
    @test passes_filter(g, R(0.1))
    insert_entry!(g, R[2, 1])
    @test !passes_filter(g, R(0.1))

    # a step raises the scales before it evicts: with the scales `(8, 9)` of the two entries the
    # first one would leave, and with `(16, 9)` the second one does
    shifted = NonlinearProblem((y, x, p) -> (y .= x; y), (A, x, p) -> (A .= R[1 0; 0 1]; A))
    g = workspace(R, blocks([1], [2]); max_entries = 2)
    for θ in (R[8, 1], R[1, 9])
        g.s .= max.(g.s, θ)
        insert_entry!(g, θ)
    end
    x = R[16, 0.5]
    globalize!!(
        g, BlockFilter(blocks([1], [2])), shifted, copy(x), copy(x), -x, nothing, nothing)
    @test g.s == [16, 9]
    @test entries(g) == [[8, 1], [16, 0.5]]
end

@testset "two solves on one solver, and a step outside a solve, $R" for R in REAL_ELTYPES
    prob, _ = counted(WEAK.F, WEAK.J)
    p, x₀ = R[1, 1], R.(WEAK.x₀)
    solver = init(
        prob, x₀, filtered(TWO_BLOCKS), p; f_abstol = 0, f_reltol = relative_tol(R))
    runs = map(1:2) do _
        xs = Vector{R}[]
        _, status = solve!(
            solver, copy(x₀), p; callback = (x, Fx, st) -> (push!(xs, copy(x)); false))
        (; xs, status)
    end
    @test runs[1].status.code == SUCCESS
    @test length(runs[1].xs) > 3
    @test runs[1].xs == runs[2].xs
    @test runs[1].status.code == runs[2].status.code

    # a state that no `start!!` saw, and one that `solve!!` returned
    m = Adapt.adapt(ToReal{R}(), filtered(TWO_BLOCKS))
    state = init_state(m, prob, x₀, p)
    _, status, closed = solve!!(state, prob, copy(x₀), m, p)
    @test status.code == SUCCESS
    F₀ = prob.F(similar(x₀), x₀, p)
    for st in (init_state(m, prob, x₀, p), closed)
        x₊, F₊, _, info = step!!(st, m, prob, copy(x₀), copy(F₀), p)
        @test info.code == NONFINITE
        @test iszero(info.stepnorm) && info.failures == 0
        @test x₊ == x₀ && F₊ == F₀
    end
    # the next start leaves nothing of the solve before it
    @test closed.g.count > 0 && !iszero(closed.g.s)
    reopened = start!!(closed, m, prob, copy(x₀), F₀, p, rnorm(F₀))
    @test reopened.g.count == 0 && iszero(reopened.g.s)
end

@testset "the codes at the edges of a step, $R" for R in REAL_ELTYPES
    partition = blocks([1], [2])
    m = filtered(partition)
    x₀ = R[1, 1]
    # the step of a residual and a Jacobian from `x₀`: whether it kept `x₀` and its residual, with the
    # code, the failures and the count of the trials
    function edge(F, J, x₀ = x₀, m = m)
        prob, n = counted(F, J)
        x₊, F₊, _, info = one_step(prob, x₀, nothing, m)
        F₀ = F(x₀, nothing)
        kept = x₊ == x₀ && isequal(F₊, F₀) && iszero(info.stepnorm) && !info.shortened &&
               !info.limited && isequal(info.fnorm, rnorm(F₀))
        return (; info.code, info.failures, kept, trials = n[] - 1), x₊, info
    end
    rejected(code, failures, trials) = (;
        code, failures = Int32(failures), kept = true, trials)
    eye(x, p) = R[1 0; 0 1]

    # a residual norm that is not finite, and a direction that is not
    for bad in (R(NaN), R(Inf))
        @test edge((x, p) -> [x[1], bad], eye)[1] == rejected(NONFINITE, 0, 0)
    end
    big_f(x, p) = [floatmax(R), zero(R)]
    @test edge(big_f, (x, p) -> R[0.01 0; 0 1])[1] == rejected(NONFINITE, 0, 0)
    # either of them alone, which `globalize!!` sees where the other one is finite
    prob, n = counted((x, p) -> x, eye)
    for (Fx, d) in ((R[NaN, 1], R[-1, -1]), (R[Inf, 1], R[-1, -1]), (R[1, 1], R[-1, Inf]))
        g = workspace(R, partition)
        x₊, F₊, _, info = globalize!!(
            g, m.globalization, prob, copy(x₀), Fx, d, nothing, nothing)
        @test info.code == NONFINITE && x₊ == x₀ && F₊ === Fx && iszero(info.stepnorm)
        @test g.count == 0 && iszero(g.s)
    end
    @test n[] == 0

    # an exact root, which leaves the filter as it is
    @test edge((x, p) -> x .- 1, eye)[1] == rejected(SUCCESS, 0, 0)
    state = one_step(counted((x, p) -> x .- 1, eye)[1], x₀, nothing, m)[3]
    @test state.g.count == 0

    # a residual that is not finite beyond half of the full step, although the other block is solved
    for bad in (R(NaN), R(Inf))
        _, x₊, info = edge((x, p) -> [x[1], x[2] < 0.5 ? bad : x[2]], eye)
        @test info.code == SUCCESS && info.shortened && info.failures == 0
        @test x₊ == [0.5, 0.5] && info.stepnorm ≈ sqrt(R(2)) / 2
    end

    # a singular factor, before the filter reads the residual
    @test edge((x, p) -> ones(R, 2), (x, p) -> R[1 2; 2 4])[1] == rejected(SINGULAR, 0, 0)

    # no trial lowers a block: `maxiter` trials, and one of them where `maxiter = 1`
    @test edge((x, p) -> x, (x, p) -> R[-1 0; 0 -1])[1] ==
          rejected(LINESEARCH_FAILED, 1, 12)
    @test edge((x, p) -> x, (x, p) -> R[-1 0; 0 -1], x₀, filtered(partition; maxiter = 1))[1] ==
          rejected(LINESEARCH_FAILED, 1, 1)
    # one block that rises is a failed search, where the other one is constant
    @test edge((x, p) -> [one(R), x[2]], (x, p) -> R[1 0; 0 -1])[1] ==
          rejected(LINESEARCH_FAILED, 1, 12)
    # so is a last trial that is not finite
    @test edge((x, p) -> [x[1], x == x₀ ? one(R) : R(NaN)], eye)[1] ==
          rejected(LINESEARCH_FAILED, 1, 12)

    # every trial point rounds to `x`; a residual that differs there shows that the point decides
    far(x, p) = R[4/eps(R) 0; 0 4/eps(R)]
    @test edge((x, p) -> ones(R, 2), far)[1] == rejected(STALLED, 0, 12)
    calls = Ref(0)
    @test edge((x, p) -> fill(R(calls[] += 1), 2), far)[1].code == STALLED
    # the residual is constant along the direction, exactly and up to its round-off
    @test edge((x, p) -> ones(R, 2), eye)[1] == rejected(STALLED, 0, 12)
    shifted(k) = (x, p) -> x == x₀ ? ones(R, 2) : fill(1 + k * eps(R), 2)
    @test edge(shifted(4), eye)[1] == rejected(STALLED, 0, 12)
    @test edge(shifted(8), eye)[1] == rejected(LINESEARCH_FAILED, 1, 12)
    @test edge(shifted(-8), eye)[1] == rejected(LINESEARCH_FAILED, 1, 12)
end

@testset "the partition and the blocks it names, $R" for R in REAL_ELTYPES
    prob, _ = counted(WEAK.F, WEAK.J)
    p, x₀ = R[1, 1], R.(WEAK.x₀)
    for n in (2, 4)
        @test_throws r"^ArgumentError: the index count .*BlockFilter.* length 3 " init_state(
            filtered(BlockPartition(n, 2)), prob, x₀, p)
    end

    options = Options(R; f_abstol = 0, f_reltol = relative_tol(R))
    function trace(prob, m, x₀, p = p)
        iterates = Vector{R}[]
        _, status = solve(prob, x₀, m, p; options,
            callback = (x, Fx, st) -> (push!(iterates, copy(x)); false))
        @test status.code == SUCCESS
        return iterates, status
    end
    # the overlap of the subdomains, and the block residuals of the problem, change nothing
    owners = [[1], [2, 3]]
    ref = trace(prob, filtered(BlockPartition(owners, owners)), x₀)
    @test any(k -> norm(ref[1][k + 1] - ref[1][k]) > 1, 1:(length(ref[1]) - 1))
    @test trace(prob, filtered(BlockPartition([[1, 2], [1, 2, 3]], owners)), x₀) == ref
    unread(i) = (f, xᵢ, x, p) -> error("the filter reads no block residual")
    three = NonlinearProblem(prob.F, prob.J; block_residuals = ntuple(unread, 3))
    @test trace(three, filtered(BlockPartition(owners, owners)), x₀) == ref

    # the same system with its fields interleaved
    field_f(x, p) = [atan(x[1]), atan(x[2]), x[3] + x[1] / 10 - 1, 2 * x[4] - x[3]]
    field_j(x, p) = R[atan_J(x[1]) 0 0 0; 0 atan_J(x[2]) 0 0; 0.1 0 1 0; 0 0 -1 2]
    q = [1, 3, 2, 4] # the unknown `q[k]` of the system is the unknown `k` of the interleaved one
    stacked, _ = counted(field_f, field_j)
    mixed, _ = counted((z, p) -> field_f(z[q], p)[q], (z, p) -> field_j(z[q], p)[q, q])
    start = R[10, -10, 0, 0]
    xs, a = trace(stacked, filtered(blocks([1, 2], [3, 4])), start)
    zs, b = trace(mixed, filtered(blocks([1, 3], [2, 4])), start[q])
    @test a.iterations == b.iterations
    @test all(k -> isapprox(zs[k][q], xs[k]; rtol = 1000 * eps(R)), eachindex(xs, zs))
end

@testset "the refused combinations" begin
    bf = BlockFilter(blocks([1], [2]))
    refused(option) = Regex("^ArgumentError: .*BlockFilter.*" * option)
    @test_throws refused("reuse") Newton(; globalization = bf, reuse = 1)
    @test_throws refused("reuse") QuasiNewton(3; globalization = bf)
    @test_throws refused("reuse") Newton(;
        globalization = bf, reuse = 3, update = BroydenUpdate(2))
    for linsolve in (GMRES(), BiCGStab(), DQGMRES(), MINRESQLP())
        name = string(nameof(typeof(linsolve)))
        @test_throws refused(name) Newton(; globalization = bf, linsolve)
    end
    @test_throws refused("KroneckerFactorization") Newton(;
        globalization = bf, linsolve = KroneckerFactorization())

    m = Newton(; globalization = bf, linsolve = QRFactorization())
    least! = LeastSquaresProblem((y, x, p) -> (y .= x .- 1; y))
    @test_throws refused("LeastSquaresProblem") init_state(m, least!, [2.0, 3.0], nothing)
    value = NonlinearProblem((x, p) -> x .- 1)
    for x in (2.0, SVector(2.0, 3.0))
        @test_throws refused("Number or a StaticArray") init_state(m, value, x, nothing)
        @test_throws refused("Number or a StaticArray") solve(value, x, m)
        xs = [x, x]
        @test KernelAbstractions.get_backend(xs) == KA_BACKEND
        @test_throws refused("solve_batch!") solve_batch!(xs, value, m)
        @test xs == [x, x]
    end
end

# A coupled system of two fields `u` and `v` on 20 points each, `K atan.(x .- 1) = 0` with the root
# `1`: the diagonal blocks of `K` are discrete Laplacians with a shift, the others multiples of the
# identity, and the equations of `v` have another unit. The full step from `x₀` overshoots in `u`.
# No function indexes a scalar.
const N_FIELD = 20
function field_matrix(::Type{R}) where {R}
    L = Matrix(SymTridiagonal(fill(R(4), N_FIELD), fill(R(-1), N_FIELD - 1)))
    C = Matrix(Diagonal(fill(R(0.5), N_FIELD)))
    return [L -C; R(0.01)*C R(0.01)*L]
end
field_start(::Type{R}) where {R} = [fill(R(4), N_FIELD); fill(R(0.9), N_FIELD)]
fields_f!(y, x, K) = (mul!(y, K, atan.(x .- 1)); y)
fields_j!(J, x, K) = (J .= K ./ (1 .+ (transpose(x) .- 1) .^ 2); J)
function fields_sparse_j!(J, x, K)
    for j in axes(J, 2), k in nzrange(J, j)

        nonzeros(J)[k] = nonzeros(K)[k] / (1 + (x[j] - 1)^2)
    end
    return J
end
const FIELDS = BlockPartition(2 * N_FIELD, 2; overlap = 0)
at_root(x, root = 1) = norm(Array(x) .- root) ≤ 100 * sqrt(eps(real(eltype(x))))

@testset "the factorisations and the Jacobian sources, $R" for R in REAL_ELTYPES
    K, x₀ = field_matrix(R), field_start(R)
    options = Options(R; f_abstol = 0, f_reltol = 100 * eps(R))
    bf = BlockFilter(FIELDS)
    for linsolve in (LUFactorization(), QRFactorization(), SVDFactorization()),
        prob in (NonlinearProblem(fields_f!, fields_j!), NonlinearProblem(fields_f!)),
        refinement in (NoRefinement(), Refinement())
        m = Newton(; linsolve, refinement, globalization = bf)
        host, device = map(ARRAY_BACKENDS) do AT
            x, status = solve(prob, AT(x₀), m, AT(K); options)
            @test x isa AT{R, 1}
            @test status.code == SUCCESS && at_root(x)
            run_steps(prob, AT(x₀), AT(K), m, 5)
        end
        @test any(r -> r.info.shortened, host)
        for (a, b) in zip(host, device)
            @test isapprox(b.x, a.x; rtol = 1000 * eps(R))
            @test a.info.shortened == b.info.shortened
        end
    end
    # the index sets are on the device of the iterate, so that no trial copies them there
    for AT in ARRAY_BACKENDS
        g = init_globalization(bf, LUFactorization(), AT(x₀), AT(x₀))
        @test g.owners isa Vector{AT{Int, 1}}
        @test map(Array, g.owners) == FIELDS.owners
    end
    # an AD back end of the method on a problem with an analytic Jacobian, and a callable
    for jacobian in (AutoForwardDiff(), fields_j!)
        x, status = solve(NonlinearProblem(fields_f!, fields_j!), x₀,
            Newton(; jacobian, globalization = bf), K; options)
        @test status.code == SUCCESS && at_root(x)
    end

    # a sparse Jacobian
    S = sparse(K)
    prob = NonlinearProblem(fields_f!, fields_sparse_j!; jacobian_prototype = S)
    for linsolve in (LUFactorization(), UMFPACKFactorization())
        R === Float32 && linsolve isa UMFPACKFactorization && continue
        x, status = solve(prob, x₀, Newton(; linsolve, globalization = bf), S; options)
        @test status.code == SUCCESS && at_root(x)
    end

    # a symmetric positive definite Jacobian, which `LDLT` and Cholesky need, and a regularised one
    A = Matrix(SymTridiagonal(fill(R(4), 4), fill(R(-1), 3)))
    spd_f!(y, x, A) = (mul!(y, A, x .- 1); y .+= x .^ 3 .- 1; y)
    function spd_j!(J, x, A)
        J .= A
        view(J, diagind(J)) .+= 3 .* x .^ 2
        return J
    end
    for linsolve in (LDLTFactorization(), CholeskyFactorization()),
        prob in (NonlinearProblem(spd_f!, spd_j!), NonlinearProblem(spd_f!)),
        regularization in (0, 1e-3), AT in ARRAY_BACKENDS
        m = Newton(; linsolve, regularization,
            globalization = BlockFilter(BlockPartition(4, 2)))
        x, status = solve(prob, AT(R[3, -2, 4, 2]), m, AT(A); f_reltol = 1000 * eps(R))
        @test status.code == SUCCESS && at_root(x)
    end
end

@testset "a factorisation precision below that of the iterate" begin
    K, x₀ = field_matrix(Float64), field_start(Float64)
    for linsolve in (
            LUFactorization(Float32), QRFactorization(Float32), SVDFactorization(Float32)),
        prob in (NonlinearProblem(fields_f!, fields_j!), NonlinearProblem(fields_f!)),
        refinement in (NoRefinement(), Refinement()), AT in ARRAY_BACKENDS
        m = Newton(; linsolve, refinement, globalization = BlockFilter(FIELDS))
        x, status = solve(prob, AT(x₀), m, AT(K); f_reltol = 1e-12)
        @test x isa AT{Float64, 1}
        @test status.code == SUCCESS && at_root(x)
    end
end

@testset "after a RAS sweep, $R" for R in REAL_ELTYPES
    K = field_matrix(R)
    sets = (1:N_FIELD, (N_FIELD + 1):(2 * N_FIELD))
    function field_residual(I, O)
        return function (f, xᵢ, x, K)
            mul!(f, view(K, I, I), atan.(xᵢ .- 1))
            mul!(f, view(K, I, O), atan.(view(x, O) .- 1), one(R), one(R))
            return f
        end
    end
    block_residuals = (field_residual(sets...), field_residual(reverse(sets)...))
    start = [fill(R(2.2), N_FIELD); fill(R(1.5), N_FIELD)]
    for linsolve in (LUFactorization(), QRFactorization(), SVDFactorization()),
        J in (fields_j!, nothing)

        prob = NonlinearProblem(fields_f!, J; block_residuals)
        m = Multiplicative(
            RAS(FIELDS), Newton(; linsolve, globalization = BlockFilter(FIELDS)))
        x, status = solve(prob, start, m, K; f_abstol = 0, f_reltol = 100 * eps(R))
        @test eltype(x) === R
        @test status.code == SUCCESS && at_root(x)
    end
end

@testset "a complex iterate, $T" for T in filter(T -> !(T <: Real), ELTYPES)
    q = T[3 + 4im, -5 + 12im, 3 - 4im, 8im] # the squares of the root
    root = T[2 + im, 2 + 3im, 2 - im, 2 + 2im]
    square_f!(y, x, q) = (y .= x .* x .- q; y)
    square_j!(J, x, q) = (fill!(J, 0); view(J, diagind(J)) .= 2 .* x; J)
    for linsolve in (LUFactorization(), QRFactorization(), SVDFactorization()),
        AT in ARRAY_BACKENDS

        m = Newton(; linsolve, globalization = BlockFilter(blocks([1, 2], [3, 4])))
        x, status = solve(NonlinearProblem(square_f!, square_j!),
            AT(T[0.3 + 0.1im, 0.1 + im, 0.2 - 0.1im, 1 + im]), m, AT(q))
        @test x isa AT{T, 1}
        @test status.code == SUCCESS
        @test at_root(x, root)
    end
end

# A step of a started solve from `(x₀, F₀)`, which the step before has overwritten.
function step_from!(state, m, prob, x, Fx, p, x₀, F₀)
    open_workspace!(state.g)
    copyto!(x, x₀)
    copyto!(Fx, F₀)
    return step!!(state, m, prob, x, Fx, p)
end

@testset "allocations and inference, $R" for R in REAL_ELTYPES
    f!(y, x, p) = (y .= p .* atan.(x); y)
    function j!(J, x, p)
        fill!(J, 0)
        for i in eachindex(x)
            J[i, i] = p * atan_J(x[i])
        end
        return J
    end
    prob = NonlinearProblem(f!, j!)
    x, p = R[10, 3, 4], R(2)
    m, state, Fx = started(prob, x, p, filtered(TWO_BLOCKS))
    x₀, F₀ = copy(x), copy(Fx)
    info = step_from!(state, m, prob, x, Fx, p, x₀, F₀)[4]
    @test info.code == SUCCESS && info.shortened
    @test min_allocated(step_from!, state, m, prob, x, Fx, p, x₀, F₀) == 0
    # a step that fills the filter and evicts an entry, and a failed search
    g = workspace(R, TWO_BLOCKS; max_entries = 2)
    g.s .= 9
    full!(g, a, b, c) = (
        g.count = 0; insert_entry!(g, a); insert_entry!(g, b); insert_entry!(g, c))
    @test min_allocated(full!, g, R[1, 9], R[9, 1], R[5, 5]) == 0
    @test g.count == 2
    wrong = NonlinearProblem(f!, (J, x, p) -> (j!(J, x, p); J .*= -1; J))
    m₂, state₂, F₂ = started(wrong, x, p, filtered(TWO_BLOCKS))
    @test step_from!(state₂, m₂, wrong, x, F₂, p, x₀, F₀)[4].code == LINESEARCH_FAILED
    @test min_allocated(step_from!, state₂, m₂, wrong, x, F₂, p, x₀, F₀) == 0
    # the control: the barrier sees an allocation where there is one
    @test min_allocated(collect, SVector{2, R}(1, 2)) > 0

    @inferred step_from!(state, m, prob, x, Fx, p, x₀, F₀)
    @jet @test_opt step!!(state, m, prob, x, Fx, p)
end
