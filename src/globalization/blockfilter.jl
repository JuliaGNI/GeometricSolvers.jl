"""
    BlockFilter(partition; γ = 1e-4, max_entries = 16, maxiter = 12)

The filter globalization of [`Newton`](@ref) on the norms of the residual blocks:
`Newton(; globalization = BlockFilter(partition))`. The owner sets of the
[`BlockPartition`](@ref) `partition` split the residual into blocks, and the filter holds the block
norms of earlier iterates of the solve. It is not a [`LineSearch`](@ref): it backtracks along the
Newton direction, but it compares the vector of block norms and not the norm of the whole residual.
So a block with large entries does not hide the progress of another one.

With ``θ_i(x) = \\|F_i(x)\\|_2`` over the owner set of block `i`, and the scale ``s_i`` the largest
``θ_i`` at the iterates from which the solve has taken a step, the current one included, a trial
passes an entry ``θ^{(j)}`` when at least one block with ``s_i > 0`` satisfies

```math
\\frac{θ_i(x + α d)}{s_i} \\le
    \\frac{θ_i^{(j)}}{s_i} - γ\\, \\Big\\|\\big(θ_l^{(j)} / s_l\\big)_{s_l > 0}\\Big\\|_2 .
```

A step tries ``α = 1, 1/2, 1/4, …``, at most `maxiter` trials, and accepts the first one whose
block norms are all finite and that passes the block norms of the current iterate and every entry
of the filter. An accepted step with ``α < 1`` sets `shortened` in its [`StepInfo`](@ref). A trial
costs one evaluation of `F` and one norm per block, and an accepted step costs no evaluation beyond
those of its trials.

The filter is that of Gould, Leyffer and Toint (2004), who combine it with a trust region. The
backtracking, the scales ``s_i`` and the margin, ``γ`` times the norm of all scaled blocks of the
entry, are this package's form. A block whose norm is zero or at its round-off gives no progress
under this margin while another block is large.

An accepted step may raise the norm of the whole residual, because one block decides it. No global
convergence is claimed: the filter can accept steps along which the iterates move away from a root,
and a search can fail.

# The entries

Each step raises the scales to the block norms of the current iterate, and then adds these norms to
the filter. An entry dominates another one when it is at most as large in every block. The new norms
remove each entry that they dominate, and are not added where an entry dominates them. Where
`max_entries` entries remain, the entry with the largest ``\\max_i θ_i^{(j)} / s_i`` is removed
first. Each solve starts with no entry and with scales of zero. A step that returns `NONFINITE`,
`SINGULAR` or `SUCCESS` at a root, as below, changes neither the entries nor the scales.

# Edges

Each edge but an accepted trial keeps the iterate and the residual:

- a factorisation that reports a singular Jacobian gives `SINGULAR`, before the filter reads the
  residual;
- a residual norm or a direction norm that is not finite, and a step on a state that no
  [`start!!`](@ref) saw or that [`solve!!`](@ref) returned, give `NONFINITE`;
- ``F(x) = 0`` otherwise gives `SUCCESS` with a step of zero norm and no evaluation of `F`;
- a trial with a block norm that is not finite is rejected;
- where all `maxiter` trials are rejected, the step returns `STALLED` if the last trial point equals
  `x` in every entry, or if each block norm there differs from that at `x` by no more than the
  round-off ``4\\,\\mathrm{eps}\\,θ_i(x)``, and `LINESEARCH_FAILED` otherwise.

With `regularization = μ > 0` the direction solves ``(J + μ I) d = -F``, and a small step along it
need not lower any block, so a search can fail there.

# Fields

- `partition::P`: the [`BlockPartition`](@ref). The filter reads its owner sets on the residual of
  the whole system. It reads neither its subdomains nor the block residuals of the problem, so the
  number of blocks need not be that of a [`BlockResidual`](@ref).
- `γ::R`: the margin, ``0 < γ < 1/\\sqrt{m}`` for `m` blocks in the type of `γ`.
- `max_entries::Int32`: the largest number of entries, at least 1. The state allocates them once.
- `maxiter::Int32`: the largest number of trials of a step, at least 1.

[`ToReal`](@ref) converts `γ` to the real type of the iterate and keeps the partition. Any other
value raises an `ArgumentError`, also one that the conversion moves out of its range.

# Where it runs

The iterate is an `AbstractVector` that is not static, on the host or on a device. `Newton` raises
an `ArgumentError` for `reuse = k`, a matrix-free linear method ([`matrix_free`](@ref)) and a
[`KroneckerFactorization`](@ref). Where the state is built, it raises one for a
[`LeastSquaresProblem`](@ref), for a `Number` or `StaticArray` iterate, which includes every
[`solve_batch!`](@ref), and for a partition whose index count is not the length of the iterate.

# References

- N. I. M. Gould, S. Leyffer and Ph. L. Toint, *A Multidimensional Filter Algorithm for Nonlinear
  Equations and Nonlinear Least-Squares*, SIAM Journal on Optimization 15(1), 17–38 (2004),
  [doi:10.1137/S1052623403422637](https://doi.org/10.1137/S1052623403422637).
"""
struct BlockFilter{P <: BlockPartition, R <: Real}
    partition::P
    γ::R
    max_entries::Int32
    maxiter::Int32
    # `adapt` rebuilds a `BlockFilter` through this constructor, so the checks read the converted `γ`.
    function BlockFilter{P, R}(partition::P, γ::Real, max_entries::Integer,
            maxiter::Integer) where {P <: BlockPartition, R <: Real}
        g = R(γ)
        # Above `1/√m` the margin of an entry with equal scaled norms is larger than each of them,
        # so no trial would pass it.
        0 < g < inv(sqrt(R(length(partition.owners)))) || throw(ArgumentError(
            "BlockFilter needs 0 < γ < 1/√m for a partition of m blocks"))
        1 <= max_entries <= typemax(Int32) ||
            throw(ArgumentError("BlockFilter needs 1 ≤ max_entries ≤ typemax(Int32)"))
        1 <= maxiter <= typemax(Int32) ||
            throw(ArgumentError("BlockFilter needs 1 ≤ maxiter ≤ typemax(Int32)"))
        return new{P, R}(partition, g, max_entries, maxiter)
    end
end

function BlockFilter(partition::BlockPartition; γ::Real = 1e-4, max_entries::Integer = 16,
        maxiter::Integer = 12)
    return BlockFilter{typeof(partition), float(typeof(γ))}(
        partition, γ, max_entries, maxiter)
end

function Adapt.adapt_structure(::ToReal{R}, bf::BlockFilter{P}) where {R, P}
    return BlockFilter{P, R}(bf.partition, bf.γ, bf.max_entries, bf.maxiter)
end

# The workspace of a `Newton` with `BlockFilter`, which its state holds in the slot `g`:
#
# - `xt`, `Ft`: the iterate and the residual of a trial, like `x`.
# - `owners`: the owner sets of the partition as index arrays on the device of `x`.
# - `θ`, `θt`: the block norms `θᵢ = ‖Fᵢ‖₂` at the current iterate and at the trial.
# - `s`: the scales `sᵢ`, the largest `θᵢ` at the iterates that the solve has stepped from.
# - `w`: the scaled norms `θᵢ / sᵢ` of one vector, `0` where `sᵢ = 0`.
# - `entries`, `count`: the filter, one column of block norms per entry in the columns `1:count`, the
#   oldest first.
# - `started`: whether a solve runs, which `start!!` sets and `finish!!` clears.
#
# The norms, the scales and the entries are host arrays for every `x`. The filter is that of Gould,
# Leyffer and Toint (2004, doi:10.1137/S1052623403422637), with the scales and the margin of
# `BlockFilter`.
mutable struct FilterWorkspace{X, F, I, R <: Real}
    const xt::X
    const Ft::F
    const owners::Vector{I}
    const θ::Vector{R}
    const θt::Vector{R}
    const s::Vector{R}
    const w::Vector{R}
    const entries::Matrix{R}
    count::Int
    started::Bool
end

@inline function init_globalization(bf::BlockFilter, ::LinearMethod, x, Fx)
    R = real(eltype(x))
    m = length(bf.partition.owners)
    owners = [device_indices(x, I) for I in bf.partition.owners]
    return FilterWorkspace(buffer(x), buffer(Fx), owners, zeros(R, m), zeros(R, m),
        zeros(R, m), zeros(R, m), zeros(R, (m, Int(bf.max_entries))), 0, false)
end

@inline function open_workspace!(g::FilterWorkspace)
    g.count = 0
    fill!(g.s, 0)
    g.started = true
    return nothing
end

@inline function close_workspace!(g::FilterWorkspace)
    g.started = false
    return nothing
end

# The refusals of `BlockFilter` that need the problem and the iterate.
function check_block_filter(bf::BlockFilter, prob, x)
    least_squares_steps(prob) && throw(ArgumentError(
        "Newton with a BlockFilter globalization takes no LeastSquaresProblem"))
    x isa Union{Number, StaticArray} && throw(ArgumentError(
        "Newton with a BlockFilter globalization needs an array iterate, not a Number or a StaticArray, which solve_batch! takes too; pass a Vector"))
    bf.partition.n == length(x) || throw(ArgumentError(
        "the index count $(bf.partition.n) of the BlockPartition of a BlockFilter must equal the length $(length(x)) of the iterate"))
    return nothing
end

# The norms of the blocks of `F` in `θ`.
@inline function block_norms!(θ, F, owners)
    for i in eachindex(θ, owners)
        θ[i] = rnorm(view(F, owners[i]))
    end
    return θ
end

# Whether the trial norms `g.θt` pass the block norms `θj` with the margin `γ`. The difference of the
# scaled norms is compared, and not the trial with a rounded difference, so that a trial equal to
# `θj` never passes a positive margin.
@inline function passes_entry(g::FilterWorkspace{X, F, I, R}, θj, γ::R) where {X, F, I, R}
    for i in eachindex(g.w, g.s, θj)
        g.w[i] = iszero(g.s[i]) ? zero(R) : θj[i] / g.s[i]
    end
    margin = γ * rnorm(g.w)
    for i in eachindex(g.w, g.s, g.θt)
        g.s[i] > 0 && g.w[i] - g.θt[i] / g.s[i] >= margin && return true
    end
    return false
end

@inline function passes_filter(g::FilterWorkspace, γ)
    passes_entry(g, g.θ, γ) || return false
    for j in 1:(g.count)
        passes_entry(g, view(g.entries, :, j), γ) || return false
    end
    return true
end

@inline function dominates(a, b)
    for i in eachindex(a, b)
        a[i] <= b[i] || return false
    end
    return true
end

# Add the block norms `θ` to the filter. Where an entry dominates `θ`, `θ` dominates no other entry,
# because no entry dominates another one, and the filter stays as it is.
@inline function insert_entry!(g::FilterWorkspace, θ)
    E = g.entries
    for j in 1:(g.count)
        dominates(view(E, :, j), θ) && return nothing
    end
    kept = 0
    for j in 1:(g.count)
        dominates(θ, view(E, :, j)) && continue
        kept += 1
        move_entry!(E, kept, j)
    end
    if kept == size(E, 2)
        for j in largest_entry(g, kept):(kept - 1)
            move_entry!(E, j, j + 1)
        end
        kept -= 1
    end
    g.count = kept + 1
    copyto!(view(E, :, g.count), θ)
    return nothing
end

@inline move_entry!(E, to, from) = (
    to == from || copyto!(view(E, :, to), view(E, :, from)); nothing)

# The first of the entries `1:n` with the largest scaled norm `maxᵢ θᵢ / sᵢ`.
@inline function largest_entry(g::FilterWorkspace{X, F, I, R}, n) where {X, F, I, R}
    largest, at = -one(R), 1
    for j in 1:n
        a = zero(R)
        for i in eachindex(g.s)
            g.s[i] > 0 && (a = max(a, g.entries[i, j] / g.s[i]))
        end
        a > largest && ((largest, at) = (a, j))
    end
    return at
end

# Whether no block norm of the trial differs from that of the iterate by more than its round-off.
@inline function unchanged_norms(g::FilterWorkspace)
    for i in eachindex(g.θ, g.θt)
        abs(g.θt[i] - g.θ[i]) <= roundoff(g.θ[i]) || return false
    end
    return true
end

@inline function globalize!!(
        g::FilterWorkspace{X, F, I, R}, bf::BlockFilter, prob, x, Fx, d, p,
        jvpprep, stepkind = MeasuredSlope()) where {X, F, I, R}
    # The blocks cover the residual, so its norm is the norm of the block norms.
    fnorm = rnorm(block_norms!(g.θ, Fx, g.owners))
    dnorm = rnorm(d)
    if !(g.started && isfinite(fnorm) && isfinite(dnorm))
        return x, Fx, g, StepInfo{R}(NONFINITE, fnorm, zero(R), Int32(0), false, false)
    end
    if iszero(fnorm)
        return x, Fx, g, StepInfo{R}(SUCCESS, fnorm, zero(R), Int32(0), false, false)
    end
    g.s .= max.(g.s, g.θ)
    insert_entry!(g, g.θ)
    α = one(R)
    for trial in Int32(1):bf.maxiter
        trial == Int32(1) || (α /= 2)
        x₊ = update_iterate!!(g.xt, x, α, d)
        F₊ = primal_residual!!(g.Ft, prob, x₊, p)
        block_norms!(g.θt, F₊, g.owners)
        if all(isfinite, g.θt) && passes_filter(g, R(bf.γ))
            x = copy!!(x, x₊)
            Fx = copy!!(Fx, F₊)
            info = StepInfo{R}(
                SUCCESS, rnorm(g.θt), α * dnorm, Int32(0), false, false, α < one(R))
            return x, Fx, g, info
        end
    end
    info = g.xt == x || unchanged_norms(g) ?
           StepInfo{R}(STALLED, fnorm, zero(R), Int32(0), false, false) :
           StepInfo{R}(LINESEARCH_FAILED, fnorm, zero(R), Int32(1), false, false)
    return x, Fx, g, info
end
