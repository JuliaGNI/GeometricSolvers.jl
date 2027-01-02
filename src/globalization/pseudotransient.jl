"""
    PseudoTransient{R, M}
    PseudoTransient([::Type{R} = Float64,] δ₀; δ_max = R(1e12), mass = nothing) where {R <: AbstractFloat}

Pseudo-transient continuation for [`Newton`](@ref) on a [`NonlinearProblem`](@ref) or a
[`StationarityProblem`](@ref): each step solves the shifted system

```math
\\left(J(x_k) + \\left(μ + \\frac{1}{\\delta_k}\\right) M\\right) d_k = -F(x_k)
```

and takes `x_{k+1} = x_k + d_k`; every step is accepted. `M` is the `mass`, the identity where
`mass = nothing`, and `μ` is the `regularization` of the `Newton`. The pseudo-time step `δ` starts
at `δ₀` in each solve and follows the switched evolution relaxation

```math
\\delta_{k+1} = \\min\\!\\left(\\delta_k \\, \\frac{\\|F(x_k)\\|_2}{\\|F(x_{k+1})\\|_2}, \\; \\delta_{\\max}\\right),
```

so it grows as the residual falls. A non-finite `δ` or `1/δ`, or a non-finite residual at the new
iterate, ends the solve with `NONFINITE`, and the iterate stays where it was. Every step sets
`limited` in its [`StepInfo`](@ref), because the shift and not the distance to a root sets its
norm, so a short step never ends the solve as a stall.

# The flow

With a small `δ` the steps follow the flow ``M \\dot x = -F(x)``, and with a large one they are
Newton steps. So `F` and `-F`, which have the same roots, are different problems: the root must be a
stable steady state of the flow, and a solve whose residual has the wrong sign can move away from
it. For a `StationarityProblem` with `E == U` and no mass the flow is the gradient flow
`ẋ = -∇S(x)`, which leaves a saddle of `S` along a direction of negative curvature; for other index
sets `F` is no gradient, and the shifted steps still aim at a root of `F`.

The convergence theory of Kelley and Keyes (1998) covers ordinary differential equations, and that
of Coffey, Kelley and Keyes (2003), whose equations (2.2) and (2.3) are the flow and the step above
with their `D` as `M` and `μ = 0`, semi-explicit differential-algebraic systems. It assumes a system
of index 1, a consistent start, a stable steady state and a small `δ₀`. The method checks none of
these.

# The mass

- `nothing`: the identity.
- a number: the mass of a `Number` iterate, and of no other one.
- a vector `w`: ``M = \\operatorname{diag}(w)``. A zero marks an algebraic equation, whose row of `J`
  gets no shift, so that the sign of this row of `F` does not change the exact solution of the
  shifted system; an inexact matrix-free solve can still give a different step.
- an `n × n` matrix, which need not be symmetric. A zero row marks an algebraic equation.
- any other object `M` with a method `mul!(y, M, v, α, β)`, which writes `α M v + β y` into `y`: for
  a matrix-free linear method only.

`μ` multiplies `M` too, so a `regularization` leaves the algebraic rows as they are. The mass of a
`StationarityProblem` acts on the unknowns `x[U]`, in the order of `U`. A static iterate takes a
static mass: a static vector, a static matrix or a `Diagonal` of a static vector. An array mass must
be in the memory of the iterate, such as a device array for a device array. A factorisation that
reads one triangle, such as [`LDLTFactorization`](@ref) or [`CholeskyFactorization`](@ref), needs a
symmetric mass.

The state raises an `ArgumentError` for a mass that does not fit the iterate, for a complex mass on a
real iterate, and for a number, a vector or a matrix with an entry that is not finite in the element
type of the iterate. It checks neither the sign of an entry nor the values of an operator. Where a
detected sparse pattern of `J` lacks the position of a nonzero entry of `M`, the factor is the dense
one; an explicit `SparseMatrixCSC` `jacobian_prototype` that lacks it raises an `ArgumentError`, and
a prototype of another type is not checked.

# Linear methods and problems

A factorising method factorises the shifted matrix. [`GMRES`](@ref), [`BiCGStab`](@ref) and
[`DQGMRES`](@ref) solve the system with the product ``v \\mapsto J v + (μ + 1/δ_k) M v``, one product
of `J`, which the solve counts, and one of `M`, which it does not. The linear residual that an
[`EisenstatWalkerChoice1`](@ref) forcing term reads at the next step is that of this shifted system.
Their preconditioner receives no shift: where [`refresh!`](@ref) builds an approximate inverse of
`J`, it does not approximate the inverse of the shifted matrix at a small `δ`, and comes close to it
only as `δ` grows.

The parameters satisfy `0 < δ₀ ≤ δ_max < Inf`, else the constructor raises an `ArgumentError`;
[`ToReal`](@ref) converts them, and a mass that is a number or static, to the real type of the
iterate. `Newton` with a `PseudoTransient` raises an `ArgumentError` for `reuse`, a refinement, a
[`MINRESQLP`](@ref) and a [`KroneckerFactorization`](@ref). Every problem other than a
`NonlinearProblem` and a `StationarityProblem` raises one where the state is built: a
[`LeastSquaresProblem`](@ref), and the problem that a combinator such as [`BlockEliminated`](@ref)
or [`LeftPreconditioned`](@ref) builds for its outer method.

# References

- T. S. Coffey, C. T. Kelley and D. E. Keyes, *Pseudotransient Continuation and
  Differential-Algebraic Equations*, SIAM J. Sci. Comput. 25(2) (2003), 553–569,
  [doi:10.1137/S106482750241044X](https://doi.org/10.1137/S106482750241044X).
- C. T. Kelley and D. E. Keyes, *Convergence Analysis of Pseudo-Transient Continuation*, SIAM J.
  Numer. Anal. 35(2) (1998), 508–523,
  [doi:10.1137/S0036142996304796](https://doi.org/10.1137/S0036142996304796).
"""
struct PseudoTransient{R <: AbstractFloat, M}
    δ₀::R
    δ_max::R
    mass::M
    # `adapt` rebuilds a `PseudoTransient` through this constructor, inside a device kernel too,
    # so the check also refuses a value that `ToReal` narrows to `Inf` or to zero. A kernel cannot
    # format a message, so the message is constant.
    function PseudoTransient{R, M}(δ₀::R, δ_max::R, mass::M) where {R <: AbstractFloat, M}
        zero(R) < δ₀ <= δ_max < R(Inf) ||
            throw(ArgumentError("PseudoTransient requires 0 < δ₀ ≤ δ_max < Inf"))
        return new{R, M}(δ₀, δ_max, mass)
    end
end

# The positional forms: the three fields, which `adapt` rebuilds a `PseudoTransient` from, and the
# two before `mass`, which give `mass = nothing`.
function PseudoTransient{R}(δ₀::R, δ_max::R, mass = nothing) where {R <: AbstractFloat}
    return PseudoTransient{R, typeof(mass)}(δ₀, δ_max, mass)
end
function PseudoTransient(δ₀::R, δ_max::R, mass = nothing) where {R <: AbstractFloat}
    return PseudoTransient{R}(δ₀, δ_max, mass)
end

function PseudoTransient(::Type{R}, δ₀::Real; δ_max::Real = R(1e12),
        mass = nothing) where {R <: AbstractFloat}
    return PseudoTransient{R}(R(δ₀), R(δ_max), mass)
end
function PseudoTransient(δ₀::Real; δ_max::Real = 1e12, mass = nothing)
    return PseudoTransient(Float64, δ₀; δ_max, mass)
end

Adapt.@adapt_structure PseudoTransient

# The trial buffers of the full step: the iterate and the residual at `x + d`, as for `Static`.
@inline function init_globalization(::PseudoTransient, ::LinearMethod, x, Fx)
    return (; xt = buffer(x), Ft = buffer(Fx))
end

# The pseudo-time step after a step from a residual of norm `fnorm` to one of norm `fnorm₊`: the
# fractions of `frexp` are multiplied and divided, and the exponents are added, so that neither
# the ratio nor the product underflows or overflows before the result does. A residual of zero
# after the step has the fraction zero, and gives the cap.
@inline function pt_next_step(pt::PseudoTransient, δ::R, fnorm::R, fnorm₊::R) where {R}
    fδ, eδ = frexp(δ)
    f, e = frexp(fnorm)
    f₊, e₊ = frexp(fnorm₊)
    return min(ldexp2(fδ * (f / f₊), eδ + e - e₊), R(pt.δ_max))
end

# ─── The shift `c M` ─────────────────────────────────────────────────────────

const StaticDiagonal = Diagonal{<:Any, <:StaticVector}

# Entry `(i, j)` of a static mass, in the type `T`.
@inline function mass_entry(::Type{T}, w::StaticVector, i, j) where {T}
    return i == j ? T(@inbounds w[i]) : zero(T)
end
@inline mass_entry(::Type{T}, D::StaticDiagonal, i, j) where {T} = mass_entry(T, D.diag, i, j)
@inline mass_entry(::Type{T}, M::StaticMatrix, i, j) where {T} = T(@inbounds M[i, j])

# The rows of column `j` in which `M` can have a nonzero entry.
@inline mass_rows(M::AbstractMatrix, j) = axes(M, 1)
@inline function mass_rows(M::SparseArrays.SparseMatrixCSC, j)
    return view(SparseArrays.rowvals(M), SparseArrays.nzrange(M, j))
end

# `J + c M` in the storage of the square `J` and in its element type, as `regularize!!` forms
# `J + c I`, for a mass `M` other than `nothing`.
@inline shift_mass!!(J::T, c, mass) where {T <: Number} = J + T(c) * T(mass)
@inline shift_mass!!(J::AbstractMatrix, c, mass) = add_mass!(J, c, mass)
@inline function shift_mass!!(J::StaticMatrix{N, N, T}, c, mass) where {N, T}
    Jv = SMatrix(J)
    cT = T(c)
    return typeof(Jv)(ntuple(Val(N * N)) do k
        col, row = divrem(k - 1, N)
        @inbounds Jv[k] + cT * mass_entry(T, mass, row + 1, col + 1)
    end)
end

add_mass!(J::AbstractMatrix, c, mass::Diagonal) = add_mass!(J, c, mass.diag)

function add_mass!(J::AbstractMatrix{T}, c, w::AbstractVector) where {T}
    view(J, diagind(J)) .+= T(c) .* T.(w)
    return J
end

# A broadcast would drop the stored zeros of a sparse `J` from its pattern, so a loop shifts a sparse
# `J`. It keeps the pattern also where a zero of `M` has no position in it: a sparse matrix stores
# no new zero.
function add_mass!(J::AbstractMatrix{T}, c, M::AbstractMatrix) where {T}
    if J isa SparseArrays.SparseMatrixCSC
        for j in axes(J, 2), i in mass_rows(M, j)

            J[i, j] += T(c) * T(M[i, j])
        end
    else
        J .+= T(c) .* T.(M)
    end
    return J
end

# `y + c M v` in the storage of `y` and in its element type.
@inline function add_mass_product!(y::AbstractVector{T}, c, ::Nothing, v) where {T}
    return axpby!!(y, one(T), y, T(c), v)
end
@inline function add_mass_product!(y::AbstractVector{T}, c, w::AbstractVector, v) where {T}
    y .+= T(c) .* T.(w) .* v
    return y
end
@inline function add_mass_product!(y::AbstractVector{T}, c, M, v) where {T}
    mul!(y, M, v, T(c), one(T))
    return y
end

# The product `J v + c M v` of a matrix-free `PseudoTransient` step: `prep` is the preparation of
# `J v`, and `c = μ + 1/δ` is that of the step, so each step builds its own.
struct MassJVP{P, R <: Real, M}
    prep::P
    c::R
    mass::M
end

@inline function jvp!!(Jv, s::MassJVP, prob, x, v, p)
    return add_mass_product!(jvp!!(Jv, s.prep, prob, x, v, p), s.c, s.mass, v)
end

# ─── The checks of a mass ────────────────────────────────────────────────────

# Whether `c M` adds only to positions that the sparse pattern `P` holds. Without a pattern the
# factor is dense and holds every position; a pattern of another type is not checked.
@inline holds_mass(P, mass) = true
@inline holds_mass(P::SparseArrays.SparseMatrixCSC, ::Nothing) = has_structural_diagonal(P)
@inline holds_mass(P::SparseArrays.SparseMatrixCSC, mass::Diagonal) = holds_mass(P, mass.diag)
@inline function holds_mass(P::SparseArrays.SparseMatrixCSC, w::AbstractVector)
    return all(j -> iszero(w[j]) || j in mass_rows(P, j), axes(P, 2))
end
@inline function holds_mass(P::SparseArrays.SparseMatrixCSC, M::AbstractMatrix)
    return all(
        j -> all(i -> iszero(M[i, j]) || i in mass_rows(P, j), mass_rows(M, j)), axes(P, 2))
end

# Refuse an entry of a mass that the element type `T` of the iterate does not hold as a finite
# number. The step cannot report it: an LU factorisation of a matrix with an infinite entry can
# give a finite direction. The complex test reads the entries: an empty static mass has the element
# type `Union{}` after `ToReal`, a subtype of `Complex`. A kernel cannot format a message, so each
# is constant.
@inline function check_mass_entries(::Type{T}, mass) where {T}
    T <: Real && any(w -> w isa Complex, mass) &&
        throw(ArgumentError("the mass of a PseudoTransient on a real iterate must be real"))
    all(w -> isfinite(T(w)), mass) || throw(ArgumentError(
        "the mass of a PseudoTransient needs entries that are finite in the element type of the iterate"))
    return nothing
end
@inline check_mass_entries(::Type{T}, mass::Diagonal) where {T} = check_mass_entries(T, mass.diag)

# Refuse a mass, other than `nothing`, that does not fit the iterate `x` or the linear method `ls`.
@inline function check_mass(mass, ls, x::Number)
    mass isa Number || throw(ArgumentError(
        "a Number iterate takes a number as the mass of a PseudoTransient"))
    return check_mass_entries(typeof(x), mass)
end

@inline function check_mass(mass, ls, x::StaticVector)
    mass isa Union{StaticVector, StaticMatrix, StaticDiagonal} || throw(ArgumentError(
        "a static iterate takes a static mass of a PseudoTransient: a static vector, a static matrix or a Diagonal of a static vector"))
    fits_iterate(mass, length(x)) || throw(ArgumentError(
        "the mass of a PseudoTransient must be a vector of length n or an n × n matrix, n the length of the iterate"))
    return check_mass_entries(eltype(x), mass)
end

@inline function check_mass(mass, ls, x::AbstractVector)
    n = length(x)
    if mass isa AbstractVecOrMat
        fits_iterate(mass, n) || throw(ArgumentError(
            "the mass of a PseudoTransient must be a vector of length $n or a $n × $n matrix, got size $(size(mass))"))
        Base.require_one_based_indexing(mass)
        return check_mass_entries(eltype(x), mass)
    end
    matrix_free(ls) && !(mass isa Union{Number, AbstractArray}) || throw(ArgumentError(
        "the mass of a PseudoTransient on an array iterate must be a vector or a matrix, or an operator with mul!(y, M, v, α, β) on a matrix-free linear method, got a $(nameof(typeof(mass))) with $(nameof(typeof(ls)))"))
    return nothing
end

@inline fits_iterate(w::AbstractVector, n::Int) = length(w) == n
@inline fits_iterate(M::AbstractMatrix, n::Int) = size(M) == (n, n)

# Refuse the explicit prototype of `prob`, which the factor of a step is built on as it is, where
# it lacks a position of the shift.
@inline function check_mass_pattern(pt::PseudoTransient, prob)
    holds_mass(jacobian_prototype(prob), pt.mass) || throw(ArgumentError(
        "the jacobian_prototype lacks the position of a nonzero entry of the shift of PseudoTransient: add the positions of the mass, or the whole diagonal where mass = nothing, and let an analytic J! write them too"))
    return nothing
end
