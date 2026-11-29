# The host reference of the device LU of `src/linear/ka/lu.jl`, the measures its tests take of a
# factor, and a backend that counts the kernels `ka_lu!` launches.
#
# `ka_lu_reference!` factorises column by column with the formulas of the device kernels, in the
# same precision: the pivot is the first row of largest `|re| + |im|`, the rows are exchanged in
# every column, the multipliers are those of `multiplier`, and a column whose pivot is zero is
# neither scaled nor used to update the columns right of it. A device factor differs from it by the
# rounding of its own order of summation only.

using ForwardDiff: ForwardDiff
using GeometricSolvers: GeometricSolvers
using KernelAbstractions: KernelAbstractions
using LinearAlgebra: norm

# A real pivot measure as a `Float64`, the value of a `ForwardDiff.Dual`.
ka_lu_float(x::Real) = Float64(x)
ka_lu_float(x::ForwardDiff.Dual) = ka_lu_float(ForwardDiff.value(x))

"""
    ka_lu_reference!(A) -> (A, ipiv, info, gap)

Factorise the square `A` in place by the unblocked LU with partial pivoting, with the formulas of
the device kernels, one column after the other, and return the factor, the pivot rows, the index
of the first zero pivot, or 0, and the smallest relative distance `(a₁ − a₂) / a₁` between the
largest and the second largest pivot candidate `a = |re| + |im|` over the columns with at least
two candidates and a nonzero largest one (`Inf` where there is none).
"""
function ka_lu_reference!(A::AbstractMatrix{F}) where {F}
    n = size(A, 1)
    ipiv = zeros(Int32, n)
    info = 0
    gap = Inf
    for k in 1:n
        p = k
        a₁ = GeometricSolvers.abs1(A[k, k])
        a₂ = zero(a₁)
        for i in (k + 1):n
            a = GeometricSolvers.abs1(A[i, k])
            if a > a₁
                p, a₁, a₂ = i, a, a₁
            elseif a > a₂
                a₂ = a
            end
        end
        if k < n && !iszero(a₁)
            gap = min(gap, ka_lu_float((a₁ - a₂) / a₁))
        end
        ipiv[k] = p
        if p != k
            for j in 1:n
                A[k, j], A[p, j] = A[p, j], A[k, j]
            end
        end
        akk = A[k, k]
        if iszero(akk)
            info == 0 && (info = k)
            continue
        end
        for i in (k + 1):n
            A[i, k] = GeometricSolvers.multiplier(A[i, k], akk)
        end
        for j in (k + 1):n
            akj = A[k, j]
            for i in (k + 1):n
                A[i, j] -= A[i, k] * akj
            end
        end
    end
    return A, ipiv, info, gap
end

ka_lu_wide(::Type{T}) where {T <: Real} = Float64
ka_lu_wide(::Type{T}) where {T <: Complex} = ComplexF64

"""
    ka_lu_backward_error(A, factors, ipiv) -> (err, ρ)

The backward error `‖P A − L U‖_F / ‖A‖_F` of the packed factor `factors` of `A` with the pivot
rows `ipiv`, in the wide element type, `P` the exchanges `k ↔ ipiv[k]` in the order `k = 1, …, n`,
and the growth factor `ρ = max|U| / max|A|`.
"""
function ka_lu_backward_error(A::AbstractMatrix, factors::AbstractMatrix, ipiv::AbstractVector)
    W = ka_lu_wide(eltype(A))
    n = size(A, 1)
    PA = W.(A)
    for k in 1:n
        p = Int(ipiv[k])
        if p != k
            for j in 1:n
                PA[k, j], PA[p, j] = PA[p, j], PA[k, j]
            end
        end
    end
    L = W[i > j ? factors[i, j] : (i == j ? one(W) : zero(W)) for i in 1:n, j in 1:n]
    U = W[i <= j ? factors[i, j] : zero(W) for i in 1:n, j in 1:n]
    ρ = maximum(abs, U) / maximum(abs, W.(A))
    return norm(PA - L * U) / norm(W.(A)), ρ
end

"""
    ka_lu_disagreement(F_dev, F_ref)

The largest distance between a device factor and the reference factor over the columns `j`: of
`U[1:j, j]` relative to the reference column's norm, which counts as at least `floatmin`, and of
the multipliers `L[j+1:n, j]` relative to `√(1 + ‖L[j+1:n, j]‖²)`, the norm of the column of the
unit `L`. Entries where the reference is not finite are left out; the caller checks that the two
are finite at the same entries.
"""
function ka_lu_disagreement(F_dev, F_ref)
    W = ka_lu_wide(eltype(F_ref))
    n = size(F_ref, 1)
    worst = 0.0
    fin(x) = isfinite(x) ? W(x) : zero(W)
    dev(i, j) = isfinite(F_ref[i, j]) ? W(F_dev[i, j]) : zero(W)
    for j in 1:n
        u_ref = fin.(F_ref[1:j, j])
        u_dev = [dev(i, j) for i in 1:j]
        nu = max(norm(u_ref), Float64(floatmin(real(eltype(F_ref)))))
        worst = max(worst, norm(u_dev - u_ref) / nu)
        l_ref = fin.(F_ref[(j + 1):n, j])
        l_dev = [dev(i, j) for i in (j + 1):n]
        worst = max(worst, norm(l_dev - l_ref) / sqrt(1 + norm(l_ref)^2))
    end
    return worst
end

# A backend that counts the launches of the two kernels of `ka_lu!` and passes them on to the
# backend `inner`. Any other kernel that `ka_lu!` built on it would have no launch method and
# throw, so the count holds every kernel of the factorisation; `fill!` of the status buffer builds
# its kernel on the backend of the array, which it does not see. A kernel name that the package
# does not define gets no method, and a launch on the backend then throws.
struct KALUCountingBackend{B} <: KernelAbstractions.Backend
    inner::B
    launches::Base.RefValue{Int}
end
KALUCountingBackend(inner) = KALUCountingBackend(inner, Ref(0))

struct KALUCountedKernel{K}
    kernel::K
    launches::Base.RefValue{Int}
end

function (k::KALUCountedKernel)(args...; kwargs...)
    k.launches[] += 1
    return k.kernel(args...; kwargs...)
end

for name in (:ka_lu_panel_kernel!, :ka_lu_trailing_kernel!)
    isdefined(GeometricSolvers, name) || continue
    @eval function GeometricSolvers.$name(b::KALUCountingBackend, workgroupsize)
        return KALUCountedKernel(GeometricSolvers.$name(b.inner, workgroupsize), b.launches)
    end
end

function KernelAbstractions.synchronize(b::KALUCountingBackend)
    return KernelAbstractions.synchronize(b.inner)
end
