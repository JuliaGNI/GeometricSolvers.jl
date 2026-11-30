# The host reference of the device Householder QR of `src/linear/ka/qr.jl`, the matrices its tests
# run on, and a backend that counts the kernels `ka_qr!` launches.
#
# `ka_qr_reference!` factorises column by column with the formulas of the device kernels, in the
# same precision: each column is scaled by its largest entry, the reflector is
# `H_k = I − τ_k v_k v_kᴴ` with `v_k[k] = 1` implicit and its other entries stored below the
# diagonal, `τ_k` is real, and `R[k, k] = −phase·σ`. A device factor differs from it by the
# rounding of its own order of summation only.

using GeometricSolvers: GeometricSolvers
using KernelAbstractions: KernelAbstractions
using LinearAlgebra: I, norm, opnorm, pinv
using Random: AbstractRNG

"""
    ka_qr_reference!(A) -> (A, τ, info)

Factorise `A` in place by the unblocked Householder QR, with the formulas of the device kernels,
one column after the other, and return the factor, the reflector scales `τ` and the index of the
first zero diagonal entry of `R`, or 0.
"""
function ka_qr_reference!(A::AbstractMatrix{F}) where {F}
    R = real(F)
    m, n = size(A)
    τ = zeros(F, n)
    info = 0
    for k in 1:n
        amax = zero(R)
        for i in k:m
            amax = max(amax, abs(A[i, k]))
        end
        σ = zero(R)
        if !iszero(amax)
            s2 = zero(R)
            for i in k:m
                s2 += abs2(A[i, k] / amax)
            end
            σ = amax * sqrt(s2)
        end
        if !iszero(σ)
            x₁ = A[k, k]
            phase = iszero(x₁) ? one(F) : x₁ / abs(x₁)
            s_norm = σ / amax
            u₁ = abs(x₁) / amax
            v₁ = phase * (s_norm + u₁)
            τ[k] = F((s_norm + u₁) / s_norm)
            for i in (k + 1):m
                A[i, k] = (A[i, k] / amax) / v₁
            end
            A[k, k] = -phase * σ
        end
        if iszero(A[k, k]) && info == 0
            info = k
        end
        τk = τ[k]
        iszero(τk) && continue
        for j in (k + 1):n
            akj = A[k, j]
            s = zero(F)
            for i in (k + 1):m
                s += conj(A[i, k]) * A[i, j]
            end
            A[k, j] = (one(τk) - τk) * akj - τk * s
            for i in (k + 1):m
                tik = A[i, k] * τk
                A[i, j] -= tik * akj + tik * s
            end
        end
    end
    return A, τ, info
end

"""
    ka_qr_thin_q(factors, τ, W)

The first `n` columns of `Q = H_1 ⋯ H_n` in the element type `W`, formed from the reflectors
stored below the diagonal of the `m × n` `factors` and from `τ`, as `ka_qr_backsolve!` reads them.
"""
function ka_qr_thin_q(factors::AbstractMatrix, τ::AbstractVector, ::Type{W}) where {W}
    m, n = size(factors)
    Q = Matrix{W}(I, m, n)
    v = zeros(W, m)
    for k in n:-1:1
        fill!(v, zero(W))
        v[k] = one(W)
        for i in (k + 1):m
            v[i] = W(factors[i, k])
        end
        τk = W(τ[k])
        for j in 1:n
            s = zero(W)
            for i in k:m
                s += conj(v[i]) * Q[i, j]
            end
            for i in k:m
                Q[i, j] -= τk * v[i] * s
            end
        end
    end
    return Q
end

ka_qr_wide(::Type{T}) where {T <: Real} = Float64
ka_qr_wide(::Type{T}) where {T <: Complex} = ComplexF64

"The condition number `‖A‖∞ ‖A⁺‖∞` of `A` in its wide element type, `A⁺` the pseudo-inverse."
function ka_qr_kinf(A::AbstractMatrix{T}) where {T}
    Aw = ka_qr_wide(T).(A)
    return opnorm(Aw, Inf) * opnorm(pinv(Aw), Inf)
end

# Standard normal draws of the element type `T`, drawn in `Float64` and rounded to `T`.
function ka_qr_randn(rng::AbstractRNG, ::Type{T}, dims...) where {T <: Real}
    T.(randn(rng, dims...))
end
function ka_qr_randn(rng::AbstractRNG, ::Type{T}, dims...) where {T <: Complex}
    return T.(complex.(randn(rng, dims...), randn(rng, dims...)) ./ sqrt(2))
end

"""
    ka_qr_matrix(rng, T, m, n, κ) -> (A, κ∞)

A seeded `m × n` matrix `A = (I + E) D` of element type `T`, `m ≥ n`, with `E` of standard normal
entries times `0.1 / √m`, `I` the first `n` columns of the identity, and
`D = Diagonal(s^(-(j - 1) / (n - 1)))`. The spread `s` is bisected so that `κ∞ = ‖A‖∞ ‖A⁺‖∞` is
within 1 % below `κ`; where no `s` reaches `κ`, as for `n = 1`, `s = 1`. Returns `A` and its `κ∞`.
"""
function ka_qr_matrix(rng::AbstractRNG, ::Type{T}, m::Int, n::Int, κ::Real) where {T}
    W = ka_qr_wide(T)
    B = W.(Matrix{T}(I, m, n) + ka_qr_randn(rng, T, m, n) .* real(T)(0.1 / sqrt(m)))
    build(t) = T.(B * [i == j ? W(exp(-t * (j - 1) / max(1, n - 1))) : zero(W)
                   for i in 1:n, j in 1:n])
    lo, hi = 0.0, log(κ * max(n, 2))
    A_lo = build(lo)
    κ_lo = ka_qr_kinf(A_lo)
    (n == 1 || κ_lo >= κ || ka_qr_kinf(build(hi)) < κ) && return A_lo, κ_lo
    for _ in 1:60
        mid = (lo + hi) / 2
        A_mid = build(mid)
        κ_mid = ka_qr_kinf(A_mid)
        if κ_mid <= κ
            lo, A_lo, κ_lo = mid, A_mid, κ_mid
            κ_mid >= 0.99 * κ && break
        else
            hi = mid
        end
    end
    return A_lo, κ_lo
end

"""
    ka_qr_disagreement(F_dev, τ_dev, F_ref, τ_ref)

The largest distance between a device factor and the reference factor, over the columns `j`, of
`R[1:j, j]`, of the stored reflector `v_j[j+1:m]` and of `τ_j`, each relative to the reference
column's norm: `‖R[:, j]‖`, `‖v_j‖` with its implicit unit entry, and `|τ_j|`. The norm of a
column of `R` counts as at least `floatmin`: below it the spacing of the floating-point numbers is
`eps · floatmin`, so a rounding error there is `eps` relative to `floatmin`, not to the entry.
Entries where the reference is not finite are left out; the caller checks that the two are finite
at the same entries.
"""
function ka_qr_disagreement(F_dev, τ_dev, F_ref, τ_ref)
    W = ka_qr_wide(eltype(F_ref))
    m, n = size(F_ref)
    worst = 0.0
    fin(x) = isfinite(x) ? W(x) : zero(W)
    for j in 1:n
        r_ref = fin.(F_ref[1:j, j])
        r_dev = [isfinite(F_ref[i, j]) ? W(F_dev[i, j]) : zero(W) for i in 1:j]
        nr = max(norm(r_ref), Float64(floatmin(real(eltype(F_ref)))))
        worst = max(worst, norm(r_dev - r_ref) / nr)
        v_ref = fin.(F_ref[(j + 1):m, j])
        v_dev = [isfinite(F_ref[i, j]) ? W(F_dev[i, j]) : zero(W) for i in (j + 1):m]
        worst = max(worst, norm(v_dev - v_ref) / sqrt(1 + norm(v_ref)^2))
        if isfinite(τ_ref[j])
            d_τ = abs(W(τ_dev[j]) - W(τ_ref[j]))
            worst = max(worst, iszero(τ_ref[j]) ? d_τ : d_τ / abs(W(τ_ref[j])))
        end
    end
    return worst
end

# A backend that counts the launches of the two kernels of `ka_qr!` and passes them on to the
# backend `inner`. Any other kernel that `ka_qr!` built on it would have no launch method and
# throw, so the count holds every kernel of the factorisation; `fill!` of the status buffer builds
# its kernel on the backend of the array, which it does not see.
struct KAQRCountingBackend{B} <: KernelAbstractions.Backend
    inner::B
    launches::Base.RefValue{Int}
end
KAQRCountingBackend(inner) = KAQRCountingBackend(inner, Ref(0))

struct KAQRCountedKernel{K}
    kernel::K
    launches::Base.RefValue{Int}
end

function (k::KAQRCountedKernel)(args...; kwargs...)
    k.launches[] += 1
    return k.kernel(args...; kwargs...)
end

for name in (:ka_qr_panel_kernel!, :ka_qr_trailing_kernel!)
    @eval function GeometricSolvers.$name(b::KAQRCountingBackend, workgroupsize)
        return KAQRCountedKernel(GeometricSolvers.$name(b.inner, workgroupsize), b.launches)
    end
end

function KernelAbstractions.synchronize(b::KAQRCountingBackend)
    return KernelAbstractions.synchronize(b.inner)
end
