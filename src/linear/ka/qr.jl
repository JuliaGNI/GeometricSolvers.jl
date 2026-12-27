# Device-resident dense Householder QR factorisation and solve (R3) on `AbstractGPUArray`,
# implemented in `KernelAbstractions` with overflow-safe column scaling, column-parallel
# triangular backsolve, zero scalar indexing on the host, and one status readback per
# factorisation.
#
# The factorisation is blocked: the columns are taken in panels of `KA_QR_BLOCK` columns, the last
# panel holding the remainder. One workgroup factorises a panel `k₀:k₁` column by column, with
# the reflector `H_k = I − τ_k v_k v_kᴴ`, `v_k[k] = 1` implicit and its other entries stored below
# the diagonal, and builds the upper triangular `T` of the compact WY form
# `H_k₀ ⋯ H_k₁ = I − V T Vᴴ` of the panel. A second kernel applies `(I − V T Vᴴ)ᴴ = I − V Tᴴ Vᴴ`
# to the columns right of the panel, one column per workgroup. A factorisation of `n` columns so
# launches `2⌈n / KA_QR_BLOCK⌉ − 1` kernels besides the fill of the status buffer.

using KernelAbstractions: @groupreduce, @localmem, @synchronize

# The columns of a panel, the order of the triangular factor `T`.
const KA_QR_BLOCK = 16

const KA_QR_WORKGROUP = 64

# Factorise the `nb` columns `k₀:k₀+nb-1` of `A`, rows `k₀:m`, with one workgroup of `G` work-items,
# and build the `nb × nb` upper triangular factor `T` of the panel in the upper triangle of the
# device buffer `Tw`, not in workgroup memory. Each column is scaled by its largest entry before
# its norm is formed, a column with `σ = 0` is not reflected and takes `τ = 0`, and `status` takes
# the first column whose diagonal entry of `R` is zero. The reductions are `@groupreduce`s over the
# rows, which every work-item reaches.
@kernel function ka_qr_panel_kernel!(A, τ, Tw, status, k₀::Int, nb::Int, m::Int,
        ::Val{G}, ::Val{B}) where {G, B}
    tid = @index(Local, Linear)
    F = eltype(A)
    R = real(F)
    l_z = @localmem eltype(A) (B,)
    for j in 1:nb
        c = k₀ + j - 1
        a = zero(R)
        i = c + tid - 1
        @inbounds while i <= m
            a = max(a, abs(A[i, c]))
            i += G
        end
        amax = @groupreduce(max, a, zero(R))
        a2 = zero(R)
        if !iszero(amax)
            i = c + tid - 1
            @inbounds while i <= m
                a2 += abs2(A[i, c] / amax)
                i += G
            end
        end
        s2 = @groupreduce(+, a2, zero(R))
        σ = amax * sqrt(s2)
        x₁ = @inbounds A[c, c]
        @synchronize()
        τc = zero(F)
        if !iszero(σ)
            phase = iszero(x₁) ? one(F) : x₁ / abs(x₁)
            s_norm = σ / amax
            u₁ = abs(x₁) / amax
            v₁ = phase * (s_norm + u₁)
            τc = F((s_norm + u₁) / s_norm)
            i = c + tid
            @inbounds while i <= m
                A[i, c] = (A[i, c] / amax) / v₁
                i += G
            end
            if tid == 1
                @inbounds A[c, c] = -phase * σ
            end
        end
        if tid == 1
            @inbounds begin
                τ[c] = τc
                Tw[j, j] = τc
                if iszero(A[c, c]) && status[1] == Int32(0)
                    status[1] = Int32(c)
                end
            end
        end
        @synchronize()
        # `H_c` on the columns of the panel right of `c`
        for jj in (c + 1):(k₀ + nb - 1)
            p = zero(F)
            i = c + tid
            @inbounds while i <= m
                p += conj(A[i, c]) * A[i, jj]
                i += G
            end
            s = @groupreduce(+, p, zero(F))
            akj = @inbounds A[c, jj]
            @synchronize()
            if !iszero(τc)
                if tid == 1
                    @inbounds A[c, jj] = (one(τc) - τc) * akj - τc * s
                end
                i = c + tid
                @inbounds while i <= m
                    tic = A[i, c] * τc
                    A[i, jj] -= tic * akj + tic * s
                    i += G
                end
            end
            @synchronize()
        end
    end
    # `T[1:j-1, j] = −τ_j T[1:j-1, 1:j-1] V[:, 1:j-1]ᴴ v_j`, with `V[c_j, i] = A[c_j, c_i]` above
    # the implicit unit entry of `v_j`
    for j in 2:nb
        cj = k₀ + j - 1
        for l in 1:(j - 1)
            cl = k₀ + l - 1
            p = zero(F)
            i = cj + tid
            @inbounds while i <= m
                p += conj(A[i, cl]) * A[i, cj]
                i += G
            end
            s = @groupreduce(+, p, zero(F))
            if tid == 1
                @inbounds begin
                    τj = Tw[j, j]
                    l_z[l] = -τj * (conj(A[cj, cl]) + s)
                end
            end
        end
        @synchronize()
        if tid < j
            acc = zero(F)
            @inbounds for l in tid:(j - 1)
                acc += Tw[tid, l] * l_z[l]
            end
            @inbounds Tw[tid, j] = acc
        end
        @synchronize()
    end
end

# The exponent `e` of `2^e ≤ a < 2^(e + 1)` for a finite nonzero `a ≥ 0`, read from the bits so that
# a device that flushes subnormals to zero reads a subnormal `a` as the host does; 0 for a zero or
# non-finite `a`, and for any type that is no `IEEEFloat`.
@inline function ka_qr_column_exponent(a::R) where {R <: Base.IEEEFloat}
    u = abs_bits(a)
    return isfinite(a) && !iszero(u) ? bits_exponent(R, u) : 0
end
@inline ka_qr_column_exponent(a) = 0

# The largest magnitude of the components of a real `x`: `abs(x)`, and for a `ForwardDiff.Dual`
# the largest magnitude of its value and of each of its partials, a nested `Dual` included.
@inline ka_qr_magnitude(x) = abs(x)
@inline function ka_qr_magnitude(x::ForwardDiff.Dual)
    a = ka_qr_magnitude(ForwardDiff.value(x))
    for p in ForwardDiff.partials(x).values
        a = max(a, ka_qr_magnitude(p))
    end
    return a
end

# The headroom `h` below `floatmax` of a trailing column of `len` rows: a column whose real and
# imaginary parts are below `μ = 2^(exponent(floatmax) - h + 1)` keeps every partial sum of
# `w = Vᴴ c`, `y = Tᴴ w` and `V y` below `2^exponent(floatmax)`. In exact arithmetic,
# `‖v_l‖² = 2 / τ_l ≤ 2` with `τ_l ∈ [1, 2]` and `|c_i| ≤ √2 μ`, so a partial sum of `w_l` is
# at most `‖v_l‖ ‖c‖ ≤ 2 √len μ`. `T[1:j-1, j] = -τ_j z`, with `z` the coefficients of
# `H_1 ⋯ H_(j-1)` applied to `v_j` one reflector at a time, each at most
# `τ_l ‖v_l‖ ‖v_j‖ ≤ 2 ‖v_j‖` as `τ_l ‖v_l‖ = 2 / ‖v_l‖ ≤ 2`; so `|T_lj| ≤ 2 τ_j ‖v_j‖ ≤ 4`,
# and a partial sum of `y_j` is at most `nb · 4 · 2 √len μ = 8 nb √len μ`. `y` holds the
# coefficients of `(I − V Tᴴ Vᴴ) c` taken one reflector at a time, so `|y_l| ≤ 2 ‖c‖`, and a
# partial sum of `V y` is at most `nb · 2√2 √len μ`, below the bound on `y`. The largest,
# `8 nb √len μ = 16 nb √len 2^(exponent(floatmax) - h)`, is at most `2^exponent(floatmax)`, about
# half of `floatmax`, where `2^h ≥ 16 nb √len`; that factor 2 absorbs the rounding of the sums.
# With `nb ≤ KA_QR_BLOCK ≤ 2^top_set_bit(KA_QR_BLOCK - 1)` and `len ≤ 2^top_set_bit(len - 1)`,
# the smallest such `h` is `4 + top_set_bit(KA_QR_BLOCK - 1) + cld(top_set_bit(len - 1), 2)`:
# `h = 10` for `5 ≤ len ≤ 16`, `h = 11` for `17 ≤ len ≤ 64`, and one more for each factor 4 of
# `len`.
@inline ka_qr_headroom(len::Int) = 4 + Base.top_set_bit(KA_QR_BLOCK - 1) +
                                   cld(Base.top_set_bit(len - 1), 2)

# The exponent of the power of two that scales a trailing column of real type `R` and `len` rows
# whose components have the largest magnitude `a` and whose values, `scale_value` of each entry,
# have the largest magnitude `v`. An `IEEEFloat` column whose largest entry is below one is scaled
# up to a largest entry in [1, 2), and one whose largest entry is at or above `2^(t + 1)`,
# `t = exponent(floatmax) - h` with `h` the headroom of `ka_qr_headroom(len)`, is scaled down to
# a largest entry in [2^t, 2^(t + 1)); a column between the two is not scaled, so an entry far
# smaller than the largest does not leave the range. Where `t < 0`, every column is scaled to a
# largest entry in [2^t, 2^(t + 1)). One power of two scales the value and the partials of a
# `ForwardDiff.Dual` together, so a `Dual` column is scaled only down, and only so far that its
# largest component is about `2^(exponent(floatmax) ÷ 2)`: a component far smaller than the
# largest is then not raised out of the range. The values bound it as well:
# `2^-e v ≥ floatmin · 2^precision`, so that the largest value, and every value down to
# `2^-precision` times it, stays normal where the partials are far larger than the values. A zero
# `v` has the exponent 0 here, and its bound, `-exponent(floatmin) - precision`, is above every
# `e` in `Float32` and `Float64`. Any other type that is no `IEEEFloat` is not scaled.
@inline function ka_qr_trailing_exponent(
        ::Type{R}, a, v, len::Int) where {R <: Base.IEEEFloat}
    e = ka_qr_column_exponent(a)
    t = exponent(floatmax(R)) - ka_qr_headroom(len)
    return max(e - t, min(e, 0))
end
@inline function ka_qr_trailing_exponent(
        ::Type{<:ForwardDiff.Dual}, a::P, v::P, len::Int) where {P}
    e = ka_qr_column_exponent(a) - exponent(floatmax(P)) ÷ 2
    return max(0, min(e, ka_qr_column_exponent(v) - exponent(floatmin(P)) - precision(P)))
end
@inline ka_qr_trailing_exponent(::Type, a, v, len::Int) = 0

# Apply `I − V Tᴴ Vᴴ` of the panel `k₀:k₀+nb-1` to column `k₀ + nb + g - 1` of `A`, rows `k₀:m`,
# with workgroup `g`: `w = Vᴴ c`, `y = Tᴴ w` and `c ← c − V y`. The column is taken as `2^-e c`
# first, `2^e` the power of two of `ka_qr_trailing_exponent` of the largest component and the
# largest value of its real and imaginary parts in rows `k₀:m`, and the result is scaled back by
# `2^e`: `w` and `y` then stay far below `floatmax` for a column whose norm is close to it. A power
# of two scales exactly, unless an entry leaves the range of the floating-point numbers.
@kernel function ka_qr_trailing_kernel!(A, @Const(Tw), k₀::Int, nb::Int, m::Int,
        ::Val{G}, ::Val{B}) where {G, B}
    tid = @index(Local, Linear)
    g = @index(Group, Linear)
    F = eltype(A)
    R = real(F)
    P = typeof(scale_value(zero(R)))
    jc = k₀ + nb + g - 1
    l_w = @localmem eltype(A) (B,)
    l_y = @localmem eltype(A) (B,)
    a = zero(P)
    v = zero(P)
    i = k₀ + tid - 1
    @inbounds while i <= m
        z = A[i, jc]
        a = max(a, ka_qr_magnitude(real(z)), ka_qr_magnitude(imag(z)))
        v = max(v, abs(scale_value(real(z))), abs(scale_value(imag(z))))
        i += G
    end
    amax = @groupreduce(max, a, zero(P))
    vmax = @groupreduce(max, v, zero(P))
    e = ka_qr_trailing_exponent(R, amax, vmax, m - k₀ + 1)
    i = k₀ + tid - 1
    @inbounds while i <= m
        A[i, jc] = ldexp2(A[i, jc], -e)
        i += G
    end
    @synchronize()
    for l in 1:nb
        cl = k₀ + l - 1
        p = zero(F)
        i = cl + tid
        @inbounds while i <= m
            p += conj(A[i, cl]) * A[i, jc]
            i += G
        end
        s = @groupreduce(+, p, zero(F))
        if tid == 1
            @inbounds l_w[l] = A[cl, jc] + s
        end
    end
    @synchronize()
    if tid <= nb
        acc = zero(F)
        @inbounds for i in 1:tid
            acc += conj(Tw[i, tid]) * l_w[i]
        end
        @inbounds l_y[tid] = acc
    end
    @synchronize()
    i = k₀ + tid - 1
    @inbounds while i <= m
        acc = zero(F)
        for l in 1:min(nb, i - k₀ + 1)
            cl = k₀ + l - 1
            acc += (i == cl ? l_y[l] : A[i, cl] * l_y[l])
        end
        A[i, jc] = ldexp2(A[i, jc] - acc, e)
        i += G
    end
end

@kernel function ka_qr_qadj_kernel!(
        d, @Const(A), @Const(τ), m::Int, n::Int, ::Val{G}) where {G}
    tid = @index(Local, Linear)
    l_dk = @localmem eltype(d) (1,)
    for k in 1:n
        @inbounds begin
            τk = τ[k]
            if tid == 1
                l_dk[1] = d[k]
            end
            acc = zero(eltype(d))
            if !iszero(τk)
                i = k + tid
                while i <= m
                    acc += conj(A[i, k]) * d[i]
                    i += G
                end
            end
        end
        s = @groupreduce(+, acc, zero(eltype(d)))
        @synchronize()
        @inbounds begin
            τk = τ[k]
            if !iszero(τk)
                dk = l_dk[1]
                if tid == 1
                    d[k] = (one(τk) - τk) * dk - τk * s
                end
                i = k + tid
                while i <= m
                    tik = A[i, k] * τk
                    d[i] -= tik * dk + tik * s
                    i += G
                end
            end
        end
        @synchronize()
    end
end

@kernel function ka_qr_trsv_r_col_kernel!(d, @Const(A), k::Int)
    i = @index(Global, Linear)
    @inbounds begin
        dk = d[k] / A[k, k]
        d[i] -= A[i, k] * dk
    end
end

@kernel function ka_qr_trsv_r_diag_kernel!(d, @Const(A))
    k = @index(Global, Linear)
    @inbounds d[k] = d[k] / A[k, k]
end

@kernel function ka_qr_copy_prefix_kernel!(d, @Const(rhs))
    i = @index(Global, Linear)
    @inbounds d[i] = rhs[i]
end

# The blocked QR of the `m × n` matrix `A`, `m ≥ n`, in place, with `τ` of length `n`, `Tw` the
# `KA_QR_BLOCK × KA_QR_BLOCK` buffer of the triangular factor of a panel, and the status buffer;
# returns the index of the first zero diagonal entry of `R`, or 0. The kernels are built on
# `backend`, which the four-argument method takes from `A`; the five-argument method is the seam
# of the test that counts the launches. A buffer of `T` of another size is refused before the first
# write, and one of another element type than `A` raises a `MethodError`.
function ka_qr!(A::AbstractGPUArray, τ::AbstractVector, Tw::AbstractMatrix,
        status::AbstractVector{Int32})
    return ka_qr!(get_backend(A), A, τ, Tw, status)
end

function ka_qr!(backend, A::AbstractGPUArray{F}, τ::AbstractVector, Tw::AbstractMatrix{F},
        status::AbstractVector{Int32}) where {F}
    size(Tw) == (KA_QR_BLOCK, KA_QR_BLOCK) ||
        throw(DimensionMismatch("the buffer of T is not KA_QR_BLOCK × KA_QR_BLOCK"))
    m, n = size(A, 1), size(A, 2)
    n == 0 && return 0
    fill!(status, Int32(0))
    B = KA_QR_BLOCK
    G = KA_QR_WORKGROUP
    panel! = ka_qr_panel_kernel!(backend, G)
    trailing! = ka_qr_trailing_kernel!(backend, G)
    for k₀ in 1:B:n
        nb = min(B, n - k₀ + 1)
        panel!(A, τ, Tw, status, k₀, nb, m, Val(G), Val(B); ndrange = G)
        nt = n - k₀ - nb + 1
        if nt > 0
            trailing!(A, Tw, k₀, nb, m, Val(G), Val(B); ndrange = nt * G)
        end
    end
    isgpu(backend) && synchronize(backend)
    return Int(Array(status)[1])
end

function ka_factorize_qr!(fac::DeviceQR, J::AbstractMatrix)
    e = load_factors!(fac.factors, J)
    info = ka_qr!(fac.factors, fac.τ, fac.tfactor, fac.status)
    return DeviceQR(fac.factors, fac.τ, fac.tfactor, fac.rhs, info, e, fac.status)
end

function factorize!!(fac::DeviceQR, ::QRFactorization, J::AbstractMatrix)
    return ka_factorize_qr!(fac, J)
end

function ka_qr_backsolve!(A::AbstractGPUArray, τ::AbstractVector, d::AbstractVector)
    m, n = size(A, 1), size(A, 2)
    length(d) == m || throw(DimensionMismatch(
        "d has length $(length(d)), the QR factor ($m, $n)"))
    n == 0 && return d
    backend = get_backend(A)
    ka_qr_qadj_kernel!(backend, KA_QR_WORKGROUP)(
        d, A, τ, m, n, Val(KA_QR_WORKGROUP); ndrange = KA_QR_WORKGROUP)
    trsv_r! = ka_qr_trsv_r_col_kernel!(backend)
    for k in n:-1:2
        trsv_r!(d, A, k; ndrange = k - 1)
    end
    ka_qr_trsv_r_diag_kernel!(backend)(d, A; ndrange = n)
    isgpu(backend) && synchronize(backend)
    return d
end

function backsolve!(fac::DeviceQR{<:AbstractMatrix{T}},
        d::AbstractVector{T}) where {T <: Number}
    return ka_qr_backsolve!(fac.factors, fac.τ, d)
end

function backsolve_shifted!(fac::DeviceQR{<:AbstractMatrix{T}},
        d::AbstractVector{T}, rhs::AbstractVector{T}) where {T <: Number}
    m, n = size(fac.factors)
    length(d) == n || throw(DimensionMismatch(
        "d has length $(length(d)), the QR factor ($m, $n)"))
    length(rhs) == m || throw(DimensionMismatch(
        "rhs has length $(length(rhs)), the QR factor ($m, $n)"))
    ka_qr_backsolve!(fac.factors, fac.τ, rhs)
    if n > 0
        backend = get_backend(fac.factors)
        ka_qr_copy_prefix_kernel!(backend)(d, rhs; ndrange = n)
        isgpu(backend) && synchronize(backend)
    end
    return 0
end
