# Device-resident dense LU factorisation with partial pivoting and triangular backsolve (R3)
# on `AbstractGPUArray`, implemented in `KernelAbstractions` with workgroup pivot reduction,
# column-parallel triangular solves, zero scalar indexing on the host, and one status readback
# per factorisation.
#
# The factorisation is blocked and right-looking: the columns are taken in panels of `KA_LU_BLOCK`
# columns, the last panel holding the remainder. One workgroup factorises a panel `k₀:k₁` column by
# column: the pivot of column `c` is the row of largest `|re| + |im|` in rows `c:n`, the first row
# on a tie; it is exchanged with row `c` in the columns of the panel; the entries below the pivot
# are divided by it, and the columns of the panel right of `c` are updated. A second kernel takes
# each column outside the panel with one workgroup and first applies the panel's row exchanges to
# it, in the order of the pivots; for a column right of the panel it then solves `L₁₁ U₁₂ = A₁₂`
# for the rows `k₀:k₁` with the unit lower triangle `L₁₁` of the panel, and updates the rows below
# by `A₂₂ − L₂₁ U₁₂`. The last panel, after which no second kernel runs, exchanges its rows in the
# columns left of it itself. A column whose pivot is zero is neither divided nor used in an update,
# as in the LU of a `StaticMatrix`. A factorisation of `n` columns so launches
# `2⌈n / KA_LU_BLOCK⌉ − 1` kernels besides the fill of the status buffer.

using KernelAbstractions: @groupreduce, @localmem, @synchronize

# The columns of a panel.
const KA_LU_BLOCK = 16

const KA_LU_WORKGROUP = 64

# The work-items of the panel kernel's one workgroup.
const KA_LU_PANEL_WORKGROUP = 256

# The pivot measure `|re| + |im|` of an entry, the value of it for a `ForwardDiff.Dual`, which is
# what a comparison of two `Dual`s compares. The measure of an entry with a `NaN` gives the pivot
# of the first maximum, which the search of the LU of a `StaticMatrix` finds: in the diagonal row
# `c` it is `Inf`, so that the `NaN` there is the pivot, also against an `Inf` below it, which
# loses the tie to the first row; in a row below `c` it is `-1/2`, under every candidate that is
# no `NaN` and above the empty candidate.
@inline function ka_lu_pivot_measure(a, diagonal::Bool)
    m = scale_value(abs1(a))
    return isnan(m) ? (diagonal ? oftype(m, Inf) : -oftype(m, 1) / 2) : m
end

# The larger of two pivot candidates `(measure, row)`, the first row on a tie: a total order on
# candidates of measures that are no `NaN`, with `(-1, typemax(Int32))` below every candidate.
@inline function ka_lu_pivot_max(x, y)
    return y[1] > x[1] || (y[1] == x[1] && y[2] < x[2]) ? y : x
end

# Factorise the `nb` columns `k₀:k₀+nb-1` of the `n × n` matrix `A`, rows `k₀:n`, with one
# workgroup of `G` work-items, and exchange each pivot row in the columns of the panel, and in the
# last panel also in the columns `1:k₀-1` left of it. The pivot search is a `@groupreduce` over the
# rows, which every work-item reaches; `status` takes the first column whose pivot is zero.
@kernel function ka_lu_panel_kernel!(
        A, ipiv, status, k₀::Int, nb::Int, n::Int, ::Val{G}) where {G}
    tid = @index(Local, Linear)
    P = typeof(scale_value(zero(real(eltype(A)))))
    none = (-one(P), typemax(Int32))
    for j in 1:nb
        c = k₀ + j - 1
        best = none
        i = c + tid - 1
        @inbounds while i <= n
            best = ka_lu_pivot_max(best, (ka_lu_pivot_measure(A[i, c], i == c), Int32(i)))
            i += G
        end
        piv = @groupreduce(ka_lu_pivot_max, best, none)
        p = Int(piv[2])
        if tid == 1
            @inbounds ipiv[c] = Int32(p)
        end
        if p != c
            # the columns of the panel; the last panel, after which no trailing launch runs,
            # also takes the columns left of it, so that it exchanges in the columns `1:n`
            jj = (k₀ + nb > n ? 1 : k₀) + tid - 1
            @inbounds while jj <= k₀ + nb - 1
                A[c, jj], A[p, jj] = A[p, jj], A[c, jj]
                jj += G
            end
        end
        @synchronize()
        @inbounds begin
            akk = A[c, c]
            if iszero(akk)
                if tid == 1 && status[1] == Int32(0)
                    status[1] = Int32(c)
                end
            else
                i = c + tid
                while i <= n
                    lic = multiplier(A[i, c], akk)
                    A[i, c] = lic
                    for jj in (c + 1):(k₀ + nb - 1)
                        A[i, jj] -= lic * A[c, jj]
                    end
                    i += G
                end
            end
        end
        @synchronize()
    end
end

# Take one column `jc` outside the panel `k₀:k₀+nb-1` with workgroup `g`: the `nt = n - k₀ - nb + 1`
# columns right of the panel with the first `nt` workgroups, `jc = k₀ + nb + g - 1`, and the
# columns `1:k₀-1` left of it with the others, `jc = g - nt`. Each workgroup first exchanges the
# rows `c` and `ipiv[c]` of its column for `c = k₀, …, k₀+nb-1` in turn, the exchanges of the
# panel kernel in the panel's columns. A workgroup of a column right of the panel then solves
# `L₁₁ u = A[k₀:k₀+nb-1, jc]` by forward substitution, with the unit lower triangle of the panel,
# stores `u` there, and updates the rows below by `A[i, jc] − Σₗ A[i, cₗ] u[l]`, one term after
# the other. A column `cₗ` whose pivot is zero takes part in neither: its terms are left out.
@kernel function ka_lu_trailing_kernel!(
        A, @Const(ipiv), k₀::Int, nb::Int, n::Int, ::Val{G}, ::Val{B}) where {G, B}
    tid = @index(Local, Linear)
    g = @index(Group, Linear)
    nt = n - k₀ - nb + 1
    right = g <= nt
    jc = right ? k₀ + nb + g - 1 : g - nt
    l_u = @localmem eltype(A) (B,)
    # `l_z[l]`: the pivot of column `cₗ` is zero, so its terms are left out, not multiplied by
    # zero, which would carry a `NaN` or `Inf` of that column into the update
    l_z = @localmem Bool (B,)
    if tid == 1
        @inbounds for c in k₀:(k₀ + nb - 1)
            p = Int(ipiv[c])
            if p != c
                A[c, jc], A[p, jc] = A[p, jc], A[c, jc]
            end
        end
    end
    @synchronize()
    r = tid
    @inbounds while right && r <= nb
        l_u[r] = A[k₀ + r - 1, jc]
        l_z[r] = iszero(A[k₀ + r - 1, k₀ + r - 1])
        r += G
    end
    @synchronize()
    for l in 1:nb
        cl = k₀ + l - 1
        @inbounds if right && !l_z[l]
            ul = l_u[l]
            r = l + tid
            while r <= nb
                l_u[r] -= A[k₀ + r - 1, cl] * ul
                r += G
            end
        end
        @synchronize()
    end
    r = tid
    @inbounds while right && r <= nb
        A[k₀ + r - 1, jc] = l_u[r]
        r += G
    end
    @synchronize()
    i = k₀ + nb + tid - 1
    @inbounds while right && i <= n
        x = A[i, jc]
        for l in 1:nb
            if !l_z[l]
                x -= A[i, k₀ + l - 1] * l_u[l]
            end
        end
        A[i, jc] = x
        i += G
    end
end

@kernel function ka_lu_perm_l_kernel!(
        d, @Const(A), @Const(ipiv), n::Int, ::Val{G}) where {G}
    tid = @index(Local, Linear)
    if tid == 1
        @inbounds for k in 1:n
            p = Int(ipiv[k])
            if p != k
                d[k], d[p] = d[p], d[k]
            end
        end
    end
    @synchronize()
    for k in 1:(n - 1)
        i = k + tid
        while i <= n
            @inbounds d[i] -= A[i, k] * d[k]
            i += G
        end
        @synchronize()
    end
end

@kernel function ka_lu_trsv_u_col_kernel!(d, @Const(A), k::Int)
    i = @index(Global, Linear)
    @inbounds begin
        dk = d[k] / A[k, k]
        d[i] -= A[i, k] * dk
    end
end

@kernel function ka_lu_trsv_u_diag_kernel!(d, @Const(A))
    k = @index(Global, Linear)
    @inbounds d[k] = d[k] / A[k, k]
end

# The blocked LU with partial pivoting of the square `A` in place, with the pivot rows in `ipiv`
# and the status buffer; returns the index of the first zero pivot, or 0. The kernels read and
# write by index, so a non-square `A`, an `ipiv` of another length than the order of `A` and an
# empty `status` are refused. The kernels are built on `backend`, which the three-argument method
# takes from `A`; the four-argument method is the seam of the test that counts the launches.
function ka_lu!(A::AbstractGPUArray, ipiv::AbstractVector{Int32},
        status::AbstractVector{Int32})
    return ka_lu!(get_backend(A), A, ipiv, status)
end

function ka_lu!(backend, A::AbstractGPUArray, ipiv::AbstractVector{Int32},
        status::AbstractVector{Int32})
    n = size(A, 1)
    size(A, 2) == n ||
        throw(DimensionMismatch("the LU factors have size $(size(A)), expected a square matrix"))
    length(ipiv) == n ||
        throw(DimensionMismatch("ipiv has length $(length(ipiv)), expected $n"))
    isempty(status) && throw(DimensionMismatch("the status buffer is empty"))
    n == 0 && return 0
    fill!(status, Int32(0))
    B = KA_LU_BLOCK
    G = KA_LU_WORKGROUP
    Gp = KA_LU_PANEL_WORKGROUP
    panel! = ka_lu_panel_kernel!(backend, Gp)
    trailing! = ka_lu_trailing_kernel!(backend, G)
    for k₀ in 1:B:n
        nb = min(B, n - k₀ + 1)
        panel!(A, ipiv, status, k₀, nb, n, Val(Gp); ndrange = Gp)
        # one workgroup per column right of the panel and per column `1:k₀-1` left of it; the
        # last panel has no column right of it and exchanges its left columns itself
        nt = n - k₀ - nb + 1
        if nt > 0
            trailing!(A, ipiv, k₀, nb, n, Val(G), Val(B); ndrange = (nt + k₀ - 1) * G)
        end
    end
    isgpu(backend) && synchronize(backend)
    return Int(Array(status)[1])
end

function ka_factorize_lu!(fac::DeviceLU, J::AbstractMatrix)
    e = load_factors!(fac.factors, J)
    info = ka_lu!(fac.factors, fac.ipiv, fac.status)
    return DeviceLU(fac.factors, fac.ipiv, fac.rhs, info, e, fac.status)
end

function factorize!!(fac::DeviceLU, ::LUFactorization, J::AbstractMatrix)
    return ka_factorize_lu!(fac, J)
end

function ka_lu_backsolve!(A::AbstractGPUArray, ipiv::AbstractVector{Int32}, d::AbstractVector)
    n = length(d)
    n == size(A, 1) || throw(DimensionMismatch(
        "d has length $n, the LU factor $(size(A))"))
    n == 0 && return d
    backend = get_backend(A)
    ka_lu_perm_l_kernel!(backend, KA_LU_WORKGROUP)(
        d, A, ipiv, n, Val(KA_LU_WORKGROUP); ndrange = KA_LU_WORKGROUP)
    trsv_u! = ka_lu_trsv_u_col_kernel!(backend)
    for k in n:-1:2
        trsv_u!(d, A, k; ndrange = k - 1)
    end
    ka_lu_trsv_u_diag_kernel!(backend)(d, A; ndrange = n)
    isgpu(backend) && synchronize(backend)
    return d
end

function backsolve!(fac::DeviceLU{<:AbstractMatrix{T}},
        d::AbstractVector{T}) where {T <: Number}
    return ka_lu_backsolve!(fac.factors, fac.ipiv, d)
end
