# Dense CPU linear factorisations (R3): LAPACK (`LAPACK.getrf!`, `geqrf!`, `lapack_gesvd`,
# `sytrf!`, `sytrs!`, `hetrf!`, `hetrs!`, `LAPACK.potrf!`, `LAPACK.potrs!`) for
# `StridedMatrix{<:BlasFloat}` with held workspace buffers, or `recursive_lu!` of `recursive_lu.jl`
# for an LU in the band of `use_recursive_lu`, and `LinearAlgebra`'s generic `lu!` and `qr!`,
# `generic_dense_svd!`, `generic_ldlt!` of `static/ldlt.jl` and `generic_cholesky!` of
# `static/cholesky.jl` for any other `AbstractMatrix`. `geqrf!`, `lapack_gesvd`, `sytrf!` and
# `hetrf!` take `lwork = -1` for a workspace query, which writes the optimal size into `work[1]`
# and factorises nothing.

for (geqrf, ormqr, gesvd, elty, relty) in (
    (:dgeqrf_, :dormqr_, :dgesvd_, :Float64, :Float64),
    (:sgeqrf_, :sormqr_, :sgesvd_, :Float32, :Float32),
    (:zgeqrf_, :zunmqr_, :zgesvd_, :ComplexF64, :Float64),
    (:cgeqrf_, :cunmqr_, :cgesvd_, :ComplexF32, :Float32))
    trans_q = elty === :ComplexF64 || elty === :ComplexF32 ? 'C' : 'T'
    @eval begin
        function geqrf!(A::StridedMatrix{$elty}, tau::AbstractVector{$elty},
                work::AbstractVector{$elty}, lwork::BlasInt = BlasInt(length(work)))
            m, n = size(A)
            lda = max(1, stride(A, 2))
            info = Ref{BlasInt}()
            ccall((BLAS.@blasfunc($geqrf), LAPACK.liblapack), Cvoid,
                (Ref{BlasInt}, Ref{BlasInt}, Ptr{$elty}, Ref{BlasInt},
                    Ptr{$elty}, Ptr{$elty}, Ref{BlasInt}, Ptr{BlasInt}),
                m, n, A, lda, tau, work, lwork, info)
            LAPACK.chkargsok(info[])
            return A, tau
        end

        function ormqr_adj!(A::StridedMatrix{$elty}, tau::AbstractVector{$elty},
                c::StridedVector{$elty}, work::AbstractVector{$elty})
            stride(c, 1) == 1 ||
                throw(ArgumentError("the QR step vector must have a unit stride"))
            m = length(c)
            k = length(tau)
            lda = max(1, stride(A, 2))
            lwork = BlasInt(length(work))
            info = Ref{BlasInt}()
            ccall((BLAS.@blasfunc($ormqr), LAPACK.liblapack), Cvoid,
                (Ref{UInt8}, Ref{UInt8}, Ref{BlasInt}, Ref{BlasInt},
                    Ref{BlasInt}, Ptr{$elty}, Ref{BlasInt}, Ptr{$elty},
                    Ptr{$elty}, Ref{BlasInt}, Ptr{$elty}, Ref{BlasInt},
                    Ref{BlasInt}, Clong, Clong),
                'L', $trans_q, m, 1, k, A, lda, tau, c, max(1, m), work, lwork, info, 1, 1)
            LAPACK.chkargsok(info[])
            return c
        end

        function lapack_gesvd(A::StridedMatrix{$elty}, S::AbstractVector{$relty},
                U::StridedMatrix{$elty}, VT::StridedMatrix{$elty},
                work::AbstractVector{$elty}, rwork::AbstractVector{$relty},
                lwork::BlasInt = BlasInt(length(work)))
            m, n = size(A)
            lda = max(1, stride(A, 2))
            ldu = max(1, stride(U, 2))
            ldvt = max(1, stride(VT, 2))
            info = Ref{BlasInt}()
            if $elty <: Complex
                ccall((BLAS.@blasfunc($gesvd), LAPACK.liblapack), Cvoid,
                    (Ref{UInt8}, Ref{UInt8}, Ref{BlasInt}, Ref{BlasInt},
                        Ptr{$elty}, Ref{BlasInt}, Ptr{$relty}, Ptr{$elty},
                        Ref{BlasInt}, Ptr{$elty}, Ref{BlasInt}, Ptr{$elty},
                        Ref{BlasInt}, Ptr{$relty}, Ref{BlasInt}, Clong, Clong),
                    'S', 'S', m, n, A, lda, S, U, ldu, VT, ldvt, work, lwork, rwork, info,
                    1, 1)
            else
                ccall((BLAS.@blasfunc($gesvd), LAPACK.liblapack), Cvoid,
                    (Ref{UInt8}, Ref{UInt8}, Ref{BlasInt}, Ref{BlasInt},
                        Ptr{$elty}, Ref{BlasInt}, Ptr{$elty}, Ptr{$elty},
                        Ref{BlasInt}, Ptr{$elty}, Ref{BlasInt}, Ptr{$elty},
                        Ref{BlasInt}, Ref{BlasInt}, Clong, Clong),
                    'S', 'S', m, n, A, lda, S, U, ldu, VT, ldvt, work, lwork, info, 1, 1)
            end
            LAPACK.chkargsok(info[])
            return info[]
        end
    end
end

for (sytrf, sytrs, hetrf, hetrs, elty) in (
    (:dsytrf_, :dsytrs_, :dsytrf_, :dsytrs_, :Float64),
    (:ssytrf_, :ssytrs_, :ssytrf_, :ssytrs_, :Float32),
    (:zsytrf_, :zsytrs_, :zhetrf_, :zhetrs_, :ComplexF64),
    (:csytrf_, :csytrs_, :chetrf_, :chetrs_, :ComplexF32))
    @eval begin
        function sytrf!(uplo::AbstractChar, A::StridedMatrix{$elty},
                ipiv::AbstractVector{BlasInt}, work::AbstractVector{$elty},
                lwork::BlasInt = BlasInt(length(work)))
            n = size(A, 1)
            lda = max(1, stride(A, 2))
            info = Ref{BlasInt}()
            ccall((BLAS.@blasfunc($sytrf), LAPACK.liblapack), Cvoid,
                (Ref{UInt8}, Ref{BlasInt}, Ptr{$elty}, Ref{BlasInt},
                    Ptr{BlasInt}, Ptr{$elty}, Ref{BlasInt}, Ptr{BlasInt}, Clong),
                uplo, n, A, lda, ipiv, work, lwork, info, 1)
            LAPACK.chkargsok(info[])
            return info[]
        end

        function sytrs!(uplo::AbstractChar, A::StridedMatrix{$elty},
                ipiv::AbstractVector{BlasInt}, B::StridedVecOrMat{$elty})
            stride(B, 1) == 1 ||
                throw(ArgumentError("matrix does not have contiguous columns"))
            n = size(A, 1)
            nrhs = size(B, 2)
            lda = max(1, stride(A, 2))
            ldb = max(1, stride(B, 2))
            info = Ref{BlasInt}()
            ccall((BLAS.@blasfunc($sytrs), LAPACK.liblapack), Cvoid,
                (Ref{UInt8}, Ref{BlasInt}, Ref{BlasInt}, Ptr{$elty},
                    Ref{BlasInt}, Ptr{BlasInt}, Ptr{$elty}, Ref{BlasInt},
                    Ptr{BlasInt}, Clong),
                uplo, n, nrhs, A, lda, ipiv, B, ldb, info, 1)
            LAPACK.chkargsok(info[])
            return B
        end

        function hetrf!(uplo::AbstractChar, A::StridedMatrix{$elty},
                ipiv::AbstractVector{BlasInt}, work::AbstractVector{$elty},
                lwork::BlasInt = BlasInt(length(work)))
            n = size(A, 1)
            lda = max(1, stride(A, 2))
            info = Ref{BlasInt}()
            ccall((BLAS.@blasfunc($hetrf), LAPACK.liblapack), Cvoid,
                (Ref{UInt8}, Ref{BlasInt}, Ptr{$elty}, Ref{BlasInt},
                    Ptr{BlasInt}, Ptr{$elty}, Ref{BlasInt}, Ptr{BlasInt}, Clong),
                uplo, n, A, lda, ipiv, work, lwork, info, 1)
            LAPACK.chkargsok(info[])
            return info[]
        end

        function hetrs!(uplo::AbstractChar, A::StridedMatrix{$elty},
                ipiv::AbstractVector{BlasInt}, B::StridedVecOrMat{$elty})
            stride(B, 1) == 1 ||
                throw(ArgumentError("matrix does not have contiguous columns"))
            n = size(A, 1)
            nrhs = size(B, 2)
            lda = max(1, stride(A, 2))
            ldb = max(1, stride(B, 2))
            info = Ref{BlasInt}()
            ccall((BLAS.@blasfunc($hetrs), LAPACK.liblapack), Cvoid,
                (Ref{UInt8}, Ref{BlasInt}, Ref{BlasInt}, Ptr{$elty},
                    Ref{BlasInt}, Ptr{BlasInt}, Ptr{$elty}, Ref{BlasInt},
                    Ptr{BlasInt}, Clong),
                uplo, n, nrhs, A, lda, ipiv, B, ldb, info, 1)
            LAPACK.chkargsok(info[])
            return B
        end
    end
end

# The lengths of the host QR, SVD and LDLᵀ workspaces of `dense_factor`: the optimal sizes that a
# workspace query of `geqrf`, `gesvd`, `sytrf` and `hetrf` returns, for the buffers that the
# factorisation then takes. Another element type factorises through `qr!`, `generic_dense_svd!` or
# `generic_ldlt!`, and does not use its one-element workspace.
function qr_work_length(A::StridedMatrix{F}, τ::AbstractVector{F}) where {F <: BlasFloat}
    work = Vector{F}(undef, 1)
    geqrf!(A, τ, work, BlasInt(-1))
    return Int(real(work[1]))
end
qr_work_length(A::AbstractMatrix, τ::AbstractVector) = 1

function svd_work_length(A::StridedMatrix{F}, S, U, VT, rwork) where {F <: BlasFloat}
    work = Vector{F}(undef, 1)
    lapack_gesvd(A, S, U, VT, work, rwork, BlasInt(-1))
    return Int(real(work[1]))
end
function svd_work_length(
        A::AbstractMatrix{<:Union{Float16, ComplexF16}}, S, U, VT, rwork)
    max(2, 2 * size(A, 2))
end
svd_work_length(A::AbstractMatrix, S, U, VT, rwork) = 1

function ldlt_work_length(
        A::StridedMatrix{F}, ipiv::AbstractVector{BlasInt}) where {F <: BlasFloat}
    size(A, 1) == 0 && return 1
    work = Vector{F}(undef, 1)
    sytrf!('L', A, ipiv, work, BlasInt(-1))
    len = max(1, Int(real(work[1])))
    if F <: Complex
        hetrf!('L', A, ipiv, work, BlasInt(-1))
        len = max(len, Int(real(work[1])))
    end
    return len
end
ldlt_work_length(A::AbstractMatrix, ipiv::AbstractVector) = 1

function qr_zero_diag(R::AbstractMatrix)
    n = min(size(R, 1), size(R, 2))
    @inbounds for i in 1:n
        iszero(R[i, i]) && return i
    end
    return 0
end

# `J / 2^e` into the factor buffer `A`, and the exponent `e` of the power of two that it was
# divided by, as `factor_matrix` does for R1, with `e = scale_exponent(J)`: `matrix_exponent` by
# default, or `cholesky_exponent` for the entries that a Cholesky factorisation reads. Where `A`
# has the element type of `J`, only `e < 0` divides, so that a matrix of subnormal or
# near-`floatmin` entries is factorised in the normal range; `e > 0` copies `J`, because the solve
# with the factor of `J / 2^e` and `r / 2^k` holds `2^(e - k)` times the solution before `ldiv!!`
# scales it back, which can overflow near `floatmax`. A Cholesky factor of the element type of `J`
# rounds that `e < 0` down to an even exponent, `e & ~1`, so that the factor of `J / 2^e` is that
# of `J` times the power of two `2^(-e/2)`, and the solve of a normal-range `J` gives the bits of
# the solve with the factor of `J`. Another element type divides for every `e`. `e = 0`, which an
# empty, zero or non-finite `J` gives, copies `J` as it is. The division is `ldexp2`, which keeps a
# subnormal entry on a device that flushes subnormals to zero.
function load_factors!(A::AbstractMatrix{F}, J::AbstractMatrix,
        scale_exponent::E = matrix_exponent) where {F, E}
    e = isempty(J) ? 0 : scale_exponent(J)
    if iszero(e) || (eltype(J) === F && e > 0)
        J === A || copyto!(A, J)
        return 0
    end
    eltype(J) === F && scale_exponent === cholesky_exponent && (e &= ~1)
    A .= ldexp2.(J, -e)
    return e
end

const DenseFactor{A} = Union{
    DenseLU{A}, DenseQR{A}, DenseSVD{A}, DenseLDLT{A}, DenseCholesky{A},
    DeviceLU{A}, DeviceQR{A}, DeviceSVD{A}, DeviceLDLT{A}, DeviceCholesky{A}}

# The `T == TF` method: `d` takes `r / 2^k`, `rhs_exponent` of `factors.jl`, `backsolve_shifted!`
# solves with the factors of `J / 2^e` in place, an SVD dividing by `σ̂ 2^t`, and the step for `J` is
# that solution times `2^(k + t - e)`.
function ldiv!!(d::AbstractVector{T}, fac::DenseFactor{<:AbstractMatrix{T}},
        r::AbstractVector{T}) where {T <: Number}
    m, n = size(fac.factors)
    length(r) == m || throw(DimensionMismatch(
        "r has length $(length(r)), the factor ($m, $n)"))
    length(d) == n || throw(DimensionMismatch(
        "d has length $(length(d)), the factor ($m, $n)"))
    k = rhs_exponent(r, fac.scale_exponent)
    t = if length(r) == length(d)
        if iszero(k)
            d === r || copyto!(d, r)
        else
            d .= ldexp2.(r, -k)
        end
        backsolve_shifted!(fac, d)
    else
        rhs = fac.rhs::AbstractVector{T}
        if iszero(k)
            rhs === r || copyto!(rhs, r)
        else
            rhs .= ldexp2.(r, -k)
        end
        backsolve_shifted!(fac, d, rhs)
    end
    e = k + t - fac.scale_exponent
    iszero(e) || map!(a -> ldexp2(a, e), d, d)
    return d
end

# `backsolve!` and the exponent `t` of the power of two its result is to be multiplied by: 0 for LU,
# QR and LDLᵀ, and for the SVD the `divisor_exponent` of its coordinates.
backsolve_shifted!(fac, d) = (backsolve!(fac, d); 0)
function backsolve_shifted!(fac, d, rhs)
    backsolve!(fac, rhs)
    @views copyto!(d, rhs[1:length(d)])
    return 0
end

# --- DenseLU ---

# An `n × n` factor with `n` in the band of `use_recursive_lu` takes `recursive_lu!`, whose `ipiv`
# is LAPACK's, so that `getrs!` solves with either factor.
function factorize!!(fac::DenseLU{<:StridedMatrix{F}}, ::LUFactorization,
        J::AbstractMatrix) where {F <: BlasFloat}
    e = load_factors!(fac.factors, J)
    if use_recursive_lu(F, size(fac.factors, 1))
        info = recursive_lu!(fac.factors, fac.ipiv, RECURSIVE_LU_BASE)
        return DenseLU(fac.factors, fac.ipiv, fac.rhs, info, e)
    end
    _, ipiv, info = LAPACK.getrf!(fac.factors, fac.ipiv; check = false)
    return DenseLU(fac.factors, ipiv, fac.rhs, Int(info), e)
end

function factorize!!(fac::DenseLU{<:AbstractMatrix}, ::LUFactorization, J::AbstractMatrix)
    e = load_factors!(fac.factors, J)
    F = lu!(fac.factors, RowMaximum(); check = false)
    copyto!(fac.ipiv, F.ipiv)
    return DenseLU(fac.factors, fac.ipiv, fac.rhs, Int(F.info), e)
end

function backsolve!(fac::DenseLU{<:StridedMatrix{T}}, d::AbstractVector{T}) where {T <:
                                                                                   BlasFloat}
    LAPACK.getrs!('N', fac.factors, fac.ipiv, d)
    return d
end

function backsolve!(fac::DenseLU{<:AbstractMatrix{T}}, d::AbstractVector{T}) where {T <:
                                                                                    Number}
    ldiv!(LU(fac.factors, fac.ipiv, BlasInt(fac.info)), d)
    return d
end

# --- DenseQR ---

function factorize!!(fac::DenseQR{<:StridedMatrix{<:BlasFloat}}, ::QRFactorization,
        J::AbstractMatrix)
    e = load_factors!(fac.factors, J)
    geqrf!(fac.factors, fac.τ, fac.work)
    info = qr_zero_diag(fac.factors)
    return DenseQR(fac.factors, fac.τ, fac.work, fac.rhs, info, e)
end

function factorize!!(fac::DenseQR{<:AbstractMatrix}, ::QRFactorization, J::AbstractMatrix)
    e = load_factors!(fac.factors, J)
    F = qr!(fac.factors)
    copyto!(fac.τ, F.τ)
    info = qr_zero_diag(fac.factors)
    return DenseQR(fac.factors, fac.τ, fac.work, fac.rhs, info, e)
end

function backsolve!(fac::DenseQR{<:StridedMatrix{T}}, d::AbstractVector{T}) where {T <:
                                                                                   BlasFloat}
    ormqr_adj!(fac.factors, fac.τ, d, fac.work)
    m, n = size(fac.factors)
    if m == n
        BLAS.trsv!('U', 'N', 'N', fac.factors, d)
    else
        # the leading `n × n` triangle of the `m × n` factors, and the first `n` entries of the
        # vector, whose remaining `m - n` entries are the tail of `Qᴴ r`
        BLAS.trsv!('U', 'N', 'N', view(fac.factors, 1:n, 1:n), view(d, 1:n))
    end
    return d
end

function backsolve!(fac::DenseQR{<:AbstractMatrix{T}}, d::AbstractVector{T}) where {T <:
                                                                                    Number}
    ldiv!(QR(fac.factors, fac.τ), d)
    return d
end

# --- DenseSVD ---

# Accumulator element type for `O(m)` dot products and squared column norms in generic dense SVD
# kernels: `Float32` / `ComplexF32` for `Float16` / `ComplexF16` so sums do not stall or overflow
# in half precision, and `T` itself for every other element type.
@inline svd_acc_type(::Type{Float16}) = Float32
@inline svd_acc_type(::Type{ComplexF16}) = ComplexF32
@inline svd_acc_type(::Type{T}) where {T} = T

function factorize!!(fac::DenseSVD{<:StridedMatrix{<:BlasFloat}}, method::SVDFactorization,
        J::AbstractMatrix)
    # `J / 2^e` for every element type of `J`, as the static and device SVDs divide it, so that a
    # matrix near either end of the exponent range neither overflows in `gesvd` nor loses its small
    # singular values to the subnormal range
    e = isempty(J) ? 0 : matrix_exponent(J)
    fac.factors .= ldexp2.(J, -e)
    # an iterative LAPACK routine is never given a non-finite entry: the factor fails before it
    if !all(isfinite, fac.factors)
        return DenseSVD(
            fac.factors, fac.U, fac.S, fac.VT, fac.work, fac.rwork, fac.tmp, fac.rhs, 1, 0, e)
    end
    info = Int(lapack_gesvd(fac.factors, fac.S, fac.U, fac.VT, fac.work, fac.rwork))
    # `gesvd` wrote the singular values `σ̂` of `J / 2^e` into `S`: the status and the rank are read
    # from them, a singular value that is not finite being a failure too
    ok = iszero(info) && all(isfinite, fac.S)
    status = ok ? 0 : (iszero(info) ? 1 : info)
    rank = ok ? svd_rank(fac.S, size(fac.factors, 1), method.rtol) : 0
    # `σ̂` into `rwork`, which `gesvd` no longer needs, for the solve, and the singular values
    # `σ̂ · 2^e` of `J` into `S`, which overflow to `Inf` where `σ̂ · 2^e` exceeds `floatmax`
    @inbounds for i in eachindex(fac.S)
        σ̂ = fac.S[i]
        fac.rwork[i] = σ̂
        fac.S[i] = ldexp2(σ̂, e)
    end
    return DenseSVD(
        fac.factors, fac.U, fac.S, fac.VT, fac.work, fac.rwork, fac.tmp, fac.rhs,
        status, rank, e)
end

# One-sided round-robin Jacobi SVD on host matrices of any non-`BlasFloat` element type `F`.
# Rotates columns of `U` (`m × n`) in place, accumulates the right singular vectors `V` (`n × n`)
# in `V`, writes the non-increasing singular values `σ̂` of `J / 2^e` into `σ̂[1:n]`, and returns
# whether the sweep converged within `JACOBI_MAX_SWEEPS`.
function generic_dense_svd!(U::AbstractMatrix{F}, V::AbstractMatrix{F},
        σ̂::AbstractVector{R}, m::Int, n::Int, rtol = nothing) where {F, R <: Real}
    AccF = svd_acc_type(F)
    AccR = real(AccF)
    fill!(V, zero(F))
    @inbounds for j in 1:n
        V[j, j] = one(F)
    end
    converged = n <= 1
    if n >= 2
        tol = sqrt(AccR(m)) * AccR(eps(R))
        cutoff = rtol === nothing ? tol : min(tol, AccR(rank_tolerance(rtol, m, R)))
        m_pad = n + Int(isodd(n))
        n_pairs = m_pad ÷ 2
        for _ in 1:JACOBI_MAX_SWEEPS
            αmax = zero(AccR)
            @inbounds for j in 1:n
                s = zero(AccR)
                for i in 1:m
                    s += abs2(AccF(U[i, j]))
                end
                αmax = max(αmax, s)
            end
            isfinite(αmax) || break
            negligible = αmax * cutoff * cutoff
            rotations = 0
            for r in 0:(m_pad - 2), k in 0:(n_pairs - 1)

                p, q = jacobi_pair(n, r, k)
                p > n && continue
                α = zero(AccR)
                β = zero(AccR)
                γ = zero(AccF)
                @inbounds for i in 1:m
                    up = AccF(U[i, p])
                    uq = AccF(U[i, q])
                    α += abs2(up)
                    β += abs2(uq)
                    γ += conj(up) * uq
                end
                (α <= negligible || β <= negligible) && continue
                abs(γ) <= tol * sqrt(α * β) && continue
                cs, sn = jacobi_rotation(α, β, γ)
                sc = conj(sn)
                @inbounds for i in 1:m
                    up = AccF(U[i, p])
                    uq = AccF(U[i, q])
                    U[i, p] = F(cs * up - sc * uq)
                    U[i, q] = F(sn * up + cs * uq)
                end
                @inbounds for i in 1:n
                    vp = AccF(V[i, p])
                    vq = AccF(V[i, q])
                    V[i, p] = F(cs * vp - sc * vq)
                    V[i, q] = F(sn * vp + cs * vq)
                end
                rotations += 1
            end
            if iszero(rotations)
                converged = true
                break
            end
        end
    end
    @inbounds for j in 1:n
        s = zero(AccR)
        for i in 1:m
            s += abs2(AccF(U[i, j]))
        end
        σ̂[j] = R(sqrt(s))
    end
    @inbounds for j in 1:(n - 1)
        k = j
        σk = σ̂[j]
        for i in (j + 1):n
            σi = σ̂[i]
            if σi > σk
                k = i
                σk = σi
            end
        end
        k == j && continue
        σ̂[k] = σ̂[j]
        σ̂[j] = σk
        for i in 1:m
            U[i, j], U[i, k] = U[i, k], U[i, j]
        end
        for i in 1:n
            V[i, j], V[i, k] = V[i, k], V[i, j]
        end
    end
    return converged
end

function factorize!!(fac::DenseSVD{<:AbstractMatrix{F}}, method::SVDFactorization,
        J::AbstractMatrix) where {F}
    m, n = size(fac.U)
    e = svd_exponent(J)
    fac.factors .= ldexp2.(J, -e)
    if !all(isfinite, fac.factors)
        return DenseSVD(
            fac.factors, fac.U, fac.S, fac.VT, fac.work, fac.rwork, fac.tmp, fac.rhs,
            1, 0, e)
    end
    if m == 0 || n == 0
        fill!(fac.S, zero(real(F)))
        @inbounds for j in 1:n
            fac.rwork[j] = zero(real(F))
        end
        fill!(fac.VT, zero(F))
        @inbounds for j in 1:n
            fac.VT[j, j] = one(F)
        end
        return DenseSVD(
            fac.factors, fac.U, fac.S, fac.VT, fac.work, fac.rwork, fac.tmp, fac.rhs,
            0, 0, 0)
    end
    copyto!(fac.U, fac.factors)
    σ̂ = view(fac.rwork, 1:n)
    converged = generic_dense_svd!(fac.U, fac.VT, σ̂, m, n, method.rtol)
    ok = converged && all(isfinite, σ̂)
    status = ok ? 0 : 1
    rank = ok ? svd_rank(σ̂, m, method.rtol) : 0
    @inbounds for j in 1:n
        σj = σ̂[j]
        if j <= rank
            for i in 1:m
                fac.U[i, j] /= σj
            end
        else
            for i in 1:m
                fac.U[i, j] = zero(F)
            end
        end
        fac.S[j] = ldexp2(σj, e)
    end
    # transpose-conjugate `V` in place into `VT = Vᴴ`
    @inbounds for j in 1:n
        fac.VT[j, j] = conj(fac.VT[j, j])
        for i in 1:(j - 1)
            a = fac.VT[i, j]
            b = fac.VT[j, i]
            fac.VT[i, j] = conj(b)
            fac.VT[j, i] = conj(a)
        end
    end
    return DenseSVD(
        fac.factors, fac.U, fac.S, fac.VT, fac.work, fac.rwork, fac.tmp, fac.rhs,
        status, rank, e)
end

# The number of the non-increasing singular values `S` of an `m_rows × n` matrix above the rank
# cutoff `rtol · S[1]`, by default `√m_rows · eps(R) · S[1]`: the rows, not the columns, are what
# the residual of a truncated direction accumulates over.
function svd_rank(S::AbstractVector{R}, m_rows::Integer, rtol) where {R <: Real}
    isempty(S) && return 0
    cutoff = rank_tolerance(rtol, m_rows, R) * S[1]
    return count(>(cutoff), S)
end

function backsolve!(fac::DenseSVD{<:AbstractMatrix{T}}, d::AbstractVector{T}) where {T <:
                                                                                     Number}
    n = size(fac.U, 2)
    if length(d) == n
        svd_solve!(fac, d, d, false)
    else
        svd_solve!(fac, view(d, 1:n), d, false)
    end
    return d
end

function backsolve_shifted!(fac::DenseSVD{<:AbstractMatrix{T}},
        d::AbstractVector{T}) where {T <: Number}
    return svd_solve!(fac, d, d, true)
end

function backsolve_shifted!(fac::DenseSVD{<:AbstractMatrix{T}},
        d::AbstractVector{T}, rhs::AbstractVector{T}) where {T <: Number}
    return svd_solve!(fac, d, rhs, true)
end

function svd_mul_adj_u!(y::AbstractVector{T}, U::AbstractMatrix{T},
        r::AbstractVector{T}, rank::Int) where {T}
    m, n = size(U)
    Acc = svd_acc_type(T)
    @inbounds for j in 1:n
        if j <= rank
            s = zero(Acc)
            for i in 1:m
                s += conj(Acc(U[i, j])) * Acc(r[i])
            end
            y[j] = T(s)
        else
            y[j] = zero(T)
        end
    end
    return y
end

function svd_mul_adj_vt!(d::AbstractVector{T}, VT::AbstractMatrix{T},
        y::AbstractVector{T}, rank::Int) where {T}
    n = size(VT, 2)
    Acc = svd_acc_type(T)
    @inbounds for i in 1:n
        s = zero(Acc)
        for j in 1:rank
            s += conj(Acc(VT[j, i])) * Acc(y[j])
        end
        d[i] = T(s)
    end
    return d
end

# The solve with the factors of `J / 2^e` divides by their singular values `σ̂` in `rwork`, the
# same-type solve by `σ̂ 2^t`, `t` the `divisor_exponent` of the coordinates `Uᴴ r`; returns `t`.
function svd_solve!(fac::DenseSVD{<:AbstractMatrix{T}}, d::AbstractVector{T},
        r::AbstractVector{T}, shift::Bool) where {T <: Number}
    # a failed factor, whose vectors can hold `NaN`, and a zero matrix give the zero step
    iszero(fac.rank) && (fill!(d, zero(T)); return 0)
    if T <: BlasFloat && fac.U isa StridedMatrix && r isa StridedVector
        mul!(fac.tmp, adjoint(fac.U), r)
    else
        svd_mul_adj_u!(fac.tmp, fac.U, r, fac.rank)
    end
    t = shift ? divisor_exponent(fac.tmp, fac.rwork, fac.rank) : 0
    Acc = svd_acc_type(T)
    AccR = real(Acc)
    @inbounds for i in 1:length(fac.S)
        σ = iszero(t) ? AccR(fac.rwork[i]) : ldexp2(AccR(fac.rwork[i]), t)
        fac.tmp[i] = i <= fac.rank ? T(Acc(fac.tmp[i]) / σ) : zero(T)
    end
    if T <: BlasFloat && fac.VT isa StridedMatrix && d isa StridedVector
        mul!(d, adjoint(fac.VT), fac.tmp)
    else
        svd_mul_adj_vt!(d, fac.VT, fac.tmp, fac.rank)
    end
    return t
end

function dense_svd_nullnorm!(
        p::AbstractVector{TF}, U::AbstractMatrix{TF}, rk::Int,
        r::AbstractVector{TF}) where {TF}
    copyto!(p, r)
    n = length(r)
    Acc = svd_acc_type(TF)
    @inbounds for j in 1:rk
        s = zero(Acc)
        for i in 1:n
            s += conj(Acc(U[i, j])) * Acc(r[i])
        end
        for i in 1:n
            p[i] = TF(Acc(p[i]) - Acc(U[i, j]) * s)
        end
    end
    return rnorm(p)
end

function factor_diagnostics(
        d::AbstractVector{T}, fac::DenseSVD{<:AbstractMatrix{TF}},
        r::AbstractVector{T}, fnorm::R) where {T, TF, R <: Real}
    fac.info == 0 || return Int32(-1), R(NaN)
    rk = fac.rank
    rk == 0 && return Int32(0), fnorm
    if TF === T
        p_buf = length(fac.tmp) == length(r) ? fac.tmp : fac.rhs::AbstractVector{TF}
        return Int32(rk), R(dense_svd_nullnorm!(p_buf, fac.U, rk, r))
    end
    s = maximum(abs, r)
    iszero(s) && return Int32(rk), zero(R)
    rhs = fac.rhs::AbstractVector{TF}
    @inbounds for i in eachindex(rhs, r)
        rhs[i] = TF(r[i] / s)
    end
    return Int32(rk), R(dense_svd_nullnorm!(rhs, fac.U, rk, rhs)) * R(s)
end

function factor_diagnostics(
        fac::Union{DenseQR, DeviceQR}, r::AbstractVector{T}) where {T}
    R = real(T)
    n = size(fac.factors, 2)
    rk = fac.info == 0 ? Int32(n) : Int32(fac.info - 1)
    return rk, zero(R)
end

function factor_diagnostics(
        fac::Union{DenseSVD, DeviceSVD}, r::AbstractVector{T}) where {T}
    R = real(T)
    fac.info == 0 || return Int32(-1), R(NaN)
    n = size(fac.factors, 2)
    rk = Int32(fac.rank)
    rk == Int32(n) && return rk, zero(R)
    fnorm = R(rnorm(r))
    iszero(fnorm) && return rk, zero(R)
    d_dummy = similar(r, n)
    _, nn = factor_diagnostics(d_dummy, fac, r, fnorm)
    return rk, nn / fnorm
end

# --- DenseLDLT ---

function factorize!!(fac::DenseLDLT{<:StridedMatrix{<:BlasFloat}}, ::LDLTFactorization,
        J::AbstractMatrix)
    e = load_factors!(fac.factors, J)
    if !all(isfinite, fac.factors)
        copyto!(fac.ipiv, eachindex(fac.ipiv))
        return DenseLDLT(fac.factors, fac.ipiv, fac.work, fac.rhs, 1, e, true)
    end
    isempty(fac.factors) &&
        return DenseLDLT(fac.factors, fac.ipiv, fac.work, fac.rhs, 0, e, true)
    herm = is_hermitian_matrix(fac.factors)
    info = if herm && eltype(fac.factors) <: Complex
        Int(hetrf!('L', fac.factors, fac.ipiv, fac.work))
    else
        Int(sytrf!('L', fac.factors, fac.ipiv, fac.work))
    end
    return DenseLDLT(fac.factors, fac.ipiv, fac.work, fac.rhs, info, e, herm)
end

function factorize!!(
        fac::DenseLDLT{<:AbstractMatrix}, ::LDLTFactorization, J::AbstractMatrix)
    e = load_factors!(fac.factors, J)
    if !all(isfinite, fac.factors)
        copyto!(fac.ipiv, eachindex(fac.ipiv))
        return DenseLDLT(fac.factors, fac.ipiv, fac.work, fac.rhs, 1, e, true)
    end
    isempty(fac.factors) &&
        return DenseLDLT(fac.factors, fac.ipiv, fac.work, fac.rhs, 0, e, true)
    herm = is_hermitian_matrix(fac.factors)
    info = Int(generic_ldlt!(fac.factors, fac.ipiv, herm))
    return DenseLDLT(fac.factors, fac.ipiv, fac.work, fac.rhs, info, e, herm)
end

function backsolve!(
        fac::DenseLDLT{<:StridedMatrix{T}}, d::AbstractVector{T}) where {T <: BlasFloat}
    isempty(d) && return d
    if fac.hermitian && T <: Complex
        hetrs!('L', fac.factors, fac.ipiv, d)
    else
        sytrs!('L', fac.factors, fac.ipiv, d)
    end
    return d
end

function backsolve!(
        fac::DenseLDLT{<:AbstractMatrix{T}}, d::AbstractVector{T}) where {T <: Number}
    isempty(d) && return d
    generic_ldlt_backsolve!(fac.factors, fac.ipiv, d, fac.hermitian)
    return d
end

# --- DenseCholesky ---

# The scale of the factor is taken from the entries that the factorisation reads, the lower
# triangle and the real diagonal (`cholesky_exponent`). A non-finite entry of `J` anywhere is
# refused before the factorisation: `potrf` reads the lower triangle only and returns
# `info = 0` for a `NaN` below the diagonal of the first column (OpenBLAS 0.3.30, n = 2 to 8). The
# test is on `J`, not on the factor buffer, where an entry above the diagonal or an imaginary part
# of the diagonal can overflow in the conversion and is not read. `potrf` leaves the upper triangle
# as it was, and it is zeroed so that `factors` holds `L` alone, as `generic_cholesky!` leaves it.
function factorize!!(fac::DenseCholesky{<:StridedMatrix{<:BlasFloat}},
        ::CholeskyFactorization, J::AbstractMatrix)
    if !all(isfinite, J)
        J === fac.factors || copyto!(fac.factors, J)
        return DenseCholesky(fac.factors, fac.rhs, 1, 0)
    end
    e = load_factors!(fac.factors, J, cholesky_exponent)
    _, info = LAPACK.potrf!('L', fac.factors)
    zero_strict_upper!(fac.factors)
    return DenseCholesky(fac.factors, fac.rhs, Int(info), e)
end

function factorize!!(
        fac::DenseCholesky{<:AbstractMatrix}, ::CholeskyFactorization, J::AbstractMatrix)
    if !all(isfinite, J)
        J === fac.factors || copyto!(fac.factors, J)
        return DenseCholesky(fac.factors, fac.rhs, 1, 0)
    end
    e = load_factors!(fac.factors, J, cholesky_exponent)
    info = Int(generic_cholesky!(fac.factors))
    return DenseCholesky(fac.factors, fac.rhs, info, e)
end

function backsolve!(
        fac::DenseCholesky{<:StridedMatrix{T}}, d::AbstractVector{T}) where {T <: BlasFloat}
    LAPACK.potrs!('L', fac.factors, d)
    return d
end

function backsolve!(
        fac::DenseCholesky{<:AbstractMatrix{T}}, d::AbstractVector{T}) where {T <: Number}
    generic_cholesky_backsolve!(fac.factors, d)
    return d
end
