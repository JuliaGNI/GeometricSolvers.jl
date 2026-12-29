# The R1 one-sided Jacobi SVD: a scalar loop that one thread runs, on a local `MMatrix` that the
# compiler keeps off the heap on the CPU, on Metal and on CUDA, as the LU of `lu.jl`, and on a
# `SizedMatrix` for an element type that is not `isbits`.
#
# The sweep rotates pairs of columns until they are mutually orthogonal, in a round-robin order:
# `n/2` disjoint pairs per round, and `n(n-1)/2` pairs per sweep, which is the order a parallel
# device kernel runs the same rotations in. A rotation is built from the Gram matrix of
# the pair — `α = ‖a_p‖²`, `β = ‖a_q‖²`, `γ = a_pᴴ a_q` — and it is the same rotation that a
# two-sided Jacobi eigensolver applies to a Hermitian matrix, so `eigen.jl` reuses it.
#
# The algorithm guards against two numerical traps:
#
# - The squared norms of the sweep underflow for a subnormal entry, so the matrix is first divided
#   by a power of two that brings its largest `|re|` or `|im|` into `[1, 2)`. The division is
#   exact, so the factors are those of the original matrix up to that power of two. It is `ldexp2`
#   per entry, not a product with `2^-e`: `ldexp(one(T), -exponent(m))` is `Inf` for a subnormal
#   `m < 2^-exponent(floatmax(T))`, and an infinite prescale turns the matrix into `Inf` and `NaN`.
# - A pair of columns that hold nothing but rounding noise — the null directions of a
#   rank-deficient matrix — is asked to become orthogonal to each other, and each rotation
#   regenerates as much noise as it removes, so a per-pair relative test alone never terminates
#   there. A pair whose two columns are negligible against the largest column of the
#   matrix is skipped, which is what ends the sweep.

# The number of sweeps the iteration will run before giving up, the same cap LAPACK's `gesvj`
# uses. Six to twelve is typical, and reaching thirty means something is wrong rather than
# merely slow. A sweep that reaches it gives `info = 1`: a kernel cannot throw.
const JACOBI_MAX_SWEEPS = 30

# The relative tolerance of the sweep, and the rank cutoff of `factorize!!` where `rtol` is
# `nothing`: `√n · eps(R)`, where `R = real(TF)`. `√n` and not a constant, because `n` roundings
# accumulate along a column.
jacobi_tolerance(n, ::Type{R}) where {R <: Real} = sqrt(R(n)) * eps(R)
jacobi_tolerance(n, ::Type{Float16}) = Float16(sqrt(Float32(n)) * Float32(eps(Float16)))

# The relative rank cutoff of an SVD factor in `R` of a matrix of `m` rows: a singular value at or
# below it times `σ̂₁` counts as zero. `rtol` is converted to `R` here, and not by the caller,
# because a direct `factorize!!` gets the method as it was built, with `rtol` in another type.
rank_tolerance(::Nothing, m, ::Type{R}) where {R <: Real} = jacobi_tolerance(m, R)
rank_tolerance(rtol::Real, m, ::Type{R}) where {R <: Real} = R(rtol)

"""
    jacobi_rotation(α, β, γ)

The rotation `(cs, sn)` that makes the Hermitian `2 × 2` matrix `[α γ; γ̄ β]` diagonal, with real
`α` and `β`: with `G = [cs sn; -conj(sn) cs]`, the product `Gᴴ [α γ; γ̄ β] G` is diagonal, and
`θ` with `tan θ = t` is at most `π/4` in modulus, which is what makes the sweep converge rather
than merely rearrange.

`γ` must not be zero: the phase of the rotation is `γ / |γ|`.
"""
function jacobi_rotation(α, β, γ)
    # t solves t² + 2ζt - 1 = 0 with ζ = (β - α)/2|γ|, and the root of smaller modulus is
    # copysign(1, ζ)/(|ζ| + √(1 + ζ²))
    ζ = (β - α) / (2 * abs(γ))
    # `copysign` and not `sign`: the two agree everywhere except at ζ = 0, where the two diagonal
    # entries are equal and the rotation that diagonalizes the pair is the full π/4 that a `sign`
    # reports as no rotation at all. A Hermitian matrix with a zero diagonal — `im * M` for a
    # real skew `M` — has ζ = 0 for every pair.
    t = copysign(one(ζ), ζ) / (abs(ζ) + sqrt(one(ζ) + ζ * ζ))
    cs = inv(sqrt(one(t) + t * t))
    return cs, (γ / abs(γ)) * (cs * t)
end

# The pair (p, q) of pair k of round r of the round-robin schedule over n indices: n/2 disjoint
# pairs per round for an even n, and for an odd n one pair per round holds the dummy index n + 1,
# which the caller skips. Each of the n(n-1)/2 real pairs then occurs exactly once per sweep.
function jacobi_pair(n::Int, r::Int, k::Int)
    m = n + isodd(n)
    k == 0 && return (m, r + 1)
    return (mod(r + k, m - 1) + 1, mod(r - k, m - 1) + 1)
end

# `a_p′ = cs a_p - conj(sn) a_q` and `a_q′ = sn a_p + cs a_q`, in place: the columns of the
# working matrix under a rotation, and the columns of the accumulated `V` under the same one.
# `@inline` for the same reason as `jacobi_sweep!` below.
@inline function rotate_columns!(A::StaticMatrix{N, N, F}, p, q, cs, sn) where {N, F}
    @inbounds for i in 1:N
        u = A[i, p]
        v = A[i, q]
        A[i, p] = cs * u - conj(sn) * v
        A[i, q] = sn * u + cs * v
    end
    return A
end

# The exponent of the largest |re| or |im| of `J`, and 0 for an empty, zero or non-finite `J`:
# `matrix_exponent`, and for a largest entry below `floatmin`, where `matrix_exponent` clamps, its
# own `exponent`, which a subnormal has too. `ldexp2` divides by it exactly.
function svd_exponent(J::AbstractMatrix)
    isempty(J) && return 0
    e = matrix_exponent(J)
    R = typeof(scale_value(zero(real(eltype(J)))))
    e == -exponent(floatmax(float(R))) || return e
    return exponent(float(maximum(
        a -> max(abs(scale_value(real(a))), abs(scale_value(imag(a)))), J)))
end

# `J` in the factor element type `F` as an `SMatrix`, and the exponent `e` of the power of two
# `2^e` that it was divided by, `svd_exponent(J)`, so that its largest |re| or |im| lies in [1, 2),
# also for a matrix of subnormal entries: the squares of the sweep neither overflow nor underflow.
# `factor_matrix` of `factors.jl` divides a matrix in the factor's own element type only for
# `e < 0`, and only as far as the exponent range allows; the sweep divides at every `e`, because it
# squares the entries. Dividing in `T` before the conversion is what keeps a `Float64` matrix below
# the `Float32` range solvable at `TF = Float32`.
function svd_matrix(::Type{F}, J::StaticMatrix{N, N, T}) where {F, N, T}
    e = svd_exponent(J)
    S = SMatrix{N, N, T}(J)
    # one return type for both branches: a `Union` of two static types here would make the
    # `MMatrix` below a runtime type construction, and the factorisation allocate
    return SMatrix{N, N, F}(iszero(e) ? S : map(a -> ldexp2(a, -e), S)), Int32(e)
end

# The squared norm of column `j` through the reduction seam of `reductions.jl`: the column is
# copied into a local `MVector` first, and not passed as a `view`. The parent of a `SubArray`
# escapes into the generic reduction, and an `MMatrix` that escapes is a heap allocation of `n²`
# values — the LU and QR kernels of the same kind take their norms the same way.
@inline function column_norm2(A::StaticMatrix{N, N, F}, j) where {N, F}
    x = local_array(zero(SVector{N, F}))
    @inbounds for i in 1:N
        x[i] = A[i, j]
    end
    return norm2(SVector(x))
end

# One sweep of the round-robin rounds, each pair rotated where its two columns are not yet
# orthogonal. Returns the number of rotations applied: a sweep that applies none is the fixed
# point of the iteration.
#
# The squared column norms are computed once at the start of the sweep, and a rotation of the
# pair `(p, q)` updates them from `α`, `β`, `γ` and the rotation, to `α′ = α - t|γ|` and
# `β′ = β + t|γ|` with `t` the tangent of the rotation, so the sweep reads no column to get them.
# An updated norm below `√eps(R)` times its old value has lost half its digits or more to the
# cancellation, and is recomputed from its column at once, as LAPACK's `gesvj` does.
#
# `@inline`, and `rotate_columns!` with it: a call that is not inlined over a local `MMatrix`
# lets the matrix escape, and each escaped matrix is a heap allocation of `n²` values (measured
# with `--track-allocation=user`: 144 bytes at `n = 4` for each). The norms are a
# `local_array`, as the column of `column_norm2` is, for the same reason.
@inline function jacobi_sweep!(
        A::StaticMatrix{N, N, F}, V::StaticMatrix{N, N, F}, tol) where {N, F}
    R = real(F)
    norms = local_array(zero(SVector{N, R}))
    αmax = zero(R)
    @inbounds for j in 1:N
        norms[j] = column_norm2(A, j)
        αmax = max(αmax, norms[j])
    end
    small = sqrt(eps(R))
    # `αmax` first, so that the product stays in the scale of the matrix rather than in the scale
    # of the pair
    negligible = αmax * tol * tol
    rotations = 0
    m = N + isodd(N)
    for r in 0:(m - 2), k in 0:(m ÷ 2 - 1)

        p, q = jacobi_pair(N, r, k)
        p > N && continue
        α = @inbounds norms[p]
        β = @inbounds norms[q]
        (α ≤ negligible || β ≤ negligible) && continue
        # the pair's own inner product, through no seam of `reductions.jl`: `rdot` returns its
        # real part alone, and the rotation needs the phase of the complex one
        γ = zero(F)
        @inbounds for i in 1:N
            γ += conj(A[i, p]) * A[i, q]
        end
        abs(γ) ≤ tol * sqrt(α * β) && continue
        cs, sn = jacobi_rotation(α, β, γ)
        rotate_columns!(A, p, q, cs, sn)
        rotate_columns!(V, p, q, cs, sn)
        # `‖cs a_p - conj(sn) a_q‖²` and `‖sn a_p + cs a_q‖²` from the Gram matrix of the pair,
        # with `cs Re(conj(sn) γ) = t|γ| cs²`: `α - t|γ|` and `β + t|γ|` in exact arithmetic
        c = real(conj(sn) * γ) * cs
        α′ = cs^2 * α + abs2(sn) * β - 2c
        β′ = abs2(sn) * α + cs^2 * β + 2c
        @inbounds norms[p] = α′ < small * α ? column_norm2(A, p) : α′
        @inbounds norms[q] = β′ < small * β ? column_norm2(A, q) : β′
        rotations += 1
    end
    return rotations
end

function factorize!!(::Union{Nothing, StaticSVD},
        method::SVDFactorization{<:Union{Nothing, AbstractFloat}},
        J::StaticMatrix{N, N, T}) where {N, T}
    F = factor_eltype(method, T)
    if N == 0
        E = SMatrix{0, 0, F}()
        return StaticSVD(E, E, SVector{0, real(F)}(), Int32(0), Int32(0), Int32(0))
    end
    Â, e = svd_matrix(F, J)
    A = local_array(Â)
    V = local_array(one(SMatrix{N, N, F}))
    tol = jacobi_tolerance(N, real(F))
    sweeps = 0
    converged = false
    while sweeps < JACOBI_MAX_SWEEPS
        sweeps += 1
        if iszero(jacobi_sweep!(A, V, tol))
            converged = true
            break
        end
    end

    # the columns of the working matrix are `σ̂ⱼ uⱼ` at the fixed point. `σ` is an `SVector` grown
    # by `setindex`, as the pivots of `lu.jl` are: an `MVector` local would escape into the
    # conversion below and be a heap allocation.
    σ = zero(SVector{N, real(F)})
    for j in 1:N
        σ = setindex(σ, sqrt(column_norm2(A, j)), j)
    end
    # non-increasing, with the matching columns of `U` and `V` carried along: the rank is a
    # leading run of `σ`, and the solve indexes it as one
    for j in 1:(N - 1)
        k = j
        for i in (j + 1):N
            σ[i] > σ[k] && (k = i)
        end
        k == j && continue
        σj = σ[j]
        σ = setindex(setindex(σ, σ[k], j), σj, k)
        @inbounds for i in 1:N
            A[i, j], A[i, k] = A[i, k], A[i, j]
            V[i, j], V[i, k] = V[i, k], V[i, j]
        end
    end

    # `info` reports a failed factorisation alone: a sweep that reached its cap, or a singular
    # value that is not finite. The rank cutoff `σ̂ᵢ ≤ rtol · σ̂₁`, by default
    # `√n · eps(real(TF)) · σ̂₁`, the tolerance of the sweep, counts a singular value as zero; `σ`
    # is non-increasing, so the rank is a leading run.
    ok = converged && all(isfinite, σ)
    info = ok ? Int32(0) : Int32(1)
    cutoff = rank_tolerance(method.rtol, N, real(F)) * σ[1]
    rank = Int32(0)
    if ok
        for j in 1:N
            σ[j] > cutoff || break
            rank += Int32(1)
        end
    end

    # `A` becomes `U`. Beyond the rank the column is zeroed rather than normalized, which keeps
    # a division by rounding noise out of the solve and leaves a `NaN` out of a zero quotient.
    for j in 1:N
        if j <= rank
            @inbounds for i in 1:N
                A[i, j] /= σ[j]
            end
        else
            @inbounds for i in 1:N
                A[i, j] = zero(F)
            end
        end
    end

    # `σ` are the singular values of the matrix as `factorize!!` divided it, the ones the solve
    # divides by; `singular_values` scales them back by `2^e`
    return StaticSVD(SMatrix(A), SMatrix(V), σ, info, rank, e)
end

# The solve with the stored factors, of the matrix that `factorize!!` divided by `2^e`: the
# truncated pseudo-inverse `V Σ⁺ Uᴴ r`. Its coordinates are taken in the scaled domain, where the
# divisor is `σ̂`, the singular value the sweep computed, and the step is multiplied back by `2^-e`
# as the LU and QR solves are: a singular value of the matrix as it was passed can be `Inf` where
# `σ₁` is above `floatmax(R)`, and a division by it would make the step zero.
function backsolve(fac::StaticSVD{N, TF}, r::SVector{N, TF}) where {N, TF}
    first(svd_solve(fac, r, false))
end

# The same-type solve divides by `σ̂ 2^t`, `t` the `divisor_exponent` of the coordinates, so that
# the step `2^(e - k) x` of the scaled system does not overflow where the step `x` is representable.
function backsolve_shifted(fac::StaticSVD{N, TF}, r::SVector{N, TF}) where {N, TF}
    svd_solve(fac, r, true)
end

function svd_solve(fac::StaticSVD{N, TF}, r::SVector{N, TF}, shift::Bool) where {N, TF}
    U = fac.factors
    V = fac.V
    # the directions the rank cutoff counted as zero contribute nothing: dividing by their
    # rounding noise is what turns a null direction into an enormous step, or into a `NaN`. A
    # failed factor has rank 0, and its step is zero whatever `V` holds.
    # the coordinates `Uᴴ r` in an `SVector` grown by `setindex`, as `σ` of `factorize!!` is: an
    # `MVector` read twice, before and after the divisor is known, escapes and is a heap allocation.
    # The largest ratio of `divisor_exponent` is taken along.
    y = zero(SVector{N, TF})
    c = coordinate_bound(TF, N)
    q = zero(real(TF))
    for j in 1:(fac.rank)
        s = zero(TF)
        @inbounds for i in 1:N
            s += conj(U[i, j]) * r[i]
        end
        y = setindex(y, s, j)
        shift && (q = max(q, coordinate_ratio(s, fac.σ̂[j], c)))
    end
    t = shift ? shift_exponent(q) : 0
    σ̂ = iszero(t) ? fac.σ̂ : map(a -> ldexp2(a, t), fac.σ̂)
    d = zero(SVector{N, TF})
    for j in 1:(fac.rank)
        d = setindex(d, y[j] / σ̂[j], j)
    end
    x = local_array(zero(SVector{N, TF}))
    @inbounds for i in 1:N, j in 1:(fac.rank)

        x[i] += V[i, j] * d[j]
    end
    return SVector{N, TF}(x), t
end

@inline function static_svd_nullnorm(
        U::SMatrix{N, N, TF}, rk::Int32, r::SVector{N, TF}) where {N, TF}
    p = local_array(r)
    @inbounds for j in 1:rk
        s = zero(TF)
        for i in 1:N
            s += conj(U[i, j]) * r[i]
        end
        for i in 1:N
            p[i] -= U[i, j] * s
        end
    end
    return rnorm(SVector{N, TF}(p))
end

@inline function factor_diagnostics(
        ::Nothing, fac::StaticSVD{N, TF}, r::StaticVector{N, T}, fnorm::R) where {
        N, TF, T, R <: Real}
    fac.info == Int32(0) || return Int32(-1), R(NaN)
    rk = fac.rank
    rk == Int32(0) && return Int32(0), fnorm
    if TF === T
        return rk, R(static_svd_nullnorm(fac.factors, rk, SVector{N, TF}(r)))
    end
    s = maximum(abs, r)
    iszero(s) && return rk, zero(R)
    r_tf = map(a -> TF(a / s), SVector{N, T}(r))
    return rk, R(static_svd_nullnorm(fac.factors, rk, r_tf)) * R(s)
end

@inline function factor_diagnostics(
        ::Nothing, fac::StaticSVD{1, TF}, r::T, fnorm::R) where {
        TF, T <: Number, R <: Real}
    return factor_diagnostics(nothing, fac, SVector{1, T}((r,)), fnorm)
end
