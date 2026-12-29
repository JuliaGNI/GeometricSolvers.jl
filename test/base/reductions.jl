using GeometricSolvers: norm2, rnorm, rdot, rmaxnorm, scaled_rdot
using ForwardDiff: ForwardDiff, Dual
using JET: JET, @test_opt
using JLArrays: JLArray
using KernelAbstractions: KernelAbstractions, @kernel, @index
using LinearAlgebra: norm
using Random: Xoshiro
using StaticArrays: SVector
using Test

include("../helpers/matrix.jl")

# The error bound of a sum of n products in any order, ``γ_{n+2} Σ |aᵢ bᵢ|`` with
# ``γ_k = k u / (1 - k u)`` (Higham, *Accuracy and Stability*, §3.1): n - 1 additions, and at
# most one product and one addition per term for a complex `abs2` or `conj(x) * y`.
γ(k, R) = k * eps(R) / (1 - k * eps(R))

@testset "exact against BigFloat within γ(n+2): $T, n = $n, $(AT)" for T in ELTYPES,
    n in (1, 7, 1000), AT in ARRAY_BACKENDS
    R = real(T)
    rng = Xoshiro(n)
    a, b = randn(rng, T, n), randn(rng, T, n)
    A, B = AT(a), AT(b)

    ref2 = sum(abs2, big.(a))
    @test norm2(A) isa R
    @test abs(norm2(A) - ref2) <= γ(n + 2, R) * ref2

    # sqrt halves the relative error of its argument and adds one rounding of its own
    @test rnorm(A) isa R
    @test abs(rnorm(A) - sqrt(ref2)) <= (γ(n + 2, R) / 2 + eps(R)) * sqrt(ref2)

    refd = real(sum(conj.(big.(a)) .* big.(b)))
    @test rdot(A, B) isa R
    @test abs(rdot(A, B) - refd) <= γ(n + 2, R) * sum(abs.(big.(a)) .* abs.(big.(b)))
end

# The pairwise sum has an error that grows like log2(n) u, a sequential fold one that grows like
# n u. On this positive uniform data, a sequential `Float32` fold misses the bound below by more
# than 50 times. All-ones data does not separate the two: its sum is exact below 2^24.
@testset "pairwise reduction: Float32, n = 10^6, within ceil(log2(n)) eps" begin
    n = 10^6
    a, b = rand(Xoshiro(1), Float32, n), rand(Xoshiro(2), Float32, n)
    bound = ceil(log2(n)) * eps(Float32)
    a64, b64 = Float64.(a), Float64.(b)
    ref2 = sum(abs2, a64)
    refd = sum(a64 .* b64)
    @test abs(norm2(a) - ref2) <= bound * ref2
    @test abs(rdot(a, b) - refd) <= bound * refd
end

@testset "a JLArray refuses scalar indexing" begin
    @test_throws ErrorException JLArray(zeros(Float32, 2))[1]
end

@testset "empty arrays reduce to zero(R)" for T in ELTYPES
    @test norm2(T[]) === zero(real(T))
    @test rdot(T[], T[]) === zero(real(T))
end

# A vector whose largest |re| or |im| is `top`, with smaller entries, and complex entries for a
# complex `T`. `LinearAlgebra.norm` scales its sum, so it is finite and positive at every `top`.
function range_vector(::Type{T}, top) where {T}
    T <: Complex && return T[top, im * top / 3, 0, (1 + im) * top / 7]
    return T[top, top / 3, 0, top / 7]
end

range_tops(R) = (floatmax(R) / 4, one(R), floatmin(R), 4nextfloat(zero(R)))

@testset "rnorm agrees with norm across the range: $T, $(AT)" for T in ELTYPES,
    AT in (ARRAY_BACKENDS..., SVector)

    R = real(T)
    for top in range_tops(R)
        v = range_vector(T, top)
        ref = norm(v)
        a = AT === SVector ? SVector{4}(v) : AT(v)
        r = rnorm(a)
        @test r isa R
        @test abs(r - ref) <= 2eps(R) * ref
    end
end

@testset "rnorm of a scalar and of an SVector above √floatmax" begin
    @test rnorm(SVector(1.0f20, 0.0f0)) === 1.0f20
    for R in REAL_ELTYPES
        @test rnorm(R(-3)) === R(3)
        @test rnorm(floatmin(R) / 8) === floatmin(R) / 8
        @test rnorm(Complex{R}(3, -4)) === R(5)
    end
end

# The scale takes the larger of the real and the imaginary part of each entry: a scale from one
# part alone overflows on the other where the two are `floatmax / floatmin` apart.
@testset "rnorm scales by the larger part of a complex entry: $R" for R in REAL_ELTYPES
    hi, lo = floatmax(R) / 4, floatmin(R)
    for v in (Complex{R}[complex(lo, hi)], Complex{R}[complex(hi, lo)])
        @test rnorm(v) ≈ norm(v) rtol = 2eps(R)
    end
end

# Where the unscaled sum is finite and at least `length * floatmin`, `rnorm` returns its square
# root and takes no scaled path, for every length.
@testset "rnorm is sqrt(norm2) where the squares stay in range: $R" for R in REAL_ELTYPES
    rng = Xoshiro(29)
    for k in -8:8, n in (5, 1000), _ in 1:20
        v = R.((0.5 .+ 1.5 .* rand(rng, n)) .* 10.0^k)
        @test rnorm(v) === sqrt(norm2(v))
    end
    for k in -8:8, _ in 1:20

        s = SVector{5}(R.((0.5 .+ 1.5 .* rand(rng, 5)) .* 10.0^k))
        @test rnorm(s) === sqrt(norm2(s))
    end
end

# 128 is a power of two, so each scaled square is 1, and a `Float16` sum of 10^5 of them overflows,
# while the norm of this vector is finite: 128 √(10^5) ≈ 40480. The unscaled sum overflows as well.
@testset "rnorm of a long Float16 vector whose sum of squares overflows" begin
    v = fill(Float16(128), 10^5)
    @test norm2(v) === Float16(Inf)
    @test rnorm(v) ≈ Float16(128 * sqrt(1e5)) rtol = 2eps(Float16)
end

# The square of 2^-13 underflows to zero in `Float16`, so the unscaled sum is 1/16, and each of the
# 10^5 small entries drops 2^-26 from it: a relative 2.4 % in total. The norm is
# √(1/16 + 10^5 · 2^-26).
@testset "rnorm of a long Float16 vector whose squares underflow" begin
    v = [Float16(0.25); fill(Float16(2.0^-13), 10^5)]
    @test norm2(v) === Float16(1 / 16)
    @test rnorm(v) ≈ Float16(sqrt(1 / 16 + 1e5 * 2.0^-26)) rtol = 2eps(Float16)
end

@testset "rnorm of empty, zero and non-finite vectors: $T" for T in ELTYPES
    R = real(T)
    @test rnorm(T[]) === zero(R)
    @test rnorm(zeros(T, 3)) === zero(R)
    @test rnorm(SVector{3, T}(0, 0, 0)) === zero(R)
    @test isnan(rnorm(T[1, NaN]))
    @test rnorm(T[1, Inf]) === R(Inf)
    @test rnorm(T[Inf, 1]) === R(Inf)
    @test isnan(rnorm(T[Inf, NaN]))
    @test isnan(rnorm(T[NaN, Inf]))
end

@testset "rnorm of a subnormal vector: $T" for T in ELTYPES
    R = real(T)
    t = nextfloat(zero(R))
    for v in (T[t, 3t], fill(T(floatmin(R)), 3))
        r = rnorm(v)
        @test r > 0
        @test abs(r - norm(v)) <= 2eps(R) * norm(v)
    end
end

# The squared norm stays unscaled: finite where its true value is below `floatmax(R)`.
@testset "norm2 is finite below floatmax and Inf above it: $R" for R in REAL_ELTYPES
    h = sqrt(floatmax(R) / 3)
    @test isfinite(norm2(R[h, h]))
    @test norm2(R[2h, 2h]) === R(Inf)
end

@testset "SVector: inferred and allocation-free, $T" for T in ELTYPES
    a = SVector{4, T}(1, 2, 3, 4)
    b = SVector{4, T}(4, 3, 2, 1)
    @test @inferred(norm2(a)) === real(T)(30)
    @test @inferred(rnorm(a)) === sqrt(real(T)(30))
    @test @inferred(rdot(a, b)) === real(T)(20)
    @test min_allocated(collect, a) > 0        # the control: `min_allocated` sees an allocation
    @test min_allocated(norm2, a) == 0
    @test min_allocated(rnorm, a) == 0
    @test min_allocated(rdot, a, b) == 0
end

@testset "Array: allocation-free, $T" for T in ELTYPES
    a, b = randn(Xoshiro(1), T, 100), randn(Xoshiro(2), T, 100)
    @test min_allocated(norm2, a) == 0
    @test min_allocated(rnorm, a) == 0
    @test min_allocated(rdot, a, b) == 0
end

@testset "arguments with different axes raise a DimensionMismatch" begin
    @test_throws DimensionMismatch rdot([1.0], [1.0, 2.0, 3.0])
    @test_throws DimensionMismatch rdot([1.0, 2.0, 3.0], [1.0 2.0 3.0])
end

include("../helpers/jet.jl")

@testset "JET: no runtime dispatch, $T" for T in ELTYPES
    a = SVector{3, T}(1, 2, 3)
    v = T[1, 2, 3]
    @jet begin
        @test_opt norm2(a)
        @test_opt rnorm(a)
        @test_opt rdot(a, a)
        @test_opt norm2(v)
        @test_opt rnorm(v)
        @test_opt rdot(v, v)
    end
end

@kernel function reduce_kernel!(n2, d, xs, ys)
    i = @index(Global)
    @inbounds begin
        n2[i] = norm2(xs[i])
        d[i] = rdot(xs[i], ys[i])
    end
end

@testset "SVector inside a KernelAbstractions kernel, $T" for T in ELTYPES
    R = real(T)
    rng = Xoshiro(1)
    xs = [randn(rng, SVector{3, T}) for _ in 1:16]
    ys = [randn(rng, SVector{3, T}) for _ in 1:16]
    n2 = zeros(R, 16)
    d = zeros(R, 16)
    backend = KA_BACKEND
    reduce_kernel!(backend)(n2, d, xs, ys; ndrange = 16)
    KernelAbstractions.synchronize(backend)
    @test n2 == norm2.(xs)
    @test d == rdot.(xs, ys)
end

@kernel function rnorm_kernel!(r, xs)
    i = @index(Global)
    @inbounds r[i] = rnorm(xs[i])
end

@testset "rnorm of an SVector in a kernel and behind a barrier, $T" for T in ELTYPES
    R = real(T)
    xs = [SVector{4}(range_vector(T, top)) for top in range_tops(R)]
    r = zeros(R, length(xs))
    rnorm_kernel!(KA_BACKEND)(r, xs; ndrange = length(xs))
    KernelAbstractions.synchronize(KA_BACKEND)
    @test all(abs.(r .- norm.(xs)) .<= 2eps(R) .* norm.(xs))
    @test allocations(collect, xs[1]) > 0    # the control
    for x in xs
        @test @inferred(rnorm(x)) isa R
        @test allocations(rnorm, x) == 0
    end
    @test allocations(rnorm, randn(Xoshiro(1), T, 100)) == 0
end

@testset "rmaxnorm is the largest modulus in real(T): $T, $(AT)" for T in ELTYPES,
    AT in ARRAY_BACKENDS

    R = real(T)
    a = T <: Complex ? T[3 + 4im, -1, 2im] : T[3, -4, 1]
    @test rmaxnorm(AT(a)) === R(T <: Complex ? 5 : 4)
    @test rmaxnorm(SVector{3}(a)) === rmaxnorm(AT(a))
    # the empty array, and the hostile entries of the exponent range
    @test rmaxnorm(AT(T[])) === zero(R)
    @test rmaxnorm(AT(T[-zero(R), zero(R)])) === zero(R)
    @test rmaxnorm(AT(T[nextfloat(zero(R)), floatmin(R)])) === floatmin(R)
    @test rmaxnorm(AT(T[eps(R), -one(R)])) === one(R)
    # no overflow where the 2-norm overflows: rnorm scales, rmaxnorm needs no scaling
    @test rmaxnorm(AT(fill(T(floatmax(R)), 4))) === floatmax(R)
    @test rmaxnorm(AT(T[floatmax(R) / 2, -floatmax(R)])) === floatmax(R)
    # a NaN entry gives NaN wherever it sits, and an Inf entry and no NaN gives Inf
    for v in (T[1, NaN, 2], T[NaN, 1, 2], T[1, 2, NaN], T[Inf, NaN], T[NaN, Inf])
        @test isnan(rmaxnorm(AT(v)))
        @test isnan(rmaxnorm(SVector{length(v)}(v)))
    end
    @test rmaxnorm(AT(T[1, -Inf])) === R(Inf)
    @test rmaxnorm(SVector{2}(T[Inf, 1])) === R(Inf)
    # the scale family: the largest modulus of the scaled entries, with no scaling of its own
    for k in -8:4:8
        b = R(10.0^k) .* a
        @test rmaxnorm(AT(b)) === maximum(abs, b)
    end
    @test rmaxnorm(T(-3)) === R(3)
end

@testset "rmaxnorm of an SVector behind a barrier allocates nothing, $T" for T in ELTYPES
    x = SVector{4}(T[1, -2, 3, 0])
    @test @inferred(rmaxnorm(x)) isa real(T)
    @test allocations(rmaxnorm, x) == 0
    @test allocations(rmaxnorm, T[1, -2, 3, 0]) == 0
    @test allocations(collect, x) > 0    # the control
end

# The scaled path needs a floating-point `R`: it converts its scaled sum back to an integer `R`,
# which raises an `InexactError`, and its `ldexp` recurses without end on a `Dual`. For these
# element types `rnorm` is `sqrt(norm2(a))`. The `Dual` cases come last.
@testset "rnorm of a non-float Number gives the base's value" begin
    @test rnorm(3) === 3.0
    @test rnorm([1, 2, 2]) === 3.0
    @test rnorm(Int32[3, 4]) === 5.0
    @test rnorm(3 + 4im) === 5.0
    @test rnorm(Int[]) === 0.0
    @test rnorm(Dual(3.0, 1.0)) === Dual(3.0, 1.0)
    r = rnorm(SVector(Dual(3.0, 1.0), Dual(4.0, 0.0)))
    @test ForwardDiff.value(r) === 5.0
    @test abs(ForwardDiff.partials(r)[1] - 0.6) <= 8eps()
end

@testset "scaled_rdot across ELTYPES, backends, scalars and extreme scales" begin
    for T in ELTYPES, AT in (ARRAY_BACKENDS..., SVector)

        R = real(T)
        for top in range_tops(R)
            v = range_vector(T, top)
            w = reverse(v)
            e = exponent(top)
            a = AT === SVector ? SVector{4}(v) : AT(v)
            b = AT === SVector ? SVector{4}(w) : AT(w)
            val = scaled_rdot(a, -e, b, -e)
            ref = real(sum(conj.(big.(v) .* exp2(big(-e))) .* (big.(w) .* exp2(big(-e)))))
            @test val isa R
            @test isfinite(val)
            @test abs(val - ref) <= 8 * eps(R) * abs(ref)
        end
    end

    for T in ELTYPES
        R = real(T)
        @test scaled_rdot(T[], 0, T[], 0) === zero(R)
        a_sc = T(floatmin(R) / 8) + (T <: Complex ? T(im) * T(floatmin(R) / 4) : zero(T))
        b_sc = T(floatmax(R) / 8) - (T <: Complex ? T(im) * T(floatmax(R) / 4) : zero(T))
        ea = exponent(rnorm(a_sc))
        eb = exponent(rnorm(b_sc))
        val = @inferred scaled_rdot(a_sc, -ea, b_sc, -eb)
        ref = real(conj(big(a_sc) * exp2(big(-ea))) * (big(b_sc) * exp2(big(-eb))))
        @test val isa R
        @test abs(val - ref) <= 8 * eps(R) * abs(ref)

        a_sv = SVector{4, T}(range_vector(T, floatmin(R) / 4))
        b_sv = SVector{4, T}(range_vector(T, floatmax(R) / 4))
        e_lo = exponent(floatmin(R) / 4)
        e_hi = exponent(floatmax(R) / 4)
        a_v, b_v = Vector(a_sv), Vector(b_sv)
        @test @inferred(scaled_rdot(a_sv, -e_lo, b_sv, -e_hi)) isa R
        @test min_allocated(collect, a_sv) > 0
        @test min_allocated(scaled_rdot, a_sc, -ea, b_sc, -eb) == 0
        @test min_allocated(scaled_rdot, a_sv, -e_lo, b_sv, -e_hi) == 0
        @test min_allocated(scaled_rdot, a_v, -e_lo, b_v, -e_hi) == 0
        @jet begin
            @test_opt scaled_rdot(a_sc, -ea, b_sc, -eb)
            @test_opt scaled_rdot(a_sv, -e_lo, b_sv, -e_hi)
            @test_opt scaled_rdot(a_v, -e_lo, b_v, -e_hi)
        end
    end

    @test_throws r"^DimensionMismatch: scaled_rdot arguments have different axes$" scaled_rdot(
        [1.0], 0, [1.0, 2.0], 0)
    @test_throws r"^DimensionMismatch: scaled_rdot arguments have different axes$" scaled_rdot(
        [1.0, 2.0], 0, [1.0 2.0], 0)
end

@testset "scaled_rdot of long Float16 and ComplexF16 vectors" begin
    # Products that underflow completely in `Float16` (`(2^-13)^2 = 2^-26 < 2^-24`) still
    # accumulate accurately because `ScaledRealProduct` widens to `Float32` before scaling and `*`.
    v_u = fill(Float16(2.0^-13), 10^5)
    d_u = @inferred scaled_rdot(v_u, 0, v_u, 0)
    @test d_u isa Float16
    @test isapprox(d_u, Float16(1e5 * 2.0^-26); rtol = 2 * eps(Float16))

    vc_u = fill(ComplexF16(Float16(2.0^-13), Float16(2.0^-13)), 10^5)
    dc_u = @inferred scaled_rdot(vc_u, 0, vc_u, 0)
    @test dc_u isa Float16
    @test isapprox(dc_u, Float16(2e5 * 2.0^-26); rtol = 2 * eps(Float16))

    # Shifted-exponent scaling where `ldexp2(x, -e)^2` would lose subnormal precision in `Float16`.
    v_s = fill(Float16(1.3), 10^6)
    e_s = exponent(rnorm(v_s))
    d_s = @inferred scaled_rdot(v_s, -e_s, v_s, -e_s)
    ref_s = Float16(1e6 * (Float64(Float16(1.3)) * exp2(-e_s))^2)
    @test d_s isa Float16
    @test isapprox(d_s, ref_s; rtol = 4 * eps(Float16))

    # Partial sum exceeds `floatmax(Float16)` (`512000 > 65504`) before cancelling to `512`.
    a_ov = fill(Float16(16), 4000)
    b_ov = [fill(Float16(16), 2000); fill(Float16(-16), 1999); Float16(16)]
    @test @inferred(scaled_rdot(a_ov, 0, b_ov, 0)) === Float16(512)

    @test min_allocated(scaled_rdot, v_u, 0, v_u, 0) == 0
    @test min_allocated(scaled_rdot, vc_u, 0, vc_u, 0) == 0
end

@kernel function scaled_rdot_kernel!(d, xs, ys, ea::Int, eb::Int)
    i = @index(Global)
    @inbounds d[i] = scaled_rdot(xs[i], ea, ys[i], eb)
end

@testset "scaled_rdot of an SVector in a KernelAbstractions kernel, $T" for T in ELTYPES
    R = real(T)
    e = exponent(floatmin(R) / 4)
    xs = [SVector{4}(range_vector(T, floatmin(R) / 4)) for _ in 1:8]
    ys = [SVector{4}(reverse(range_vector(T, floatmin(R) / 4))) for _ in 1:8]
    out = zeros(R, 8)
    scaled_rdot_kernel!(KA_BACKEND)(out, xs, ys, -e, -e; ndrange = 8)
    KernelAbstractions.synchronize(KA_BACKEND)
    @test out == [scaled_rdot(xs[i], -e, ys[i], -e) for i in 1:8]
end
