# The second solve of a geodesic `LevenbergMarquardt` trial, `a = -(Jᴴ J + μ D²)⁻¹ Jᴴ w`, against the
# same solve in BigFloat. The stacked path solves the semi-normal equations `Rᴴ R a = -Jᴴ w` with the
# damped triangle `R` of its trial, and the SVD path takes its damped step for `w`. Each row is the
# largest relative error over 200 random `5 × 3` systems of one condition `κ`, with `μ` between
# `1e-6 ‖J‖²` and `1e-2 ‖J‖²`, or with columns scaled by `(1e4, 1, 1e-4)`, `scaling = :diagonal` and
# `μ = 1e-3`. The script fails where an error is above `1e3 eps` at `κ = 1e1`, `1e4 eps` with the
# column scaling, or `1e5 eps` at `κ = 1e3`.
#
#     julia --startup-file=no --project=. scripts/lm_geodesic_seminormal.jl
using GeometricSolvers, LinearAlgebra, Printf, Random, StaticArrays

const G = GeometricSolvers

# A random `5 × 3` matrix with the singular values `1`, `κ^(-1/2)` and `κ^(-1)` before the scaling of
# its columns. The draws are in double precision.
function random_matrix(rng, ::Type{T}, κ, columns) where {T}
    C = T <: Complex ? ComplexF64 : Float64
    U = Matrix(qr(randn(rng, C, 5, 5)).Q)[:, 1:3]
    V = Matrix(qr(randn(rng, C, 3, 3)).Q)
    return T.(U * Diagonal([1, 1 / sqrt(κ), 1 / κ]) * V' * Diagonal(columns))
end

# The relative errors of `a` on the stacked and the SVD path, static and dense, in units of `eps`. The
# SVD path serves `scaling = :none` only.
function relative_errors(J::Matrix{T}, w::Vector{T}, μ, scaling) where {T}
    R = real(T)
    B = Complex{BigFloat}
    Js, ws, F = SMatrix{5, 3, T}(J), SVector{5, T}(w), ones(T, 5)
    d = G.lm_damping_diagonal(Js, Val(scaling))
    Jb = B.(J)
    ref = -((Jb' * Jb + Diagonal(big(μ) .* big.(Vector(d)) .^ 2)) \ (Jb' * B.(w)))
    err(a) = Float64(norm(B.(Vector(a)) - ref) / norm(ref) / eps(R))

    p1 = G.lm_qr_prepare(
        QRFactorization(), nothing, nothing, Js, SVector{5, T}(F), Val(scaling))
    _, ok1, R1 = G.lm_trial_factor(p1, μ)
    g = G.init_globalization(
        LevenbergMarquardt(R; scaling, geodesic = true), QRFactorization(), zeros(T, 3), F)
    p3 = G.lm_qr_prepare(QRFactorization(), zeros(T, 3), g, copy(J), F, Val(scaling))
    _, ok3, R3 = G.lm_trial_factor(p3, μ)
    (ok1 && ok3) || error("a trial failed at $((T, scaling, μ))")
    stacked = (err(G.lm_acceleration(nothing, p1, R1, Js, ws, μ)),
        err(G.lm_acceleration(g.a, p3, R3, J, w, μ)))
    scaling === :none || return (stacked..., NaN, NaN)

    f1 = G.factorize!!(nothing, SVDFactorization(), Js)
    a1 = G.lm_acceleration(nothing, G.LMSvd(f1, nothing, ws), nothing, Js, ws, μ)
    a3 = zeros(T, 3)
    prob = LeastSquaresProblem((F, x, _) -> mul!(F, J, x), 5)
    f3 = G.factorize!!(
        G.dense_factor(SVDFactorization(), prob, a3, nothing), SVDFactorization(), copy(J))
    G.lm_acceleration(a3, G.LMSvd(f3, a3, w), nothing, J, w, μ)
    return (stacked..., err(a1), err(a3))
end

function main()
    println("largest relative error of a over 200 draws, in units of eps")
    println("type          κ      scaling     bound   stacked R1   stacked R3       SVD R1       SVD R3")
    passed = true
    for T in (Float32, Float64, ComplexF32, ComplexF64),
        (κ, columns, scaling, bound) in ((1e1, [1, 1, 1], :none, 1e3),
            (1e3, [1, 1, 1], :none, 1e5), (1e1, [1e4, 1, 1e-4], :diagonal, 1e4),
            (1e3, [1e4, 1, 1e-4], :diagonal, 1e5))

        rng = Xoshiro(11)
        worst = zeros(4)
        for _ in 1:200
            J = random_matrix(rng, T, κ, columns)
            w = T.(randn(rng, T <: Complex ? ComplexF64 : Float64, 5))
            μ = scaling === :diagonal ? real(T)(1e-3) :
                real(T)(opnorm(J)^2 * 10.0^(-6 + 4 * rand(rng)))
            worst .= max.(worst, relative_errors(J, w, μ, scaling))
        end
        @printf("%-11s %.0e  %-9s %.0e %12.1f %12.1f %12.1f %12.1f\n", T, κ, scaling,
            bound, worst...)
        # the SVD columns are `NaN` by design under the column scaling; any other `NaN` fails
        computed = scaling === :none ? worst : worst[1:2]
        passed &= all(<=(bound), computed)
    end
    passed || error("an error is above its bound")
    return nothing
end

main()
