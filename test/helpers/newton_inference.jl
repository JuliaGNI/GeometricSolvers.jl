# The keyword constructor of `Newton` called from a runtime context: `@inferred` on a literal
# keyword value would see a constant, so each value reaches the constructor as an argument of a
# function. `test/nonlinear/newton.jl` runs these cases in its own process and in a child process
# under `--code-coverage=user`, where Julia folds no call to a package method at compile time.

using GeometricSolvers: Backtracking, BroydenUpdate, DogLeg, EisenstatWalkerChoice1, GMRES,
                        LevenbergMarquardt, NaturalMonotonicity, Newton, QRFactorization,
                        Refinement
using LinearAlgebra: I

newton_glob(g) = Newton(; globalization = g)
newton_lm(μ) = Newton(; globalization = LevenbergMarquardt(; μ₀ = μ))
function newton_lm_qr(μ)
    return Newton(; linsolve = QRFactorization(), globalization = LevenbergMarquardt(;
        μ₀ = μ))
end
function newton_lm_power(δ)
    return Newton(;
        globalization = LevenbergMarquardt(;
        update = :nielsen, residual_power = δ))
end
function newton_lm_geodesic(α)
    return Newton(; globalization = LevenbergMarquardt(;
        geodesic = true, α_geo = α))
end
newton_reg(μ) = Newton(; regularization = μ)
newton_reuse(k) = Newton(; reuse = k)
newton_best(b) = Newton(; best = b)
newton_refinement(r) = Newton(; refinement = r)
newton_forcing(f) = Newton(; linsolve = GMRES(), forcing = f)
newton_preconditioner(P) = Newton(; linsolve = GMRES(), preconditioner = P)
newton_reuse_update(k) = Newton(; reuse = k, update = BroydenUpdate(4))
newton_update(u) = Newton(; reuse = 3, update = u)

# Each case: a label, the function, and its runtime argument.
function newton_inference_cases()
    return (
        ("globalization = LevenbergMarquardt()", newton_glob, LevenbergMarquardt()),
        ("globalization = Backtracking()", newton_glob, Backtracking()),
        ("globalization = DogLeg()", newton_glob, DogLeg()),
        ("globalization = NaturalMonotonicity()", newton_glob, NaturalMonotonicity()),
        ("globalization = LevenbergMarquardt(; μ₀ = μ)", newton_lm, 1e-3),
        ("QRFactorization(), LevenbergMarquardt(; μ₀ = μ)", newton_lm_qr, 1e-3),
        ("LevenbergMarquardt(; update = :nielsen, residual_power = δ)",
            newton_lm_power, 1.5),
        ("LevenbergMarquardt(; geodesic = true, α_geo = α)", newton_lm_geodesic, 0.5),
        ("regularization = μ", newton_reg, 0.25),
        ("reuse = k", newton_reuse, 3),
        ("refinement = Refinement()", newton_refinement, Refinement()),
        ("forcing = EisenstatWalkerChoice1()", newton_forcing, EisenstatWalkerChoice1()),
        ("preconditioner = I", newton_preconditioner, I),
        ("reuse = k, update = BroydenUpdate(4)", newton_reuse_update, 3),
        ("update = BroydenUpdate(4)", newton_update, BroydenUpdate(4)),
        ("best = Val(false)", newton_best, Val(false)),
        ("best = Val(true)", newton_best, Val(true))
    )
end

# The labels of the cases whose inferred return type is not concrete.
function newton_abstract_cases()
    return [label
            for (label, f, x) in newton_inference_cases()
            if !isconcretetype(only(Base.return_types(f, (typeof(x),))))]
end
