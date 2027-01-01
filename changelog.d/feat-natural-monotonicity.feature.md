- **Affine-invariant damping of `Newton`: `NaturalMonotonicity(; λ_min, θ_max, maxiter)`.** The new
  globalization is the natural monotonicity test of Deuflhard (2011,
  doi:10.1007/978-3-642-23899-4): it tests a trial step in the norm of the simplified Newton
  correction instead of the norm of the residual, so a scaling `D F(x) = 0` of the equations leaves
  the steps unchanged, up to the round-off of the solves. Each trial costs one evaluation of `F` and
  one more solve with the factor of the step. It runs in R1, R2 and R3, on the host and on a device,
  with every factorisation but `KroneckerFactorization`. It refuses `reuse`, a refinement,
  `regularization > 0`, a matrix-free linear method, a factorisation precision below the element
  type of the iterate and a `LeastSquaresProblem` with an `ArgumentError`.
