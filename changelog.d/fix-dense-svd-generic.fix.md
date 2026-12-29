- **Support non-`BlasFloat` element types in `DenseSVD` (`SVDFactorization`).** Host `DenseSVD` now
  factorises and solves for `BigFloat`, `Complex{BigFloat}`, `Float16`, `ComplexF16`, and other
  non-`BlasFloat` matrices via one-sided round-robin Jacobi sweeps (`generic_dense_svd!`),
  enabling mixed-precision `SVDFactorization(Float16)` at `Float32`, `Float64`, `ComplexF32`, and
  `ComplexF64`, as well as `BigFloat` `VariableProjection` solves with `SVDFactorization()`.
  Half-precision factorisations, solves, null-space residual projections, and
  `LevenbergMarquardt` damped SVD steps accumulate in `Float32` / `ComplexF32` with zero heap
  allocations, and `generic_dense_svd!` honours `rtol = 0` when rotating small columns.

- **Prevent intermediate overflow in same-type wide (`m < n`) and half-precision SVD solves.**
  Same-type `LinearProblem` solves with `m < n` and `DenseSVD` or `DeviceSVD` now shift singular
  values by `divisor_exponent` / `ka_divisor_exponent` and unscale by `t - e` (matching `ldiv!!`),
  and `divisor_exponent` and host SVD coordinate division widen `Float16` / `ComplexF16`
  intermediates to `Float32` / `ComplexF32`, keeping solutions finite when small singular values
  (such as under `rtol = 0`) would otherwise overflow intermediate coordinates `Vᴴ b / σ̂`.

