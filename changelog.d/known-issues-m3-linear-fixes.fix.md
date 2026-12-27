- **Dense, mixed-precision, and KA linear solves validate vector lengths against the factor.**
  `ldiv!!` on `DenseFactor` (same-type and mixed-precision `T ≠ TF`) and the KernelAbstractions
  backsolves (`ka_lu_backsolve!`, `ka_ldlt_backsolve!`, `ka_qr_backsolve!`, and `backsolve_shifted!`
  for `DeviceQR`) now raise `DimensionMismatch` before indexing or branching when `r` or `d` does
  not match the dimensions of `fac.factors`, instead of raising a `TypeError`, silently solving a
  leading subblock, or reading out of bounds.
- **`factorize!!` with `SVDFactorization` handles `0 × 0` static matrices.** It returns an empty
  `StaticSVD` with `info = 0`, `rank = 0`, and `scale_exponent = 0` instead of throwing a
  `BoundsError` on `σ[1]`.
- **`gmres_solve!` returns `converged = false` for a non-finite right-hand-side norm.** A
  non-finite `bnorm` (such as `Inf` or `NaN`) returns immediately after 0 iterations with `d = 0`
  and `converged = false` instead of treating `Inf <= Inf` as converged.
- **Static factor docstrings qualify `isbits` on `TF`.** `StaticLU`, `StaticSVD`, `StaticLDLT`,
  and `StaticRectQR` document that the factor is `isbits` only for an `isbits` factor element type
  `TF` (not `BigFloat`), matching `StaticCholesky`.
