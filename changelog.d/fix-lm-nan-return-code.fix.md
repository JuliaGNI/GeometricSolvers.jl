- **Return `NONFINITE` instead of `STALLED` for non-finite `ForwardDiff.Dual` Jacobians and
  unrecovered non-finite trial residuals under `LevenbergMarquardt()`.** Forward-mode AD Jacobian
  extraction (`jacobian_partial` in `jacobian!!` for `ChunkedForwardDiff` and `StaticVector` /
  `Number` iterates) now propagates `NaN` when a residual entry has a non-finite primal value with
  finite partials or drops its `Dual` wrapper as a plain `Real` / `Complex` non-finite value,
  preventing a `ForwardDiff.Dual`-only `NaN`/`Inf` residual from producing a finite zero Jacobian
  while leaving `dual_partial` in `jvp!!` unchanged. In `LevenbergMarquardt()`, hitting `μ_max`
  after non-finite trial residuals that are not recovered by any finite moved trial now returns
  `NONFINITE` rather than `STALLED`, while transient non-finite trials that damping recovers still
  succeed and finite non-decreasing trials still return `STALLED`.
