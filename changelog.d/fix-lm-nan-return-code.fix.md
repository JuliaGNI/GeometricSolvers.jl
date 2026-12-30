- **Return `NONFINITE` instead of `STALLED` for non-finite `ForwardDiff.Dual` Jacobians and
  unrecovered non-finite trial residuals under `LevenbergMarquardt()`.** Forward-mode AD partial
  extraction (`dual_partial`) now propagates `NaN` when a dual residual entry has a non-finite
  primal value with finite (e.g. zero) partials, preventing a `ForwardDiff.Dual`-only `NaN`/`Inf`
  residual from producing a finite zero Jacobian. In `LevenbergMarquardt()`, hitting `μ_max` after
  non-finite trial residuals that are not recovered by any finite moved trial now returns
  `NONFINITE` rather than `STALLED`, while transient non-finite trials that damping recovers still
  succeed and finite non-decreasing trials still return `STALLED`.
