- **Optional per-step `callback` on `solve!!`, `solve!` and `solve`.** On `NonlinearProblem`,
  `LeastSquaresProblem`, `BlockEliminated`, `VariableProjection`, `BatchEliminated` and
  `Deflated{<:NonlinearProblem}`, passing `callback = (x, Fx, status) -> Bool` invokes the
  callback once after each accepted step (a `SUCCESS` step or a finite nonzero-step
  `LINESEARCH_FAILED` step that is not discarded by returning the step start). When no solver
  stopping test ends the solve, returning `true` stops immediately with `STALLED` through
  `finish!!` before checking `max_iterations`, preserving solver state such as
  `LevenbergMarquardt` damping across steps. Accepted steps that end by a solver stopping test
  invoke `callback` with the closing status without demoting `SUCCESS` to `STALLED`, and a
  non-`Bool` return raises an `ArgumentError`. On a scalar `LeastSquaresProblem`, `callback`
  receives the unwrapped `Number` iterate. `callback` is not stored in `NonlinearSolver` or
  `Options`, can be passed alongside `options`, and compiles away with zero overhead when
  `callback === nothing`. Passing a non-`nothing` `callback` with `ForwardDiff.Dual` inputs or on
  `StationarityProblem`, `Deflated{<:StationarityProblem}`, `Reparametrized`, `Fallback` or
  `Continuation` raises an `ArgumentError` without mutating solver state.
