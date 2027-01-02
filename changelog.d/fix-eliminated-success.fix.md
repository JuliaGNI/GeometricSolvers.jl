- **`BlockEliminated` with a nonlinear inner block no longer returns `SUCCESS` after a step that
  solves the eliminated equations too loosely.** No stopping test reads the inner residual, and the
  inner tolerance of a step came from the outer residual before that step. A step that lowered the
  outer residual far, as an exact line search such as `Bisection()` does, could therefore stop with
  an inner residual of order one and no failure in `status.step_failures`. Such a step now
  eliminates again at the same outer iterate, with the tolerance that the new outer residual sets.
  An inner solve that fails still counts in `status.step_failures`, and the solve can still return
  `SUCCESS` there.
