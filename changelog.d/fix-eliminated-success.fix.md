- **`BlockEliminated` with a nonlinear inner block no longer returns `SUCCESS` where the eliminated
  equations do not hold.** The stopping tests read the outer residual alone, and the inner tolerance
  of a step came from the outer residual before that step. A step that lowered the outer residual
  far, as an exact line search such as `Bisection()` does, could therefore stop with an inner
  residual of order one. Such a step now eliminates again at the same outer iterate, with the
  tolerance that the new outer residual sets.
