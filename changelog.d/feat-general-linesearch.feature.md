- **The line searches serve any smooth objective through five public names: `linesearch`,
  `LineSearchResult`, `φ`, `φ′` and `φφ′`.** A caller defines `φ` and `φ′` for a type of its own
  and runs `GeometricSolvers.linesearch` along it; none of the names is exported. The new
  `φφ′(lf, α)` returns the merit and the slope of one evaluation, and `StrongWolfe` evaluates its
  trials through it. Its default method returns `(φ(lf, α), nothing)`, so a line function without
  one keeps its evaluation counts.

- **`Backtracking(; expand = false)` can lengthen an accepted first trial.** With `expand = true`
  it extrapolates by a factor of at most 10 per trial, for at most three trials within `maxiter`
  and the ceiling, and returns the best step. This serves a direction that is too short, such as an
  unscaled gradient. The step of an inexact Newton solve is not lengthened.

- **`StrongWolfe(; approximate = false)` can decide by the slope where the merit shows only
  rounding.** With `approximate = true`, a trial whose merit is within the round-off of `φ(0)` is
  accepted by the approximate Wolfe condition `φ′(α) ≤ (2c₁ − 1) φ′(0)` and the curvature
  condition, and its code is `SUCCESS`. A minimisation can then reach a gradient far below
  `√(eps |f|)`, where a test on values of the objective stops.

  Both options are off by default, and the positional constructors leave them off, so no present
  solve changes. Each option is a type parameter, `Backtracking{R, E}` and `StrongWolfe{R, A}`,
  that is read as `ls.expand` and `ls.approximate`; the stored fields stay as they were.
