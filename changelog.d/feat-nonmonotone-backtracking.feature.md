- **Non-monotone backtracking: `Backtracking(; nonmonotone = η)`.** With `0 < η < 1` the search
  tests a step against a weighted average of the merits of the iterates, that of Zhang and Hager
  (2004, doi:10.1137/S1052623403428208), instead of the merit at the start of the step, so the merit
  may rise for some steps, as along a curved valley. `Newton`, `QuasiNewton`, `Picard`,
  `BlockEliminated`, `VariableProjection` and the combinators carry the average in their state. The
  default `nonmonotone = 0` is the monotone search, with the same results as before. `Backtracking`
  has a new field `nonmonotone` before `maxiter` and a third type parameter; the positional
  constructors with `c₁`, `p` and `maxiter` stay.
- **`linesearch` takes a reference merit as an optional seventh argument `φ_ref`.** `Backtracking`
  tests a step against `φ_ref` instead of `φ₀`, so a caller with its own iteration can run a
  non-monotone search. A `φ_ref` below `φ₀` counts as `φ₀`. One that is not finite returns
  `NONFINITE` with no evaluation, except where `φ₀` is the same value: the search then checks the
  anchor as without a reference, which evaluates `φ′(0)` once for a `MeasuredSlope`. The other line
  searches ignore `φ_ref`.
