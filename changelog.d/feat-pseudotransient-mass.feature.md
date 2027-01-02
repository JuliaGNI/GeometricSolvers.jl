- **`PseudoTransient` solves a `NonlinearProblem`, takes a `mass`, and runs without a Jacobian
  matrix.** Each step solves `(J + (μ + 1/δ) M) d = -F` with the `mass` `M`, so the steps follow the
  flow `M ẋ = -F(x)` to a stable steady state. `PseudoTransient(δ₀; mass)` takes a vector, which is
  the diagonal of `M`, or a matrix, and for a `Number` iterate a number; the default `nothing` is the
  identity, and gives the same results as before. A zero of the mass vector marks an algebraic
  equation of a differential-algebraic system. Before, the method took a `StationarityProblem` only,
  and a factorisation only: `GMRES`, `BiCGStab` and `DQGMRES` now take it too, with the product
  `J v + (μ + 1/δ) M v`, and for them the mass can be any object with the five-argument `mul!`. The
  method runs in R1, R2, R3 and R5, and on a device array. `MINRESQLP`, `KroneckerFactorization`, a
  `LeastSquaresProblem`, `reuse` and a refinement stay refused. The type has the mass as a third
  field and its type as a second parameter; the constructors with two arguments stay. The references
  are Kelley and Keyes (1998, doi:10.1137/S0036142996304796) and Coffey, Kelley and Keyes (2003,
  doi:10.1137/S106482750241044X).
