- **`solve!` on a `ReparametrizedSolver` now accepts `refactorize = true` to drop a kept factor
  before the next solve.** Added `drop_factor!!` methods for `StaticReparamState` and
  `DenseReparamState` and the `refactorize::Bool = false` keyword on
  `solve!(::ReparametrizedSolver, ...)` mirroring `NonlinearSolver`, so a caller using
  `Newton(; reuse = k, keep_factor = true)` on a reparametrized problem can refresh its kept factor
  when problem parameters change (K150).

- **`GaussNewton` now accepts `best = Val(true)` and `best = Val(false)` with aggressive constant
  propagation.** Forwarded `best` as a `Val` to `Newton` under `Base.@constprop :aggressive`,
  matching `Newton` and `QuasiNewton` so callers passing `Val` or runtime keywords infer a concrete
  `Newton` type instead of raising a `TypeError` (K187).

- **Retired `KNOWN_ISSUES.md` after migrating open entries to GitHub issues, and resolved the
  remaining nonlinear, test, and documentation backlog items.** Updated documentation and test
  references from `KNOWN_ISSUES.md` to their GitHub issue numbers; documented the by-hand CUDA
  vendor suite in `test/gpu/README.md` (K49); drew random matrices in `Float64`/`ComplexF64` before
  converting to `T` in `test/helpers/own_kernel.jl` (K121, K122); generalised matrix-free solver
  wording in docstrings and the regimes manual to `matrix_free` (K136) and updated the Krylov
  keyword comment (K137); matched padded column headers in `test/verification/standard.jl` (K145);
  added `Recording` coverage for `MeasuredSlope()` on rank-truncated `SVDFactorization(TF)` solves
  with `TF != T` (K192); and advanced `st_alloc` past step 1 with state restoration in
  `_r3_broyden_step_alloc_probe` so the allocation probe exercises accelerated Broyden steps
  (K201).
