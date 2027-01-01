- **Filter globalization of `Newton` on block norms: `BlockFilter(partition; γ, max_entries, maxiter)`.**
  The owner sets of a `BlockPartition` split the residual into blocks. A step backtracks along the
  Newton direction until, for the current iterate and for each entry of a filter of earlier iterates,
  at least one block norm lies below that of the iterate or entry by a margin, after Gould, Leyffer
  and Toint (2004, doi:10.1137/S1052623403422637). Each block norm is divided by its largest value at
  the iterates of the solve. So a factor on a block leaves the accepted steps unchanged, up to
  round-off, where `regularization = 0` and the linear solve keeps every direction, which an
  `SVDFactorization` with a cutoff need not do. The stopping tests read `‖F(x)‖`, so such a factor
  can still change the step at which a solve ends. An accepted step may raise `‖F(x)‖`, and no global
  convergence is claimed. Each trial costs one evaluation of `F`. It runs on array iterates,
  on the host and on a device, with every factorisation but `KroneckerFactorization`, each where that
  factorisation itself runs. It refuses `reuse`, a matrix-free linear method, a `LeastSquaresProblem`,
  a `Number` or `StaticArray` iterate, and so `solve_batch!`, and a partition of another length than
  the iterate with an `ArgumentError`.
