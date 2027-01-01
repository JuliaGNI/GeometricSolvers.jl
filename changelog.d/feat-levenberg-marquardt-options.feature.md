- **Three options of `LevenbergMarquardt`: `update`, `residual_power` and `geodesic`.** They are off by
  default, and the default method gives the same results as before.
  `update = :nielsen` moves the damping by the factors of Nielsen (1999, IMM-REP-1999-05), which vary
  with the gain ratio, instead of `μ_decrease` and `μ_increase`. `residual_power = δ`, `1 ≤ δ ≤ 2`,
  also multiplies the damping after an accepted step by `(‖F(x₊)‖ / ‖F(x)‖)^δ`, so the convergence to
  a rank-deficient root is quadratic where `‖F‖` bounds the distance to a smooth set of roots, until
  the damping meets its lower bound. An isolated singular root keeps its linear rate.
  `geodesic = true` adds the geodesic acceleration of Transtrum and Sethna (2012, arXiv:1201.5885) to
  the step, for one more evaluation of `F` per trial. A correction that fails the ratio test
  `2‖a‖ ≤ α_geo ‖v‖`, `α_geo = 0.75`, leaves the step without it, which is accepted at a gain ratio
  above 9/10. The options run on every path of the method, in R1, R2 and R3, and on a device array
  with an `SVDFactorization`. The type has three new parameters after `R` and `S`; the positional
  constructors with seven arguments stay.
