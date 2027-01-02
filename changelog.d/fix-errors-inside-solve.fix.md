- **A `BlockEliminated` problem on an array iterate takes every line search, `reuse` and
  `regularization`.** `StrongWolfe` and `Bisection`, and any line search along a reused, updated or
  regularised factor, threw a `FieldError` there, because the slope of the merit had no product with
  the reduced Jacobian.
- **`Anderson` and `Broyden` take a `Float32` residual that is `NaN * x` outside its domain.** That
  product is a `Float64` value for a `Float32` number or `SVector`, and the solve threw a
  `MethodError`. A trial step outside the domain now restarts the history, as in `Float64`.
- **`Picard` refuses a globalization that is no line search.** `DogLeg`, `LevenbergMarquardt` and the
  others that read the Jacobian raise an `ArgumentError` in the constructor instead of a `MethodError`
  inside the solve.
- **A start iterate of an integer or a rational type raises an `ArgumentError`.** The message names
  `float(x₀)`; before, the solve threw a `MethodError` of `eps`.
