- **`Backtracking` makes progress where the full step leaves the domain of the residual.** After a
  trial whose merit was `NaN` or `Inf`, the search cut the step to about `1e-8` of its length in
  `Float64` and `5e-4` in `Float32`, accepted it, and a solve such as `log(x) = 0` from 5 ended with
  `MAXITERS`. The `k`-th such trial of a search now multiplies the step by `10^(-2^(k-1))`, and a
  step accepted directly after one is followed by a bisection in the logarithm of the step, until
  the two ends differ by at most a factor 10. A search whose trials all have a finite merit takes
  the same trials as before. The manual has a section on a residual with a limited domain: the
  residual returns `NaN * x` outside, and an action `NaN` times a sum over its argument.
