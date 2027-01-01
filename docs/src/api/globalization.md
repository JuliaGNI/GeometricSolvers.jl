```@meta
CurrentModule = GeometricSolvers
```

# Line searches

A line search is scalar code: [`linesearch`](@ref) sees the line only through the merit
[`φ`](@ref) and its derivative [`φ′`](@ref), or [`φφ′`](@ref), which gives both. It allocates
nothing and never throws, so the same search runs on the host and inside a kernel. Its iteration
cap, where it has one, is its own field. Along a [`LineFunction`](@ref) its
[`LineSearchResult`](@ref) also carries the residual at the step, so the caller does not evaluate
it again.

```@docs
Static
Backtracking
Bisection
StrongWolfe
```

## A line function of your own

A search runs along any smooth objective, not only along the residual norm of a solver. These
names are public and not exported: reach them as `GeometricSolvers.name`. A type of your own
defines [`φ`](@ref) and [`φ′`](@ref), and [`φφ′`](@ref) where one evaluation gives both, and
[`linesearch`](@ref) runs a search along it. [Globalization](@ref globalization) has an example.
Its argument `φ_ref` is the reference merit of a non-monotone [`Backtracking`](@ref) in an iteration
of your own; [`Newton`](@ref) and [`Picard`](@ref) carry that reference themselves with
`Backtracking(; nonmonotone = η)`.

```@docs
linesearch
LineSearchResult
φ
φ′
φφ′
```

## Trust region and damped steps

[`DogLeg`](@ref) and [`LevenbergMarquardt`](@ref) are the trust-region and damped-step
globalizations of [`Newton`](@ref). Neither is a line search: each needs the Jacobian, its
factor and a parameter that lives across iterations (the trust-region radius or the damping
parameter `μ`), so `Newton` keeps that parameter in its state and runs the trial loop against
the factor itself. Three options of `LevenbergMarquardt` are off by default: `update = :nielsen` moves
`μ` by a function of the gain ratio, `residual_power = δ` lowers it with the residual norm, and
`geodesic = true` adds a second-order correction to the step.

[`Steihaug`](@ref) is the trust region of a [`Newton`](@ref) with [`MINRESQLP`](@ref) on a
[`StationarityProblem`](@ref) with `E == U`: truncated conjugate gradients on the quadratic model
of the action, with the acceptance and radius rule of [`DogLeg`](@ref) on the merit ``\|F\|``.

[`PseudoTransient`](@ref) is the pseudo-transient continuation of a [`Newton`](@ref) on a
[`NonlinearProblem`](@ref) or a [`StationarityProblem`](@ref): each step solves
``(J + (μ + 1/δ) M) d = -F`` with the `mass` ``M`` and is accepted, and the pseudo-time step `δ`,
which `Newton` keeps in its state, grows as the residual falls. A small `δ` follows the flow
``M \dot x = -F(x)``, and a zero of a diagonal ``M`` marks an algebraic equation. For a
`StationarityProblem` with `E == U` and no mass it is the gradient flow of the action, so the steps
leave a saddle that a Newton step converges to. [`GMRES`](@ref), [`BiCGStab`](@ref) and
[`DQGMRES`](@ref) take the step without a matrix.

[`NaturalMonotonicity`](@ref) damps the Newton direction by a test in the norm of the simplified
Newton correction, which a scaling of the equations leaves unchanged where the solve keeps every
direction. Each trial solves with the factor of the step, and `Newton` keeps the estimate that
predicts the next damping in its state.

[`BlockFilter`](@ref) backtracks along the Newton direction until the trial improves at least one
block of the residual against the current iterate, and at least one against each entry of a filter,
which holds the block norms of earlier iterates. The blocks are the owner sets of a
[`BlockPartition`](@ref), and `Newton` keeps the filter in its state.

```@docs
DogLeg
LevenbergMarquardt
Steihaug
PseudoTransient
NaturalMonotonicity
BlockFilter
```
