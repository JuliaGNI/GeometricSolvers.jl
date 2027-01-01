```@meta
CurrentModule = GeometricSolvers
```

# Linear-solver methods

The factorisation precision `TF` of a linear-solver method is a type parameter. `Nothing` selects
the working type of the problem, a real float type a lower (or higher) precision, and a marker a
vendor tensor-core path. These names are exported.

```@docs
LUFactorization
LDLTFactorization
CholeskyFactorization
QRFactorization
SVDFactorization
UMFPACKFactorization
TF32
FP16
BF16
```

## Factorisation and solve

A linear-solver method enters a solve through [`init_linear`](@ref) (and [`dense_factor`](@ref)),
[`factorize!!`](@ref) and [`ldiv!!`](@ref). For a static matrix (R1) [`factorize!!`](@ref) and
[`ldiv!!`](@ref) return new values, `isbits` for an `isbits` element type, so they run inside a
kernel: [`StaticLU`](@ref) is LU with partial pivoting and `Int32` pivots, [`StaticLDLT`](@ref)
is Bunch–Kaufman `L D Lᵀ` / `L D Lᴴ` with `1×1` and `2×2` diagonal blocks,
[`StaticCholesky`](@ref) is Cholesky `L Lᴴ` without pivoting, [`StaticQR`](@ref) and
[`StaticRectQR`](@ref) are Householder QR without column pivoting, and [`StaticSVD`](@ref) and
[`StaticRectSVD`](@ref) are a one-sided Jacobi singular value decomposition whose solve
truncates at the rank cutoff `√n · eps(TF) · σ₁` for a square matrix and `√m · eps(TF) · σ₁` for
a rectangular one, `m` its row count, which is what makes a rank-revealing solve finite.
`SVDFactorization(; rtol)` sets the cutoff to `rtol · σ₁` on every route, R1 and R3. For a
vector state (R3) with no sparse pattern (`jacobian_pattern(prob, jacprep) === nothing`),
[`init_linear`](@ref) pre-allocates [`DenseLU`](@ref), [`DenseLDLT`](@ref),
[`DenseCholesky`](@ref), [`DenseQR`](@ref) or [`DenseSVD`](@ref) on a host `Array` and
[`DeviceLU`](@ref), [`DeviceLDLT`](@ref), [`DeviceCholesky`](@ref), [`DeviceQR`](@ref) or
[`DeviceSVD`](@ref) on an `AbstractGPUArray`, and
[`factorize!!`](@ref) and [`ldiv!!`](@ref) reuse its buffers in place: through LAPACK on the host,
and on a device through the `GeometricSolversMetalExt` (`Metal` MPS `lu!` and `ldiv!` on
`MtlMatrix{Float32}` and `MtlVector{Float32}`, with every MPS failure status reported as a singular
factor) and `GeometricSolversCUDAExt` (`CUDA` cuSOLVER `getrf!`, `getrs!`, `potrf!`, `potrs!`,
`geqrf!`, `ormqr!` with cuBLAS `trsv!`, and `gesvdj!` on `CuMatrix{T}` and `CuVector{T}` for `T <:
LinearAlgebra.BlasFloat`, falling back to `ka_factorize_svd!` where `gesvdj!` does not converge,
and calling it in place of `gesvdj!` where the `rtol` cutoff lies below `√m · eps(real(T))`, `m`
the number of rows)
package extensions where available and through `KernelAbstractions` otherwise. When `Sparspak` is
loaded and [`jacobian_pattern`](@ref) is a `SparseMatrixCSC{<:Any, Int}` on a host `Vector{T}` (`T <:
AbstractFloat`) — from an explicit `jacobian_prototype`, or detected automatically by
`GeometricSolversSparseADExt` when `SparseMatrixColorings` is loaded — the
`GeometricSolversSparspakExt` package extension pre-allocates a `SparspakLU`
workspace and unfactorised `Sparspak.SparseSolver` in `init_linear` for an `LUFactorization` whose
factor element type is `T` (`LUFactorization()` or `LUFactorization(T)`); the first `factorize!!`
call runs symbolic ordering and symbolic factorisation, and subsequent `factorize!!` and `ldiv!!`
calls reuse them across Newton steps. [`UMFPACKFactorization`](@ref) builds the sparse factor
[`UMFPACKLU`](@ref) on such a pattern on a host `Vector{Float64}` or `Vector{ComplexF64}`, with no
package to load: its first `factorize!!` runs UMFPACK's symbolic analysis, and every later one
reuses it. It raises `ArgumentError` at `init` for any other element type and for a solve with no
sparse pattern, such as one on a static or scalar iterate, or one whose detected pattern `Newton`
does not use: under `LevenbergMarquardt`, and where the pattern does not hold the shift of the step.
The shift is the nonzero entries of the mass under `PseudoTransient`, with the identity as the
default mass, and the whole structural diagonal under `regularization ≠ 0` with any other
globalization. The Sparspak LU and UMFPACK have a host sparse factor, and
[`has_sparse_factor`](@ref) names their configurations. A detected pattern is used only where
`has_sparse_factor` holds and the pattern holds the shift. Everywhere else — `QRFactorization`,
`SVDFactorization`, a factor precision other than the iterate's, such as `LUFactorization(Float64)`
on a `Float32` iterate, an `LUFactorization` on a complex iterate, or no `Sparspak` — a detected
pattern gives the dense factor and a dense Jacobian buffer, as a solve with no pattern does. An
explicit `jacobian_prototype` outside these configurations and the cuDSS one below raises an error in
`init_linear` or at the first `factorize!!`.
When `CUDA` and `CUDSS` are loaded, the `GeometricSolversCUDSSExt` package
extension builds a cuDSS factor for an `LUFactorization` in the element type of a `CuVector{T}`
iterate (`T <: LinearAlgebra.BlasFloat`) with an explicit `CuSparseMatrixCSR` `jacobian_prototype`;
its first `factorize!!` runs the cuDSS analysis and factorisation, and every later one the
refactorisation. A
[`LeastSquaresProblem`](@ref) takes no detected pattern, because the sparse factors are square: its
`m × n` factor is dense.
[`factorize!!`](@ref) states what a singular matrix gives: an SVD factor records its numerical rank
in `rank` apart from its status, and [`exact_solve`](@ref) tells `Newton` whether the solve is
exact or truncated; [`singular_values`](@ref) gives the singular values of a [`StaticSVD`](@ref)
or [`StaticRectSVD`](@ref). These names are not exported and are reached as
`GeometricSolvers.name`.

```@docs
init_linear
has_sparse_factor
dense_factor
factorize!!
ldiv!!
factor_eltype
StaticLU
StaticLDLT
StaticCholesky
StaticQR
StaticRectQR
StaticSVD
StaticRectSVD
DenseLU
DeviceLU
DenseLDLT
DeviceLDLT
DenseCholesky
DeviceCholesky
DenseQR
DeviceQR
DenseSVD
DeviceSVD
UMFPACKLU
returncode
exact_solve
singular_values
```

## Linear-solve object

[`LinearProblem`](@ref)`(A)` holds a dense matrix that is factorised once and solved for many
right-hand sides: `init(prob, method)` factorises it into a [`LinearSolver`](@ref) with one of the
five dense factorisations above, `solve!(solver, b)` returns the solution and a
[`LinearStatus`](@ref), and [`refactorize!!`](@ref) factorises a new matrix of the same size, into
the same buffers on an array. A square system takes every factorisation, an `m × n` system with `m > n` the least-squares solution through QR and SVD, and
one with `m < n` the minimum-norm solution through the SVD of `Aᴴ`, or a QR of `Aᴴ` on a static
matrix and a host array. The status carries the numerical rank of an SVD. These names are
exported. [`linear_solver_type`](@ref) gives the type of the solver of a square host matrix from
the method and the element type alone; it is public and reached as `GeometricSolvers.linear_solver_type`.

```@docs
LinearProblem
LinearSolver
LinearStatus
refactorize!!
linear_solver_type
```

## Matrix-free Krylov solves

[`GMRES`](@ref) is a [`LinearMethod`](@ref) with no factor. The Jacobian enters a step only through
a Jacobian–vector product, so a [`Newton`](@ref) with it holds no `n × n` Jacobian (`state.J ===
nothing`) and serves a system that no array can hold the Jacobian of: a small system whose every
column costs a full evaluation of an expensive residual, or a device array. Its step solves
``J M^{-1} u = -F(x)`` and returns ``d = M^{-1} u`` to the relative tolerance that the forcing term
returns.

The forcing term sets that tolerance. [`EisenstatWalkerChoice2`](@ref) is the default, and
[`EisenstatWalkerChoice1`](@ref) and [`FixedForcing`](@ref) are the alternatives; a term is an
[`AbstractForcingTerm`](@ref), and [`compute_forcing`](@ref) is its rule. The right preconditioner
of `GMRES(; preconditioner = P)` is refreshed by [`refresh!`](@ref) once per Newton step and
applied by [`apply_preconditioner!`](@ref) before every product. Under `Newton(; reuse = k)` it is
kept for up to `k` consecutive steps: refreshed at the first step, `k` steps after each refresh,
and early at the step after a `STALLED` step or an inner solve that reached its cap; without a
preconditioner `reuse` raises an `ArgumentError`.
`GMRES(; flexible = true)` keeps each preconditioned vector ``z_j = M_j^{-1} v_j`` and forms the
direction from them (Saad 1993, doi:10.1137/0914028), so a preconditioner that changes between
inner iterations still gives the minimal-residual direction. `GMRES(; basis_eltype = Float32)`
stores the Krylov basis in `Float32`, `ComplexF32` for a complex iterate, with every product and
update in the working type, as the compressed basis of Aliaga et al. (2020, arXiv:2009.12101);
each cycle then ends on the true residual, which costs one product, and restarts where it misses
the tolerance. A matrix-free problem supplies its
own product as [`JVPFunction`](@ref)`(jvp!)` in the `jacobian` field of [`Newton`](@ref), and the
solve reports the exact counts of its residual and product evaluations in
[`f_calls`](@ref)/[`jvp_calls`](@ref) and in the `f_calls` and `jvp_calls` fields of
[`SolverStatus`](@ref). A combinator other than [`Repeat`](@ref) reports `0` in those fields:
the members of a step-level combinator count only their own steps, and [`Fallback`](@ref) does
not add the counts of the solves of its members. `GMRES(; maxiter)` caps the inner iterations of
one Newton step, and
[`max_inner_iterations`](@ref) gives the largest count of the last solve.

The Arnoldi process of `GMRES` orthogonalises each new Krylov vector by classical Gram–Schmidt with
a second pass (CGS2), which takes two reductions over the basis per inner iteration, and one more,
or three where [`rnorm`](@ref) scales, on an iteration where the norm of the new vector is formed
explicitly. `GMRES(; mgs = true)` selects modified Gram–Schmidt, which takes `j + 1` reductions at
inner iteration `j`; on a device, each reduction is a synchronisation. The inner GMRES of a
[`GMRESRefinement`](@ref) orthogonalises by modified Gram–Schmidt whatever `GMRES` selects.

The matrix-free [`DogLeg`](@ref) runs on the Arnoldi relation of an unrestarted `GMRES` only
(`restart == maxiter`), and a `Newton` with a preconditioner, a restarted `GMRES` or a
`basis_eltype` other than `Nothing` under it raises an `ArgumentError`. `GMRES` also solves a
[`StationarityProblem`](@ref), whose Jacobian is not symmetric where `E ≠ U`, with a
[`JVPFunction`](@ref) on the unknowns or the Hessian–vector product of the problem's automatic
differentiation.

[`MINRESQLP`](@ref) is the linear method of a `StationarityProblem` with `E == U`, whose Jacobian
is a symmetric block of the Hessian of `S`: MINRES-QLP (Choi, Paige and Saunders 2011,
doi:10.1137/100787921), with four Lanczos vectors and no Krylov basis. On a singular Hessian it
returns the solution of minimum length of the least-squares problem in the Krylov space; on an
incompatible system in `Float32`, rounding can end the solve before that space holds it. It
takes the forcing terms of `GMRES` and no preconditioner, and the trust regions
[`DogLeg`](@ref), whose Cauchy point takes two Hessian–vector products, and [`Steihaug`](@ref).

[`BiCGStab`](@ref) and [`DQGMRES`](@ref) solve the step of a `Newton` with storage that does not
grow with the iteration count. `BiCGStab` (van der Vorst 1992, doi:10.1137/0913035) keeps nine
vectors, takes two products per iteration and minimises no residual; where one of its four
divisors is exactly zero, it stops and returns the last finite iterate with no convergence.
`DQGMRES` (Saad and Wu 1996,
doi:10.1002/(SICI)1099-1506(199607/08)3:4<329::AID-NLA86>3.0.CO;2-8) orthogonalises each
Krylov vector against the last `min(memory, n)` and takes one product per iteration; its residual
is quasi-minimal, and with `memory` at least the iteration count its iterate is that of
unrestarted `GMRES` with modified Gram–Schmidt. Both take the forcing terms and the right
preconditioner of `GMRES`, the line searches and [`Static`](@ref), and no [`DogLeg`](@ref).
[`matrix_free`](@ref) is the trait that marks a linear method of this section, and a `Newton`
reads it for its refusals and keywords.

A matrix-free linear solve outside a `Newton` calls the GMRES of a step directly:
[`init_gmres_workspace`](@ref) allocates a [`GMRESWorkspace`](@ref) once, and each
[`gmres_solve!`](@ref) solves one right-hand side through a caller's product `jvp_op!(Jv, v)` and
right preconditioner, and reports a [`GMRESInfo`](@ref). On an `Array` a solve allocates nothing
where the product and the preconditioner allocate nothing. These names are exported, except `matrix_free`, `GMRESWorkspace`, `GMRESInfo`, `init_gmres_workspace`
and `gmres_solve!`, which are public.

```@docs
GMRES
MINRESQLP
BiCGStab
DQGMRES
matrix_free
GMRESWorkspace
init_gmres_workspace
GMRESInfo
gmres_solve!
AbstractForcingTerm
EisenstatWalkerChoice2
EisenstatWalkerChoice1
FixedForcing
JVPFunction
refresh!
apply_preconditioner!
f_calls
jvp_calls
```

## Stage systems of implicit Runge–Kutta methods

[`KroneckerFactorization`](@ref) is the linear method of a [`Newton`](@ref) on the stage system that
a [`NonlinearProblem`](@ref) with `stage_matrix` carries. It factorises the `n × n` blocks of
`I - h A ⊗ J` in the eigenbasis of the stage matrix `A`, in place of the `s n × s n` Jacobian of
the stacked residual, and each block with the linear method of its `block` keyword. It runs in R3 on a
host array iterate only. This name is exported.

```@docs
KroneckerFactorization
```

## Eigensolver

[`jacobi_eigen`](@ref) is a function on a matrix and not a linear-solver method: cyclic two-sided
Jacobi for a Hermitian or a real symmetric matrix, on the rotations and the round-robin ordering of
the Jacobi SVD with a Frobenius-norm pair floor `eps(R) * ‖H‖_F`, for the case
`jacobi_eigen(im * M)` of a real skew `M` that the `ProjectedSkew` exponential algorithm of
GeometricOptimizers needs. It adds no method to `LinearAlgebra.eigen`, because a method of `eigen`
for a `StaticArrays` type would be type piracy.

```@docs
jacobi_eigen
```
