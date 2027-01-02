@doc raw"""
Solvers with the problem/method/solver interface of `SimpleSolvers`, built so that the same
solvers run on the CPU and on CUDA, ROCm and Metal devices through KernelAbstractions.
"""
module GeometricSolvers

using ADTypes: AbstractADType, AutoEnzyme, AutoFiniteDiff, AutoForwardDiff, AutoSparse,
               KnownHessianSparsityDetector, KnownJacobianSparsityDetector,
               NoSparsityDetector, coloring_algorithm, dense_ad, sparsity_detector
using Adapt: Adapt
import CommonSolve: init, solve, solve!
using DifferentiationInterface: DifferentiationInterface as DI
using ForwardDiff: ForwardDiff
using GPUArraysCore: AbstractGPUArray
using KernelAbstractions: CPU, KernelAbstractions, @Const, @index, @kernel, allocate,
                          get_backend, synchronize
using LinearAlgebra: BLAS, BlasFloat, BlasInt, Diagonal, LAPACK, LU, QR, RowMaximum,
                     UniformScaling, diagind, givens, ldiv!, lu!, mul!, qr!
using LinearAlgebra: cond, eigen
using SparseArrays: SparseArrays
using StaticArrays: MMatrix, MVector, SMatrix, SizedMatrix, SizedVector, StaticArray,
                    StaticMatrix, StaticVector, SVector,
                    setindex, similar_type

# KernelAbstractions 0.10 has no `isgpu`. Every backend subtypes `Backend` and `CPU` aliases
# `POCLBackend`, the host backend, so a backend is a device exactly when it is not a `CPU`.
# A `CPU` launch completes before it returns and `synchronize(::CPU)` does nothing, so
# `isgpu(backend) && synchronize(backend)` skips nothing.
isgpu(backend) = !(backend isa CPU)

export ReturnCode, SUCCESS, STALLED, MAXITERS, SINGULAR, NONFINITE, LINESEARCH_FAILED,
       NOBRACKET
export SolverStatus, StepInfo, Options, stopping_test
export L2Norm, MaxNorm
export NonlinearProblem, StationarityProblem, LeastSquaresProblem, Reparametrized, Deflated,
       BlockEliminated, VariableProjection
export LUFactorization, LDLTFactorization, QRFactorization, SVDFactorization,
       CholeskyFactorization
export KroneckerFactorization, StageResidual, stage_matrix, stage_jacobian
export UMFPACKFactorization
export LinearProblem, LinearSolver, LinearStatus, refactorize!!
export TF32, FP16, BF16
export jacobi_eigen
export Static, Backtracking, Bisection, StrongWolfe, DogLeg, LevenbergMarquardt, Steihaug
export PseudoTransient
export NaturalMonotonicity
export BlockFilter
export MINRESQLP
export BiCGStab, DQGMRES
export GMRES, AbstractForcingTerm, EisenstatWalkerChoice2, EisenstatWalkerChoice1,
       FixedForcing, JVPFunction, refresh!, apply_preconditioner!, f_calls, jvp_calls
export BroydenUpdate
export NonlinearMethod
export Newton, GaussNewton, QuasiNewton, NoRefinement, Refinement, GMRESRefinement,
       PerSystem, Picard, NonlinearSolver, ReparametrizedSolver, init, solve, solve!
export default_method
export stored_factors, promoted_factors, preconditioned_buffer, linear_residual_buffer
export OptimalWeights, FixedWeights, Additive, Multiplicative, Repeat, Switch, Fallback,
       Anderson, Broyden
export Continuation, NewtonHomotopy, FixedPointHomotopy, ParameterHomotopy
export BlockResidual, block_residuals, block_jacobians, block_residual, block_jacobian
export BlockPartition, RAS, RASState, ras_prolongate!, ras_sweep!!, ras_counts
export LeftPreconditioned, LeftPreconditionedState, LeftPreconditionedProblem,
       raspen_jvp!, raspen_jacobian!
export solve_batch!
export IntervalNonlinearProblem, ITP
export BatchParams, BatchSummary, BatchEliminated, DepositedMoments, batch_summary,
       deposited_moments, eliminated_indices, reset_batch!

public solve!!, sciml_retcode, certify, needs_jacobian
public continuation_steps
public matrix_free
public linear_solver_type
public fallback_member
public GMRESWorkspace, GMRESInfo, init_gmres_workspace, gmres_solve!
public linesearch, LineSearchResult, φ, φ′, φφ′

include("base/returncodes.jl")
include("base/status.jl")
include("base/options.jl")
include("base/reductions.jl")
include("base/adapt.jl")
include("base/bang.jl")

include("linear/methods.jl")
include("linear/factors.jl")
include("linear/static/lu.jl")
include("linear/static/ldlt.jl")
include("linear/static/cholesky.jl")
include("linear/static/qr.jl")
include("linear/static/qr_rect.jl")
include("linear/static/svd.jl")
include("linear/static/svd_rect.jl")
include("linear/static/eigen.jl")
include("linear/recursive_lu.jl")
include("linear/dense.jl")
include("linear/sparse.jl")
include("linear/ka/lu.jl")
include("linear/ka/ldlt.jl")
include("linear/ka/cholesky.jl")
include("linear/ka/qr.jl")
include("linear/ka/svd.jl")
include("linear/ka/csr.jl")
include("linear/mixed.jl")
include("linear/gmres.jl")
include("linear/minres.jl")
include("linear/bicgstab.jl")
include("linear/dqgmres.jl")
include("linear/kronecker.jl")
include("linear/linearproblem.jl")

include("globalization/linesearch.jl")
include("globalization/static.jl")
include("globalization/backtracking.jl")
include("globalization/bisection.jl")
include("globalization/strongwolfe.jl")

include("nonlinear/problem.jl")
include("nonlinear/leastsquares.jl")

include("ad/forwarddiff_static.jl")
include("ad/di.jl")
include("ad/chunked.jl")
include("ad/jvp.jl")

include("globalization/linefunction.jl")
include("globalization/dogleg.jl")
include("globalization/steihaug.jl")
include("globalization/levenbergmarquardt.jl")
include("globalization/pseudotransient.jl")
include("globalization/naturalmonotonicity.jl")
include("nonlinear/solver.jl")
include("nonlinear/refinement.jl")
include("nonlinear/newton.jl")
include("nonlinear/picard.jl")
include("nonlinear/implicit.jl")
include("nonlinear/batched.jl")
include("nonlinear/stationarity.jl")
include("ad/hessian.jl")
include("nonlinear/reparametrized.jl")
include("nonlinear/deflation.jl")
include("nonlinear/eliminate.jl")
include("nonlinear/certify.jl")
include("nonlinear/default.jl")
include("nonlinear/interval.jl")

include("composition/weights.jl")
include("composition/additive.jl")
include("composition/multiplicative.jl")
include("composition/repeat.jl")
include("composition/switch.jl")
include("composition/fallback.jl")
include("composition/continuation.jl")
include("composition/anderson.jl")
include("composition/ras.jl")
include("globalization/blockfilter.jl") # after `ras.jl`, which defines `BlockPartition`
include("composition/preconditioning.jl")
include("composition/implicit.jl")

# `solve!` asks the type of the problem which path it takes. The predicate is defined below the
# `eliminate.jl` include, and not beside `solve!`, because its signature names `BlockEliminated`,
# which `eliminate.jl` defines after `solver.jl` has loaded. A `<:` test on the problem type would
# build a `UnionAll` at run time and allocate, so the test is a dispatch on the type instead.

@inline function is_elim_stationarity_problem(
        ::Type{<:BlockEliminated{<:StationarityProblem}})
    return true
end
@inline is_elim_stationarity_problem(::Type) = false

end
