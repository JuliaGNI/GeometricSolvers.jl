using ExplicitImports
using GeometricSolvers
using IntervalArithmetic
using Metal
using SparseMatrixColorings
using Sparspak
using Test

# Non-public names imported explicitly or accessed qualified; each carries its owner.
const NON_PUBLIC_IMPORTS = (
    :BlasFloat,  # LinearAlgebra
    :BlasInt,    # LinearAlgebra
    :getcolptr   # SparseArrays
)

const NON_PUBLIC_QUALIFIED = (
    Symbol("@adapt_structure"),  # Adapt
    :IEEEFloat,                  # Base
    :RefValue,                   # Base
    :exponent_bias,              # Base
    :exponent_bits,              # Base
    :exponent_mask,              # Base
    :exponent_raw_max,           # Base
    :setindex,                   # Base
    :sign_mask,                  # Base
    :significand_bits,           # Base
    :significand_mask,           # Base
    :top_set_bit,                # Base
    :unalias,                    # Base
    :unwrap_unionall,            # Base
    :broadcasted,                # Base.Broadcast
    :instantiate,                # Base.Broadcast
    :Builtin,                    # Core
    :TypeofVararg,               # Core
    :Dual,                       # ForwardDiff
    :Partials,                   # ForwardDiff
    :Tag,                        # ForwardDiff
    :partials,                   # ForwardDiff
    :pickchunksize,              # ForwardDiff
    :value,                      # ForwardDiff
    Symbol("@blasfunc"),         # LinearAlgebra.BLAS
    :chkargsok,                  # LinearAlgebra.LAPACK
    :getrf!,                     # LinearAlgebra.LAPACK
    :getrs!,                     # LinearAlgebra.LAPACK
    :liblapack,                  # LinearAlgebra.LAPACK
    :potrf!,                     # LinearAlgebra.LAPACK
    :potrs!                      # LinearAlgebra.LAPACK
)

const INTERVAL_NON_PUBLIC_IMPORTS = (
    :buffer,      # GeometricSolvers
    :residual!!   # GeometricSolvers
)
const INTERVAL_NON_PUBLIC_QUALIFIED = (
    :derivative,  # ForwardDiff
    :jacobian     # ForwardDiff
)

const METAL_NON_PUBLIC_IMPORTS = (
    :DeviceLU,  # GeometricSolvers
    :BlasInt    # LinearAlgebra
)
const METAL_NON_PUBLIC_QUALIFIED = (
    :backsolve!,   # GeometricSolvers
    :factorize!!,  # GeometricSolvers
    :load_factors! # GeometricSolvers
)

const SPARSE_AD_NON_PUBLIC_IMPORTS = (
    :DIJacobian,        # GeometricSolvers
)
const SPARSE_AD_NON_PUBLIC_QUALIFIED = (
    :jacobian_pattern,  # GeometricSolvers
)

const SPARSPAK_NON_PUBLIC_IMPORTS = (
    :sparspaklu,   # Sparspak.SparseCSCInterface
    :sparspaklu!   # Sparspak.SparseCSCInterface
)
const SPARSPAK_NON_PUBLIC_QUALIFIED = (
    :factor_diagnostics,  # GeometricSolvers
    :factor_eltype,       # GeometricSolvers
    :factorize!!,         # GeometricSolvers
    :has_sparse_factor,   # GeometricSolvers
    :init_linear,         # GeometricSolvers
    :ldiv!!,              # GeometricSolvers
    :returncode,          # GeometricSolvers
    :getcolptr            # SparseArrays
)

# `test_explicit_imports(GeometricSolvers)` also walks every currently loaded extension of
# `GeometricSolvers`, so merge the extension allowlists here for order independence; each
# extension is also checked individually below with its own tight allowlist.
test_explicit_imports(GeometricSolvers;
    all_explicit_imports_are_public = (;
        ignore = (
        NON_PUBLIC_IMPORTS...,
        INTERVAL_NON_PUBLIC_IMPORTS...,
        METAL_NON_PUBLIC_IMPORTS...,
        SPARSE_AD_NON_PUBLIC_IMPORTS...,
        SPARSPAK_NON_PUBLIC_IMPORTS...
    )),
    all_qualified_accesses_are_public = (;
        ignore = (
        NON_PUBLIC_QUALIFIED...,
        INTERVAL_NON_PUBLIC_QUALIFIED...,
        METAL_NON_PUBLIC_QUALIFIED...,
        SPARSE_AD_NON_PUBLIC_QUALIFIED...,
        SPARSPAK_NON_PUBLIC_QUALIFIED...
    )))

const INTERVAL_EXT = Base.get_extension(
    GeometricSolvers, :GeometricSolversIntervalArithmeticExt)
@test INTERVAL_EXT isa Module
test_explicit_imports(INTERVAL_EXT;
    all_explicit_imports_are_public = (; ignore = INTERVAL_NON_PUBLIC_IMPORTS),
    all_qualified_accesses_are_public = (; ignore = INTERVAL_NON_PUBLIC_QUALIFIED))

const METAL_EXT = Base.get_extension(GeometricSolvers, :GeometricSolversMetalExt)
@test METAL_EXT isa Module
test_explicit_imports(METAL_EXT;
    all_explicit_imports_are_public = (; ignore = METAL_NON_PUBLIC_IMPORTS),
    all_qualified_accesses_are_public = (; ignore = METAL_NON_PUBLIC_QUALIFIED))

const SPARSE_AD_EXT = Base.get_extension(GeometricSolvers, :GeometricSolversSparseADExt)
@test SPARSE_AD_EXT isa Module
test_explicit_imports(SPARSE_AD_EXT;
    all_explicit_imports_are_public = (; ignore = SPARSE_AD_NON_PUBLIC_IMPORTS),
    all_qualified_accesses_are_public = (; ignore = SPARSE_AD_NON_PUBLIC_QUALIFIED))

const SPARSPAK_EXT = Base.get_extension(GeometricSolvers, :GeometricSolversSparspakExt)
@test SPARSPAK_EXT isa Module
test_explicit_imports(SPARSPAK_EXT;
    all_explicit_imports_are_public = (; ignore = SPARSPAK_NON_PUBLIC_IMPORTS),
    all_qualified_accesses_are_public = (; ignore = SPARSPAK_NON_PUBLIC_QUALIFIED))

# Extensions whose trigger packages are not in `test/Project.toml` (not loaded here):
# - `GeometricSolversAMDGPUExt` (`AMDGPU`)
# - `GeometricSolversCUDAExt` (`CUDA`)
# - `GeometricSolversCUDSSExt` (`CUDA`, `CUDSS`)
# - `GeometricSolversSciMLBaseExt` (`SciMLBase`)
