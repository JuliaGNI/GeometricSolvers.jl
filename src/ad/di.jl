# The R3 AD path for every back end other than ForwardDiff: DifferentiationInterface, on an
# `Array`. DI is one API over every ADTypes back end, so `AutoEnzyme()`, `AutoFiniteDiff()` and the
# others need no line of their own here. `AutoForwardDiff` takes the own chunked mode of
# `src/ad/chunked.jl` on every array type.
#
# The path is selected once, in `prepare_ad`, and `jacobian!!` and `jvp!!` dispatch on the object
# it returns. The solver therefore takes no `ad` keyword and makes no runtime choice.

"""
    prepare_ad(backend, prob, r, x, p)

Build the AD preparation for the residual of `prob` at an iterate like `x`, with a residual buffer
like `r` and a representative parameter set `p`, and return the object that [`jacobian!!`](@ref)
and [`jvp!!`](@ref) dispatch on. The values of `p`, and the parameter object itself, may be
replaced on every call. Parameters of another type than `typeof(p)` are taken where
[`prep_context_type`](@ref) is `Any`: for `AutoFiniteDiff`, `AutoForwardDiff` and `AutoEnzyme`,
and an `AutoSparse` of one of them with a known pattern. Elsewhere [`jacobian!!`](@ref) and
[`jvp!!`](@ref) raise `ArgumentError` on them.

An `AutoSparse` back end that detects its sparsity pattern, with a detector other than
`KnownJacobianSparsityDetector` and `NoSparsityDetector`, detects it at `p`. The Jacobian then has
the entries of that pattern only, so parameters of the same type whose values change the pattern
give an incomplete Jacobian; nothing checks the values. A `jacobian_prototype` on the problem gives
the pattern for every parameter.

`AutoForwardDiff()` gives a [`ChunkedForwardDiff`](@ref) on every array type. Any other back end
gives a [`DIJacobian`](@ref) on a CPU iterate, and raises `ArgumentError` on a device array
iterate: DifferentiationInterface's `jacobian!` raises "Scalar indexing is disallowed" on an
`MtlArray`, a `CuArray` and a `JLArray`. The iterate must be a vector.

Where `prob` carries a `jacobian_prototype`, a back end other than `AutoForwardDiff()` raises
`ArgumentError` unless the prototype has the size of the Jacobian, and an `AutoSparse` back end
takes that prototype as its sparsity pattern, whatever detector it carries. `AutoForwardDiff()`
does not read the prototype.
"""
function prepare_ad end

# A chunk is a range of Jacobian columns, one per entry of the iterate, so a matrix-shaped unknown
# is refused with its shape rather than with a `DimensionMismatch` out of a broadcast.
function check_iterate_shape(x::AbstractArray)
    x isa AbstractVector || throw(
        ArgumentError(
        "the R3 iterate is a vector; got an array of size $(size(x)). Reshape the unknown " *
        "and its residual into vectors, for example with `vec`, before preparing the Jacobian."
    )
    )
    return x
end

"""
    DIJacobian

The AD preparation of the R3 path through DifferentiationInterface: the back end, DI's prepared
`jacobian!` and `pushforward!`, and a residual buffer. [`prepare_ad`](@ref) builds it. The
parameters are a context and not a differentiated argument, so each call wraps them in DI's
`Constant`. `C` is the type of the parameters that the Jacobian and the Jacobian–vector product
take, which [`prep_context_type`](@ref) gives.
"""
struct DIJacobian{B <: AbstractADType, J, V, Y <: AbstractArray, C}
    backend::B
    jacprep::J
    jvpprep::V
    y::Y
end

function DIJacobian(::Type{C}, backend::B, jacprep::J, jvpprep::V,
        y::Y) where {C, B <: AbstractADType, J, V, Y <: AbstractArray}
    return DIJacobian{B, J, V, Y, C}(backend, jacprep, jvpprep, y)
end

"""
    prep_context_type(backend, p)

The type of the parameters that a DifferentiationInterface preparation of `backend` with
parameters `p` holds for. DifferentiationInterface prepares here without its strict type check, so
it is `Any` for a back end whose prepared state does not depend on the parameter type:
`AutoFiniteDiff`, `AutoForwardDiff` and `AutoEnzyme`, in every mode. It is `typeof(p)` for every
other back end, whose prepared state may hold the parameter type: Mooncake's does, and refuses
another type. An `AutoSparse` back end takes the type of its dense back end where its pattern is
known (a `KnownJacobianSparsityDetector`, a `KnownHessianSparsityDetector` or a
`NoSparsityDetector`), and `typeof(p)` where it detects the pattern at `p`.
"""
prep_context_type(::AbstractADType, p) = typeof(p)
prep_context_type(::Union{AutoFiniteDiff, AutoForwardDiff, AutoEnzyme}, p) = Any
function prep_context_type(backend::AutoSparse, p)
    return detects_pattern(backend) ? typeof(p) : prep_context_type(dense_ad(backend), p)
end

# Whether the preparation of `backend` detects a sparsity pattern, at the parameters it is given.
detects_pattern(::AbstractADType) = false
function detects_pattern(backend::AutoSparse)
    return !(sparsity_detector(backend) isa Union{
        KnownJacobianSparsityDetector, KnownHessianSparsityDetector, NoSparsityDetector})
end

# The check that the parameters of a call are of the type that the preparation of `backend` holds
# for. It folds to nothing where that type is `Any` or matches, and the throw is out of line, so
# the check allocates nothing.
@inline function check_context(backend, ::Type{C}, p) where {C}
    return p isa C ? nothing : context_error(backend, C, p)
end

@noinline function context_error(backend, C, p)
    reason = if detects_pattern(backend)
        "the AutoSparse back end detected its sparsity pattern with parameters of type $C, " *
        "and that pattern need not hold for parameters of type $(typeof(p)). Prepare with " *
        "parameters of type $(typeof(p)), or give the back end a known pattern, such as the " *
        "jacobian_prototype of a NonlinearProblem."
    else
        "the preparation of the back end $(nameof(typeof(backend))) holds for parameters of " *
        "type $C only, and a call has parameters of type $(typeof(p)): only AutoFiniteDiff, " *
        "AutoForwardDiff and AutoEnzyme prepare for every parameter type. Prepare with " *
        "parameters of type $(typeof(p))."
    end
    throw(ArgumentError(reason))
end

function prepare_ad(backend::AbstractADType, prob, r::AbstractArray, x::AbstractArray, p)
    x isa AbstractGPUArray && throw(
        ArgumentError(
        "a device array iterate has an R3 Jacobian through AutoForwardDiff() only: " *
        "DifferentiationInterface raises a scalar-indexing error on an MtlArray, a " *
        "CuArray and a JLArray. Solve on an Array to use another back end."
    )
    )
    check_iterate_shape(x)
    P = prob isa NonlinearProblem ? jacobian_prototype(prob) : nothing
    if P !== nothing
        size(P) == (length(r), length(x)) || throw(
            ArgumentError(
            "jacobian_prototype has size $(size(P)), expected ($(length(r)), $(length(x)))"
        )
        )
    end
    eff_backend = if P !== nothing && backend isa AutoSparse
        AutoSparse(
            dense_ad(backend);
            sparsity_detector = KnownJacobianSparsityDetector(P),
            coloring_algorithm = coloring_algorithm(backend)
        )
    else
        backend
    end
    jvp_backend = backend isa AutoSparse ? dense_ad(backend) : backend
    context = DI.Constant(p)
    jacprep = DI.prepare_jacobian(
        prob.F, similar(r), eff_backend, x, context; strict = Val(false))
    # the tangent is zeroed, so that preparation does not evaluate the residual on whatever is in
    # a fresh buffer
    jvpprep = DI.prepare_pushforward(
        prob.F, similar(r), jvp_backend, x, (zero(x),), context; strict = Val(false))
    C = prep_context_type(eff_backend, p)
    return DIJacobian(C, eff_backend, jacprep, jvpprep, similar(r))
end

"""
    prepare_jvp(backend, prob, r, x, p)

Build the Jacobian–vector preparation of a solve that forms no Jacobian and reads the product
alone, such as a [`Newton`](@ref) with [`GMRES`](@ref): the same [`DIJacobian`](@ref) that
[`prepare_ad`](@ref) returns, without the prepared `jacobian!` it would never call. `AutoForwardDiff`
takes the own chunked forward mode of `src/ad/chunked.jl` on every array type; any other back end
takes DifferentiationInterface's `pushforward!` on a CPU iterate, and raises `ArgumentError` on a
device array iterate, as [`prepare_ad`](@ref) does. `r` is a residual buffer like a residual of the
problem at `x`.
"""
function prepare_jvp end

function prepare_jvp(backend::AbstractADType, prob, r::AbstractArray, x::AbstractArray, p)
    x isa AbstractGPUArray && throw(
        ArgumentError(
        "a device array iterate takes a Jacobian-vector product through AutoForwardDiff() only: " *
        "DifferentiationInterface raises a scalar-indexing error on an MtlArray, a " *
        "CuArray and a JLArray. Solve on an Array to use another back end."
    )
    )
    check_iterate_shape(x)
    jvp_backend = backend isa AutoSparse ? dense_ad(backend) : backend
    # the tangent is zeroed, so that preparation does not evaluate the residual on whatever is in
    # a fresh buffer
    jvpprep = DI.prepare_pushforward(
        prob.F, similar(r), jvp_backend, x, (zero(x),), DI.Constant(p); strict = Val(false))
    C = prep_context_type(jvp_backend, p)
    return DIJacobian(C, jvp_backend, nothing, jvpprep, similar(r))
end

function jvp!!(Jv, prep::DIJacobian{<:AutoSparse, <:Any, <:Any, <:Any, C},
        prob, x, v, p) where {C}
    check_context(prep.backend, C, p)
    DI.pushforward!(
        prob.F, prep.y, (Jv,), prep.jvpprep, dense_ad(prep.backend), x, (v,), DI.Constant(p)
    )
    return Jv
end

function jacobian!!(
        J, prep::DIJacobian{<:Any, <:Any, <:Any, <:Any, C}, prob, x, p) where {C}
    check_context(prep.backend, C, p)
    # an empty iterate has no column, so there is nothing to write; DI with `AutoFiniteDiff()`
    # raises "range must be non-empty" there
    isempty(x) && return J
    DI.jacobian!(prob.F, prep.y, J, prep.jacprep, prep.backend, x, DI.Constant(p))
    return J
end

jacobian!!(J::AbstractMatrix, ::Nothing, prob, x::AbstractVector, p) = (prob.J(J, x, p); J)
function jacobian!!(
        J::AbstractMatrix, s::JacobianFunction, prob, x::AbstractVector, p)
    s.f(J, x, p)
    return J
end
