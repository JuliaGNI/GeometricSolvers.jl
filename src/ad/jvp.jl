# The R3 Jacobian–vector product: one pushforward, and exactly one evaluation of the residual.
#
# The merit derivative of a line search is `φ′(α) = F(x + αd)ᵀ J(x + αd) d`, and one
# Jacobian–vector product gives it for the cost of one directional derivative, where the whole
# Jacobian costs `n`. The mixed-precision refinement residual is the other consumer.
#
# Through DifferentiationInterface that is its prepared `pushforward!`; through the chunked mode
# one `N = 1` dual pass in its own buffers, which leaves the Jacobian buffers untouched.

function jvp!!(
        Jv, prep::DIJacobian{<:Any, <:Any, <:Any, <:Any, C}, prob, x, v, p) where {C}
    check_context(prep.backend, C, p)
    DI.pushforward!(
        prob.F, prep.y, (Jv,), prep.jvpprep, prep.backend, x, (v,), DI.Constant(p))
    return Jv
end

function jvp!!(Jv, prep::ChunkedForwardDiff, prob, x, v, p)
    prep.xdual1 .= seed.(prep.xdual1, x, tuple.(v))
    prob.F(prep.rdual1, prep.xdual1, p)
    Jv .= dual_partial.(prep.rdual1, 1)
    return Jv
end

"""
    JacobianMatrixJVP(J)

The R3 JVP preparation when the problem provides an analytic Jacobian `prob.J(J, x, p)`: a preallocated
`m × n` matrix buffer `J` (`m = n` unless the problem has more residuals than unknowns) into
which [`jvp!!`](@ref) evaluates `prob.J(J, x, p)` and multiplies by `v`
via [`mul!!`](@ref). Because this buffer is distinct from Newton's Jacobian buffer, evaluating a
line-search slope under Jacobian reuse (`reuse > 1`) leaves the held Newton Jacobian untouched.
"""
struct JacobianMatrixJVP{M <: AbstractMatrix}
    J::M
end

"""
    JVPFunction(jvp!)

The Jacobian–vector product of a matrix-free problem, as the `jacobian` field of a
[`Newton`](@ref) with a matrix-free linear method ([`matrix_free`](@ref)) takes it:
`jvp!(Jv, x, v, p)` writes ``J v`` into `Jv`, output first, as [`jvp!!`](@ref) takes it. On a
[`StationarityProblem`](@ref) it is the product on the unknowns `x[U]`. A problem that no array
can hold the Jacobian of — an expensive residual whose every column costs a full evaluation, or a
device array — solves through it:

```julia
jvp!(Jv, x, v, p) = (Jv .= (3 .* x .^ 2 .+ 2) .* v; Jv)
method = Newton(; linsolve = GMRES(; maxiter = 10), jacobian = JVPFunction(jvp!))
```

A callback that returns `nothing` is accepted, as are the vectors of a device backend: the call is
`jvp!(Jv, x, v, p)` on the storage of the iterate, and the product is counted by the solve.
"""
struct JVPFunction{F}
    jvp!::F
end

@inline function jvp!!(Jv, prep::JVPFunction, prob, x, v, p)
    prep.jvp!(Jv, x, v, p)
    return Jv
end

# The R3 JVP preparation from an analytic Jacobian under globalization `g`. Only a line search
# that searches takes the slope of the merit, so `Static`, `DogLeg` and every other
# globalization get `nothing` and no `m × n` buffer.
function jacobian_matrix_jvp(::LineSearch, x, Fx)
    return JacobianMatrixJVP(buffer(x, eltype(x), length(Fx), length(x)))
end
jacobian_matrix_jvp(g, x, Fx) = nothing
jacobian_matrix_jvp(::Static, x, Fx) = nothing

function jvp!!(Jv::AbstractVector, prep::JacobianMatrixJVP, prob,
        x::AbstractVector, v::AbstractVector, p)
    prob.J(prep.J, x, p)
    mul!!(Jv, prep.J, v)
    return Jv
end

# The R1 value methods. The preparation is built from the problem and never from a method's
# operator, so `nothing` is the problem's own `J` and an `AutoForwardDiff` one dual
# evaluation of `F` — one partial, one residual evaluation, and no buffer. A `JacobianFunction`
# has no method here: a method's operator is not the derivative of the residual.
#
# The direction has the element type and the length of the iterate, as the line-search slope
# does: `v` is typed with `x`, so a direction of another element type is a host `MethodError`
# and no `Float64` value reaches a `Float32` kernel.
function jvp!!(::Nothing, ::Nothing, prob, x::StaticVector{N, T}, v::StaticVector{N, T},
        p) where {N, T}
    return prob.J(x, p) * v
end

function jvp!!(::Nothing, ::Nothing, prob, x::T, v::T, p) where {T <: Number}
    return prob.J(x, p) * v
end

function jvp!!(::Nothing, backend::AutoForwardDiff, prob, x::StaticVector{N, T},
        v::StaticVector{N, T}, p) where {N, T}
    D = dual_type(T, typeof(tag_of(backend, prob, x)), 1)
    xdual = SVector{N, D}(ntuple(i -> seed(zero(D), x[i], (v[i],)), Val(N)))
    return static_jvp(prob.F(xdual, p), T)
end

# The directional derivative of `rdual`, the residual of a dual iterate seeded in one direction:
# `M` is a type parameter of `rdual`, so that the vector type is inferred.
@inline function static_jvp(rdual::StaticVector{M, D}, ::Type{T}) where {M, D, T}
    return SVector{M, T}(ntuple(i -> dual_partial(rdual[i], 1), Val(M)))
end

function jvp!!(::Nothing, backend::AutoForwardDiff, prob, x::T, v::T, p) where {T <: Number}
    D = dual_type(typeof(x), typeof(tag_of(backend, prob, x)), 1)
    return dual_partial(prob.F(seed(zero(D), x, tuple(v)), p), 1)
end
