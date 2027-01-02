# The shift `J + c M` of a device matrix in compressed sparse row form, on the three arrays of the
# format: `rowptr`, `colval` and `nzval`. `M` is the identity `I`, the vector of a diagonal, a dense
# matrix, or the named tuple `(; rowptr, colval, nzval)` of a CSR matrix. The CUDA extension calls
# these functions for a `CuSparseMatrixCSR`, which has no linear view of its diagonal and no scalar
# indexing.

# Entry `(i, j)` of `M`.
@inline csr_entry(M::UniformScaling, i, j) = M[i, j]
@inline csr_entry(w::AbstractVector{S}, i, j) where {S} = i == j ? (@inbounds w[i]) :
                                                          zero(S)
@inline csr_entry(M::AbstractMatrix, i, j) = @inbounds M[i, j]
@inline function csr_entry(M::NamedTuple, i, j)
    @inbounds for k in M.rowptr[i]:(M.rowptr[i + 1] - 1)
        M.colval[k] == j && return M.nzval[k]
    end
    return zero(eltype(M.nzval))
end

# A zero of `M` adds nothing, so that a `c` that is not finite reaches no other entry.
@kernel function csr_shift_kernel!(nzval, @Const(rowptr), @Const(colval), c, M)
    i = @index(Global, Linear)
    @inbounds for k in rowptr[i]:(rowptr[i + 1] - 1)
        m = csr_entry(M, i, colval[k])
        iszero(m) || (nzval[k] += c * eltype(nzval)(m))
    end
end

# Add `c M` to the stored entries `nzval`. A nonzero entry of `M` at a position that the pattern
# lacks is not added: `csr_holds` tells whether there is one.
function csr_shift!(nzval::AbstractVector{T}, rowptr, colval, c, M) where {T}
    backend = get_backend(nzval)
    csr_shift_kernel!(backend)(nzval, rowptr, colval, T(c), M; ndrange = length(rowptr) - 1)
    isgpu(backend) && synchronize(backend)
    return nzval
end

# A zero of `M` adds nothing, so that a `c` that is not finite reaches no other entry.
@kernel function csr_add_kernel!(J, c, M)
    i = @index(Global, Linear)
    @inbounds for k in M.rowptr[i]:(M.rowptr[i + 1] - 1)
        m = M.nzval[k]
        iszero(m) || (J[i, M.colval[k]] += c * eltype(J)(m))
    end
end

# Add `c M` to the dense `J`, for a CSR `M`.
function csr_add!(J::AbstractMatrix{T}, c, M::NamedTuple) where {T}
    backend = get_backend(J)
    csr_add_kernel!(backend)(J, T(c), M; ndrange = size(J, 1))
    isgpu(backend) && synchronize(backend)
    return J
end

@inline csr_nonzeros(::UniformScaling, n) = n
@inline csr_nonzeros(M::AbstractArray, n) = count(!iszero, M)
@inline csr_nonzeros(M::NamedTuple, n) = count(!iszero, M.nzval)
@inline csr_eltype(M::NamedTuple) = eltype(M.nzval)
@inline csr_eltype(M) = eltype(M)

# Whether the pattern holds the position of every nonzero entry of `M`: the shift of a zero matrix
# by `M` then has as many nonzero entries as `M`.
function csr_holds(rowptr, colval, M)
    S = csr_eltype(M)
    nzval = fill!(similar(colval, S), zero(S))
    csr_shift!(nzval, rowptr, colval, one(S), M)
    return count(!iszero, nzval) == csr_nonzeros(M, length(rowptr) - 1)
end
