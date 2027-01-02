using SparseArrays: getcolptr, nonzeros, rowvals, sparse

# The CSR arrays of a host matrix, in the storage `S`: the CSC arrays of its transpose.
function csr_arrays(S, A)
    At = sparse(transpose(A))
    return (; rowptr = S(Int32.(getcolptr(At))), colval = S(Int32.(rowvals(At))),
        nzval = S(nonzeros(At)))
end
