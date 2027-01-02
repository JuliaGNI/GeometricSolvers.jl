- **`regularization > 0` and `PseudoTransient` work with a `CuSparseMatrixCSR` `jacobian_prototype`.**
  The shift of the Jacobian, by `μ I` or by a mass, threw an error on that matrix type. A mass can be
  a `CuVector`, a `CuMatrix`, a `Diagonal` or a `CuSparseMatrixCSR`, and a `CuSparseMatrixCSR` mass
  also serves a dense Jacobian and a matrix-free method on a `CuVector` iterate.
- **`regularization > 0` refuses a sparse `jacobian_prototype` without the whole diagonal at `init`.**
  It raises an `ArgumentError` that names the cause. Under a `PseudoTransient` with a mass, the
  prototype needs the positions of the mass instead. Before, a `SparseMatrixCSC` prototype failed at
  the first factorisation with an error about a changed sparsity pattern.
