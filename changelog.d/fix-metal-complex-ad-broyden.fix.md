- **The batched `ComplexF32` kernel of `Newton` with `BroydenUpdate(2)` and an AD Jacobian compiles
  on Metal again.** The static AD Jacobian checks each entry for a non-finite residual value, and
  with these checks inlined the kernel of `solve_batch!(X, prob, method, P)` failed with
  "Compilation to native code failed". The Jacobian entries are now read in a function of their own,
  and their values do not change. The static AD Jacobian also allocates nothing of its own where the
  residual returns an `MVector`.
